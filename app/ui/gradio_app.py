"""Gradio UI: chat with documents through the RAG graph.

Two modes. Local: upload PDFs and switch engines. Demo (DEMO_MODE=true):
a preloaded read-only corpus, a fixed engine, and no upload widget.

Architecture note: this module owns the LONG-LIVED state a server
needs, the compiled graph and the BM25 index. Both are rebuilt
whenever a new document is indexed, because BM25 is in-memory
statistics over the corpus and goes stale the moment Chroma grows.
"""

from urllib.parse import urlparse

import gradio as gr

from app.config import settings
from app.graph import build_graph
from app.ingestion.loader import ingest_pdf
from app.retrieval.bm25 import build_bm25_index
from app.retrieval.vectorstore import index_chunks
from app.tracing import run_config
from app.ui.theme_vercel import (  # noqa: F401
    CSS,
    THEME,
    data_notice_html,
    flow_html,
    footer_html,
    hero_html,
    local_setup_html,
    monitoring_html,
    nav_html,
    steps_html,
    workspace_head_html,
)

# Graceful voice degradation: if the user doesn't have the optional dependencies installed,
# the voice panel will be hidden and the app will still work for text-only chat.
try:
    from app.voice.stt import transcribe
    from app.voice.tts import synthesize

    VOICE_AVAILABLE = True
except ImportError:
    VOICE_AVAILABLE = False


class RagApp:
    """Holds the compiled graph; rebuilds it when the corpus changes."""

    def __init__(self) -> None:
        self.graph = None
        try:
            self.rebuild()  # pick up any previously indexed corpus
        except ValueError:
            pass  # empty Chroma on first launch: fine, wait for an upload

    def rebuild(self) -> None:
        self.graph = build_graph(build_bm25_index())  # the agent when AGENT_ENABLED

    # Event handlers

    def upload(self, file_path: str | None) -> str:
        if not file_path:
            return "No file received."
        try:
            chunks = ingest_pdf(file_path)
            count = index_chunks(chunks)
            self.rebuild()
            return f"Indexed {count} chunks. Ready to chat."
        except (FileNotFoundError, ValueError) as exc:
            return f"Error — {exc}"

    def chat(self, message: str, history: list[dict], provider: str = "local") -> str:
        if self.graph is None:
            if settings.demo_mode:
                return "The demo corpus is not loaded yet. Please try again shortly."
            return "Please upload a PDF first — I have no documents indexed yet."

        try:
            state = self.graph.invoke(
                {"question": message, "provider": provider}, config=run_config("ui")
            )
        except ValueError as exc:  # hosted selected but no API key
            return f"Error — {exc}"

        if state["refused"]:
            return state["answer"]

        sources = {f"{s['source']}, p.{s['page']}" for s in state["sources"]}
        cited = "\n".join(f"- {s}" for s in sorted(sources))
        return f"{state['answer']}\n\n**Evidence shown to the model:**\n{cited}"

    def voice_ask(self, audio_path: str | None, provider: str = "local"):
        if self.graph is None:
            if settings.demo_mode:
                return "", "The demo corpus is not loaded yet.", None
            return "", "Please upload a PDF first.", None

        question = transcribe(audio_path)
        if not question:
            return "", "I couldn't hear anything — try recording again.", None

        try:
            state = self.graph.invoke(
                {"question": question, "provider": provider}, config=run_config("voice")
            )
        except ValueError as exc:
            return question, f"Error — {exc}", None

        answer = state["answer"]

        if not state["refused"]:
            sources = {f"{s['source']}, p.{s['page']}" for s in state["sources"]}
            answer_display = f"{answer}\n\n**Evidence:** " + "; ".join(sorted(sources))
        else:
            answer_display = answer

        # Speak ONLY the answer text, citations are for the screen.
        audio_out = synthesize(answer)
        return question, answer_display, audio_out


TRACE_RETENTION_DAYS = 14  # configured on the LangSmith project; stated here for visitors

# OpenAI-compatible hosts the hosted switch is known to point at. Anything else
# falls back to the bare hostname, so the disclosure is never vaguer than the config.
_PROVIDER_NAMES = {
    "api.groq.com": "Groq",
    "api.openai.com": "OpenAI",
    "api.together.xyz": "Together AI",
    "openrouter.ai": "OpenRouter",
    "api.fireworks.ai": "Fireworks AI",
    "api.mistral.ai": "Mistral",
}


def _engine(provider: str) -> tuple[str, str]:
    """(provider display name, model id) for an engine, read from live settings."""
    if provider == "hosted":
        host = urlparse(settings.hosted_base_url).hostname or ""
        name = _PROVIDER_NAMES.get(host, host or "API provider")
        if settings.provider_order:  # a router: also name who really receives the text
            hosts = " or ".join(p.capitalize() for p in settings.provider_order)
            name = f"{hosts} via {name}"
        return name, settings.hosted_model
    return "Ollama", settings.ollama_model


def _privacy_text(provider: str) -> str:
    """Live privacy disclosure — must match the selected engine, not the default."""
    name, model = _engine(provider)
    if provider == "local" and not settings.tracing_enabled:
        return "**Local** — documents, embeddings, and answers stay on this machine."
    if provider == "local":
        text = "**Local** — the model runs on this machine."
    else:
        text = (
            f"**Hosted** — your question and the retrieved excerpts are sent to {name} (`{model}`)."
        )
    if settings.tracing_enabled:
        text += (
            "\n\n**Monitoring** — each question, its retrieved excerpts, and the answer "
            f"are recorded in LangSmith and kept for {TRACE_RETENTION_DAYS} days."
        )
    return text


def _mode_changed(mode: str):
    """Public demo: Hosted shows the live chat, Local shows how to run it yourself."""
    return gr.Column(visible=mode == "hosted"), gr.Column(visible=mode == "local")


def build_demo() -> gr.Blocks:
    app = RagApp()
    demo_mode = settings.demo_mode
    traced = settings.tracing_enabled
    threshold = settings.refusal_threshold
    corpus_name = settings.demo_corpus_name
    provider_name, model = _engine(settings.llm_provider)

    if demo_mode:
        tagline = f"Ask questions about {corpus_name}. Every answer cites its evidence."
        corpus_pill = "preloaded · read-only" if app.graph is not None else "not loaded"
    else:
        tagline = "Ask questions of your own documents. Every answer cites its evidence."
        corpus_pill = "loaded" if app.graph is not None else "awaiting upload"

    raw = {"elem_classes": "vx-raw"}  # un-boxed wrapper for hand-written sections

    with gr.Blocks(title="rag-voice-chat") as demo:
        gr.HTML(nav_html(), **raw)
        gr.HTML(hero_html(tagline, corpus_pill, model, provider_name, threshold, traced), **raw)
        gr.HTML(steps_html(demo_mode, threshold), **raw)
        gr.HTML(workspace_head_html(demo_mode, corpus_name), **raw)

        if demo_mode:
            # Public demo: read-only corpus and a fixed engine. The upload widget is
            # never built, so there is nothing for a visitor to re-enable.
            provider = gr.State(settings.llm_provider)
            with gr.Group(elem_id="mode-panel"):
                mode = gr.Radio(
                    choices=[("Hosted: ask here", "hosted"), ("Local: run it yourself", "local")],
                    value="hosted",
                    label="How do you want to use it?",
                    info="Hosted answers here from the preloaded document. Local shows how "
                    "to run it on your machine with your own PDFs.",
                    elem_id="mode-switch",
                )
            with gr.Column(visible=True) as hosted_view:
                gr.HTML(
                    data_notice_html(
                        corpus_name,
                        hosted=settings.llm_provider == "hosted",
                        provider_name=provider_name,
                        model=model,
                        traced=traced,
                        retention_days=TRACE_RETENTION_DAYS,
                        attribution=settings.demo_corpus_attribution,
                    ),
                    **raw,
                )
                examples = [q.strip() for q in settings.demo_examples.split("|") if q.strip()]

                def demo_chat(message: str, history: list[dict]) -> str:
                    return app.chat(message, history, settings.llm_provider)

                with gr.Column(elem_id="chat-panel"):
                    gr.ChatInterface(
                        fn=demo_chat,
                        # No additional_inputs here, so Gradio renders the examples as
                        # clickable cards inside the chat instead of a table beneath it.
                        examples=examples,
                        # Caching would call the LLM at startup and log traces no visitor made.
                        cache_examples=False,
                        chatbot=gr.Chatbot(
                            height=520,
                            show_label=False,
                            placeholder=(
                                "<div style='color:#8f8f8f;font-size:0.9375rem;'>"
                                "Pick a suggestion or write your own question."
                                "</div>"
                            ),
                        ),
                        textbox=gr.Textbox(
                            placeholder=f"Ask a question about {corpus_name}…",
                            show_label=False,
                        ),
                    )
            with gr.Column(visible=False) as local_view:
                gr.HTML(local_setup_html(), **raw)
            mode.change(_mode_changed, inputs=mode, outputs=[hosted_view, local_view])
        else:
            # Running on your own machine: uploads are always available, and the
            # engine starts on the configured default (local in .env.example).
            with gr.Group(elem_id="corpus-panel"):
                with gr.Row():
                    file_box = gr.File(
                        label="Upload a PDF",
                        file_types=[".pdf"],
                        type="filepath",
                        elem_id="file-box",
                    )
                    status = gr.Textbox(
                        label="Index status",
                        interactive=False,
                        elem_id="status-box",
                        placeholder="Nothing indexed this session yet. Upload a PDF to start.",
                    )
            file_box.upload(app.upload, inputs=file_box, outputs=status)

            with gr.Group(elem_id="provider-panel"):
                provider = gr.Radio(
                    choices=["local", "hosted"],
                    value=settings.llm_provider,
                    label="Answer engine",
                    info="Hosted needs HOSTED_API_KEY in .env; see the README.",
                    elem_id="provider-switch",
                )
                privacy_note = gr.Markdown(_privacy_text(settings.llm_provider))
            provider.change(_privacy_text, inputs=provider, outputs=privacy_note)

            with gr.Column(elem_id="chat-panel"):
                gr.ChatInterface(
                    fn=app.chat,
                    additional_inputs=[provider],
                    chatbot=gr.Chatbot(
                        height=520,
                        show_label=False,
                        placeholder=(
                            "<div style='color:#8f8f8f;font-size:0.9375rem;'>"
                            "Upload a PDF above, then ask it anything."
                            "</div>"
                        ),
                    ),
                    textbox=gr.Textbox(
                        placeholder="Ask a question about your documents…",
                        show_label=False,
                    ),
                )

        if VOICE_AVAILABLE:
            with gr.Accordion("Voice mode", open=True, elem_id="voice-panel"):
                with gr.Row():
                    mic = gr.Audio(sources=["microphone"], type="filepath", label="Ask by voice")
                    heard = gr.Textbox(label="What I heard", interactive=False, elem_id="heard-box")
                voice_answer = gr.Markdown(label="Answer")
                speaker = gr.Audio(label="Spoken answer", autoplay=True)

                mic.stop_recording(
                    app.voice_ask,
                    inputs=[mic, provider],
                    outputs=[heard, voice_answer, speaker],
                )
        elif not demo_mode:
            gr.Markdown(
                "*Voice mode requires a native Apple Silicon run "
                "(MLX Whisper). Running in text-only mode.*"
            )

        agent_model = settings.agent_model if settings.agent_enabled else ""
        gr.HTML(flow_html(provider_name, threshold, agent=agent_model), **raw)
        gr.HTML(
            monitoring_html(
                traced,
                TRACE_RETENTION_DAYS,
                settings.rerank_top_k,
                threshold,
                agent=settings.agent_enabled,
            ),
            **raw,
        )
        gr.HTML(footer_html(), **raw)

    return demo


def main() -> None:
    print(
        f"Effective config: provider={settings.llm_provider}, "
        f"hosted={settings.hosted_base_url} ({settings.hosted_model}), "
        f"refusal_threshold={settings.refusal_threshold}, "
        f"hf_offline={settings.hf_offline}"
    )
    # localhost only, no public share link: privacy by default.
    build_demo().launch(
        server_name=settings.server_name,
        share=False,
        theme=THEME,
        css=CSS,
        show_error=True,
    )


if __name__ == "__main__":
    main()
