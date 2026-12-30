"""Central, validated configuration for the RAG system.

All settings are read from environment variables / the .env file.
This is the single source of truth for the local-vs-hosted LLM switch.
"""

import os
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # reads from .env in development, but in production env vars can be set directly
        # and it will ignore the missing .env file
        env_file=".env",
        # explicitly specify encoding to avoid issues on different platforms
        env_file_encoding="utf-8",
        extra="ignore",  # ignore unrelated env variables instead of crashing
        # a validation error normally prints the input values, which include the API keys
        hide_input_in_errors=True,
    )

    # The switch. Pydantic enforces it's one of exactly these two values.
    # "="local"" assigns local as the default option
    llm_provider: Literal["local", "hosted"] = "local"

    # Local provider (Ollama)
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.2:3b"

    # Hosted provider (OpenAI-compatible)
    hosted_base_url: str = "https://api.openai.com/v1"
    hosted_model: str = "gpt-4o-mini"
    # repr=False: never print the secret when the object is printed
    hosted_api_key: str = Field(default="", repr=False)
    # OpenRouter only: which hosts may serve the model, comma-separated, in order of
    # preference. OpenRouter otherwise picks a host per request, and hosts differ in
    # speed, precision and how they report errors, so results would not be repeatable.
    hosted_providers: str = ""

    # Evaluation judge (defaults to generation provider if unset)
    judge_base_url: str = ""
    judge_model: str = ""
    judge_api_key: str = Field(default="", repr=False)

    # Server
    server_name: str = "127.0.0.1"

    # Embeddings & vector store
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_dir: str = "chroma_db"
    collection_name: str = "documents"

    # Ingestion & chunking
    chunk_size: int = 1000
    chunk_overlap: int = 150
    min_chunk_chars: int = 50

    # Hybrid retrieval
    retrieval_k: int = 10  # candidates pulled from each retriever before fusion
    rrf_k: int = 60  # RRF damping constant
    hybrid_top_n: int = 10  # fused candidates kept, the reranker's input pool

    # Reranking
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_top_k: int = 4  # final chunks handed to the LLM

    # Generation
    temperature: float = 0.0
    # Shared by the model's hidden reasoning and the visible answer. At 512, 9 of 31
    # benchmark answers (2 Dec 2026) hit the limit: reasoning alone used up to 510.
    # Finished answers used at most 439. It is a ceiling, not a cost: answers that
    # finish early use (and are billed for) only what they need.
    max_answer_tokens: int = 2048
    # Per attempt; the SDK may retry twice (it honours rate-limit waits)
    answer_timeout_s: float = Field(default=30.0, gt=0, le=120)
    prompt_file: str = "prompts/rag_system.yaml"

    # Answerability gate
    refusal_threshold: float = -5.0  # top rerank score below this -> refuse
    refusal_message: str = (
        "I don't have enough information in the provided documents to answer that."
    )
    # Shown when the answering model can't be reached (rate limit, timeout, outage).
    # It's a refusal with its own reason, so metrics never count it as a content one.
    unavailable_message: str = (
        "The answering service is busy right now. Please try again in a minute."
    )

    # Query rewrite (feature 1): one retry for near-miss questions.
    # Between rewrite_floor and refusal_threshold, a small model rephrases the
    # question; retrieval runs again and the gate re-scores against the ORIGINAL
    # question. Floor from measurement (4-9 Dec 2026): the largest score lift any
    # rewrite produced was +1.81 (-6.44 -> -4.63), so questions starting below
    # about -6.8 cannot be rescued; -7.0 adds a margin. Same rescues as -10.5,
    # less than half the rewrites (hard set 9 -> 4, benchmark 3 -> 0).
    rewrite_enabled: bool = True
    rewrite_floor: float = -7.0
    # Hosted only; local runs use ollama_model. llama-3.1-8b-instant was shut down
    # on Groq's free/dev tiers on 16 Aug 2026; Groq's named replacement is gpt-oss-20b.
    rewrite_model: str = "openai/gpt-oss-20b"
    # gpt-oss is a reasoning model: hidden reasoning shares max_tokens with the JSON
    # (the lesson from MAX_ANSWER_TOKENS). Low effort keeps it fast and short.
    rewrite_reasoning_effort: Literal["low", "medium", "high"] = "low"
    rewrite_max_variants: int = Field(default=3, ge=1, le=3)
    rewrite_max_tokens: int = Field(default=1024, ge=32, le=2048)
    rewrite_timeout_s: float = Field(default=5.0, gt=0, le=30)
    rewrite_prompt_file: str = "prompts/rewrite.yaml"

    # Evidence-gathering agent (feature 2). Off by default; the public server turns it on
    # in deploy/deploy.sh. It answers more questions but takes about 5 s instead of 2.6 s
    # (23 Dec 2026), and on Groq's free tier it handles only about one question a minute.
    # The agent always searches with the hosted provider, so it needs HOSTED_API_KEY.
    agent_enabled: bool = False

    # Evidence-gathering agent (feature 2): read-only tools. These shape what the tools
    # return (to the agent and to MCP clients). Groq's free tier allows 8,000 tokens per
    # minute and every agent call re-sends the conversation, so results are kept small:
    # on 20 Dec 2026 a 5-call question with 4 x 300-character excerpts used 8,403 tokens.
    agent_search_top_k: int = Field(default=3, ge=1, le=10)  # passages per search call
    # Passages each agent search scores with the cross-encoder; 0 skips it and keeps the
    # fused BM25 + vector order. On the server (28 Dec 2026) scoring took about 0.08 s per
    # passage: 3.5 searches of 10 are 2.8 s of a 6.8 s answer. It only orders what the
    # agent sees: the gate scores everything again, against the original question.
    # Robustness set, 28 Dec 2026: 5 matches 10 (25 of 39 answered, the expected page
    # found for 27); 0 is worse (22 answered, found for 24). All declined 8 of 8.
    agent_rerank_candidates: int = Field(default=5, ge=0, le=10)
    agent_snippet_chars: int = Field(default=200, ge=100, le=2000)
    agent_page_max_chars: int = Field(default=2500, ge=500, le=8000)  # read_page cap
    # Older tool results are re-sent shortened to ids, pages and this many characters:
    # the model has already read them in full and only needs the ids for its DONE line.
    agent_history_excerpt_chars: int = Field(default=60, ge=0, le=300)

    # The evidence-gathering loop (feature 2, step 4). Hosted provider only.
    # gpt-oss-20b, not the answer model: each Groq model has its own 8,000
    # tokens-per-minute budget, so the search loop can't use up the answer's.
    agent_model: str = "openai/gpt-oss-20b"
    agent_reasoning_effort: Literal["low", "medium", "high"] = "low"
    # Spec: at most 6. Default 5 so a question can always afford its final model call
    # (the DONE line): on 20 Dec 2026 a question that used all 6 calls had spent 6,262
    # tokens and needed about 1,400 more to finish, over the cap below. 5 calls plus
    # that final call measured about 6,200. The prompt tells the model this number.
    agent_max_tool_calls: int = Field(default=5, ge=1, le=6)
    # All loop calls of one question together, counting full prompts: Groq's prefix
    # cache hit only 29% of prompt tokens on 20 Dec 2026 and missed a whole call, so it
    # can't be relied on. Checked before each call against the projected next prompt,
    # so only one reply can go over, by at most agent_call_max_tokens:
    # 6,500 + 512 stays under Groq's 8,000 per minute.
    agent_max_tokens: int = Field(default=6500, ge=1000, le=100_000)
    agent_max_seconds: float = Field(default=30.0, gt=0, le=120)
    # One reply, hidden reasoning included. Replies used 34-151 tokens (20 Dec 2026).
    agent_call_max_tokens: int = Field(default=512, ge=128, le=4096)
    agent_call_timeout_s: float = Field(default=10.0, gt=0, le=60)
    agent_prompt_file: str = "prompts/agent.yaml"
    # The gate (feature 2, step 5). The pool is re-scored against the ORIGINAL question.
    # per_chunk: every chunk shown to the answer step must pass on its own (default).
    # top_score: the pipeline's rule, the best chunk passes and the rest go along.
    # Step 7 measures both on the robustness set.
    agent_gate_mode: Literal["per_chunk", "top_score"] = "per_chunk"
    # Chunks shown to the answer step. 10, not 6: with 6, a passage that answered the
    # question could pass the gate and still be cut (seen 23 Dec 2026). Measured on the
    # robustness set: 27 of 39 answered instead of 26, none lost, 8 of 8 declined.
    agent_max_context_chunks: int = Field(default=10, ge=1, le=10)
    # When the search budget (tool calls or tokens) runs out:
    # gate: searching ends, and the gate judges the evidence found so far, by the same
    # rule as always. It never answers on weaker evidence. Time limits always refuse.
    # refuse: refuse without looking at what was found (the original rule).
    # Measured 23 Dec 2026, robustness set: 26 of 39 answered with gate, 18 with refuse,
    # and all 8 unanswerable questions declined with both.
    agent_on_limit: Literal["refuse", "gate"] = "gate"
    # Shown when a limit ended the search and what was found isn't enough to answer
    agent_limit_message: str = (
        "I couldn't finish searching the documents within my limits, so I won't guess. "
        "Please try a narrower question."
    )

    # Self-check (feature 3): is every claim supported by the passages, and does the
    # answer address the question? One call per answer. Not part of any graph yet:
    # evaluation/self_check_eval.py measures it on saved answers first. On 182 of them
    # (30 Dec 2026), 120b at low effort failed 6 of 120 good answers and 33 of 40 bad
    # ones. 20b missed more; more effort left 1 check in 10 without a usable reply.
    self_check_model: str = "openai/gpt-oss-120b"
    self_check_reasoning_effort: Literal["low", "medium", "high"] = "low"
    # Hidden reasoning, plus up to 12 claims with a quote each
    self_check_max_tokens: int = Field(default=3000, ge=256, le=8192)
    self_check_timeout_s: float = Field(default=15.0, gt=0, le=60)
    self_check_prompt_file: str = "prompts/self_check.yaml"

    # Voice
    whisper_model: str = "mlx-community/whisper-base-mlx"
    piper_voice: str = "models/voices/en_US-lessac-medium.onnx"

    # Hugging Face Hub
    # sentence-transformers contacts the HF Hub at import/load time; on a
    # throttled connection this measured 346s vs 5.7s offline. Enable once
    # models are cached locally.
    hf_offline: bool = False

    # API
    api_key: str = Field(default="", repr=False)  # empty = /ask refuses every request (503)
    rate_limit: str = "10/minute"
    api_port: int = 8000

    # fastembed model cache — explicit so it persists and can be baked into images
    fastembed_cache: str = "models/fastembed"

    # Demo mode: public deployment with a preloaded corpus.
    demo_mode: bool = False
    demo_corpus_name: str = "the NIST AI Risk Management Framework"
    demo_corpus_attribution: str = (
        "Source: NIST AI 100-1, Artificial Intelligence Risk Management Framework "
        "(AI RMF 1.0), January 2023, https://doi.org/10.6028/NIST.AI.100-1. "
        "A U.S. Government work, not subject to copyright in the United States."
    )
    demo_examples: str = (  # pipe-separated
        "What are the four core functions of the AI RMF?"
        "|What makes an AI system trustworthy?"
        "|How does the framework approach measuring AI risk?"
        "|What does the framework say about training a transformer model?"
    )

    # Tracing (LangSmith). Off unless BOTH the switch and a key are set.
    langsmith_tracing: bool = False
    langsmith_api_key: str = Field(default="", repr=False)
    langsmith_project: str = "rag-dev"  # the server uses its own project
    app_version: str = "dev"  # the server sets this to the image's git commit

    @model_validator(mode="after")
    def _rewrite_floor_below_threshold(self):
        # A floor at or above the threshold would make the rewrite band empty or
        # inverted; fail at startup instead of silently never rewriting.
        if self.rewrite_floor >= self.refusal_threshold:
            raise ValueError(
                f"REWRITE_FLOOR ({self.rewrite_floor}) must be below "
                f"REFUSAL_THRESHOLD ({self.refusal_threshold})"
            )
        return self

    @model_validator(mode="after")
    def _openrouter_names_its_hosts(self):
        # Both or neither: OpenRouter without a host list picks hosts at random, and
        # other APIs reject the routing field this setting adds to every request
        if self.uses_openrouter and not self.provider_order:
            raise ValueError("HOSTED_BASE_URL is OpenRouter: set HOSTED_PROVIDERS (e.g. groq)")
        if self.provider_order and not self.uses_openrouter:
            raise ValueError("HOSTED_PROVIDERS only works when HOSTED_BASE_URL is OpenRouter")
        return self

    @model_validator(mode="after")
    def _agent_needs_a_hosted_key(self):
        # The agent's search loop always uses the hosted provider: fail at startup,
        # not on the first question
        if self.agent_enabled and not self.hosted_api_key:
            raise ValueError("AGENT_ENABLED=true needs HOSTED_API_KEY (the agent searches with it)")
        return self

    @property
    def uses_openrouter(self) -> bool:
        return urlparse(self.hosted_base_url).hostname == "openrouter.ai"

    @property
    def provider_order(self) -> list[str]:
        return [p.strip().lower() for p in self.hosted_providers.split(",") if p.strip()]

    @property
    def hosted_route(self) -> str:
        """Who serves the hosted models, e.g. "openrouter.ai/groq". Saved in every
        evaluation report, so runs over different routes are never merged."""
        host = urlparse(self.hosted_base_url).hostname or ""
        return "/".join([host, ",".join(self.provider_order)]) if self.provider_order else host

    @property
    def tracing_enabled(self) -> bool:
        return self.langsmith_tracing and bool(self.langsmith_api_key)


# A single shared instance the rest of the app imports.
# Here the instructions for how to configure the app are centralized, and Pydantic
# will validate the settings on startup, erroring if something is misconfigured.
settings = Settings()

# Bridge to the process environment: HF libraries read os.environ, and
# pydantic-settings does not export .env values there automatically.
if settings.hf_offline:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Same bridge for tracing: the LangSmith library reads os.environ only.
# Tracing without a key is forced off, so a half-configured server never tries.
if settings.tracing_enabled:
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
else:
    os.environ["LANGSMITH_TRACING"] = "false"
