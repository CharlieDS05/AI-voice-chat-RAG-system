"""The swappable LLM provider: one client, two backends.

Both local Ollama and hosted providers speak the OpenAI-compatible
protocol, so the ONLY difference between them is base_url, model
name, and API key. The switch is pure configuration, no branching
logic anywhere else in the codebase.
"""

from langsmith.wrappers import wrap_openai
from openai import OpenAI

from app.config import settings

# Appended when the model stops at max_answer_tokens, so a cut-off answer is never
# shown (or scored) as if it were complete.
TRUNCATION_NOTE = "(Answer cut off: it reached the length limit.)"


def get_client(provider: str | None = None, max_retries: int = 2) -> tuple[OpenAI, str]:
    """Return (client, model_name) for the requested or configured provider.

    max_retries=0 for calls with a time budget: the SDK's automatic retries would
    otherwise multiply the timeout.
    """
    provider = provider or settings.llm_provider

    if provider == "local":
        client = wrap_openai(
            OpenAI(base_url=settings.ollama_base_url, api_key="ollama", max_retries=max_retries)
        )
        return client, settings.ollama_model

    if not settings.hosted_api_key:
        raise ValueError(
            "Hosted mode selected but HOSTED_API_KEY is not set. Add it to your .env file."
        )
    client = wrap_openai(
        OpenAI(
            base_url=settings.hosted_base_url,
            api_key=settings.hosted_api_key,
            max_retries=max_retries,
        )
    )
    return client, settings.hosted_model


def complete(prompt: str, provider: str | None = None) -> str:
    """Send one prompt to the selected LLM and return its text reply.

    `provider` overrides the configured default ("local" | "hosted"),
    which is how the UI switch routes a single request without mutating
    global state.
    """
    client, model = get_client(provider)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=settings.temperature,
        max_tokens=settings.max_answer_tokens,
        timeout=settings.answer_timeout_s,
    )
    choice = response.choices[0]
    text = (choice.message.content or "").strip()
    if choice.finish_reason == "length":
        text = f"{text}\n\n{TRUNCATION_NOTE}" if text else TRUNCATION_NOTE
    return text
