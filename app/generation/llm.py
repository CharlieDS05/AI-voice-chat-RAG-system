"""The swappable LLM provider: one client, two backends.

Both local Ollama and hosted providers speak the OpenAI-compatible
protocol, so the ONLY difference between them is base_url, model
name, and API key. The switch is pure configuration, no branching
logic anywhere else in the codebase.
"""

from langsmith.wrappers import wrap_openai
from openai import (
    APIConnectionError,
    APIStatusError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from app.config import settings

# Appended when the model stops at max_answer_tokens, so a cut-off answer is never
# shown (or scored) as if it were complete.
TRUNCATION_NOTE = "(Answer cut off: it reached the length limit.)"


class ModelUnavailable(Exception):
    """The provider replied, but without an answer, for a reason that isn't a bug here:
    credit used up, or an upstream failure reported inside a 200 response."""


# What callers catch to refuse with "busy" instead of failing the request.
# Everything else (bad key 401, unknown model 404, bad request 400) must fail loudly.
UNAVAILABLE = (RateLimitError, APIConnectionError, InternalServerError, ModelUnavailable)

# 402: no credit left. 408: the provider timed out. The SDK has no class for either.
_UNAVAILABLE_STATUS = {402, 408}

# How Groq names output it rejects (a tool call where none was allowed or a malformed
# one, and text it can't parse), with the words of its messages. OpenRouter drops the
# code and keeps only the message (seen 23 Dec 2026), so the words are needed too.
_REJECTED_OUTPUT = {
    "tool_use_failed": ("tool choice is none", "failed to call a function", "tool call validation"),
    "output_parse_failed": ("could not be parsed", "parsing failed"),
}


def hosted_body(**params) -> dict:
    """Extra request fields for a hosted call. On OpenRouter this adds the host list;
    allow_fallbacks=False means only those hosts, never a silent switch to another."""
    if settings.provider_order:
        params["provider"] = {"order": settings.provider_order, "allow_fallbacks": False}
    return params


def rejected_output(exc: Exception) -> str | None:
    """The provider's code when it rejected what the MODEL wrote, else None.

    Groq puts it in error.code. OpenRouter puts its own number there, so the whole
    error is searched, for the code and for Groq's own words.
    """
    text = f"{getattr(exc, 'code', '')} {getattr(exc, 'body', '')} {exc}".lower()
    named = [code for code in _REJECTED_OUTPUT if code in text]  # the code is exact: it wins
    worded = [c for c, words in _REJECTED_OUTPUT.items() if any(w in text for w in words)]
    return next(iter(named + worded), None)


def create_chat(client, **request):
    """One chat completion that either has a reply in it or raises."""
    try:
        response = client.chat.completions.create(**request)
    except APIStatusError as exc:
        status = getattr(exc, "status_code", None)
        # OpenRouter also uses 403 for a key that reached its own spending limit
        if status in _UNAVAILABLE_STATUS or (status == 403 and "limit" in str(exc).lower()):
            raise ModelUnavailable(str(exc)) from exc
        raise
    # OpenRouter can report a failure inside a 200: no choices, or finish_reason "error"
    choices = getattr(response, "choices", None)
    if not choices:
        raise ModelUnavailable(f"no reply: {getattr(response, 'error', None)}")
    if getattr(choices[0], "finish_reason", None) == "error":
        raise ModelUnavailable(f"reply failed: {getattr(choices[0], 'error', None)}")
    return response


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
    hosted = (provider or settings.llm_provider) == "hosted"
    response = create_chat(
        client,
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=settings.temperature,
        max_tokens=settings.max_answer_tokens,
        timeout=settings.answer_timeout_s,
        extra_body=hosted_body() if hosted else None,
    )
    choice = response.choices[0]
    text = (choice.message.content or "").strip()
    if choice.finish_reason == "length":
        text = f"{text}\n\n{TRUNCATION_NOTE}" if text else TRUNCATION_NOTE
    return text
