"""Query rewrite: the contract for the small model's output.

The rewrite model returns JSON. Its output drives control flow (which searches
run next), so it is validated against a strict schema before anything uses it.
Anything that doesn't fit the schema is treated as "no rewrite", and the
question is refused exactly as it would have been without this feature.
"""

import logging
from dataclasses import dataclass
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from app.config import settings
from app.generation.llm import create_chat, get_client, hosted_body
from app.generation.prompts import load_prompt

log = logging.getLogger(__name__)

Rephrasing = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)]


class Rephrasings(BaseModel):
    """Exactly what the rewrite prompt asks for: {"rephrasings": ["...", ...]}."""

    model_config = ConfigDict(extra="forbid")  # unknown keys mean the model ignored the format
    rephrasings: list[Rephrasing] = Field(min_length=1, max_length=3)


def parse_rephrasings(raw: str, original: str, limit: int = 3) -> list[str] | None:
    """Validate the model's JSON and return usable rephrasings, or None.

    None means "fall back to refusing". Rephrasings that merely repeat the
    original question, or each other, are dropped: they would only re-run the
    search that already failed.
    """
    try:
        parsed = Rephrasings.model_validate_json(raw)
    except ValidationError:
        return None

    seen = {original.strip().casefold()}
    usable = []
    for text in parsed.rephrasings:
        key = text.casefold()
        if key not in seen:
            seen.add(key)
            usable.append(text)
    return usable[:limit] or None


@dataclass
class RewriteResult:
    rephrasings: list[str] | None  # None means: refuse, as without this feature
    tokens: int = 0  # billed tokens of the rewrite call, reasoning included (the cost)


def request_rephrasings(question: str, provider: str | None = None) -> RewriteResult:
    """Ask the small model for rephrasings. rephrasings is None on ANY failure.

    Caps: one attempt (no SDK retries), rewrite_timeout_s, rewrite_max_tokens.
    A timeout, an API error, a reply cut off at the token cap (invalid JSON) or
    an off-contract reply all return None, which the graph turns into a refusal.
    """
    try:
        hosted = (provider or settings.llm_provider) == "hosted"
        client, default_model = get_client(provider, max_retries=0)
        model = settings.rewrite_model if hosted else default_model
        # reasoning_effort is a Groq/gpt-oss parameter; Ollama models don't take it
        effort = settings.rewrite_reasoning_effort
        extra = hosted_body(reasoning_effort=effort) if hosted else None
        prompt = load_prompt(settings.rewrite_prompt_file).render(
            question=question, n=str(settings.rewrite_max_variants)
        )
        response = create_chat(
            client,
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=settings.rewrite_max_tokens,
            response_format={"type": "json_object"},
            timeout=settings.rewrite_timeout_s,
            extra_body=extra,
        )
        raw = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        tokens = int(getattr(usage, "total_tokens", 0) or 0)
    except Exception as exc:  # noqa: BLE001 - any failure means "no rewrite", never a crash
        # The error text names the cause (model, auth, timeout) and holds no secrets
        log.warning("rewrite failed: %s: %s", type(exc).__name__, str(exc)[:200])
        return RewriteResult(None)
    return RewriteResult(
        parse_rephrasings(raw, question, limit=settings.rewrite_max_variants), tokens
    )
