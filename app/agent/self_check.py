"""The self-check (feature 3): is each claim in an answer supported by the passages it
was written from, and does the answer address the question?

One model call reads the question, the answer and the passages. Its reply must fit a
strict schema (CheckReply): each claim with a quote, and who or what the quote is about.

Code checks that each quote is really on one of the pages. A quote that isn't there is
recorded, but doesn't fail the answer by itself. Measured on 182 saved answers (30 Dec
2026): the model sometimes rewords a real sentence, so that rule failed 4 more good
answers and caught no wrong one that the other findings had missed.

If the check itself can't be done (timeout, provider down, invalid reply) the result is
"skipped". Decision of 30 Dec 2026: the answer is then shown and the skip is recorded,
because it has already passed the gate and the citation check.
"""

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import permutations, product, starmap
from typing import Annotated, Literal

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.config import settings
from app.generation.answer import format_context
from app.generation.llm import create_chat, get_client, hosted_body
from app.generation.prompts import load_prompt
from app.retrieval.text import for_model

log = logging.getLogger(__name__)

Text = Annotated[str, StringConstraints(strip_whitespace=True, max_length=1000)]

MIN_QUOTE_WORDS = 3  # anything shorter could be found by chance
MIN_OVERLAP = 5  # words two passages must share to be joined
LONG_PART = 8  # words; a real sentence, not a phrase many pages could contain
CLOSE_ENOUGH = 0.8  # share of a quote's words that must be on the page, in order
# Changing or skipping one of these can reverse a sentence (written as _words() writes them)
DECISIVE = {
    "not", "no", "never", "nor", "neither", "without", "unlezz", "except", "only", "cannot", "|",
}  # fmt: skip


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: Text
    quote: Text
    about: Text  # who or what the quote is about: asked for before "supported" on purpose
    supported: bool


class CheckReply(BaseModel):
    """Exactly what the prompt asks for."""

    model_config = ConfigDict(extra="forbid")
    claims: list[Claim] = Field(min_length=1, max_length=30)
    answers_question: bool
    problem: Text


def _strict_schema(node):
    """CheckReply as a JSON schema for the provider's strict mode, which writes only what
    fits it. Limits on length are left out (strict modes differ on them): Pydantic
    checks those when the reply arrives."""
    if isinstance(node, dict):
        limits = ("title", "description", "minItems", "maxItems", "maxLength")
        return {k: _strict_schema(v) for k, v in node.items() if k not in limits}
    return [_strict_schema(v) for v in node] if isinstance(node, list) else node


# Plain JSON mode was not enough: with more reasoning, Groq rejected 1 reply in 4 as
# invalid JSON (30 Dec 2026)
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "self_check",
        "strict": True,
        "schema": _strict_schema(CheckReply.model_json_schema()),
    },
}


@dataclass
class SelfCheck:
    status: Literal["passed", "failed", "skipped"]
    claims: int = 0
    # The model's objection when it marked nothing: it contradicts itself, so don't trust it
    objection: str = ""
    unsupported: list[str] = field(default_factory=list)  # the model found no support
    unquoted: list[str] = field(default_factory=list)  # quote not on the page: recorded only
    answers_question: bool = True
    problem: str = ""  # the checker's words, or why the check was skipped
    tokens: int = 0
    reply: CheckReply | None = None  # the model's findings, for the evaluation report


def _words(text: str) -> list[str]:
    """Lowercase words and numbers. Undoes what PDFs and models change when copying:
    words broken across lines, dashes, quotes, spaces, and -ise/-ize spelling."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text).replace("\u00ad", "")
    text = re.sub(r",?\s+but\s+not\s+limited\s+to\b", "", text)  # its "not" negates nothing
    # "met-\nrics", "met- rics" and "off-label" all become one word, on both sides
    text = re.sub(r"(?<=\w)-\s*(?=\w)", "", text)
    return [w.replace("s", "z") for w in re.findall(r"\d+(?:\.\d+)*|[^\W_\d]+", text)]


def _pages(docs: list[Document]) -> list[list[str]]:
    """The words of each page shown. The index cuts pages into overlapping passages, so
    a sentence may start in one and end in the next: they are joined again here."""
    pages: dict[tuple, list[list[str]]] = {}
    for doc in docs:
        key = (doc.metadata.get("source"), doc.metadata.get("page"))
        pages.setdefault(key, []).append(_words(for_model(doc.page_content)))
    return [_join(passages) for passages in pages.values()]


def _join(passages: list[list[str]]) -> list[str]:
    """Join passages where the end of one repeats the start of another. The passages
    come in order of relevance, not of reading, so every pair is tried."""
    parts = [list(p) for p in passages]
    while pair := next(filter(None, starmap(_overlap, permutations(parts, 2))), None):
        first, second, joined = pair
        parts = [p for p in parts if p is not first and p is not second] + [joined]
    # Parts that don't connect are kept apart by a word no quote can contain
    return [word for part in parts for word in (*part, "|")]


def _overlap(first: list[str], second: list[str]) -> tuple | None:
    """The two passages and their union, when the second continues the first. A passage
    may end or start in the middle of a word ("valida-", "tion of"), so the last word of
    the first and the first word of the second may be left out."""
    for left, right in product((first, first[:-1]), (second, second[1:])):
        for size in range(min(len(left), len(right)), MIN_OVERLAP - 1, -1):
            if left[-size:] == right[:size]:
                return first, second, left + right[size:]
    return None


def _part_exists(part: list[str], page: list[str]) -> bool:
    """True when these words are on the page, nearly word for word: at most 1 in 5 may
    differ, and never a number or a word that turns the meaning around."""
    blocks = SequenceMatcher(None, part, page, autojunk=False)
    anchor = blocks.find_longest_match()
    if anchor.size < min(3, len(part)):
        return False
    start = max(0, anchor.b - anchor.a - 5)
    window = page[start : anchor.b + len(part) - anchor.a + 5]
    matches = [
        m
        for m in SequenceMatcher(None, part, window, autojunk=False).get_matching_blocks()
        if m.size
    ]
    if sum(m.size for m in matches) < CLOSE_ENOUGH * len(part):
        return False
    first, last = matches[0], matches[-1]
    kept = {i for m in matches for i in range(m.a, m.a + m.size)}
    used = {i for m in matches for i in range(m.b, m.b + m.size)}
    changed = [word for i, word in enumerate(part) if i not in kept]
    skipped = [window[i] for i in range(first.b, last.b + last.size) if i not in used]
    return not any(w in DECISIVE or w[0].isdigit() for w in changed + skipped)


_SKIP = r"\[?(?:\.{3}|…)\]?"  # "...", "…" or "[...]"
_SENTENCE = r"(?<=[a-z)][.;])\s"


def quote_exists(quote: str, docs: list[Document]) -> bool:
    """True when the quote is text from the pages shown. It may skip words with "..." or
    leave out whole sentences. A long part proves itself; short parts, easier to find by
    chance, must be on the same page as each other."""
    pages = _pages(docs)
    for cut in (_SKIP, f"{_SKIP}|{_SENTENCE}"):
        parts = [words for part in re.split(cut, quote) if (words := _words(part))]
        if sum(map(len, parts)) < MIN_QUOTE_WORDS:
            return False
        long = [p for p in parts if len(p) >= LONG_PART]
        short = [p for p in parts if len(p) < LONG_PART]
        if all(any(_part_exists(p, page) for page in pages) for p in long) and any(
            all(_part_exists(p, page) for p in short) for page in pages
        ):
            return True
    return False


def judge(reply: CheckReply, docs: list[Document], tokens: int = 0) -> SelfCheck:
    """The verdict: code decides, from the model's validated findings."""
    unsupported = [c.claim for c in reply.claims if not c.supported]
    unquoted = [c.claim for c in reply.claims if c.supported and not quote_exists(c.quote, docs)]
    marked = bool(unsupported) or not reply.answers_question
    noted = reply.problem.strip(' ."').lower() not in ("", "none", "n/a", "no problem")
    objection = reply.problem if noted and not marked else ""
    ok = not (marked or objection)
    return SelfCheck(
        status="passed" if ok else "failed",
        claims=len(reply.claims),
        objection=objection,
        unsupported=unsupported,
        unquoted=unquoted,
        answers_question=reply.answers_question,
        problem=reply.problem,
        tokens=tokens,
        reply=reply,
    )


def check_answer(
    question: str,
    answer: str,
    docs: list[Document],
    client=None,
    model: str | None = None,
    effort: str | None = None,
) -> SelfCheck:
    """Check one answer. Never raises: a check that can't be done is "skipped"."""
    tokens = 0
    try:
        prompt = load_prompt(settings.self_check_prompt_file).render(
            context=format_context(docs), question=question, answer=answer
        )
        if client is None:
            client, _ = get_client("hosted", max_retries=0)
        response = create_chat(
            client,
            model=model or settings.self_check_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=settings.self_check_max_tokens,
            response_format=RESPONSE_FORMAT,
            timeout=settings.self_check_timeout_s,
            extra_body=hosted_body(reasoning_effort=effort or settings.self_check_reasoning_effort),
        )
        tokens = int(getattr(getattr(response, "usage", None), "total_tokens", 0) or 0)
        reply = CheckReply.model_validate_json(response.choices[0].message.content or "")
    except Exception as exc:  # noqa: BLE001 - a failed check is "skipped", never a crash
        # Pydantic's message would repeat the model's whole reply: its type is enough
        reason = type(exc).__name__
        detail = "" if isinstance(exc, ValueError) else f": {str(exc)[:200]}"
        log.warning("self-check skipped: %s%s", reason, detail)
        return SelfCheck("skipped", problem=f"{reason}{detail}", tokens=tokens)
    return judge(reply, docs, tokens)
