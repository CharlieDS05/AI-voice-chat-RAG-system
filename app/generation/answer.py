"""Grounded answer generation: retrieved chunks -> formatted context ->
versioned prompt -> LLM -> cited answer.

The context format is a contract with the prompt template: each chunk
is labeled with its citation metadata so the model can cite by copying
the label adjacent to the text it used.
"""

import re
from dataclasses import dataclass

from langchain_core.documents import Document

from app.generation.llm import complete
from app.generation.prompts import load_prompt
from app.retrieval.text import for_model


@dataclass
class GroundedAnswer:
    answer: str
    sources: list[dict]  # citation metadata of the chunks shown to the LLM


# A citation as models actually write it: [ ] or gpt-oss's 【 】 brackets, with or
# without spaces inside, any capitalisation of "source". Group 1 is the label.
_CITATION = re.compile(r"[\[【]\s*source\s*:\s*([^\]】]*?)\s*[\]】]", re.IGNORECASE)


# Looser forms, seen in saved evaluation reports (23 Dec 2026): no "source:" at all,
# "[corpus.pdf, p.43]", or several in one bracket, "[source: a.pdf, p.1; source: b.pdf, p.2]".
# Anything the citation check can't read would escape it, so these are rewritten too.
_BRACKET = re.compile(r"[\[【]([^\[\]【】]*\.pdf[^\[\]【】]*)[\]】]", re.IGNORECASE)
# In round brackets only with "source:", so ordinary remarks in parentheses stay as written
_ROUND = re.compile(r"\((\s*source\s*:[^()\[\]【】]*)\)", re.IGNORECASE)
_LABEL = re.compile(r"\s*(?:source\s*:)?\s*([^;,]+?\.pdf\s*,\s*p\.\s*\d+)\s*", re.IGNORECASE)


def _split_bracket(match: re.Match) -> str:
    labels = [_LABEL.fullmatch(part) for part in match.group(1).split(";")]
    if not all(labels):
        return match.group(0)  # not (only) citations: leave it alone
    return " ".join(f"[source: {label.group(1)}]" for label in labels)


def normalize_citations(text: str) -> str:
    """Rewrite every citation into the exact form the prompt asks for.

    The excerpts are labelled "[source: corpus.pdf, p.42]", and the UI, the smoke
    test and the benchmark all look for that form. Models drift from it, for
    example "[ source: corpus.pdf, p.42 ]", so one function restores it.
    """
    text = _ROUND.sub(_split_bracket, _BRACKET.sub(_split_bracket, text))
    return _CITATION.sub(r"[source: \1]", text)


def format_context(docs: list[Document]) -> str:
    """Render chunks as labeled excerpts the model can cite."""
    blocks = []
    for doc in docs:
        meta = doc.metadata
        blocks.append(
            f"[source: {meta['source']}, p.{meta['page']}]\n{for_model(doc.page_content)}"
        )
    return "\n\n---\n\n".join(blocks)


def generate_answer(
    question: str, docs: list[Document], provider: str | None = None
) -> GroundedAnswer:
    """Build the grounded prompt and query the configured LLM."""
    prompt = load_prompt()
    rendered = prompt.render(context=format_context(docs), question=question)
    answer = normalize_citations(complete(rendered, provider=provider))

    sources = [
        {
            "source": d.metadata["source"],
            "page": d.metadata["page"],
            "chunk_id": d.metadata["chunk_id"],
        }
        for d in docs
    ]
    return GroundedAnswer(answer=answer, sources=sources)
