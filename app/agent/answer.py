"""The end of the agent's graph (feature 2, step 5): gate, context, citation check.

Pure functions, so every safety decision is testable without a model:

  1. choose_context: rerank the evidence pool against the user's ORIGINAL question
     (done by the caller) and decide which chunks the answer step may see.
     AGENT_GATE_MODE picks the rule (both are measured in step 7):
       per_chunk  every chunk shown must score >= REFUSAL_THRESHOLD on its own
       top_score  the pipeline's rule: if the best chunk passes, the chosen chunks
                  go along with it, whatever their own score
     The chunks the agent named in its DONE line go first, then the rest by score,
     up to AGENT_MAX_CONTEXT_CHUNKS.
  2. citations_outside: the answer may cite only the pages it was shown. A citation
     to anything else means the model used something it wasn't given: refuse.
"""

import re
from typing import Literal

from langchain_core.documents import Document

Scored = list[tuple[Document, float]]
GateMode = Literal["per_chunk", "top_score"]

# [source: corpus.pdf, p.42], the form normalize_citations() guarantees
_CITATION = re.compile(r"\[source:\s*([^,\]]+?)\s*,\s*p\.\s*(\d+)\s*\]", re.IGNORECASE)

# The same pair written any other way: "(see corpus.pdf, p. 9)", "corpus.pdf, page 9".
# Three formats escaped the check before this (23 and 28 Dec 2026).
_ANY_CITATION = re.compile(
    r"([^\[\]【】():;,\n]+\.pdf)\s*,\s*(?:pp?\.?|pages?)\s*(\d+)", re.IGNORECASE
)


def choose_context(
    scored: Scored,
    selected_ids: list[str],
    mode: GateMode,
    threshold: float,
    limit: int,
) -> Scored:
    """The chunks the answer step may see, best first; [] means refuse.

    `scored` is the whole evidence pool, reranked against the original question.
    """
    if not scored or not max(score for _, score in scored) >= threshold:  # NaN refuses
        return []
    if mode == "per_chunk":
        eligible = [(doc, score) for doc, score in scored if score >= threshold]
    else:
        eligible = list(scored)

    by_id = {doc.metadata["chunk_id"]: (doc, score) for doc, score in eligible}
    picked = [by_id[chunk_id] for chunk_id in selected_ids if chunk_id in by_id]
    seen = {doc.metadata["chunk_id"] for doc, _ in picked}
    rest = sorted(
        (pair for pair in eligible if pair[0].metadata["chunk_id"] not in seen),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return (picked + rest)[:limit]


def cited_locations(answer: str) -> set[tuple[str, int]]:
    """Every (source, page) the answer cites."""
    return {(source.strip(), int(page)) for source, page in _CITATION.findall(answer or "")}


def citations_outside(answer: str, docs: list[Document]) -> set[tuple[str, int]]:
    """Cited (source, page) pairs that no chunk shown to the model comes from,
    whatever brackets or words the model put around them."""
    shown = {(doc.metadata["source"], int(doc.metadata["page"])) for doc in docs}
    cited = cited_locations(answer)
    cited |= {(text.strip(), int(page)) for text, page in _ANY_CITATION.findall(answer or "")}

    def was_shown(name: str, page: int) -> bool:
        # The loose pattern may catch extra words ("see corpus.pdf") or only the end of
        # a file name with brackets ("v2.pdf"), so either may end with the other
        return any(
            page == shown_page and (name.endswith(source) or source.endswith(name))
            for source, shown_page in shown
        )

    return {(name, page) for name, page in cited if not was_shown(name, page)}
