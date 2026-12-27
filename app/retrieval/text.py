"""How a chunk's text is shown to a model."""

import re

# A line that holds only the page number printed on the page: "Page 28", "Page ii",
# "Page 3 of 48"
_PRINTED_PAGE = re.compile(
    r"^[ \t]*Page[ \t]+(?:\d+|[ivxlc]+)(?:[ \t]+of[ \t]+\d+)?[ \t]*$\n?",
    re.IGNORECASE | re.MULTILINE,
)


def for_model(text: str) -> str:
    """The text without printed page numbers.

    Citations use the PDF's page number, which is often not the printed one: page 33 of
    the NIST framework says "Page 28". With both in view the model cited the printed one
    in 2 of 5 tries (27 Dec 2026), and the citation check refused a good answer.

    Only what models read is changed. The index keeps the full text, so search results,
    reranker scores and the refusal threshold stay as they were measured.
    """
    return _PRINTED_PAGE.sub("", text).rstrip()
