"""A reply cut off at max_answer_tokens is marked, never passed off as complete."""

from types import SimpleNamespace

import pytest

from app.generation import llm


def fake_client(content: str | None, finish_reason: str):
    choice = SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)
    create = lambda **kwargs: SimpleNamespace(choices=[choice])  # noqa: E731
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@pytest.mark.parametrize(
    ("content", "reason", "expected"),
    [
        ("Done [source: a.pdf, p.1].", "stop", "Done [source: a.pdf, p.1]."),
        ("Partial [source", "length", f"Partial [source\n\n{llm.TRUNCATION_NOTE}"),
        ("", "length", llm.TRUNCATION_NOTE),  # all tokens spent on reasoning
        (None, "length", llm.TRUNCATION_NOTE),
    ],
)
def test_truncation_is_marked(monkeypatch, content, reason, expected):
    monkeypatch.setattr(
        llm, "get_client", lambda provider=None: (fake_client(content, reason), "m")
    )
    assert llm.complete("prompt") == expected
