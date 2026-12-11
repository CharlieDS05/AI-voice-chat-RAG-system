"""The rewrite call itself: every failure becomes None, never an exception."""

from types import SimpleNamespace

import pytest

import app.generation.rewrite as rewrite
from app.config import settings

Q = "Who decides how much danger from AI is acceptable?"


def client_returning(content=None, error=None, sink=None):
    def create(**kwargs):
        if sink is not None:
            sink.update(kwargs)
        if error:
            raise error
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(total_tokens=210),
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@pytest.fixture
def use(monkeypatch):
    def install(client):
        seen = {}

        def fake_get_client(provider=None, max_retries=2):
            seen["retries"] = max_retries
            return client, "default-model"

        monkeypatch.setattr(rewrite, "get_client", fake_get_client)
        return seen

    return install


def test_good_reply_is_parsed_and_the_caps_are_sent(use, monkeypatch):
    sent = {}
    monkeypatch.setattr(settings, "llm_provider", "hosted")
    seen = use(client_returning('{"rephrasings": ["AI risk tolerance"]}', sink=sent))
    assert rewrite.request_rephrasings(Q).rephrasings == ["AI risk tolerance"]
    assert rewrite.request_rephrasings(Q).tokens == 210  # cost is recorded
    assert seen["retries"] == 0  # no SDK retries: the timeout is a real cap
    assert sent["model"] == settings.rewrite_model
    assert sent["timeout"] == settings.rewrite_timeout_s
    assert sent["max_tokens"] == settings.rewrite_max_tokens
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["extra_body"] == {"reasoning_effort": "low"}


def test_local_run_uses_the_local_model_without_groq_parameters(use, monkeypatch):
    sent = {}
    monkeypatch.setattr(settings, "llm_provider", "local")
    use(client_returning('{"rephrasings": ["AI risk tolerance"]}', sink=sent))
    assert rewrite.request_rephrasings(Q).rephrasings == ["AI risk tolerance"]
    assert sent["model"] == "default-model" and sent["extra_body"] is None


@pytest.mark.parametrize("error", [TimeoutError("slow"), RuntimeError("api down")])
def test_errors_become_none(use, error):
    use(client_returning(error=error))
    result = rewrite.request_rephrasings(Q)
    assert result.rephrasings is None and result.tokens == 0


def test_reply_cut_off_at_the_token_cap_becomes_none(use):
    use(client_returning('{"rephrasings": ["AI risk tol'))  # invalid JSON
    assert rewrite.request_rephrasings(Q).rephrasings is None
