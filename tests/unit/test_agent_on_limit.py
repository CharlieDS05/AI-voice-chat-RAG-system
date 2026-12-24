"""AGENT_ON_LIMIT=gate: a spent search budget ends the search, and the gate judges
what was found by its usual rule. It must never let weaker evidence through."""

import openai
import pytest

from app.config import Settings, settings
from tests.unit.test_agent_answer import SCORES, Recorder, run, stub_error
from tests.unit.test_agent_loop import ScriptedModel, reply, tool_call

REJECTED = stub_error(openai.BadRequestError)  # an unnamed 400 on the final call


@pytest.fixture(autouse=True)
def on_limit(monkeypatch):
    monkeypatch.setattr(settings, "agent_max_tool_calls", 1)
    monkeypatch.setattr(settings, "agent_max_tokens", 6000)


def search(**usage):
    return reply(tool_call("search", {"query": "personally identifiable information"}), **usage)


def test_evidence_that_passes_the_gate_is_answered():
    recorder = Recorder(SCORES)
    state = run(ScriptedModel(search(), REJECTED), recorder)
    assert state["stop_reason"] == "limit_tool_calls"  # still visible in the metrics
    assert state["refused"] is False and state["answer"]
    assert recorder.answered is not None
    assert all(score >= settings.refusal_threshold for score in state["scores"])


def test_the_token_budget_works_the_same_way(monkeypatch):
    monkeypatch.setattr(settings, "agent_max_tool_calls", 5)
    monkeypatch.setattr(settings, "agent_max_tokens", 1000)
    state = run(ScriptedModel(search(prompt_tokens=900)), Recorder(SCORES))
    assert state["stop_reason"] == "limit_tokens" and state["refused"] is False


def test_weak_evidence_still_refuses_with_the_limit_message():
    recorder = Recorder({chunk_id: -9.0 for chunk_id in SCORES})
    state = run(ScriptedModel(search(), REJECTED), recorder)
    assert recorder.answered is None  # the answering model was never called
    assert state["refused"] is True and state["refusal_reason"] == "limit_tool_calls"
    assert state["answer"] == settings.agent_limit_message


def test_nothing_found_still_refuses():
    recorder = Recorder(SCORES)
    state = run(ScriptedModel(reply(tool_call("search", {"query": "x"})), REJECTED), recorder)
    assert recorder.answered is None and state["refusal_reason"] == "limit_tool_calls"


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (openai.RateLimitError, "model_unavailable"),
        (openai.BadRequestError, "agent_error"),
    ],
)
def test_other_failures_never_reach_the_gate(monkeypatch, failure, reason):
    monkeypatch.setattr(settings, "agent_max_tool_calls", 5)
    recorder = Recorder(SCORES)
    state = run(ScriptedModel(search(), stub_error(failure)), recorder)
    assert recorder.reranked is None and recorder.answered is None
    assert state["refusal_reason"] == reason


def test_gate_is_the_default(monkeypatch):
    monkeypatch.delenv("AGENT_ON_LIMIT", raising=False)
    assert Settings(_env_file=None).agent_on_limit == "gate"


def test_refuse_brings_back_the_original_rule(monkeypatch):
    monkeypatch.setattr(settings, "agent_on_limit", "refuse")
    recorder = Recorder(SCORES)
    state = run(ScriptedModel(search(), REJECTED), recorder)
    assert recorder.reranked is None and state["refused"] is True
