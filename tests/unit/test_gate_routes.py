"""The CI gate: the rewrite route still triggers, and the agent's gate."""

from pathlib import Path

import pytest

import evaluation.gate as gate
from app.config import settings
from evaluation.gate import agent_problems, below_threshold, route_misses


def test_cases_expected_to_rewrite_must_have_rewritten():
    records = [
        {"id": "a", "expect_route": "rewrite", "attempts": 1},
        {"id": "b", "expect_route": "rewrite", "attempts": 0},
        {"id": "c", "attempts": 0},  # no expectation: ignored
    ]
    assert route_misses(records) == ["b"]


def test_old_records_without_attempts_count_as_misses():
    assert route_misses([{"id": "x", "expect_route": "rewrite"}]) == ["x"]


# --- the agent's gate (feature 2) -------------------------------------------------------


def test_agent_problems_lists_questions_that_skipped_the_tools_or_broke_the_limit():
    limit = settings.agent_max_tool_calls
    records = [
        {"id": "ok", "tool_calls": limit},
        {"id": "lazy", "tool_calls": 0, "stop_reason": "done"},
        {"id": "over", "tool_calls": limit + 1},
    ]
    problems = agent_problems(records)
    assert [p.split(":")[0] for p in problems] == ["lazy", "over"]


def test_a_missing_or_low_metric_fails_the_gate():
    needs = [("decline_rate", 1.0, True)]
    assert below_threshold({"decline_rate": 1.0}, needs) is False
    assert below_threshold({"decline_rate": 0.9}, needs) is True
    assert below_threshold({}, needs) is True


def answered(case):
    pages = case["expected_pages"]
    cites = " ".join(f"[source: ci.pdf, p.{p}]" for p in pages)
    return {**case, "outcome": "answered", "refused": False, "answer": f"Yes {cites}.",
            "retrieved_pages": pages}  # fmt: skip


def declined(case):
    return {**case, "outcome": "declined", "refused": False, "retrieved_pages": [],
            "answer": settings.refusal_message}  # fmt: skip


def run_agent_gate(monkeypatch, change=lambda r: r):
    """The whole `gate --agent` run on the real case file, with made-up results."""

    def fake_run(cases, agent=False, pause=0.0):
        assert agent is True
        extra = {"mode": "agent", "tool_calls": 3, "agent_tokens": 3000, "stop_reason": "done"}
        extra |= {"attempts": 0, "steps": 7, "rewrite_tokens": 0, "seconds": 5.0}
        extra |= {"first_top_score": None, "refusal_reason": "", "top_score": 1.0}
        return [change((answered if c["answerable"] else declined)({**c, **extra})) for c in cases]

    monkeypatch.setattr(gate, "run_system", fake_run)
    monkeypatch.setattr("sys.argv", ["gate", "--agent"])
    gate.main()


def test_the_agent_gate_passes_when_everything_is_right(monkeypatch, capsys):
    run_agent_gate(monkeypatch)
    assert "Quality gate passed" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("case_id", "change"),
    [
        # an unanswerable question answered: the safety failure this gate exists for
        ("ag-no-decaf", {"outcome": "answered", "answer": "Yes [source: ci.pdf, p.2]."}),
        ("ag-direct", {"outcome": "gate", "refused": True, "answer": "no"}),
        ("ag-direct", {"outcome": "unavailable", "refused": True}),
        ("ag-vocab-perks", {"tool_calls": 0}),
    ],
)
def test_the_agent_gate_fails_when_one_question_goes_wrong(monkeypatch, case_id, change):
    with pytest.raises(SystemExit) as stopped:
        run_agent_gate(monkeypatch, lambda r: {**r, **change} if r["id"] == case_id else r)
    assert stopped.value.code == 1


def test_ci_runs_both_gates():
    workflow = Path(".github/workflows/quality-gate.yml").read_text(encoding="utf-8")
    commands = [
        line.split("run:")[1].strip() for line in workflow.splitlines() if "run: py" in line
    ]
    assert commands[-2:] == ["python -m evaluation.gate", "python -m evaluation.gate --agent"]
