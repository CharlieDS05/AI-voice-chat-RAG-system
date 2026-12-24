"""Running an evaluation within a daily request limit: stop early, resume later.

On Groq's free tier each model allows 100 requests a day (December 2026). An agent
run of the 47-question set needs about 280, so it is split across days: the run
stops when questions keep coming back unavailable, and --resume continues it.
"""

import json

import pytest

import evaluation.run_eval as run_eval
from app.config import settings

OK = {
    "answer": "Yes [source: a.pdf, p.1].",
    "refused": False,
    "top_score": 2.0,
    "sources": [{"source": "a.pdf", "page": 1}],
}
BUSY = {
    "answer": settings.unavailable_message,
    "refused": True,
    "refusal_reason": "model_unavailable",
    "top_score": float("-inf"),
    "sources": [],
}
CASES = [
    {"id": f"q{i}", "question": "q", "answerable": True, "expected_pages": [1]} for i in range(6)
]


class Graph:
    def __init__(self, replies):
        self.replies = list(replies)

    def invoke(self, state):
        return self.replies.pop(0)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(run_eval, "build_bm25_index", lambda: None)
    monkeypatch.setattr(run_eval.time, "sleep", lambda s: None)

    def go(replies, cases=CASES):
        monkeypatch.setattr(run_eval, "make_graph", lambda index: Graph(replies))
        return run_eval.run_system(cases)

    return go


TRIES = run_eval.UNAVAILABLE_RETRIES + 1  # a question is unavailable after all its tries


def test_the_run_stops_after_three_unavailable_questions_in_a_row(run):
    records = run([OK] + [BUSY] * (3 * TRIES))
    assert [r["id"] for r in records] == ["q0", "q1", "q2", "q3"]  # q4, q5 never ran
    assert [r["outcome"] for r in records[1:]] == ["unavailable"] * 3


def test_an_answer_in_between_resets_the_count(run):
    replies = [BUSY] * (2 * TRIES) + [OK] + [BUSY] * (2 * TRIES) + [OK]
    records = run(replies, cases=CASES[:6])
    assert len(records) == 6  # never 3 in a row: the run went to the end


def report_file(tmp_path, records, **scores):
    path = tmp_path / "eval_agent_old.json"
    base = {
        "mode": "agent",
        "route": settings.hosted_route,
        "agent_model": settings.agent_model,
        "agent_gate_mode": settings.agent_gate_mode,
        "agent_on_limit": settings.agent_on_limit,
    }
    path.write_text(json.dumps({"scores": {**base, **scores}, "records": records}))
    return str(path)


def rec(qid, outcome):
    return {"id": qid, "outcome": outcome}


def test_resume_skips_done_questions_and_retries_unavailable_ones(tmp_path):
    path = report_file(
        tmp_path, [rec("q0", "answered"), rec("q1", "unavailable"), rec("q2", "gate")]
    )
    done, todo = run_eval.resume_from(path, CASES[:4], agent=True)
    assert [r["id"] for r in done] == ["q0", "q2"]
    assert [c["id"] for c in todo] == ["q1", "q3"]  # unavailable, and never run


@pytest.mark.parametrize(
    ("scores", "agent"),
    [
        ({}, False),  # an agent report can't continue a pipeline run
        (
            {
                "agent_gate_mode": "top_score"
                if settings.agent_gate_mode == "per_chunk"
                else "per_chunk"
            },
            True,
        ),
        ({"agent_model": "some-other-model"}, True),
        ({"route": "another-provider.example"}, True),
    ],
)
def test_resume_refuses_to_mix_different_runs(tmp_path, scores, agent):
    path = report_file(tmp_path, [rec("q0", "answered")], **scores)
    with pytest.raises(SystemExit, match="Can't resume"):
        run_eval.resume_from(path, CASES, agent=agent)


def test_merged_records_follow_the_golden_order_and_the_new_run_wins():
    old = [rec("q2", "gate"), rec("q0", "answered")]
    new = [rec("q1", "answered"), rec("q2", "answered")]
    merged = run_eval.merge_records(CASES[:4], old, new)
    assert [(r["id"], r["outcome"]) for r in merged] == [
        ("q0", "answered"),
        ("q1", "answered"),
        ("q2", "answered"),
    ]  # q3 is in neither run, so it is missing (still to do)
