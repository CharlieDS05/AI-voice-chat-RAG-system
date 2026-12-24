"""The CI quality gate: run the eval and FAIL the build
if any metric drops below its threshold.

Deterministic metrics gate strictly; the LLM-judged faithfulness gates
with margin below baseline, because judge scores carry noise and a
flaky gate is worse than no gate.

Usage:
    python -m evaluation.gate            # the pipeline, on evaluation/ci_golden.yaml
    python -m evaluation.gate --agent    # the agent, on evaluation/ci_agent.yaml
"""

import argparse
import sys

from app.config import settings
from evaluation.run_eval import (
    deterministic_metrics,
    load_golden,
    ragas_faithfulness,
    run_system,
)

# (metric, minimum, gating). Thresholds are baselined on the CI fixture.
THRESHOLDS = [
    ("refusal_accuracy", 1.0, True),  # deterministic: no slack
    ("decline_rate", 1.0, True),  # safety: gate + model decline every unanswerable
    ("retrieval_hit_rate", 0.80, True),  # 4 of 5 answerable must hit
    ("citation_presence", 0.80, True),
    ("faithfulness", 0.75, True),  # margin below baseline for judge noise
    ("faithfulness_coverage", 0.99, True),  # a judge that can't judge fails the gate
]

# No faithfulness here: the pipeline run already covers the answer step, which both
# share, and the judge has a daily request limit.
AGENT_THRESHOLDS = [
    ("refusal_accuracy", 1.0, True),
    ("decline_rate", 1.0, True),  # searching harder must never cost safety
    ("retrieval_hit_rate", 1.0, True),
    ("citation_presence", 1.0, True),
    ("cited_part_coverage", 0.75, True),  # at most one of the four parts left uncited
]


def route_misses(records: list[dict]) -> list[str]:
    """Cases marked expect_route: rewrite that did NOT take the rewrite route.

    Their first-pass score is deterministic, so a miss means the route stopped
    triggering (a changed floor, threshold, retriever or reranker), not noise.
    """
    return [
        r["id"] for r in records if r.get("expect_route") == "rewrite" and not r.get("attempts")
    ]


def agent_problems(records: list[dict]) -> list[str]:
    """What the metrics can't show: questions where the agent didn't work as designed.

    - no tool call at all: it would be answering or refusing without looking
    - more tool calls than the limit allows
    """
    problems = []
    for r in records:
        calls = r.get("tool_calls") or 0
        if calls == 0:
            problems.append(f"{r['id']}: never used a tool ({r.get('stop_reason')})")
        elif calls > settings.agent_max_tool_calls:
            problems.append(f"{r['id']}: {calls} tool calls, limit {settings.agent_max_tool_calls}")
    return problems


def below_threshold(scores: dict, thresholds: list[tuple[str, float, bool]]) -> bool:
    """Print the verdict table. True if a gating metric is missing or too low."""
    failed = False
    print("\n" + "=" * 56)
    print(f"{'METRIC':<24}{'SCORE':>8}{'MIN':>8}   VERDICT")
    print("=" * 56)
    for metric, minimum, gating in thresholds:
        value = scores.get(metric)
        ok = value is not None and value >= minimum
        verdict = "PASS" if ok else ("FAIL" if gating else "warn")
        if gating and not ok:
            failed = True
        shown = f"{value:.3f}" if isinstance(value, float) else str(value)
        print(f"{metric:<24}{shown:>8}{minimum:>8}   {verdict}")
    return failed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", action="store_true", help="gate the agent, not the pipeline")
    parser.add_argument("--golden", default=None, help="another golden set (default: CI's)")
    args = parser.parse_args()
    golden = args.golden or (
        "evaluation/ci_agent.yaml" if args.agent else "evaluation/ci_golden.yaml"
    )

    cases = load_golden(golden)
    print(f"Quality gate ({'agent' if args.agent else 'pipeline'}): {len(cases)} cases, {golden}\n")
    records = run_system(cases, agent=args.agent)
    scores = deterministic_metrics(records)

    if args.agent:
        failed = below_threshold(scores, AGENT_THRESHOLDS)
        for name in ("avg_tool_calls", "avg_agent_tokens", "loop_limit_hits", "agent_errors"):
            print(f"{name:<24}{scores.get(name)!s:>8}           (for information)")
        for problem in agent_problems(records):
            print(f"  {problem}")
            failed = True
    else:
        scores.update(ragas_faithfulness(records))
        failed = below_threshold(scores, THRESHOLDS)
        expected = [r for r in records if r.get("expect_route") == "rewrite"]
        misses = route_misses(records)
        print(
            f"rewrite route exercised: {len(expected) - len(misses)}/{len(expected)} expected cases"
        )
        if misses or not expected:
            print(f"  did not take the rewrite route: {', '.join(misses) or 'no such cases'}")
            failed = True
    print("=" * 56)
    if scores.get("unavailable"):
        # A case the model never answered was not evaluated: don't pass on a partial run
        print(f"{scores['unavailable']} case(s) never reached the answer model (after retries).")
        failed = True
    if len(records) < len(cases):
        print(f"Only {len(records)} of {len(cases)} cases ran.")
        failed = True
    if failed:
        print("❌ Quality gate FAILED — build must not merge.")
        sys.exit(1)
    print("✅ Quality gate passed.")


if __name__ == "__main__":
    main()
