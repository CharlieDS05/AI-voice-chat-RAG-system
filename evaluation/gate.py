"""The CI quality gate: run the eval and FAIL the build
if any metric drops below its threshold.

Deterministic metrics gate strictly; the LLM-judged faithfulness gates
with margin below baseline, because judge scores carry noise and a
flaky gate is worse than no gate.

Usage: python -m evaluation.gate --golden evaluation/ci_golden.yaml
"""

import argparse
import sys

from evaluation.run_eval import (
    deterministic_metrics,
    load_golden,
    ragas_faithfulness,
    run_system,
)

# Thresholds are baselined on the CI fixture.
THRESHOLDS = [
    ("refusal_accuracy", 1.0, True),  # deterministic: no slack
    ("decline_rate", 1.0, True),  # safety: gate + model decline every unanswerable
    ("retrieval_hit_rate", 0.80, True),  # 4 of 5 answerable must hit
    ("citation_presence", 0.80, True),
    ("faithfulness", 0.75, True),  # margin below baseline for judge noise
    ("faithfulness_coverage", 0.99, True),  # a judge that can't judge fails the gate
]


def route_misses(records: list[dict]) -> list[str]:
    """Cases marked expect_route: rewrite that did NOT take the rewrite route.

    Their first-pass score is deterministic, so a miss means the route stopped
    triggering (a changed floor, threshold, retriever or reranker), not noise.
    """
    return [
        r["id"] for r in records if r.get("expect_route") == "rewrite" and not r.get("attempts")
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default="evaluation/ci_golden.yaml")
    args = parser.parse_args()

    cases = load_golden(args.golden)
    print(f"Quality gate: {len(cases)} cases from {args.golden}\n")
    records = run_system(cases)

    scores = deterministic_metrics(records)
    scores.update(ragas_faithfulness(records))

    print("\n" + "=" * 56)
    print(f"{'METRIC':<24}{'SCORE':>8}{'MIN':>8}   VERDICT")
    print("=" * 56)

    failed = False
    for metric, minimum, gating in THRESHOLDS:
        value = scores.get(metric)
        ok = value is not None and value >= minimum
        verdict = "PASS" if ok else ("FAIL" if gating else "warn")
        if gating and not ok:
            failed = True
        shown = f"{value:.3f}" if isinstance(value, float) else str(value)
        print(f"{metric:<24}{shown:>8}{minimum:>8}   {verdict}")

    expected = [r for r in records if r.get("expect_route") == "rewrite"]
    misses = route_misses(records)
    print(f"rewrite route exercised: {len(expected) - len(misses)}/{len(expected)} expected cases")
    if misses or not expected:
        print(f"  did not take the rewrite route: {', '.join(misses) or 'no such cases'}")
        failed = True
    print("=" * 56)
    if scores.get("unavailable"):
        # A case the model never answered was not evaluated: don't pass on a partial run
        print(f"{scores['unavailable']} case(s) never reached the answer model (after retries).")
        failed = True
    if failed:
        print("❌ Quality gate FAILED — build must not merge.")
        sys.exit(1)
    print("✅ Quality gate passed.")


if __name__ == "__main__":
    main()
