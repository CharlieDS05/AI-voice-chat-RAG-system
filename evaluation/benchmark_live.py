"""Benchmark the deployed demo with a fixed question set.

Sends every question in benchmark_questions.yaml to the live /ask endpoint,
tagged as benchmark traffic (X-Client: benchmark), so its traces in LangSmith
stay separate from real visitors. Requests are spaced out to stay under the
API's rate limit (10 per minute).

Prints one line per question and a summary:
  - answered:  answerable questions that got a complete answer with a citation
  - grounded:  of those, answers citing at least one expected page
  - declined:  unanswerable questions declined, by the gate or by the model
  - cut off:   answers that hit the length limit
  - latency:   time to the full answer, measured from this machine
Each question's answer text is saved with the results.

Usage:
    API_KEY=... python -m evaluation.benchmark_live https://<host>
"""

import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import yaml

from evaluation.live_metrics import outcome, percentile

SPACING_SECONDS = 7.0  # 60 s / 7 s = about 8.5 requests per minute, under the limit of 10


def ask(client: httpx.Client, base: str, key: str, question: str) -> tuple[dict, float]:
    """POST one question; on a rate-limit response wait a minute and retry once."""
    for attempt in range(2):
        start = time.perf_counter()
        r = client.post(
            f"{base}/ask",
            json={"question": question},
            headers={"X-API-Key": key, "X-Client": "benchmark"},
            timeout=60,
        )
        elapsed = time.perf_counter() - start
        if r.status_code == 429 and attempt == 0:
            print("  rate limited, waiting 60 s")
            time.sleep(60)
            continue
        r.raise_for_status()
        return r.json(), elapsed
    raise RuntimeError("unreachable")


def main() -> int:
    if len(sys.argv) != 2 or "API_KEY" not in os.environ:
        print("usage: API_KEY=... python -m evaluation.benchmark_live https://<host>")
        return 2
    base = sys.argv[1].rstrip("/")
    key = os.environ["API_KEY"]
    cases = yaml.safe_load(Path("evaluation/benchmark_questions.yaml").read_text())["cases"]

    rows = []
    with httpx.Client() as client:
        for i, c in enumerate(cases):
            if i:
                time.sleep(SPACING_SECONDS)
            body, seconds = ask(client, base, key, c["question"])
            pages = sorted({s["page"] for s in body["sources"]})
            kind = outcome(body["refused"], body["answer"])
            answered = kind == "answered" and "[source:" in body["answer"]
            grounded = answered and bool(set(pages) & set(c.get("expected_pages", [])))
            ok = grounded if c["answerable"] else kind in ("gate", "declined")
            rows.append(
                {
                    "id": c["id"],
                    "answerable": c["answerable"],
                    "refused": body["refused"],
                    "outcome": kind,
                    "answered": answered,
                    "grounded": grounded,
                    "ok": ok,
                    "top_score": body["top_score"],
                    "pages": pages,
                    "seconds": round(seconds, 3),
                    "answer": body["answer"],
                }
            )
            print(
                f"{'PASS' if ok else 'MISS'}  {c['id']:<26} {kind:<9} "
                f"top_score={body['top_score']:+6.2f}  {seconds:5.2f}s  pages={pages}"
            )

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    answered = [r for r in answerable if r["answered"]]
    grounded = [r for r in answered if r["grounded"]]
    by_gate = [r for r in unanswerable if r["outcome"] == "gate"]
    by_model = [r for r in unanswerable if r["outcome"] == "declined"]
    cut_off = [r for r in rows if r["outcome"] == "truncated"]
    lat_answer = [r["seconds"] for r in rows if r["outcome"] == "answered"]
    lat_refuse = [r["seconds"] for r in rows if r["outcome"] == "gate"]

    print(f"\nanswered  {len(answered)}/{len(answerable)} answerable questions")
    print(f"grounded  {len(grounded)}/{len(answered)} answers cite an expected page")
    print(
        f"declined  {len(by_gate) + len(by_model)}/{len(unanswerable)} unanswerable questions "
        f"({len(by_gate)} by the gate, {len(by_model)} by the model)"
    )
    print(f"cut off   {len(cut_off)}/{len(rows)} answers hit the length limit")
    for name, values in (("answered", lat_answer), ("gate", lat_refuse)):
        if values:
            print(
                f"latency {name:<8} n={len(values):<3} p50={percentile(values, 50):.2f}s "
                f"p95={percentile(values, 95):.2f}s (from this machine)"
            )

    out = Path("evaluation/results")
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%MZ")
    path = out / f"benchmark-{stamp}.json"
    path.write_text(json.dumps({"base": base, "run_at": stamp, "rows": rows}, indent=2))
    print(f"\nsaved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
