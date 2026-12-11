"""Live metrics for the deployed demo, read from its LangSmith traces.

Every question the server answers becomes one root trace named "rag-question",
tagged with where it came from (api, ui, voice) and, for synthetic traffic,
"smoke-test" or "benchmark". This script groups the traces of the last N days
and prints a Markdown table:

  - questions, and how each ended (see `outcome`): answered, refused by the
    evidence gate, declined by the model, or cut off at the length limit
  - errors
  - server-side latency (p50, p95), separately for answers and gate refusals
  - median tokens per answered question (gate refusals never call the model)

Latency here is measured on the server, from the start to the end of the graph
run; it excludes the network between the visitor and the server.

Needs a LangSmith key that can READ traces (the server's key can only write):
    LANGSMITH_API_KEY=$(aws ssm get-parameter --name /rag-demo/LANGSMITH_READ_KEY \\
      --with-decryption --query Parameter.Value --output text) \\
      python -m evaluation.live_metrics --days 7
"""

import argparse
import math
import statistics
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.config import settings
from app.generation.llm import TRUNCATION_NOTE

GROUPS = ("visitors", "benchmark", "smoke-test")
MIN_FOR_P95 = 20  # below this many values, a p95 is not meaningful


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile: the smallest value with at least p% of values at or below it."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def outcome(refused: bool, answer: str) -> str:
    """How one question ended. The system has two layers that can decline:

    - "gate":      the reranker score was below the threshold; the model was never called
    - "declined":  the gate let it through, and the model gave the prompt's refusal sentence
    - "truncated": the model hit the length limit; the answer is incomplete
    - "answered":  a complete answer
    - "unavailable": the answering model couldn't be reached (rate limit, timeout);
                   says nothing about quality, so it counts as an error
    """
    answer = (answer or "").strip()
    if answer == settings.unavailable_message:
        return "unavailable"
    if refused:
        return "gate"
    if answer == settings.refusal_message:
        return "declined"
    if answer.endswith(TRUNCATION_NOTE):
        return "truncated"
    return "answered"


def group_of(tags: list[str] | None) -> str:
    """Which traffic a trace belongs to, from its tags."""
    tags = tags or []
    if "benchmark" in tags:
        return "benchmark"
    if "smoke-test" in tags:
        return "smoke-test"
    return "visitors"


@dataclass
class Summary:
    questions: int = 0
    refused: int = 0  # by the gate
    declined: int = 0  # by the model
    truncated: int = 0
    errors: int = 0
    answer_seconds: list[float] | None = None
    refuse_seconds: list[float] | None = None
    answer_tokens: list[int] | None = None

    def __post_init__(self):
        self.answer_seconds = self.answer_seconds or []
        self.refuse_seconds = self.refuse_seconds or []
        self.answer_tokens = self.answer_tokens or []


def summarize(runs) -> dict[str, Summary]:
    """Group finished root runs by traffic type and collect their numbers.

    A run needs: tags, start_time, end_time, error, outputs, total_tokens.
    Unfinished runs (no end_time) are skipped.
    """
    out = {g: Summary() for g in GROUPS}
    for run in runs:
        if run.end_time is None:
            continue
        s = out[group_of(run.tags)]
        s.questions += 1
        if run.error:
            s.errors += 1
            continue
        seconds = (run.end_time - run.start_time).total_seconds()
        outputs = run.outputs or {}
        kind = outcome(outputs.get("refused", False), outputs.get("answer", ""))
        if kind == "unavailable":
            s.errors += 1
        elif kind == "gate":
            s.refused += 1
            s.refuse_seconds.append(seconds)
        elif kind == "declined":
            s.declined += 1
        elif kind == "truncated":
            s.truncated += 1
        else:
            s.answer_seconds.append(seconds)
            if run.total_tokens:
                s.answer_tokens.append(run.total_tokens)
    return out


def _latency(values: list[float]) -> str:
    if not values:
        return "—"
    p50 = f"{percentile(values, 50):.2f} s"
    p95 = f"{percentile(values, 95):.2f} s" if len(values) >= MIN_FOR_P95 else "n<20"
    return f"{p50} / {p95}"


def _share(n: int, total: int) -> str:
    return f"{n} ({n / total:.0%})"


def to_markdown(summaries: dict[str, Summary], days: int, versions: set[str]) -> str:
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    lines = [
        f"Live metrics, last {days} days to {today} (build {', '.join(sorted(versions)) or '—'})",
        "",
        "| Traffic | Questions | Gate refusals | Model declines | Cut off | Errors "
        "| Answer latency p50 / p95 | Refusal latency p50 / p95 | Median tokens per answer |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in GROUPS:
        s = summaries[name]
        if not s.questions:
            continue
        tokens = f"{statistics.median(s.answer_tokens):.0f}" if s.answer_tokens else "—"
        lines.append(
            f"| {name} | {s.questions} | {_share(s.refused, s.questions)} "
            f"| {_share(s.declined, s.questions)} | {_share(s.truncated, s.questions)} "
            f"| {s.errors} | {_latency(s.answer_seconds)} | {_latency(s.refuse_seconds)} "
            f"| {tokens} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default="rag-demo-prod")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--version", help="only traces served by this build (app_version)")
    args = parser.parse_args()

    from langsmith import Client

    # list_runs() works until 2027-01-31; client.runs.query() replaces it (backlog item).
    warnings.filterwarnings("ignore", message=".*list_runs.*deprecated")
    runs = list(
        Client().list_runs(
            project_name=args.project,
            is_root=True,
            start_time=datetime.now(UTC) - timedelta(days=args.days),
        )
    )
    runs = [r for r in runs if r.name == "rag-question"]

    def version_of(run) -> str:
        return (run.extra or {}).get("metadata", {}).get("app_version", "?")

    if args.version:
        runs = [r for r in runs if version_of(r) == args.version]
    versions = {version_of(r) for r in runs}
    print(to_markdown(summarize(runs), args.days, versions))


if __name__ == "__main__":
    main()
