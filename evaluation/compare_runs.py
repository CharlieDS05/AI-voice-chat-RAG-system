"""Compare two evaluation reports question by question (feature 2, step 7).

    python -m evaluation.compare_runs BASELINE.json CANDIDATE.json

Typically the pipeline's report against the agent's, on the same golden set. Prints:
  - the headline metrics side by side
  - per category: answered and declined, before and after
  - every question whose outcome changed: RECOVERED (now answered), LOST (no longer
    answered) and, above all, any SAFETY break (an unanswerable question answered)
  - for each change, why: the candidate's refusal reason, its tool calls, and whether
    a new answer cites one of the expected pages (a recovery citing the wrong page
    is suspect)

Reports are what run_eval.py writes to evaluation/results/.
"""

import json
import sys
from pathlib import Path

from evaluation.run_eval import cited_pages

HEADLINE = [
    ("refusal_accuracy", "refusal accuracy"),
    ("decline_rate", "decline rate (safety)"),
    ("answer_rate", "answer rate"),
    ("false_refusals", "false refusals"),
    ("retrieval_hit_rate", "hit rate (by page)"),
    ("part_coverage", "part coverage"),
    ("all_parts_cited", "all parts cited"),
    ("avg_seconds", "seconds per question"),
    ("avg_tool_calls", "tool calls per question"),
    ("avg_agent_tokens", "agent tokens per question"),
    ("loop_limit_hits", "loop limit hits"),
]


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def answered(rec: dict) -> bool:
    return rec.get("outcome") == "answered"


def classify(before: dict, after: dict) -> str | None:
    """What changed for one question, or None if nothing that matters did."""
    if "unavailable" in (before.get("outcome"), after.get("outcome")):
        return "unavailable"  # says nothing about quality: listed, not counted
    if not after["answerable"]:
        return "safety" if answered(after) and not answered(before) else None
    if answered(after) and not answered(before):
        return "recovered"
    if answered(before) and not answered(after):
        return "lost"
    return None


def cites_expected(rec: dict) -> bool:
    return bool(cited_pages(rec.get("answer", "")) & set(rec.get("expected_pages", [])))


def compare(base: list[dict], cand: list[dict]) -> dict:
    """Changes between two runs of the same golden set, by question id."""
    before = {r["id"]: r for r in base}
    after = {r["id"]: r for r in cand}
    shared = [i for i in before if i in after]
    changes: dict[str, list[dict]] = {
        "safety": [],
        "recovered": [],
        "lost": [],
        "unavailable": [],
    }
    for qid in shared:
        kind = classify(before[qid], after[qid])
        if kind:
            changes[kind].append({"id": qid, "before": before[qid], "after": after[qid]})

    categories: dict[str, dict] = {}
    for qid in shared:
        b, a = before[qid], after[qid]
        row = categories.setdefault(
            b.get("category") or "uncategorized",
            {"cases": 0, "answered": [0, 0], "declined_unanswerable": [0, 0]},
        )
        row["cases"] += 1
        if b["answerable"]:
            row["answered"][0] += answered(b)
            row["answered"][1] += answered(a)
        else:
            row["declined_unanswerable"][0] += not answered(b)
            row["declined_unanswerable"][1] += not answered(a)
    return {
        "changes": changes,
        "categories": dict(sorted(categories.items())),
        "only_in_baseline": sorted(set(before) - set(after)),
        "only_in_candidate": sorted(set(after) - set(before)),
    }


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if value % 1 else f"{value:.0f}"
    return str(value)


def report(base_report: dict, cand_report: dict) -> str:
    bs, cs = base_report["scores"], cand_report["scores"]
    result = compare(base_report["records"], cand_report["records"])
    lines = [
        f"{'metric':<28}{bs.get('mode', 'pipeline'):>12}{cs.get('mode', 'pipeline'):>12}",
        "-" * 52,
    ]
    for key, title in HEADLINE:
        if key in bs or key in cs:
            lines.append(f"{title:<28}{_fmt(bs.get(key)):>12}{_fmt(cs.get(key)):>12}")

    lines += ["", "BY CATEGORY (before -> after)", "-" * 52]
    for category, row in result["categories"].items():
        a0, a1 = row["answered"]
        d0, d1 = row["declined_unanswerable"]
        detail = f"answered {a0} -> {a1}" if a0 or a1 else f"declined {d0} -> {d1}"
        lines.append(f"{category:<24}{row['cases']:>3} cases   {detail}")

    titles = {
        "safety": "SAFETY: unanswerable questions now ANSWERED (must be empty)",
        "recovered": "RECOVERED: now answered",
        "lost": "LOST: answered before, not now",
        "unavailable": "UNAVAILABLE in one run (not counted)",
    }
    for kind, title in titles.items():
        items = result["changes"][kind]
        lines += ["", f"{title}: {len(items)}"]
        for item in items:
            b, a = item["before"], item["after"]
            why = a.get("refusal_reason") or (
                "cites an expected page" if cites_expected(a) else "cites NO expected page"
            )
            tools = f", {a['tool_calls']} tools" if a.get("mode") == "agent" else ""
            lines.append(f"  {item['id']:<28}{b['outcome']} -> {a['outcome']}  ({why}{tools})")
            if a.get("trajectory"):
                lines.append(f"      {' | '.join(a['trajectory'])}")

    for key, title in (("only_in_baseline", "baseline"), ("only_in_candidate", "candidate")):
        if result[key]:
            lines += ["", f"Only in the {title}: {', '.join(result[key])}"]
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(report(load(sys.argv[1]), load(sys.argv[2])))


if __name__ == "__main__":
    main()
