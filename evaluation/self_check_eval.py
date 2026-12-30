"""Measure the self-check (feature 3) on saved answers, before it is used anywhere.

    LLM_PROVIDER=hosted python -m evaluation.self_check_eval
    LLM_PROVIDER=hosted python -m evaluation.self_check_eval --model openai/gpt-oss-20b
    LLM_PROVIDER=hosted python -m evaluation.self_check_eval --effort medium
    python -m evaluation.self_check_eval --rescore evaluation/results/self_check_<...>.json

--rescore judges a report's saved replies again, without calling a model: free, for when
the code that checks quotes changes.

The cases (evaluation/self_check_cases.json) are real answers with the passages they
were written from, labelled by reading them, plus good answers spoiled by hand (a false
claim, a true statement moved to the wrong subject, another question). Two questions
matter:
  - caught:       how many bad answers does it fail?
  - false alarms: how many good answers does it fail? Each one would cost a rewrite,
                  and possibly a refusal, for a visitor who had a good answer
"debatable" answers are counted apart and never scored.
"""

import argparse
import json
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from langchain_core.documents import Document

from app.agent.self_check import CheckReply, SelfCheck, check_answer, judge
from app.config import settings
from app.generation.prompts import load_prompt

CASES = Path("evaluation/self_check_cases.json")


def load_cases(path: Path = CASES) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    for case in data["cases"]:
        case["docs"] = [
            Document(
                page_content=data["passages"][key]["text"],
                metadata={k: data["passages"][key][k] for k in ("source", "page")},
            )
            for key in case["passages"]
        ]
    return data["cases"]


# Which findings make an answer fail. The first is the verdict of app/agent/self_check.py;
# the others show what each kind of finding contributes.
RULES = {
    "the verdict": lambda c: c.status == "failed",
    "+ quotes": lambda c: c.status == "failed" or bool(c.unquoted),
    "claims only": lambda c: bool(c.unsupported),
    "question only": lambda c: not c.answers_question,
}


def group_of(case: dict) -> str:
    if case["label"] != "bad":
        return case["label"]
    return f"bad, {case['kind']}"


def score(results: list[tuple[dict, SelfCheck]]) -> dict[str, dict[str, tuple[int, int]]]:
    """rule -> group -> (failed, checked). Skipped checks are left out of both."""
    table: dict[str, dict[str, tuple[int, int]]] = {}
    for rule, fails in RULES.items():
        failed, checked = Counter(), Counter()
        for case, check in results:
            if check.status == "skipped":
                continue
            checked[group_of(case)] += 1
            failed[group_of(case)] += fails(check)
        table[rule] = {group: (failed[group], checked[group]) for group in checked}
    return table


def reasons(check: SelfCheck) -> str:
    found = [f"unsupported: {claim}" for claim in check.unsupported]
    quotes = {c.claim: c.quote for c in check.reply.claims} if check.reply else {}
    found += [f"quote not found: {quotes.get(claim, claim)}" for claim in check.unquoted]
    if check.objection:
        found.append(f"objection: {check.objection}")
    if not check.answers_question:
        found.append(f"doesn't answer: {check.problem}")
    return " | ".join(found)[:400]


def rescore(path: Path, cases: list[dict]) -> tuple[dict, list[tuple[dict, SelfCheck, float]]]:
    """Judge the saved replies of a report again with today's code."""
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in report["results"]}
    done = []
    for case in cases:
        row = rows.get(case["id"])
        if row is None:
            continue
        if row.get("reply"):
            reply = CheckReply.model_validate(row["reply"])
            check = judge(reply, case["docs"], row["tokens"])
        else:
            check = SelfCheck("skipped", problem=row["problem"], tokens=row["tokens"])
        done.append((case, check, row["seconds"]))
    return report, done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=settings.self_check_model)
    parser.add_argument(
        "--effort", choices=["low", "medium", "high"], default=settings.self_check_reasoning_effort
    )
    parser.add_argument("--rescore", type=Path, help="judge a saved report again, for free")
    parser.add_argument("--workers", type=int, default=4, help="checks run at the same time")
    parser.add_argument("--limit", type=int, help="only the first N cases, for a quick try")
    args = parser.parse_args()

    cases = load_cases()[: args.limit]

    def run(case: dict) -> tuple[dict, SelfCheck, float]:
        started = time.monotonic()
        check = check_answer(
            case["question"], case["answer"], case["docs"], model=args.model, effort=args.effort
        )
        return case, check, time.monotonic() - started

    if args.rescore:
        report, done = rescore(args.rescore, cases)
        print(f"Judged again: {len(done)} saved replies, {report['model']}, {report['effort']}\n")
    else:
        about = f"{args.model}, {args.effort} effort, route {settings.hosted_route}"
        print(f"Self-check: {len(cases)} saved answers, {about}\n")
        with ThreadPoolExecutor(args.workers) as pool:
            done = list(pool.map(run, cases))
    results = [(case, check) for case, check, _ in done]

    for title, wanted, status in (
        ("FALSE ALARMS: good answers it failed", "good", "failed"),
        ("MISSED: bad answers it passed", "bad", "passed"),
        ("DEBATABLE answers it failed (not scored)", "debatable", "failed"),
    ):
        hits = [(c, k) for c, k in results if c["label"] == wanted and k.status == status]
        print(f"{title}: {len(hits)}")
        for case, check in hits:
            print(f"  {case['id']}\n      {reasons(check) or case.get('note', '')}")
        print()

    groups = [
        "good",
        "bad, real",
        "bad, tampered",
        "bad, swapped",
        "bad, off-question",
        "debatable",
    ]
    print(f"{'FAILED BY THE CHECK':<18}" + "".join(f"{g:>19}" for g in groups))
    for rule, row in score(results).items():
        cells = (f"{row[g][0]} of {row[g][1]}" if g in row else "-" for g in groups)
        print(f"{rule:<18}" + "".join(f"{cell:>19}" for cell in cells))

    skipped = Counter(k.problem for _, k in results if k.status == "skipped")
    seconds = sorted(s for _, _, s in done)
    print(f"\nskipped            : {sum(skipped.values())} {dict(skipped) or ''}")
    print(
        f"seconds per check  : median {statistics.median(seconds):.1f}, slowest {seconds[-1]:.1f}"
    )
    print(f"tokens per check   : median {statistics.median(k.tokens for _, k in results):.0f}")
    print(f"claims per answer  : median {statistics.median(k.claims for _, k in results):.0f}")

    if args.rescore:
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"self_check_{args.model.split('/')[-1]}_{args.effort}_{stamp}.json"
    out = Path("evaluation/results") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            **{key: c[key] for key in ("id", "kind", "label")},
            "seconds": round(s, 2),
            **asdict(k),
            "reply": k.reply.model_dump() if k.reply else None,
        }
        for c, k, s in done
    ]
    report = {
        "model": args.model,
        "effort": args.effort,
        "route": settings.hosted_route,
        "prompt_version": load_prompt(settings.self_check_prompt_file).version,
        "results": rows,
    }
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull report: {out}")


if __name__ == "__main__":
    main()
