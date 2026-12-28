"""Offline evaluation: run the graph over the golden dataset and score it.

Metrics:
  Deterministic (always run, no LLM):
    - retrieval_hit_rate : expected page present in retrieved chunks
    - refusal_accuracy   : refused unanswerables AND answered answerables
    - citation_presence  : answered responses contain [source: ...] markers
    - part_coverage      : multi-page questions: share of their parts with a page
                           among the retrieved chunks (cited_part_coverage: in the answer)
  Per category (golden sets with a `category` field): a table of the above, so a
  weak spot such as abbreviations can't hide inside an overall average.
  LLM-judged (slow; skip with: --no-ragas):
    - faithfulness (Ragas): fraction of answer claims supported by context

Usage (from project root):
    python -m evaluation.run_eval
    python -m evaluation.run_eval --no-ragas
    CHROMA_DIR=chroma_demo python -m evaluation.run_eval --no-ragas \
        --golden evaluation/golden_robust.yaml
    # the agent (feature 2) instead of the pipeline, paced for Groq's per-minute budget:
    CHROMA_DIR=chroma_demo python -m evaluation.run_eval --no-ragas --agent \
        --golden evaluation/golden_robust.yaml
    # continue a run that stopped (e.g. at a daily request limit), skipping done questions:
    ... --resume evaluation/results/eval_agent_<timestamp>.json
"""

import argparse
import json
import math
import re

# compat shim
# ragas (<=0.4.3) imports ChatVertexAI from langchain_community.chat_models,
# but langchain-community 0.4.x removed that module (it moved to the separate
# langchain-google-vertexai package). We never use VertexAI; this registers a
# stub so ragas can import. Delete once ragas fixes the import.
# Ref: github.com/vibrantlabsai/ragas/issues/2745
import sys
import time
import types
from pathlib import Path

import yaml

from app.agent.loop import make_agent_graph
from app.config import settings
from app.graph import make_graph
from app.retrieval.bm25 import build_bm25_index
from evaluation.live_metrics import outcome

try:
    import langchain_community.chat_models.vertexai  # noqa: F401
except ModuleNotFoundError:
    _shim = types.ModuleType("langchain_community.chat_models.vertexai")

    class _StubChatVertexAI:
        """Placeholder; ragas only references this class, never instantiates it here."""

        def __init__(self, *args, **kwargs):
            raise RuntimeError("VertexAI is not available in this environment.")

    _shim.ChatVertexAI = _StubChatVertexAI
    sys.modules["langchain_community.chat_models.vertexai"] = _shim

CITATION_RE = re.compile(r"[\[\(]source:.*?[\]\)]")
# The page number inside a citation such as [source: corpus.pdf, p.42]
CITED_PAGE_RE = re.compile(r"[\[\(]source:[^\]\)]*?p\.\s*(\d+)", re.IGNORECASE)


# Loads the golden dataset from evaluation/golden.yaml, runs the RAG graph on each case,
# and computes metrics.
def load_golden(path: str = "evaluation/golden.yaml") -> list[dict]:
    """Load the cases. A multi-page case lists `parts` (the pages of each part of the
    question); its expected_pages are all of those pages, so every existing metric
    treats it like any other case."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cases = data["cases"]
    for case in cases:
        if case.get("parts") and "expected_pages" not in case:
            case["expected_pages"] = sorted({p for part in case["parts"] for p in part})
    return cases


# Runs the RAG graph on each case and collects the results for metric computation.
# When the answering model is unavailable (e.g. Groq's free tier allows 8,000
# tokens per minute), wait for the window to reset and run the case again.
UNAVAILABLE_RETRIES = 3
RETRY_WAIT_S = 20
# Stop the run after this many questions in a row stay unavailable after their retries:
# that is a daily limit, not a busy minute. On 21 Dec 2026 a run retried for 2.8 hours
# after Groq's free tier (100 requests per model per day) ran out. Resume later instead.
STOP_AFTER_UNAVAILABLE = 3


# Pause between agent questions: on Groq's free tier one agent question can use most
# of a minute's 8,000 tokens, and the budget is shared across questions (20 Dec 2026).
AGENT_PAUSE_S = 60


def run_system(cases: list[dict], agent: bool = False, pause: float = 0.0) -> list[dict]:
    """Invoke the graph once per case; collect everything metrics need.

    agent=True runs the agent's graph (feature 2) instead of the pipeline, waiting
    `pause` seconds between questions so each starts with a fresh per-minute budget.
    Stops early when STOP_AFTER_UNAVAILABLE questions in a row stay unavailable; the
    questions not run are simply missing from the result (see --resume).
    """
    index = build_bm25_index()
    graph = make_agent_graph(index) if agent else make_graph(index)
    retry_wait = max(RETRY_WAIT_S, pause)
    records = []
    unavailable_in_a_row = 0
    for number, case in enumerate(cases):
        if unavailable_in_a_row >= STOP_AFTER_UNAVAILABLE:
            print(
                f"\n  Stopping: {unavailable_in_a_row} questions in a row were unavailable, "
                "probably a daily limit. Continue later with --resume."
            )
            break
        if number and pause:
            time.sleep(pause)
        for attempt in range(UNAVAILABLE_RETRIES + 1):
            started = time.perf_counter()
            state = graph.invoke({"question": case["question"]})
            seconds = time.perf_counter() - started
            if state.get("refusal_reason") != "model_unavailable":
                break
            if attempt < UNAVAILABLE_RETRIES:
                print(f"  {case['id']}: model unavailable, retrying in {retry_wait:.0f} s")
                time.sleep(retry_wait)
        attempts = state.get("attempts", 0)
        tool_calls = state.get("tool_calls", 0)
        records.append(
            {
                **case,
                "answer": state["answer"],
                "refused": state["refused"],
                "outcome": outcome(state["refused"], state["answer"]),
                "top_score": state.get("top_score"),
                # the agent has no "first pass": recovery is measured against the
                # pipeline's report instead (step 7)
                "first_top_score": None
                if agent
                else state.get("first_top_score", state.get("top_score")),
                "attempts": attempts,
                "rephrasings": state.get("rephrasings", []),
                "refusal_reason": state.get("refusal_reason"),
                "rewrite_tokens": state.get("rewrite_tokens", 0),
                # pipeline: graph nodes run, retrieve + (rewrite + retrieve_rewrites) +
                # generate/refuse. Agent: its loop's model calls + tool calls.
                "steps": state.get("model_calls", 0) + tool_calls
                if agent
                else 2 + attempts + (1 if state.get("rephrasings") else 0),
                "mode": "agent" if agent else "pipeline",
                "tool_calls": tool_calls,
                "agent_tokens": state.get("agent_tokens", 0),
                "stop_reason": state.get("stop_reason"),
                "trajectory": state.get("trajectory", []),
                "selected_ids": state.get("selected_ids", []),
                "seconds": round(seconds, 2),
                "retrieved_pages": [s["page"] for s in state["sources"]],
                "contexts": [f"[source: {s['source']}, p.{s['page']}]" for s in state["sources"]],
                "docs_text": [d.page_content for d in state.get("docs", [])],
            }
        )
        pages = sorted({s["page"] for s in state["sources"]})
        hit = any(p in pages for p in case.get("expected_pages", []))
        rec = records[-1]
        lift = f" (first {rec['first_top_score']:+.2f}, rewritten)" if attempts else ""
        if agent:
            lift = f" ({tool_calls} tools, {rec['agent_tokens']:,} tok, {rec['stop_reason']})"
        print(
            f"  ran: {case['id']:<28} {rec['outcome']:<9} "
            f"top_score={state.get('top_score', float('nan')):+6.2f}{lift}  pages={pages}"
            + (f"  hit={hit}" if case["answerable"] and rec["outcome"] == "answered" else "")
        )
        unavailable_in_a_row = unavailable_in_a_row + 1 if rec["outcome"] == "unavailable" else 0
    return records


def resume_from(path: str, cases: list[dict], agent: bool) -> tuple[list[dict], list[dict]]:
    """(records already done, cases still to run) from an earlier report of the same
    golden set. Unavailable questions count as not done. Refuses to mix runs of a
    different mode, provider route, agent model, gate or limit mode: the merged report would
    mean nothing."""
    previous = json.loads(Path(path).read_text(encoding="utf-8"))
    scores = previous["scores"]
    current = {
        "mode": "agent" if agent else "pipeline",
        "route": settings.hosted_route if agent or settings.llm_provider == "hosted" else "local",
        **(
            {
                "agent_model": settings.agent_model,
                "agent_gate_mode": settings.agent_gate_mode,
                "agent_on_limit": settings.agent_on_limit,
            }
            if agent
            else {}
        ),
    }
    for key, value in current.items():
        if scores.get(key, "pipeline" if key == "mode" else None) != value:
            raise SystemExit(f"Can't resume: {path} has {key}={scores.get(key)}, this run {value}")
    done = {r["id"]: r for r in previous["records"] if r.get("outcome") != "unavailable"}
    return (
        [done[c["id"]] for c in cases if c["id"] in done],
        [c for c in cases if c["id"] not in done],
    )


def merge_records(cases: list[dict], *runs: list[dict]) -> list[dict]:
    """One record per question, in golden-set order; later runs win."""
    by_id = {r["id"]: r for run in runs for r in run}
    return [by_id[c["id"]] for c in cases if c["id"] in by_id]


def _declined(r: dict) -> bool:
    """Declined by EITHER layer: the score gate, or the model's own refusal sentence.

    Records from before outcomes existed fall back to the gate's flag alone.
    """
    if "outcome" in r:
        return r["outcome"] in ("gate", "declined")
    return r["refused"]


def deterministic_metrics(records: list[dict]) -> dict:
    # Cases the model never answered (still unavailable after retries) say nothing
    # about quality: leave them out of the rates; agentic_metrics reports the count.
    usable = [r for r in records if r.get("outcome") != "unavailable"]
    answerable = [r for r in usable if r["answerable"]]
    unanswerable = [r for r in usable if not r["answerable"]]

    hits = [
        any(p in r["retrieved_pages"] for p in r["expected_pages"])
        for r in answerable
        if not r["refused"]
    ]
    # Both refusal layers count: an unanswerable question declined by the model is
    # a correct refusal, and an answerable one declined by the model is a false one.
    refusal_ok = [_declined(r) for r in unanswerable] + [not _declined(r) for r in answerable]
    cited = [bool(CITATION_RE.search(r["answer"])) for r in answerable if not _declined(r)]

    scores = {
        "retrieval_hit_rate": sum(hits) / len(hits) if hits else 0.0,
        "refusal_accuracy": sum(refusal_ok) / len(refusal_ok),
        "citation_presence": sum(cited) / len(cited) if cited else 0.0,
        "false_refusals": sum(_declined(r) for r in answerable),
    }
    scores.update(agentic_metrics(records))
    scores.update(agent_metrics(records))
    scores.update(part_coverage(records))
    return scores


def _share(flags: list[bool]) -> float | None:
    return round(sum(flags) / len(flags), 3) if flags else None


def agentic_metrics(records: list[dict]) -> dict:
    """Both refusal layers, and what the rewrite route costs and recovers.

    - decline_rate:   unanswerable questions declined by the gate OR the model.
                      The safety metric: must stay 1.0.
    - answer_rate:    answerable questions that got a complete answer (not refused,
                      not declined by the model, not cut off)
    - recovery_rate:  answerable questions whose FIRST-pass score was below the
                      threshold (refused without a rewrite) that ended up answered
    - rewrite_rate:   share of all questions that took the rewrite route
    - avg_steps:      graph nodes per question (2 direct, 3-4 with a rewrite)
    - rewrite_tokens: total billed tokens of all rewrite calls (the added cost)
    """
    if not records or "outcome" not in records[0]:
        return {}
    unavailable = sum(r["outcome"] == "unavailable" for r in records)
    records = [r for r in records if r["outcome"] != "unavailable"]
    if not records:
        return {"unavailable": unavailable}
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    first_pass_refused = [
        r
        for r in answerable
        if r.get("first_top_score") is not None
        and r["first_top_score"] < settings.refusal_threshold
    ]
    return {
        "decline_rate": _share([r["outcome"] in ("gate", "declined") for r in unanswerable]),
        "answer_rate": _share([r["outcome"] == "answered" for r in answerable]),
        "recovery_rate": _share([r["outcome"] == "answered" for r in first_pass_refused]),
        "recovered": sum(r["outcome"] == "answered" for r in first_pass_refused),
        "first_pass_refusals": len(first_pass_refused),
        "rewrite_rate": _share([r["attempts"] == 1 for r in records]),
        "avg_steps": round(sum(r["steps"] for r in records) / len(records), 2),
        "rewrite_tokens": sum(r["rewrite_tokens"] for r in records),
        "avg_seconds": round(sum(r["seconds"] for r in records) / len(records), 2),
        "unavailable": unavailable,
    }


LOOP_LIMITS = ("limit_tool_calls", "limit_tokens", "limit_time")


def agent_metrics(records: list[dict]) -> dict:
    """What the agent (feature 2) costs, and where it stops.

    - avg_tool_calls / max_tool_calls: tool calls per question (the cap is 5)
    - avg_agent_tokens / max_agent_tokens: loop tokens per question (the cap is 6,500)
    - loop_limit_hits: questions whose search was ended by a loop limit
    - answered_after_limit: how many of those were still answered (AGENT_ON_LIMIT=gate)
    - agent_errors:    replies the provider couldn't parse
    - citation_refusals: answers refused for citing a page they weren't shown
    """
    runs = [r for r in records if r.get("mode") == "agent" and r.get("outcome") != "unavailable"]
    if not runs:
        return {}
    tools = [r["tool_calls"] for r in runs]
    tokens = [r["agent_tokens"] for r in runs]
    return {
        "avg_tool_calls": round(sum(tools) / len(runs), 2),
        "max_tool_calls": max(tools),
        "avg_agent_tokens": round(sum(tokens) / len(runs)),
        "max_agent_tokens": max(tokens),
        "loop_limit_hits": sum(r.get("stop_reason") in LOOP_LIMITS for r in runs),
        "answered_after_limit": sum(
            r.get("stop_reason") in LOOP_LIMITS and r.get("outcome") == "answered" for r in runs
        ),
        "agent_errors": sum(r.get("refusal_reason") == "agent_error" for r in runs),
        "citation_refusals": sum(r.get("refusal_reason") == "citation_outside_gate" for r in runs),
    }


def cited_pages(answer: str) -> set[int]:
    """Page numbers the answer cites, e.g. {42, 7} for "... [source: x.pdf, p.42] ..."."""
    return {int(page) for page in CITED_PAGE_RE.findall(answer or "")}


def _parts_covered(parts: list[list[int]], pages: set[int]) -> float:
    return sum(any(p in pages for p in part) for part in parts) / len(parts)


def part_coverage(records: list[dict]) -> dict:
    """For answered multi-page questions: did the evidence, and the answer, cover
    EVERY part? retrieval_hit_rate can't tell: one matching page counts as a hit.

    - part_coverage:       share of parts with a page among the retrieved chunks
    - cited_part_coverage: share of parts with a page cited in the answer
    - all_parts_cited:     share of these questions whose answer cites every part
    Refused questions are left out (answer_rate shows those).
    """
    multi = [r for r in records if r.get("parts") and r.get("outcome") == "answered"]
    if not multi:
        return {}
    retrieved = [_parts_covered(r["parts"], set(r["retrieved_pages"])) for r in multi]
    cited = [_parts_covered(r["parts"], cited_pages(r["answer"])) for r in multi]
    return {
        "part_coverage": round(sum(retrieved) / len(retrieved), 3),
        "cited_part_coverage": round(sum(cited) / len(cited), 3),
        "all_parts_cited": _share([c == 1.0 for c in cited]),
        "multi_part_answered": len(multi),
    }


def category_breakdown(records: list[dict]) -> dict[str, dict]:
    """The main metrics per category, for golden sets whose cases carry a category."""
    usable = [r for r in records if r.get("outcome") != "unavailable"]
    table = {}
    for category in sorted({r.get("category") or "uncategorized" for r in usable}):
        group = [r for r in usable if (r.get("category") or "uncategorized") == category]
        answerable = [r for r in group if r["answerable"]]
        unanswerable = [r for r in group if not r["answerable"]]
        answered = [r for r in answerable if r["outcome"] == "answered"]
        table[category] = {
            "cases": len(group),
            "answer_rate": _share([r["outcome"] == "answered" for r in answerable]),
            "false_refusals": sum(_declined(r) for r in answerable) if answerable else None,
            "decline_rate": _share([_declined(r) for r in unanswerable]),
            "hit_rate": _share(
                [any(p in r["retrieved_pages"] for p in r["expected_pages"]) for r in answered]
            ),
            "part_coverage": part_coverage(group).get("part_coverage"),
            "rewritten": sum(r.get("attempts", 0) == 1 for r in group),
            "tools": round(sum(r.get("tool_calls", 0) for r in group) / len(group), 1)
            if any(r.get("mode") == "agent" for r in group)
            else None,
        }
    return table


def format_breakdown(table: dict[str, dict]) -> str:
    """The per-category table as text; '-' where a metric doesn't apply."""
    columns = [
        ("answer_rate", "answered"),
        ("false_refusals", "false ref"),
        ("decline_rate", "declined"),
        ("hit_rate", "hit"),
        ("part_coverage", "parts"),
        ("rewritten", "rewritten"),
        ("tools", "tools"),
    ]
    header = f"{'category':<22}{'cases':>6}" + "".join(f"{title:>11}" for _, title in columns)
    lines = [header, "-" * len(header)]
    for category, row in table.items():
        cells = "".join(f"{'-' if row[key] is None else row[key]:>11}" for key, _ in columns)
        lines.append(f"{category:<22}{row['cases']:>6}{cells}")
    return "\n".join(lines)


# Calculates the faithfulness metric using Ragas, which requires an LLM judge.
# Returns None if no answerable cases were answered.
def ragas_faithfulness(records: list[dict]) -> float | None:
    """Judge answered answerables with Ragas faithfulness."""
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness

    from app.generation.llm import get_client  # reuse the provider switch

    _, model = get_client()
    base_url = settings.judge_base_url or (
        settings.ollama_base_url if settings.llm_provider == "local" else settings.hosted_base_url
    )
    model = settings.judge_model or (
        settings.ollama_model if settings.llm_provider == "local" else settings.hosted_model
    )
    api_key = settings.judge_api_key or (
        "ollama" if settings.llm_provider == "local" else settings.hosted_api_key
    )
    # TODO: migrate to ragas llm_factory when convenient
    judge = LangchainLLMWrapper(
        ChatOpenAI(model=model, base_url=base_url, api_key=api_key, temperature=0.0)
    )

    rows = [
        {
            "user_input": r["question"],
            "response": CITATION_RE.sub("", r["answer"]).strip(),
            "retrieved_contexts": r["docs_text"],
        }
        for r in records
        if r["answerable"] and not r["refused"]
    ]
    if not rows:
        return None

    result = evaluate(
        dataset=EvaluationDataset.from_list(rows),
        metrics=[Faithfulness(llm=judge)],
        run_config=RunConfig(timeout=600, max_retries=1, max_workers=1),
    )

    per_case = [float(s) for s in result["faithfulness"] if not math.isnan(s)]
    coverage = len(per_case) / len(rows)
    if not per_case:
        return {"faithfulness": None, "faithfulness_coverage": 0.0}
    return {
        "faithfulness": round(sum(per_case) / len(per_case), 3),
        "faithfulness_coverage": round(coverage, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-ragas", action="store_true", help="skip the LLM judge")
    parser.add_argument("--golden", default="evaluation/golden.yaml", help="golden dataset path")
    parser.add_argument(
        "--agent", action="store_true", help="run the agent (feature 2) instead of the pipeline"
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=None,
        help=f"seconds between questions (default: {AGENT_PAUSE_S} with --agent, else 0)",
    )
    parser.add_argument(
        "--resume", metavar="REPORT", help="continue an earlier run, skipping questions it did"
    )
    args = parser.parse_args()
    pause = args.pause if args.pause is not None else (AGENT_PAUSE_S if args.agent else 0.0)

    cases = load_golden(args.golden)
    mode = (
        f"agent ({settings.agent_model}, gate {settings.agent_gate_mode}, {pause:.0f} s pauses)"
        if args.agent
        else "pipeline"
    )
    done, todo = resume_from(args.resume, cases, args.agent) if args.resume else ([], cases)
    print(f"Golden dataset: {len(cases)} cases from {args.golden}\nMode: {mode}")
    if args.resume:
        print(f"Resuming {args.resume}: {len(done)} done, {len(todo)} to run")
    print("\nRunning...")
    start = time.time()
    records = merge_records(cases, done, run_system(todo, agent=args.agent, pause=pause))

    scores = deterministic_metrics(records)
    if not args.no_ragas:
        print("\nJudging faithfulness with Ragas...")
        scores.update(ragas_faithfulness(records))

    scores["mode"] = "agent" if args.agent else "pipeline"
    hosted = args.agent or settings.llm_provider == "hosted"
    scores["route"] = settings.hosted_route if hosted else "local"
    if args.agent:
        scores["agent_model"] = settings.agent_model
        scores["agent_gate_mode"] = settings.agent_gate_mode
        scores["agent_on_limit"] = settings.agent_on_limit
        scores["agent_rerank_candidates"] = settings.agent_rerank_candidates
        scores["agent_max_context_chunks"] = settings.agent_max_context_chunks
    else:
        scores["rewrite_enabled"] = settings.rewrite_enabled
    scores["eval_seconds"] = round(time.time() - start, 1)
    finished = sum(r["outcome"] != "unavailable" for r in records)
    scores["questions_done"] = f"{finished}/{len(cases)}"

    print("\n" + "=" * 50)
    print("EVALUATION SCORECARD")
    print("=" * 50)
    for key, value in scores.items():
        print(f"  {key:<22}: {value}")

    categories = category_breakdown(records)
    if len(categories) > 1:
        print("\nBY CATEGORY (answered/declined/hit/parts are shares; '-' = not applicable)")
        print(format_breakdown(categories))

    out = Path("evaluation/results")
    out.mkdir(exist_ok=True)
    report = out / f"eval_{scores['mode']}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    report.write_text(
        json.dumps(
            {"scores": scores, "categories": categories, "records": records},
            indent=2,
            default=str,
        )
    )
    print(f"\nFull report: {report}")
    if finished < len(cases):
        print(
            f"Incomplete: {len(cases) - finished} questions still to run. When the limit "
            f"resets, add:  --resume {report}"
        )


if __name__ == "__main__":
    main()
