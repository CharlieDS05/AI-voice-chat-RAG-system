"""Run the agent on one question and show what it did: its searches, what the
gate let through (scored against the original question), and the final answer.

    CHROMA_DIR=chroma_demo python -m scripts.agent_try "Does training an AI on PII change anything?"
    CHROMA_DIR=chroma_demo python -m scripts.agent_try       # a two-part question

Uses the hosted provider (HOSTED_API_KEY): AGENT_MODEL searches, HOSTED_MODEL answers.
"""

import sys
import time

from app.agent.loop import make_agent_graph
from app.config import settings
from app.retrieval.bm25 import build_bm25_index

DEFAULT = "Which core function covers responding to AI incidents after deployment, and what does the framework say about who should be on AI risk teams?"  # noqa: E501


def main(question: str) -> None:
    index = build_bm25_index()
    graph = make_agent_graph(index)
    began = time.perf_counter()
    state = graph.invoke(
        {"question": question, "provider": "hosted"}, config={"recursion_limit": 25}
    )
    seconds = time.perf_counter() - began

    print(f"question : {question}")
    print(f"model    : {settings.agent_model} (effort {settings.agent_reasoning_effort})")
    for i, step in enumerate(state["trajectory"], 1):
        print(f"  {i}. {step}")
    print(f"stopped  : {state['stop_reason']}")
    print(
        f"cost     : {state['tool_calls']} tool calls, {state['model_calls']} model calls, "
        f"{state['agent_tokens']:,} tokens (cap {settings.agent_max_tokens:,}), {seconds:.1f} s"
    )
    print("per call : prompt (of which cached) + completion")
    for i, u in enumerate(state["usage_log"], 1):
        print(f"  {i}. {u['prompt']:>5} ({u['cached']:>5} cached) + {u['completion']:>4}")
    cached = sum(u["cached"] for u in state["usage_log"])
    print(f"  uncached total: {state['agent_tokens'] - cached:,} of {state['agent_tokens']:,}")
    print(f"pool     : {len(state['pool'])} chunks")
    print(f"selected : {state['selected_ids'] or '(none: the gate picks by score)'}")
    print(f"gate     : {settings.agent_gate_mode}, best score {state['top_score']:+.2f}")
    for doc, score in zip(state.get("docs", []), state.get("scores", []), strict=True):
        print(f"  shown  {score:+6.2f}  {doc.metadata['chunk_id']}")
    declined = state["answer"].strip() == settings.refusal_message
    ending = state.get("refusal_reason") or ("declined by the model" if declined else "answered")
    print(f"result   : {ending}")
    print(f"answer   : {state['answer']}")


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or DEFAULT)
