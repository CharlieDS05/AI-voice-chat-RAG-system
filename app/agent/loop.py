"""The evidence-gathering loop (feature 2, step 4).

    start ──► agent ──► tools ──► agent ──► tools ──► ... ──► end
                │                   │
                └──── done, or a limit was hit ──────────────► end

The model decides HOW to search: which tool, which words, which page. It never
writes the answer and never decides WHETHER to answer: the loop only fills an
evidence pool. The gate (step 5) then scores that pool against the user's original
question, and only chunks that pass can reach the answer step.

Hard limits, per question (spec: a limit hit means a refusal, never a guess):
  - AGENT_MAX_TOOL_CALLS tool calls (at most 6). Enforced by construction: once they
    are spent, the final call is made with tool_choice="none", so the model can only
    reply with its DONE line and the gate decides on the evidence found (decision of
    21 Dec 2026: the model ignored a "no calls left" note and asked for more). A reply
    that still carries tool calls, or more calls in one reply than are left, refuses.
  - AGENT_MAX_TOKENS tokens, checked BEFORE each call against the projected prompt
  - AGENT_MAX_SECONDS seconds; each call's timeout shrinks to the time left

Keeping each call small (Groq's free tier: 8,000 tokens per minute): every call
re-sends the conversation, so only the newest tool results go in full; older ones
are shortened to ids, pages and a short excerpt (compact_history). The state keeps
everything in full: only what is sent to the model is shortened.

Every model output that steers the loop is checked, with a safe fallback:
  - tool calls: against the tools' schemas (app/agent/tools.py); a bad call becomes
    an error message for the model and still counts as a call
  - the final DONE line: against AgentSelection; anything invalid is dropped and the
    gate falls back to picking chunks by score
  - output Groq can't parse (400 output_parse_failed): the loop stops (agent_error)
"""

import json
import logging
import math
import re
import time
from collections.abc import Callable
from typing import Literal, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from openai import APIConnectionError, BadRequestError, InternalServerError, RateLimitError
from pydantic import BaseModel, Field, ValidationError

from app.agent.tools import Corpus, RetrieveFn, Toolbox, tool_specs
from app.config import settings
from app.generation.llm import get_client
from app.generation.prompts import load_prompt
from app.retrieval.bm25 import BM25Index
from app.retrieval.pipeline import retrieve

log = logging.getLogger(__name__)

StopReason = Literal[
    "done",  # the model said DONE
    "limit_tool_calls",  # it asked for more tool calls than allowed
    "limit_tokens",  # the next call would go over the token budget
    "limit_time",  # the time budget ran out
    "model_unavailable",  # rate limit, timeout or provider outage
    "agent_error",  # the model produced output the provider couldn't parse
]

# Token projection: until a question's first reply reports its real prompt size, assume
# 3 characters per token (deliberately low: the first real prompt measured about 4.4).
# After that, use that question's measured ratio plus a 10% margin.
CHARS_PER_TOKEN = 3
PROJECTION_MARGIN = 1.1

# Added to the last allowed tool result. On 21 Dec 2026 the model spent its whole
# budget and then asked for one more call (refused), with useful evidence in hand.
LAST_CALL = (
    "That was your last tool call. Reply now with DONE and the chunk_ids that answer "
    "the question, or DONE alone."
)


class AgentState(TypedDict, total=False):
    question: str
    messages: list[dict]  # the conversation sent to the model, OpenAI format
    pending: list[dict]  # tool calls the model just asked for, not yet run
    pool: dict[str, Document]  # every chunk any tool returned: the gate's only input
    searched: list[str]  # normalized queries already run (repeat block)
    pages_read: list[tuple[str, int]]
    tool_calls: int
    model_calls: int
    agent_tokens: int  # prompt + completion, all loop calls of this question
    usage_log: list[dict]  # per model call: prompt, cached (Groq prefix cache), completion
    tokens_per_char: float  # measured on this question's latest call, for the projection
    started: float
    stop_reason: StopReason
    selected_ids: list[str]  # the chunk ids the model's DONE line named (validated)
    trajectory: list[str]  # e.g. ['search("third-party risk")', "read_page(corpus.pdf, p.37)"]


class AgentSelection(BaseModel):
    """The chunk ids in the model's DONE line. More than 20 is not a selection."""

    chunk_ids: list[str] = Field(default_factory=list, max_length=20)


# A chunk id as the tools print it: <file name with extension>:p<page>:c<index>
CHUNK_ID = re.compile(r"[\w.\-]+\.\w+:p\d+:c\d+")


def parse_selection(text: str | None, pool: dict[str, Document]) -> list[str]:
    """Chunk ids from the DONE line, keeping only ids a tool actually returned.
    An invalid selection becomes [], and the gate then picks by score alone."""
    found = list(dict.fromkeys(CHUNK_ID.findall(text or "")))
    try:
        selection = AgentSelection(chunk_ids=found)
    except ValidationError:
        return []
    return [chunk_id for chunk_id in selection.chunk_ids if chunk_id in pool]


def projected_tokens(state: AgentState, next_chars: int) -> int:
    """Tokens used so far plus a high guess at the next prompt, from its size in
    characters and this question's measured tokens per character."""
    measured = state.get("tokens_per_char")
    rate = measured * PROJECTION_MARGIN if measured else 1 / CHARS_PER_TOKEN
    return state.get("agent_tokens", 0) + math.ceil(next_chars * rate)


def _chars(messages: list[dict]) -> int:
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)


def _shorten(content: str) -> str:
    """An older tool result as it is re-sent: ids, pages and a short excerpt."""
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return content
    keep = settings.agent_history_excerpt_chars
    if "results" in data:
        data = {
            "results": [
                {"chunk_id": r["chunk_id"], "page": r["page"], "text": r["text"][:keep]}
                for r in data["results"]
            ],
            **({"note": data["note"]} if "note" in data else {}),
        }
    elif "chunk_ids" in data:  # a page
        data = {
            "source": data["source"],
            "page": data["page"],
            "chunk_ids": data["chunk_ids"],
            "text": data["text"][: keep * 2],
        }
    else:
        return content  # errors and the document list are short already
    data["shortened"] = True
    return json.dumps(data, ensure_ascii=False)


def compact_history(messages: list[dict]) -> list[dict]:
    """What is sent to the model: tool results from the latest round in full, older
    ones shortened. The model already read those in full on an earlier turn."""
    last_reply = max(
        (i for i, m in enumerate(messages) if m["role"] == "assistant"), default=len(messages)
    )
    return [
        {**m, "content": _shorten(m["content"])} if m["role"] == "tool" and i < last_reply else m
        for i, m in enumerate(messages)
    ]


def route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
    return END if state.get("stop_reason") else "tools"


def route_after_tools(state: AgentState) -> Literal["agent", "__end__"]:
    return END if state.get("stop_reason") else "agent"


def make_agent_graph(
    bm25_index: BM25Index,
    client=None,
    clock: Callable[[], float] = time.monotonic,
    retrieve_fn: RetrieveFn = retrieve,
):
    """The loop around a ready BM25 index. `client`, `clock` and `retrieve_fn` are
    injectable so tests run without a model, a real clock or a vector store."""
    corpus = Corpus(bm25_index.chunks)
    prompt = load_prompt(settings.agent_prompt_file)
    # list_documents isn't offered to the agent: its answer is already in the
    # instructions, and every tool description is re-sent on every call.
    tools = [t for t in tool_specs() if t["function"]["name"] != "list_documents"]
    tool_chars = len(json.dumps(tools))
    clients: dict[str, object] = {}

    def model_client():
        if client is not None:
            return client
        if "hosted" not in clients:  # built on first use, so the graph builds without a key
            clients["hosted"], _ = get_client("hosted", max_retries=0)
        return clients["hosted"]

    def start(state: AgentState) -> AgentState:
        system = prompt.render(
            documents=corpus.describe(), max_tool_calls=str(settings.agent_max_tool_calls)
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": state["question"]},
        ]
        return {
            "messages": messages,
            "pending": [],
            "pool": {},
            "searched": [],
            "pages_read": [],
            "tool_calls": 0,
            "model_calls": 0,
            "agent_tokens": 0,
            "usage_log": [],
            "started": clock(),
            "selected_ids": [],
            "trajectory": [],
        }

    def agent(state: AgentState) -> AgentState:
        left = settings.agent_max_seconds - (clock() - state["started"])
        if left <= 0:
            return {"stop_reason": "limit_time"}
        request = compact_history(state["messages"])
        request_chars = _chars(request) + tool_chars  # tool descriptions go in every prompt
        if projected_tokens(state, request_chars) > settings.agent_max_tokens:
            return {"stop_reason": "limit_tokens"}

        # Budget spent: the model may still reply (DONE), but may not call a tool
        spent = state["tool_calls"] >= settings.agent_max_tool_calls
        try:
            response = model_client().chat.completions.create(
                model=settings.agent_model,
                messages=request,
                tools=tools,  # still sent: same prompt prefix, so the cache can hit
                tool_choice="none" if spent else "auto",
                temperature=0,
                max_tokens=settings.agent_call_max_tokens,
                timeout=min(settings.agent_call_timeout_s, left),
                extra_body={"reasoning_effort": settings.agent_reasoning_effort},
            )
        except (RateLimitError, APIConnectionError, InternalServerError) as exc:
            # Transient (a timeout is a kind of connection error): refuse clearly.
            log.warning("agent model unavailable: %s", type(exc).__name__)
            return {"stop_reason": "model_unavailable"}
        except BadRequestError as exc:
            if getattr(exc, "code", None) == "output_parse_failed":
                log.warning("agent output could not be parsed by the provider")
                return {"stop_reason": "agent_error"}
            raise  # any other 400 is a configuration bug: fail loudly

        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        # Groq caches a repeated prompt prefix; cached tokens don't count toward its
        # rate limits. Recorded per call to measure how much of each prompt hits it.
        details = getattr(usage, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", None) or 0) if details else 0
        message = response.choices[0].message
        update: AgentState = {
            "model_calls": state["model_calls"] + 1,
            "agent_tokens": state["agent_tokens"] + prompt_tokens + completion_tokens,
            "usage_log": [
                *state["usage_log"],
                {"prompt": prompt_tokens, "cached": cached, "completion": completion_tokens},
            ],
        }
        if prompt_tokens:
            update["tokens_per_char"] = prompt_tokens / request_chars

        if message.tool_calls:
            calls = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments},
                }
                for call in message.tool_calls
            ]
            reply = {"role": "assistant", "content": message.content or "", "tool_calls": calls}
            return {**update, "messages": [*state["messages"], reply], "pending": calls}

        return {
            **update,
            "stop_reason": "done",
            "selected_ids": parse_selection(message.content, state["pool"]),
        }

    def run_tools(state: AgentState) -> AgentState:
        box = Toolbox(
            bm25_index,
            corpus=corpus,
            retrieve_fn=retrieve_fn,
            pool=state["pool"],
            searched=state["searched"],
            pages_read=state["pages_read"],
        )
        messages = list(state["messages"])
        trajectory = list(state["trajectory"])
        calls = state["tool_calls"]
        stop: StopReason | None = None

        for call in state["pending"]:
            if calls >= settings.agent_max_tool_calls:
                stop = "limit_tool_calls"
                break
            calls += 1
            result = box.call(call["function"]["name"], call["function"]["arguments"])
            # Every result tells the model what is left, so it can stop in time
            left = settings.agent_max_tool_calls - calls
            content = {**result.content, "tool_calls_left": left}
            if left == 0:
                content["budget"] = LAST_CALL
            reply = {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(content, ensure_ascii=False),
            }
            messages.append(reply)
            trajectory.append(result.label if result.ok else f"{result.label} [rejected]")

        update: AgentState = {
            "messages": messages,
            "pending": [],
            "pool": box.pool,
            "searched": box.searched,
            "pages_read": box.pages_read,
            "tool_calls": calls,
            "trajectory": trajectory,
        }
        if stop:
            update["stop_reason"] = stop
        return update

    graph = StateGraph(AgentState)
    graph.add_node("start", start)
    graph.add_node("agent", agent)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "start")
    graph.add_edge("start", "agent")
    graph.add_conditional_edges("agent", route_after_agent)
    graph.add_conditional_edges("tools", route_after_tools)
    return graph.compile()
