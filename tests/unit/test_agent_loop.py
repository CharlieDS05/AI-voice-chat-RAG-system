"""The evidence-gathering loop (feature 2, step 4), driven by a scripted fake model.

No API calls, no vector store, no real clock. Each test scripts what the model
"says" turn by turn and checks what the loop does: which tools ran, what went into
the evidence pool, and why it stopped. Every limit and every failure path is here.
"""

import json
from types import SimpleNamespace

import openai
import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from app.agent.loop import (
    LAST_CALL,
    AgentSelection,
    compact_history,
    make_agent_graph,
    parse_selection,
    projected_tokens,
    route_after_agent,
    route_after_tools,
)
from app.config import Settings, settings

QUESTION = "Which function covers incidents, and who should be on risk teams?"


def chunk(page: int, index: int, text: str) -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": "corpus.pdf",
            "page": page,
            "chunk_index": index,
            "chunk_id": f"corpus.pdf:p{page}:c{index}",
        },
    )


CHUNKS = [
    chunk(28, 81, "GOVERN 3.1: decision-making is informed by a diverse team."),
    chunk(38, 111, "MANAGE 4.1: post-deployment monitoring includes incident response."),
    chunk(38, 112, "MANAGE 4.3: incidents and errors are communicated."),
]


class FakeIndex:
    chunks = CHUNKS


def fake_retrieve(query, index, top_k=None):
    """'team' finds page 28; anything else finds page 38."""
    hits = [CHUNKS[0]] if "team" in query.lower() else CHUNKS[1:]
    return [(doc, 3.0) for doc in hits][:top_k]


# --- the scripted model ---------------------------------------------------------------


def tool_call(name, arguments, call_id="c1"):
    args = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=args))


def reply(*calls, content=None, prompt_tokens=400, completion_tokens=40, cached=None):
    details = None if cached is None else SimpleNamespace(cached_tokens=cached)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=list(calls)))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_tokens_details=details,
        ),
    )


def done(text, **usage):
    return reply(content=text, **usage)


class ScriptedModel:
    """Plays its script one turn per call; an exception in the script is raised."""

    def __init__(self, *turns):
        self.turns = list(turns)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


def stub_error(cls, code=None):
    """An SDK exception without its constructor (which needs a real HTTP response)."""

    class Stub(cls):
        def __init__(self):
            Exception.__init__(self, cls.__name__)
            self.code = code

    return Stub()


class Clock:
    def __init__(self, step=0.0):
        self.now, self.step = 0.0, step

    def __call__(self):
        self.now += self.step
        return self.now


def fake_rerank(query, docs, top_k=None):
    """Every chunk passes: these tests are about the loop; test_agent_answer.py
    covers what the gate does with the scores."""
    return [(doc, 3.0) for doc in docs][:top_k]


def fake_answer(question, docs, provider=None):
    first = docs[0].metadata
    return SimpleNamespace(
        answer=f"An answer [source: {first['source']}, p.{first['page']}].",
        sources=[{"source": d.metadata["source"], "page": d.metadata["page"]} for d in docs],
    )


def run(model, clock=None):
    graph = make_agent_graph(
        FakeIndex(),
        client=model,
        clock=clock or Clock(),
        retrieve_fn=fake_retrieve,
        rerank_fn=fake_rerank,
        answer_fn=fake_answer,
    )
    return graph.invoke({"question": QUESTION})


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    for key, value in {
        "agent_max_tool_calls": 6,
        "agent_max_tokens": 6000,
        "agent_max_seconds": 30.0,
        "agent_call_timeout_s": 10.0,
    }.items():
        monkeypatch.setattr(settings, key, value)


# --- the normal path ------------------------------------------------------------------


def test_searches_each_part_reads_a_page_and_stops_with_a_selection():
    model = ScriptedModel(
        reply(tool_call("search", {"query": "incident response after deployment"})),
        reply(tool_call("search", {"query": "who is on AI risk teams"}, "c2")),
        reply(tool_call("read_page", {"source": "corpus.pdf", "page": 38}, "c3")),
        done("DONE corpus.pdf:p38:c111, corpus.pdf:p28:c81, corpus.pdf:p99:c1"),
    )
    state = run(model)

    assert state["stop_reason"] == "done"
    assert state["tool_calls"] == 3 and state["model_calls"] == 4
    assert state["trajectory"] == [
        'search("incident response after deployment")',
        'search("who is on AI risk teams")',
        "read_page(corpus.pdf, p.38)",
    ]
    assert list(state["pool"]) == [
        "corpus.pdf:p38:c111",
        "corpus.pdf:p38:c112",
        "corpus.pdf:p28:c81",
    ]
    # p99:c1 was never returned by a tool, so it is dropped from the selection
    assert state["selected_ids"] == ["corpus.pdf:p38:c111", "corpus.pdf:p28:c81"]
    assert state["agent_tokens"] == 4 * 440


def test_the_conversation_pairs_every_tool_result_with_its_call():
    model = ScriptedModel(
        reply(tool_call("search", {"query": "incidents"}, "call-A")),
        done("DONE"),
    )
    messages = run(model)["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[2]["tool_calls"][0]["id"] == "call-A"
    assert messages[3]["tool_call_id"] == "call-A"
    assert json.loads(messages[3]["content"])["results"][0]["page"] == 38
    # and the model saw that whole conversation on its second turn
    assert model.requests[1]["messages"] == messages


def test_each_request_carries_the_tools_and_the_limits():
    model = ScriptedModel(done("DONE"))
    run(model)
    request = model.requests[0]
    assert request["model"] == settings.agent_model
    # list_documents isn't offered: the document list is in the instructions
    assert {t["function"]["name"] for t in request["tools"]} == {"search", "read_page"}
    assert request["tool_choice"] == "auto"
    assert request["max_tokens"] == settings.agent_call_max_tokens
    assert request["timeout"] == 10.0
    assert request["extra_body"] == {"reasoning_effort": settings.agent_reasoning_effort}
    system = request["messages"][0]["content"]
    assert "- corpus.pdf (38 pages)" in system  # the document list, no tool call needed
    assert "at most 6." in system  # the tool-call limit, from settings
    assert request["messages"][1] == {"role": "user", "content": QUESTION}


def test_every_tool_result_tells_the_model_how_many_calls_are_left(monkeypatch):
    monkeypatch.setattr(settings, "agent_max_tool_calls", 3)
    model = ScriptedModel(
        reply(tool_call("search", {"query": "incidents"}, "a")),
        reply(tool_call("search", {"query": "ab"}, "b")),  # rejected, but it counts
        reply(tool_call("read_page", {"source": "corpus.pdf", "page": 28}, "c")),
        done("DONE corpus.pdf:p28:c81"),
    )
    state = run(model)
    results = [json.loads(m["content"]) for m in state["messages"] if m["role"] == "tool"]
    assert [r["tool_calls_left"] for r in results] == [2, 1, 0]
    assert "budget" not in results[0] and "budget" not in results[1]
    assert results[2]["budget"] == LAST_CALL
    # told it had none left, the model stopped: a normal end, not a limit
    assert state["stop_reason"] == "done"
    assert state["selected_ids"] == ["corpus.pdf:p28:c81"]


def test_a_bad_tool_call_is_shown_to_the_model_and_still_counts():
    model = ScriptedModel(
        reply(tool_call("search", {"query": "ab"})),  # too short
        reply(tool_call("delete_document", {"source": "corpus.pdf"}, "c2")),  # no such tool
        done("DONE"),
    )
    state = run(model)
    assert state["tool_calls"] == 2 and state["pool"] == {}
    assert state["trajectory"] == [
        "search(<invalid>) [rejected]",
        "delete_document(<invalid>) [rejected]",
    ]
    assert "error" in json.loads(state["messages"][3]["content"])


def test_a_repeated_search_is_refused_by_the_toolbox_across_turns():
    model = ScriptedModel(
        reply(tool_call("search", {"query": "incident response"})),
        reply(tool_call("search", {"query": "Incident  response!"}, "c2")),
        done("DONE"),
    )
    state = run(model)
    assert state["trajectory"][1].endswith("[rejected]")
    assert "already" in json.loads(state["messages"][-1]["content"])["error"]


def test_cached_prompt_tokens_are_recorded_per_call():
    model = ScriptedModel(
        reply(tool_call("search", {"query": "incidents"}), prompt_tokens=400),  # no details
        done("DONE", prompt_tokens=900, cached=384, completion_tokens=20),
    )
    assert run(model)["usage_log"] == [
        {"prompt": 400, "cached": 0, "completion": 40},
        {"prompt": 900, "cached": 384, "completion": 20},
    ]


# --- the limits: each one stops the loop with its own reason ---------------------------


def test_once_the_budget_is_spent_the_final_call_cannot_use_tools():
    turns = [reply(tool_call("search", {"query": f"incidents {i}"}, f"c{i}")) for i in range(6)]
    model = ScriptedModel(*turns, done("DONE corpus.pdf:p38:c111"))
    state = run(model)
    assert [r["tool_choice"] for r in model.requests] == ["auto"] * 6 + ["none"]
    assert state["stop_reason"] == "done"  # it ended with its DONE line, not a refusal
    assert state["tool_calls"] == 6 and state["selected_ids"] == ["corpus.pdf:p38:c111"]


def test_a_tool_call_despite_tool_choice_none_still_refuses():
    turns = [reply(tool_call("search", {"query": f"incidents {i}"}, f"c{i}")) for i in range(7)]
    model = ScriptedModel(*turns)  # the 7th reply ignores tool_choice="none"
    state = run(model)
    assert model.requests[6]["tool_choice"] == "none"
    assert state["stop_reason"] == "limit_tool_calls"
    assert state["tool_calls"] == 6 and len(state["trajectory"]) == 6  # the 7th never ran


def test_the_limit_also_applies_inside_one_reply_with_several_calls(monkeypatch):
    monkeypatch.setattr(settings, "agent_max_tool_calls", 2)
    model = ScriptedModel(
        reply(
            tool_call("search", {"query": "incidents"}, "a"),
            tool_call("search", {"query": "teams"}, "b"),
            tool_call("list_documents", {}, "c"),
        )
    )
    state = run(model)
    assert state["stop_reason"] == "limit_tool_calls"
    assert state["tool_calls"] == 2 and state["trajectory"][-1] == 'search("teams")'


def test_the_token_budget_stops_the_loop_before_the_call_that_would_exceed_it(monkeypatch):
    monkeypatch.setattr(settings, "agent_max_tokens", 3000)
    model = ScriptedModel(
        reply(
            tool_call("search", {"query": "incidents"}), prompt_tokens=1500, completion_tokens=50
        ),
        reply(tool_call("search", {"query": "teams"}, "c2"), prompt_tokens=2000),  # never sent
    )
    state = run(model)
    assert state["stop_reason"] == "limit_tokens"
    assert len(model.requests) == 1  # it stopped BEFORE the second call
    assert state["agent_tokens"] == 1550


def test_the_time_budget_stops_the_loop_and_shrinks_each_call_timeout(monkeypatch):
    monkeypatch.setattr(settings, "agent_max_seconds", 12.0)
    clock = Clock(step=5.0)  # every clock reading is 5 s later
    model = ScriptedModel(
        reply(tool_call("search", {"query": "incidents"})),
        reply(tool_call("search", {"query": "teams"}, "c2")),
    )
    state = run(model, clock=clock)
    assert state["stop_reason"] == "limit_time"
    assert model.requests[0]["timeout"] == 7.0  # 12 s budget, 5 s gone: 7 s left, not 10


# --- failures: never a crash, never a guess -----------------------------------------


@pytest.mark.parametrize("kind", ["RateLimitError", "APITimeoutError", "InternalServerError"])
def test_an_unreachable_model_stops_the_loop_as_unavailable(kind):
    state = run(ScriptedModel(stub_error(getattr(openai, kind))))
    assert state["stop_reason"] == "model_unavailable"


def test_groq_rejecting_a_tool_call_on_the_final_call_refuses_as_a_tool_limit():
    """What Groq really does: with tool_choice="none" it returns 400 tool_use_failed
    instead of the tool call (21 Dec 2026). That must refuse, never crash."""
    turns = [reply(tool_call("search", {"query": f"incidents {i}"}, f"c{i}")) for i in range(6)]
    model = ScriptedModel(*turns, stub_error(openai.BadRequestError, code="tool_use_failed"))
    state = run(model)
    assert model.requests[6]["tool_choice"] == "none"
    assert state["stop_reason"] == "limit_tool_calls"
    assert state["refused"] is True and state["answer"] == settings.agent_limit_message


def test_a_malformed_tool_call_before_the_budget_is_spent_is_an_agent_error():
    model = ScriptedModel(
        reply(tool_call("search", {"query": "incidents"})),
        stub_error(openai.BadRequestError, code="tool_use_failed"),
    )
    state = run(model)
    assert state["stop_reason"] == "agent_error" and state["refused"] is True


def test_output_the_provider_cannot_parse_stops_the_loop_as_an_agent_error():
    model = ScriptedModel(
        reply(tool_call("search", {"query": "incidents"})),
        stub_error(openai.BadRequestError, code="output_parse_failed"),
    )
    state = run(model)
    assert state["stop_reason"] == "agent_error"
    assert len(state["pool"]) == 2  # what was found before the failure is kept


@pytest.mark.parametrize("kind", ["AuthenticationError", "NotFoundError", "BadRequestError"])
def test_configuration_errors_fail_loudly(kind):
    with pytest.raises(getattr(openai, kind)):
        run(ScriptedModel(stub_error(getattr(openai, kind))))


# --- the DONE line ----------------------------------------------------------------------


POOL = {c.metadata["chunk_id"]: c for c in CHUNKS}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "DONE corpus.pdf:p38:c111 corpus.pdf:p28:c81",
            ["corpus.pdf:p38:c111", "corpus.pdf:p28:c81"],
        ),
        ("DONE: chunk_ids=[corpus.pdf:p28:c81]", ["corpus.pdf:p28:c81"]),
        ("DONE:corpus.pdf:p28:c81, corpus.pdf:p28:c81", ["corpus.pdf:p28:c81"]),  # once
        ("DONE corpus.pdf:p5:c1", []),  # never returned by a tool
        ("DONE", []),
        ("I could not find anything relevant.", []),
        (None, []),
    ],
)
def test_parse_selection(text, expected):
    assert parse_selection(text, POOL) == expected


def test_a_selection_of_more_than_20_ids_is_ignored_entirely():
    many = " ".join(f"corpus.pdf:p{i}:c{i}" for i in range(21))
    assert parse_selection(f"DONE {many} corpus.pdf:p28:c81", POOL) == []
    with pytest.raises(ValidationError):
        AgentSelection(chunk_ids=["x"] * 21)


# --- small pieces ---------------------------------------------------------------------


def test_projection_assumes_3_chars_per_token_until_it_has_measured():
    assert projected_tokens({}, next_chars=3001) == 1001  # 3,001 / 3, rounded up


def test_projection_then_uses_the_measured_ratio_plus_a_margin():
    state = {"agent_tokens": 1000, "tokens_per_char": 0.25}
    assert projected_tokens(state, next_chars=4000) == 1000 + 1100  # 4,000 x 0.25 x 1.1


# --- keeping each call small: older tool results are re-sent shortened ----------------


def tool_msg(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(content)}


def assistant(call_id):
    call = {"id": call_id, "type": "function", "function": {"name": "search", "arguments": "{}"}}
    return {"role": "assistant", "content": "", "tool_calls": [call]}


SEARCH_RESULT = {
    "results": [
        {
            "chunk_id": "corpus.pdf:p38:c111",
            "source": "corpus.pdf",
            "page": 38,
            "score": 3.31,
            "text": "MANAGE 4.1: " + "x" * 190,
        },
    ]
}
PAGE_RESULT = {
    "source": "corpus.pdf",
    "page": 28,
    "chunk_ids": ["corpus.pdf:p28:c81"],
    "text": "GOVERN 3.1: " + "y" * 2000,
    "truncated": False,
}


def test_only_the_newest_tool_results_go_in_full(monkeypatch):
    monkeypatch.setattr(settings, "agent_history_excerpt_chars", 20)
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": QUESTION},
        assistant("a"),
        tool_msg("a", SEARCH_RESULT),
        assistant("b"),
        tool_msg("b", PAGE_RESULT),
        assistant("c"),
        tool_msg("c", SEARCH_RESULT),  # the newest round
    ]
    sent = compact_history(messages)

    old_search = json.loads(sent[3]["content"])
    assert old_search == {
        "results": [
            {"chunk_id": "corpus.pdf:p38:c111", "page": 38, "text": "MANAGE 4.1: xxxxxxxx"}
        ],
        "shortened": True,
    }
    old_page = json.loads(sent[5]["content"])
    assert old_page["chunk_ids"] == ["corpus.pdf:p28:c81"] and len(old_page["text"]) == 40
    assert sent[7] == messages[7]  # the newest result is untouched
    assert sent[:3] == messages[:3] and sent[4] == messages[4]  # only tool results change
    assert len(json.dumps(sent)) < len(json.dumps(messages)) / 2


def test_errors_are_re_sent_as_they_were():
    error = tool_msg("a", {"error": "You already ran this search."})
    messages = [assistant("a"), error, assistant("b"), tool_msg("b", SEARCH_RESULT)]
    assert compact_history(messages)[1] == error


def test_the_model_gets_the_shortened_history_but_the_state_keeps_everything():
    model = ScriptedModel(
        reply(tool_call("search", {"query": "incidents"}, "a")),
        reply(tool_call("read_page", {"source": "corpus.pdf", "page": 28}, "b")),
        done("DONE"),
    )
    state = run(model)
    first_result_in_state = json.loads(state["messages"][3]["content"])
    first_result_as_sent_last = json.loads(model.requests[2]["messages"][3]["content"])
    assert "shortened" not in first_result_in_state  # traces and the gate see it whole
    assert first_result_as_sent_last["shortened"] is True


def test_routes():
    # every way out of the loop goes through the gate, which decides what happens next
    assert route_after_agent({}) == "tools"
    assert route_after_agent({"stop_reason": "done"}) == "gate"
    assert route_after_tools({}) == "agent"
    assert route_after_tools({"stop_reason": "limit_tool_calls"}) == "gate"


def test_the_default_tool_budget_leaves_room_for_the_final_call():
    defaults = {name: field.default for name, field in Settings.model_fields.items()}
    assert defaults["agent_max_tool_calls"] == 5  # below the spec's 6, on purpose
    # each reply can go over the projection by at most agent_call_max_tokens:
    # together they must stay under Groq's free-tier 8,000 tokens per minute
    assert defaults["agent_max_tokens"] + defaults["agent_call_max_tokens"] < 8000


@pytest.mark.parametrize(
    "override",
    [
        {"agent_max_tool_calls": 7},  # the spec's hard ceiling
        {"agent_max_tool_calls": 0},
        {"agent_max_tokens": 500},
        {"agent_max_seconds": 0},
        {"agent_call_max_tokens": 64},
    ],
)
def test_out_of_range_loop_settings_fail_at_startup(override):
    with pytest.raises(ValidationError):
        Settings(**override)
