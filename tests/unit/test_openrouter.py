"""OpenRouter as the hosted provider: pinned hosts, and errors in its own format.

The error tests use the real OpenAI SDK against a small local server, because the
question is what the SDK makes of OpenRouter's replies. The reply shapes follow
OpenRouter's documentation (errors and debugging, December 2026).
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import openai
import pytest
from pydantic import ValidationError

import app.agent.loop as loop
import app.graph as graph
from app.config import Settings, settings
from app.generation import llm
from app.ui.gradio_app import _privacy_text
from tests.unit.test_agent_loop import ScriptedModel, reply, run, tool_call

OPENROUTER = "https://openrouter.ai/api/v1"
PINNED = {"provider": {"order": ["groq"], "allow_fallbacks": False}}


@pytest.fixture
def pinned(monkeypatch):
    monkeypatch.setattr(settings, "hosted_base_url", OPENROUTER)
    monkeypatch.setattr(settings, "hosted_providers", "groq")


# --- settings -------------------------------------------------------------------------


def make(**values):
    return Settings(_env_file=None, **values)


def test_openrouter_without_a_host_list_fails_at_startup():
    with pytest.raises(ValidationError, match="set HOSTED_PROVIDERS"):
        make(hosted_base_url=OPENROUTER, hosted_providers="")


def test_a_host_list_without_openrouter_fails_at_startup():
    with pytest.raises(ValidationError, match="only works when"):
        make(hosted_base_url="https://api.groq.com/openai/v1", hosted_providers="groq")


def test_a_settings_error_never_prints_a_key():
    with pytest.raises(ValidationError) as error:
        make(hosted_base_url=OPENROUTER, hosted_providers="", hosted_api_key="TOP-SECRET")
    assert "TOP-SECRET" not in str(error.value)


def test_the_route_names_the_host_that_serves_the_model():
    both = make(hosted_base_url=OPENROUTER, hosted_providers=" Groq, nebius ,")
    assert both.provider_order == ["groq", "nebius"]
    assert both.hosted_route == "openrouter.ai/groq,nebius"
    direct = make(hosted_base_url="https://api.groq.com/openai/v1", hosted_providers="")
    assert direct.hosted_route == "api.groq.com"


# --- requests -------------------------------------------------------------------------


def test_every_hosted_call_is_pinned_and_keeps_its_own_fields(pinned):
    assert llm.hosted_body(reasoning_effort="low") == {"reasoning_effort": "low", **PINNED}


def test_a_direct_provider_gets_no_routing_field():
    assert llm.hosted_body(reasoning_effort="low") == {"reasoning_effort": "low"}
    assert llm.hosted_body() == {}


def test_the_agent_sends_the_pin(pinned):
    model = ScriptedModel(reply(content="DONE"))
    run(model)
    assert model.requests[0]["extra_body"] == {"reasoning_effort": "low", **PINNED}


def test_visitors_are_told_who_receives_their_question(pinned):
    assert "sent to Groq via OpenRouter" in _privacy_text("hosted")


# --- replies: the real SDK against a server that answers like OpenRouter ----------------


@pytest.fixture
def server():
    """Set server.reply = (status, body); requests are kept in server.requests."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            size = int(self.headers["Content-Length"])
            httpd.requests.append(json.loads(self.rfile.read(size)))
            status, body = httpd.reply
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.requests = []
    httpd.client = openai.OpenAI(
        base_url=f"http://127.0.0.1:{httpd.server_port}", api_key="test", max_retries=0
    )
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def error(code, message="Provider returned error", **metadata):
    return {"error": {"code": code, "message": message, "metadata": metadata}}


def groq_error(code):
    raw = json.dumps({"error": {"message": "Tool choice is none", "code": code}})
    return error(400, provider_name="Groq", raw=raw)


def seen(message):
    """The shape OpenRouter really sends (23 Dec 2026): Groq's words, without its code."""
    return error(400, f"Upstream error from Groq: {message}", provider_name="Groq")


def completion(finish_reason="stop", **choice):
    message = {"role": "assistant", "content": "ready"}
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 1,
        "model": "openai/gpt-oss-20b",
        "provider": "Groq",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason, **choice}],
    }


def call(server):
    return llm.create_chat(
        server.client,
        model="m",
        messages=[{"role": "user", "content": "q"}],
        extra_body=llm.hosted_body(),
    )


def test_a_good_reply_passes_and_the_pin_is_in_the_request_body(server, pinned):
    server.reply = (200, completion())
    response = call(server)
    assert response.choices[0].message.content == "ready"
    assert response.provider == "Groq"  # what scripts.check_provider reads
    assert server.requests[0]["provider"] == PINNED["provider"]


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (402, error(402, "Insufficient credits")),
        (403, error(403, "Key limit exceeded (monthly limit)")),
        (408, error(408, "Request timed out")),
        (429, error(429, "Rate limited")),
        (502, error(502)),
        (503, error(503, "No available provider")),
        (200, error(502)),  # failed after the 200 was sent: no choices at all
        (200, completion(finish_reason="error", error={"code": 502, "message": "x"})),
    ],
)
def test_no_reply_for_a_reason_outside_the_app_counts_as_unavailable(server, status, body):
    server.reply = (status, body)
    with pytest.raises(llm.UNAVAILABLE):
        call(server)


@pytest.mark.parametrize(
    ("status", "message"),
    [(400, "bad"), (401, "bad key"), (403, "flagged by moderation"), (404, "no such model")],
)
def test_configuration_errors_still_fail_loudly(server, status, message):
    server.reply = (status, error(status, message))
    with pytest.raises(openai.APIStatusError):
        call(server)


@pytest.mark.parametrize("status", [400, 502])
@pytest.mark.parametrize("code", ["tool_use_failed", "output_parse_failed"])
def test_groqs_error_code_is_found_inside_openrouters_error(server, status, code):
    server.reply = (status, groq_error(code))
    with pytest.raises(openai.APIStatusError) as caught:
        call(server)
    assert caught.value.code != code  # why looking at error.code alone isn't enough
    assert llm.rejected_output(caught.value) == code


@pytest.mark.parametrize(
    ("message", "code"),
    [
        ("Tool choice is none, but model called a tool", "tool_use_failed"),
        ("Failed to call a function. Please adjust your prompt.", "tool_use_failed"),
        ("Parsing failed. The output could not be parsed.", "output_parse_failed"),
        ("unknown parameter", None),
    ],
)
def test_groqs_words_are_recognized_when_openrouter_drops_the_code(server, message, code):
    server.reply = (400, seen(message))
    with pytest.raises(openai.BadRequestError) as caught:
        call(server)
    assert llm.rejected_output(caught.value) == code


# --- what the graphs do with them -------------------------------------------------------


def caught_from(server, status, body):
    server.reply = (status, body)
    try:
        call(server)
    except Exception as exc:  # noqa: BLE001
        return exc
    raise AssertionError("the call should have failed")


def searches(n):
    return [reply(tool_call("search", {"query": f"incidents {i}"}, f"c{i}")) for i in range(n)]


@pytest.mark.parametrize(
    "body",
    [
        groq_error("tool_use_failed"),
        error(400, "Another host's own words for the same refusal"),
    ],
)
def test_a_rejected_final_call_refuses_as_a_tool_limit(server, body):
    spent = settings.agent_max_tool_calls
    state = run(ScriptedModel(*searches(spent), caught_from(server, 400, body)))
    assert state["stop_reason"] == "limit_tool_calls" and state["refused"] is True


def test_a_malformed_tool_call_through_openrouter_is_an_agent_error(server):
    exc = caught_from(server, 400, groq_error("tool_use_failed"))
    assert run(ScriptedModel(*searches(1), exc))["stop_reason"] == "agent_error"


def test_a_bad_request_before_the_final_call_still_fails_loudly(server):
    with pytest.raises(openai.BadRequestError):
        run(ScriptedModel(caught_from(server, 400, error(400, "unknown parameter"))))


def test_an_unnamed_400_after_a_good_call_refuses_instead_of_crashing(server):
    exc = caught_from(server, 400, seen("something Groq never said before"))
    state = run(ScriptedModel(*searches(1), exc))
    assert state["stop_reason"] == "agent_error" and state["refused"] is True


def test_running_out_of_credit_stops_the_agent_as_unavailable(server):
    exc = caught_from(server, 402, error(402, "Insufficient credits"))
    state = run(ScriptedModel(exc))
    assert state["stop_reason"] == "model_unavailable"
    assert state["answer"] == settings.unavailable_message


def test_running_out_of_credit_makes_the_pipeline_refuse_as_busy(monkeypatch, server):
    exc = caught_from(server, 402, error(402, "Insufficient credits"))

    def no_credit(*args, **kwargs):
        raise exc

    monkeypatch.setattr(graph, "retrieve", lambda q, index: [("doc", 3.0)])
    monkeypatch.setattr(graph, "generate_answer", no_credit)
    state = graph.make_graph(None).invoke({"question": "q"})
    assert state["refusal_reason"] == "model_unavailable"
    assert state["answer"] == settings.unavailable_message


def test_both_graphs_catch_the_same_failures():
    assert loop.UNAVAILABLE is graph.UNAVAILABLE is llm.UNAVAILABLE
