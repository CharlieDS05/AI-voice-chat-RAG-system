"""The self-check: code decides from validated findings, and records unverified quotes."""

import json
from types import SimpleNamespace

import openai
import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from app.agent import self_check
from app.agent.self_check import CheckReply, check_answer, judge, quote_exists
from app.config import settings
from evaluation.self_check_eval import load_cases, rescore, score
from tests.unit.test_agent_loop import stub_error

# As in the index: a word broken across lines, curly quotes, a printed page number
PASSAGE = (
    "Incidents and errors are communicated to relevant AI actors, includ-\ning affected "
    "communities. It is an “open, transparent” process.\nPage 33"
)
DOCS = [Document(page_content=PASSAGE, metadata={"source": "corpus.pdf", "page": 38})]
QUOTE = "communicated to relevant AI actors, including affected communities"


def found(quote=QUOTE, supported=True, claim="Errors are communicated to those affected."):
    return {"claim": claim, "quote": quote, "about": "incidents", "supported": supported}


def reply(*claims, answers=True, problem=""):
    return {"claims": list(claims), "answers_question": answers, "problem": problem}


class FakeClient:
    """Returns one fixed reply and keeps the request."""

    def __init__(self, content=None, error=None):
        self.content, self.error, self.request = content, error, None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.request = request
        if self.error:
            raise self.error
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(total_tokens=1500),
        )


def check(content=None, error=None):
    content = json.dumps(content) if isinstance(content, dict) else content
    return check_answer("q?", "An answer.", DOCS, client=FakeClient(content, error))


# --- quotes are checked by code ---------------------------------------------------------


@pytest.mark.parametrize(
    "quote",
    [
        QUOTE,  # the line-break hyphen in the PDF text doesn't matter
        "communicated to relevant AI actors, includ- ing affected",  # copied as it was cut
        'an "open, transparent" process',  # nor do straight quotes for curly ones
        "Incidents and errors … including affected communities",
        "INCIDENTS and errors [...] relevant AI actors",
    ],
)
def test_a_real_quote_is_found_despite_pdf_and_typing_differences(quote):
    assert quote_exists(quote, DOCS)


@pytest.mark.parametrize(
    "quote",
    [
        "communicated to the relevant regulator within 72 hours",
        "Incidents and errors … within 72 hours",  # one invented part is enough
        "errors",  # too short to prove anything
        "",
        "...",
    ],
)
def test_an_invented_or_empty_quote_is_not_found(quote):
    assert not quote_exists(quote, DOCS)


def page(*texts, number=1):
    return [Document(page_content=t, metadata={"source": "a.pdf", "page": number}) for t in texts]


# The index cuts pages into overlapping passages; the second one was found first
CUT = page(
    "for test, evaluation, verification, and validation processes are in place, followed, "
    "and documented.",
    "After completing the MEASURE function, objective methods for test, evaluation, "
    "verification, and valida-",
)


def test_a_sentence_cut_between_two_passages_is_found():
    quote = "After completing the MEASURE function, objective methods for test, evaluation, "
    assert quote_exists(quote + "verification, and validation processes are in place", CUT)


def test_passages_that_start_in_the_middle_of_a_word_are_joined():
    docs = page(
        "tion of the context or intended use of the AI system, and the truth may not exist.",
        "The data may not be a true or appropriate representa-\ntion of the context or intended",
    )
    assert quote_exists(
        "The data may not be a true or appropriate representation of the context or intended "
        "use of the AI system, and the truth may not exist.",
        docs,
    )


def test_a_quote_may_leave_out_a_whole_sentence():
    text = "Tasks are done by actors with skills. This is not always so. They work in every phase."
    both = "Tasks are done by actors with skills. They work in every phase."
    assert quote_exists(both, page(text))
    assert not quote_exists("Tasks are done by actors with skills. They work 24 hours.", page(text))


def test_a_quote_may_not_be_stitched_from_two_places():
    parts = ("the system is open and transparent", "the process is closed to visitors")
    stitched = "the system is open and transparent the process is closed to visitors"
    assert not quote_exists(stitched, page(*parts))  # same page, but they don't connect
    pages = page(parts[0]) + page(parts[1], number=2)
    assert not quote_exists(stitched, pages)
    assert not quote_exists(parts[0] + " … " + parts[1], pages)


SENTENCE = page("MEASURE 2.8: The organisation does not have to report minor errors in 30 days.")


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        ("The organization does not have to report minor errors in 30 days", True),  # spelling
        ("The organisation does not have to report small errors in 30 days", True),  # one word
        ("The organisation does have to report minor errors in 30 days", False),  # "not" dropped
        ("The organisation does not have to report minor errors in 60 days", False),  # a number
        ("MEASURE 2.9: The organisation does not have to report minor errors", False),
        ("The organisation must never hide small or large mistakes", False),
    ],
)
def test_small_copying_slips_are_fine_but_not_ones_that_change_the_meaning(quote, found):
    assert quote_exists(quote, SENTENCE) is found


# --- the verdict ------------------------------------------------------------------------


def test_supported_claims_with_real_quotes_pass():
    result = check(reply(found(), found()))
    assert (result.status, result.claims, result.tokens) == ("passed", 2, 1500)


def test_an_unsupported_claim_fails():
    result = check(reply(found(), found("", supported=False, claim="Within 72 hours.")))
    assert result.status == "failed" and result.unsupported == ["Within 72 hours."]


def test_a_quote_that_is_not_there_is_recorded_but_does_not_fail_the_answer():
    result = check(reply(found("must be reported to the regulator within 72 hours")))
    assert result.status == "passed" and len(result.unquoted) == 1


def test_a_true_statement_that_answers_another_question_fails():
    result = check(reply(found(), answers=False, problem="Asked about deadlines."))
    assert result.status == "failed" and result.problem == "Asked about deadlines."
    assert result.unsupported == [] and result.unquoted == []


def test_an_objection_fails_even_when_every_claim_is_marked_supported():
    result = check(reply(found(), problem="The Playbook is voluntary, not mandatory."))
    assert result.status == "failed" and "voluntary" in result.objection
    assert check(reply(found(), problem="None.")).status == "passed"


# --- a check that can't be done is skipped, never a crash or a verdict --------------------


@pytest.mark.parametrize(
    "content",
    [
        "",
        "not json",
        '{"claims": [{"claim": "cut off at the tok',
        json.dumps(reply()),  # no claims at all
        json.dumps({**reply(found()), "verdict": "fine"}),  # an unknown field
        json.dumps({"claims": [found()], "problem": ""}),  # the question wasn't judged
    ],
)
def test_a_reply_off_contract_is_skipped(content):
    assert check(content).status == "skipped"


@pytest.mark.parametrize("kind", ["APITimeoutError", "RateLimitError", "AuthenticationError"])
def test_a_provider_problem_is_skipped(kind):
    assert check(error=stub_error(getattr(openai, kind))).status == "skipped"


def test_a_skip_never_logs_the_reply(caplog):
    check('{"claims": "SECRET TEXT FROM THE ANSWER"}')
    assert "self-check skipped" in caplog.text and "SECRET TEXT" not in caplog.text


# --- what the checker is shown ------------------------------------------------------------


def test_the_request_has_the_passages_the_question_and_the_answer():
    client = FakeClient(json.dumps(reply(found())))
    check_answer("How are errors reported?", "To those affected.", DOCS, client=client)
    prompt = client.request["messages"][0]["content"]
    assert "[source: corpus.pdf, p.38]" in prompt and "Page 33" not in prompt
    assert "How are errors reported?" in prompt and "To those affected." in prompt
    assert '{"claims": [{"claim"' in prompt  # the JSON braces survived rendering
    assert client.request["model"] == settings.self_check_model


def test_the_provider_is_given_the_schema_in_strict_mode():
    spec = self_check.RESPONSE_FORMAT["json_schema"]
    assert spec["strict"] is True
    root = spec["schema"]
    claim = root["$defs"]["Claim"]
    for part in (root, claim):  # what strict mode demands of every object
        assert part["additionalProperties"] is False
        assert set(part["required"]) == set(part["properties"])
    # The order the model writes in: it names what the quote is about, then decides
    assert list(claim["properties"]) == ["claim", "quote", "about", "supported"]
    assert "maxLength" not in json.dumps(root)


def test_the_schema_is_strict():
    with pytest.raises(ValidationError):
        CheckReply.model_validate(reply({**found(), "note": "x"}))


# --- the saved cases ------------------------------------------------------------------------


def test_the_cases_load_and_are_labelled():
    cases = load_cases()
    assert len({c["id"] for c in cases}) == len(cases)
    assert {c["label"] for c in cases} == {"good", "bad", "debatable"}
    assert {c["kind"] for c in cases} == {"real", "tampered", "swapped", "off-question"}
    assert all(c["docs"] and c["answer"] and c["question"] for c in cases)
    assert all(c.get("note") for c in cases if c["label"] != "good")  # every verdict explained


def test_scoring_counts_each_rule_and_leaves_skips_out():
    good = {"label": "good", "kind": "real"}
    bad = {"label": "bad", "kind": "tampered"}
    ok = judge(CheckReply.model_validate(reply(found())), DOCS)
    invented = judge(CheckReply.model_validate(reply(found("this text is not in there"))), DOCS)
    unsupported = judge(CheckReply.model_validate(reply(found("", supported=False))), DOCS)
    skipped = self_check.SelfCheck("skipped")
    table = score([(good, ok), (good, invented), (bad, unsupported), (bad, skipped)])
    assert table["the verdict"] == {"good": (0, 2), "bad, tampered": (1, 1)}
    assert table["+ quotes"] == {"good": (1, 2), "bad, tampered": (1, 1)}
    assert table["question only"] == {"good": (0, 2), "bad, tampered": (0, 1)}


def test_a_saved_report_can_be_judged_again_for_free(tmp_path):
    cases = [{"id": "a", "docs": DOCS}, {"id": "b", "docs": DOCS}, {"id": "new", "docs": DOCS}]
    rows = [
        {"id": "a", "reply": reply(found()), "tokens": 9, "seconds": 1.0, "problem": ""},
        {"id": "b", "reply": None, "tokens": 0, "seconds": 15.0, "problem": "APITimeoutError"},
    ]
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"results": rows}), encoding="utf-8")
    _, done = rescore(path, cases)
    assert [(c["id"], k.status) for c, k, _ in done] == [("a", "passed"), ("b", "skipped")]
