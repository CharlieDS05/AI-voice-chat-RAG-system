"""Does the configured hosted provider support everything the app needs?

    python -m scripts.check_provider

Run it before switching provider, and after changing HOSTED_* settings. It makes about
20 tiny calls (less than one cent) through the app's own functions, so it tests exactly
what production sends. It never prints the key. Exit code 1 if a required check fails.
"""

import json
import sys
import time
import urllib.request

from app.agent.tools import tool_specs
from app.config import settings
from app.generation.llm import create_chat, get_client, hosted_body, rejected_output
from app.generation.rewrite import request_rephrasings

BURST = 12  # more than the 10 requests per minute of Groq's free tier

failures: list[str] = []


def report(name: str, ok: bool, detail: str, required: bool = True) -> None:
    mark = "PASS" if ok else ("FAIL" if required else "WARN")
    print(f"  {mark}  {name:<34} {detail}")
    if not ok and required:
        failures.append(name)


def attempt(name: str, check) -> None:
    """Run one check; an exception is a failed check, not a crash."""
    try:
        check()
    except Exception as exc:  # noqa: BLE001 - every problem should be listed
        report(name, False, f"{type(exc).__name__}: {str(exc)[:300]}")


def main() -> None:
    if not settings.hosted_api_key:
        sys.exit("HOSTED_API_KEY is not set")
    client, answer_model = get_client("hosted", max_retries=0)
    small = settings.agent_model
    print(f"Route: {settings.hosted_route}\nModels: {answer_model} (answers), {small} (agent)\n")

    def ask(model, text, **options):
        started = time.monotonic()
        response = create_chat(
            client,
            model=model,
            messages=options.pop("messages", [{"role": "user", "content": text}]),
            temperature=0,
            max_tokens=options.pop("max_tokens", 600),
            timeout=30,
            extra_body=hosted_body(**options.pop("extra", {})),
            **options,
        )
        return response, time.monotonic() - started

    def key_limit():
        url = f"{settings.hosted_base_url}/key"
        request = urllib.request.Request(
            url, headers={"Authorization": f"Bearer {settings.hosted_api_key}"}
        )
        with urllib.request.urlopen(request, timeout=15) as reply:  # noqa: S310 - our own URL
            data = json.load(reply)["data"]
        limit, left = data.get("limit"), data.get("limit_remaining")
        report(
            "key has a spending limit",
            limit is not None,
            f"limit ${limit}, ${left} left, resets: {data.get('limit_reset') or 'never'}"
            if limit is not None
            else "no limit set: add one on the OpenRouter keys page",
            required=False,
        )

    def answers(model):
        def check():
            response, seconds = ask(model, "Reply with the single word: ready")
            text = (response.choices[0].message.content or "").strip()
            report(f"{model} answers", bool(text), f"{text[:20]!r} in {seconds:.1f} s")
            usage = response.usage
            report(
                "  reports token usage",
                bool(usage and usage.prompt_tokens and usage.completion_tokens),
                f"{usage.prompt_tokens} in, {usage.completion_tokens} out" if usage else "none",
            )
            if settings.provider_order:
                served = str(getattr(response, "provider", None))
                allowed = served.lower().replace(" ", "-") in settings.provider_order
                report("  served by the pinned host", allowed, served)

        return check

    def effort():
        puzzle = "A bat and a ball cost 1.10. The bat costs 1 more than the ball. Ball price?"
        used = {}
        for level in ("low", "high"):
            response, _ = ask(small, puzzle, extra={"reasoning_effort": level}, max_tokens=3000)
            used[level] = response.usage.completion_tokens
        # A small puzzle can take similar effort at both levels, hence a warning only
        report(
            "reasoning_effort has an effect",
            used["low"] < used["high"],
            f"{used['low']} tokens at low, {used['high']} at high",
            required=False,
        )

    def rewrite():
        result = request_rephrasings("Who decides how much danger from AI is OK?", "hosted")
        found = result.rephrasings or []
        report("JSON mode (the rewrite step)", bool(found), f"{len(found)} valid rephrasings")

    tools = [t for t in tool_specs() if t["function"]["name"] != "list_documents"]
    question = [{"role": "user", "content": "Use the search tool to find: AI risk tolerance"}]

    def tool_calls():
        response, _ = ask(small, "", messages=question, tools=tools, tool_choice="auto")
        calls = response.choices[0].message.tool_calls or []
        valid = bool(calls) and "query" in json.loads(calls[0].function.arguments)
        detail = f"{calls[0].function.name}({calls[0].function.arguments})" if calls else "none"
        report("tool calling (the agent)", valid, detail[:80])

    def no_tools_allowed():
        # The agent's final call: tools are listed but may not be used. Either a text
        # reply or a rejection the code recognizes is fine; anything else is not.
        name = 'tool_choice="none" (final call)'
        try:
            response, _ = ask(small, "", messages=question, tools=tools, tool_choice="none")
        except Exception as exc:  # noqa: BLE001
            code = rejected_output(exc)
            status = getattr(exc, "status_code", None)
            detail = f"rejected with status {status}, code {code}: handled as a refusal"
            if code is None and status != 400:
                detail = f"unexpected: {type(exc).__name__}: {str(exc)[:300]}"
            report(name, code is not None or status == 400, detail)
            return
        called = bool(response.choices[0].message.tool_calls)
        report(name, not called, "called a tool anyway" if called else "replied without tools")

    def burst():
        started = time.monotonic()
        for _ in range(BURST):
            ask(small, "Reply with the single word: ok", max_tokens=200)
        report(
            "no per-minute cap in the way",
            True,
            f"{BURST} calls in a row, {time.monotonic() - started:.0f} s",
        )

    if settings.uses_openrouter:
        attempt("key has a spending limit", key_limit)
    attempt(f"{answer_model} answers", answers(answer_model))
    attempt(f"{small} answers", answers(small))
    attempt("reasoning_effort has an effect", effort)
    attempt("JSON mode (the rewrite step)", rewrite)
    attempt("tool calling (the agent)", tool_calls)
    attempt('tool_choice="none" (final call)', no_tools_allowed)
    attempt("no per-minute cap in the way", burst)

    if failures:
        sys.exit(f"\n{len(failures)} required check(s) failed. Don't switch yet.")
    print("\nAll required checks passed: this provider can run the app.")


if __name__ == "__main__":
    main()
