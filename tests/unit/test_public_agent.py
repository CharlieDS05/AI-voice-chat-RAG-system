"""The public demo runs the search agent: the deploy switch, and a page and API that
describe what really runs."""

import os
import re
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.main import api
from app.config import settings
from app.ui.theme_vercel import flow_html, monitoring_html

SCRIPT = Path("deploy/deploy.sh").read_text(encoding="utf-8")


@pytest.mark.parametrize(("env", "expected"), [({}, "true"), ({"AGENT_ENABLED": "false"}, "false")])
def test_deploy_turns_the_agent_on_unless_told_otherwise(tmp_path, env, expected):
    # Run only the part of the script that writes the Compose settings
    block = re.search(r"cat > \.env <<EOF\n.*?\nEOF\n", SCRIPT, re.DOTALL).group(0)
    clean = {"PATH": os.environ["PATH"], "REGISTRY": "r", "TAG": "t", "IP": "1.2.3.4", **env}
    subprocess.run(["bash", "-euc", block], cwd=tmp_path, env=clean, check=True)
    assert f"AGENT_ENABLED={expected}" in (tmp_path / ".env").read_text().splitlines()


def test_the_container_receives_the_switch():
    assert "AGENT_ENABLED: ${AGENT_ENABLED}" in SCRIPT


@pytest.mark.parametrize(("on", "mode"), [(True, "agent"), (False, "pipeline")])
def test_health_says_which_one_is_running(monkeypatch, on, mode):
    monkeypatch.setattr(settings, "agent_enabled", on)
    assert TestClient(api).get("/health").json()["mode"] == mode


def test_the_page_describes_the_agent_when_it_is_on():
    flow = flow_html("Groq", -5.0, agent="openai/gpt-oss-20b")
    assert "openai/gpt-oss-20b" in flow and "the gate decides" in flow
    trace = monitoring_html(True, 14, 4, -5.0, agent=True)
    assert "read_page" in trace and "keeps top" not in trace


def test_the_page_describes_the_pipeline_when_it_is_off():
    assert "Agentic search" not in flow_html("Groq", -5.0)
    assert "keeps top 4" in monitoring_html(True, 14, 4, -5.0)


@pytest.mark.parametrize("agent", [True, False])
def test_the_page_never_claims_that_no_model_ran_on_a_refusal(agent):
    # false with the agent (it searches first) and with the rewrite route
    page = flow_html("Groq", -5.0, agent="m" if agent else "")
    page += monitoring_html(True, 14, 4, -5.0, agent=agent)
    assert "LLM never called" not in page and "zero tokens" not in page
