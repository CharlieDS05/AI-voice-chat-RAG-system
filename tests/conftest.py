"""Pytest configuration, applied before any test module is imported.

sentence-transformers contacts the Hugging Face Hub at import time.
On a throttled connection this measured 346s vs 5.7s offline, and it
made the unit tier unusable. Tests must never depend on the network:
model files are already cached locally, and importing the library
needs no downloads at all.
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest  # noqa: E402 - after the environment is set


@pytest.fixture(autouse=True)
def default_settings(monkeypatch):
    """Tests start from the defaults for the provider route and the limit rule, whatever
    the developer's .env says.
    Tests about OpenRouter set their own route."""
    from app.config import settings

    monkeypatch.setattr(settings, "hosted_base_url", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(settings, "hosted_providers", "")
    monkeypatch.setattr(settings, "agent_on_limit", "refuse")
