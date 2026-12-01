"""Labels for traced requests.

Tracing itself is switched on in app/config.py (off unless configured).
Each question becomes one trace; these labels say where it came from
(API, web chat, or voice), whether it was synthetic traffic the operator
sent on purpose (smoke test or benchmark), and which build served it, so
live metrics can keep real visitors and synthetic runs apart.
"""

from app.config import settings

# Synthetic traffic the operator sends on purpose, named by the X-Client header.
# Only these exact names become tags, so a caller can't add arbitrary tags.
SYNTHETIC_CLIENTS = frozenset({"smoke-test", "benchmark"})


def run_config(channel: str, client: str | None = None) -> dict:
    """Config for one graph run: its trace name, tags, and metadata."""
    tags = [channel]
    if client in SYNTHETIC_CLIENTS:
        tags.append(client)
    return {
        "run_name": "rag-question",
        "tags": tags,
        "metadata": {"channel": channel, "app_version": settings.app_version},
    }
