# rag-voice-chat

Local-first RAG chatbot with voice: ask questions of your own PDFs by text or
speech, and get grounded answers that cite the exact page they came from.
Private by default in local mode, nothing leaves your machine.

The system is built to refuse rather than guess: if the retrieved evidence
doesn't support an answer, it says so instead of inventing one.

**Live demo: <https://52-44-32-240.sslip.io>** answers questions about the
NIST AI Risk Management Framework, cites the page behind every claim, and
declines what the document doesn't cover. Ask *"What does the framework say
about training a transformer model?"* to watch it refuse.

## Results at a glance

| | |
|---|---|
| Demo golden set (7 cases, hosted `gpt-oss-120b`) | retrieval hit rate 1.0 · refusal accuracy 1.0 · citation presence 1.0 · 0 false refusals |
| Live smoke test against the deployed URL | 7/7 |
| Live benchmark, 40 questions against the deployed URL (3 Dec 2026) | answered 30/30 · all 30 cite an expected page · declined 10/10 unanswerable · 0 cut off |
| Production latency, measured on the server from traces | answers p50 2.07 s / p95 3.02 s · refusals p50 1.04 s |
| Faithfulness (Ragas, 12-case real-document set) | 0.92 at full judge coverage |
| Search agent, 47-question robustness set (23 Dec 2026) | answered 25–27/39 (two runs) vs 22/39 for the pipeline · both declined 8/8 unanswerable · 4.6 s vs 2.6 s per question |
| Search agent, demo golden set (7 cases) | 7/7 |
| Refusal margin on the demo corpus | hardest answerable question scores −1.20, closest unanswerable −10.25 for the pipeline and −5.34 for the agent (30 Dec 2026), threshold −5.0 |
| Container | ≈500 MB compressed (arm64) · 525 MiB peak memory under a 1 GB limit · ~5 s to healthy |
| Hosting | AWS EC2 `t4g.small` (Graviton) · about $17/month |

---

## Features

- **Hybrid retrieval** — BM25 keyword search fused with dense vector search via
  Reciprocal Rank Fusion, so both exact terms and paraphrased meaning are found
- **Cross-encoder reranking** — a cross-encoder re-scores candidates by reading
  query and passage together, which is far more accurate than vector similarity
  alone; it runs on ONNX Runtime via fastembed
- **Citations with page numbers** — every chunk carries `source` and `page`
  metadata from ingestion through to the answer
- **Structural refusal gate** — questions the corpus can't answer are refused
  *before* the LLM is called, making anti-hallucination a property of the
  architecture rather than of prompt compliance
- **Search agent (optional)** — a LangGraph tool-calling loop that searches several
  times and reads pages before answering; the same numeric gate still decides
  whether to answer. On in the public demo, off by default elsewhere (`AGENT_ENABLED`)
- **MCP server** — the agent's three read-only tools for any MCP client, over stdio
- **Swappable LLM provider** — local Ollama or any OpenAI-compatible hosted API,
  switchable from the UI or a single environment variable
- **Voice mode** — MLX Whisper for speech-to-text, Piper for text-to-speech,
  both running locally on Apple Silicon
- **Versioned prompts** — prompts live in `prompts/*.yaml` under version control,
  not buried in code
- **Measured quality** — Ragas faithfulness scoring against a hand-reviewed golden
  dataset, enforced by a CI gate that fails the build when quality drops
- **HTTP API** — FastAPI service with `/ask` (API-key auth that fails closed,
  plus rate limiting), `/health`, OpenAPI docs at `/docs`, and the Gradio UI
  mounted at `/ui`
- **Demo mode** — a read-only public configuration: a fixed corpus with
  attribution, uploads and the provider switch hidden, and a notice that
  answers come from a hosted model
- **Production deployment** — one Docker image on AWS Graviton behind HTTPS,
  with no SSH port and no stored credentials on the server

## Architecture

```
Upload → chunk (+ source/page metadata) → embed → Chroma

Question
   ├── BM25 (lexical)  ─┐
   │                     ├── RRF fusion → cross-encoder rerank → top-k
   └── Vector (dense)  ─┘
                                    │
                            answerability gate (scores the ORIGINAL question)
                            ├── at or above −5.0 → generate with citations
                            ├── −7.0 to −5.0, first try → rewrite: a small model
                            │     proposes rephrasings → search again → gate again
                            └── below → refuse (answering model never called)
                                    │
                            generate: the model itself may still decline
```

With `AGENT_ENABLED=true`, a tool-calling loop replaces the single search
(`app/agent/loop.py`):

```
Question ─► agent ⇄ tools: search(query), read_page(source, page)
              │     at most 5 calls, 6,500 tokens, 30 s
              ▼
            gate: every chunk found is re-scored against the ORIGINAL question,
              │   and only chunks at or above −5.0 go on
              ├── none → refuse
              └── generate with citations → citation check → answer
                                             └── cites a page it wasn't shown → refuse
```

**The model decides how to search. The gate decides whether to answer.** Running out
of tool calls or tokens ends the search, and the gate judges what was found
(`AGENT_ON_LIMIT`). Running out of time refuses.

The retrieval funnel is **cheap-and-broad first, expensive-and-precise second**:
hybrid search optimizes recall over the whole corpus, then the cross-encoder
optimizes precision over a small candidate pool.

The flow is a LangGraph state machine (`app/graph.py`), so the refusal branch is
an explicit edge rather than an `if` buried in application code.

### Deployed demo

```
Browser ──HTTPS──▶ Caddy (automatic certificates) ──▶ app container :8000
                                                      ├── FastAPI   /ask  /health  /docs
                                                      └── Gradio    /ui
                   EC2 t4g.small · Amazon Linux 2023 · Docker Compose

Image    ◀── ECR (arm64, tagged with the git commit it was built from)
Secrets  ◀── SSM Parameter Store (read with the server's IAM role)
Answers  ──▶ Groq via OpenRouter (openai/gpt-oss-120b)
```

The image bakes in the NIST corpus (48 pages, 144 chunks), its index, the
embedding and reranker models, and the validated non-secret configuration.
Secrets are injected only when the container starts.

**Stack:** LangGraph · ChromaDB · fastembed (ONNX Runtime) · rank-bm25 · Ollama ·
Groq · FastAPI · Gradio · MLX Whisper · Piper · Ragas · Pydantic Settings ·
Docker · AWS (EC2 Graviton, ECR, SSM) · Caddy · GitHub Actions

---

## Prerequisites

- **macOS Apple Silicon** for the full experience (voice), or **any Docker host**
  for the demo image
- **[Ollama](https://ollama.com)** running natively (local mode):
  ```bash
  ollama pull llama3.2:3b
  ```
  Ollama must run natively rather than in Docker — Docker Desktop on macOS has no
  GPU access, which forces CPU-only inference.
- **Python 3.10+** (native mode)
- **ffmpeg** for voice mode: `brew install ffmpeg` (macOS) or
  `apt-get install ffmpeg` (Linux)
- **AWS CLI v2**, only if you deploy (see [Deployment](#deployment-aws))

At least 8 GB of RAM and ~5 GB of free disk space.

---

## Quickstart — native (full voice)

```bash
git clone https://github.com/CharlieDS05/AI-voice-chat-RAG-system.git
cd AI-voice-chat-RAG-system

python3 -m venv .venv
source .venv/bin/activate          # run this in every new terminal
pip install -r requirements.txt

cp .env.example .env               # defaults work as-is: local and private

python -m piper.download_voices en_US-lessac-medium --data-dir models/voices

python -m scripts.run_ui
```

Open **http://127.0.0.1:7860**, upload a PDF, and ask it something.

To run the API server with the UI mounted inside it instead:

```bash
python -m scripts.run_api
```

Then open **http://127.0.0.1:8000/ui** for the UI, or **/docs** for the API.

The first run downloads the embedding and reranker models (~160 MB total) and can
take several minutes; see [first-run speed](#note-on-first-run-speed) below.

## Quickstart — the demo image (Docker)

The Docker image is the public demo: it bakes in the NIST corpus, its index, and
the model files, and answers with a hosted model. It's text-only (see
[Limitations](#limitations)).

```bash
# 1. Create what the image bakes in, using the native setup above.
#    Skip the first command if chroma_demo/ already exists.
CHROMA_DIR=chroma_demo python -m scripts.build_index demo/corpus.pdf
CHROMA_DIR=chroma_demo python -m scripts.compare_rerank "What are the four core functions of the AI RMF?"   # caches the reranker

# 2. Build. On an x86 machine, use --platform linux/amd64.
docker build --platform linux/arm64 -t rag-demo:local .

# 3. Secrets are passed at run time, never baked into the image.
printf 'API_KEY=%s\nHOSTED_API_KEY=%s\n' \
  "$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" "your_openrouter_key" > .env.secrets

# 4. Run with the same memory limit as production.
docker run --rm -p 8000:8000 --memory=1g --env-file .env.secrets rag-demo:local
```

Open **http://localhost:8000/ui**. `.env.secrets` is git-ignored. Write its
values without quotes: Docker's `--env-file` keeps quote characters as part of
the value.

---

## Verifying your setup

Work through these in order. Each step's failure tells you exactly where the
problem is.

**1. Confirm config is loading**

```bash
python -m scripts.check_config
```

Shows the effective provider, URLs, and model. If the values don't match your
`.env`, check `env | grep HOSTED` — exported shell variables override the file.

**2. Confirm the local engine (local mode only)**

```bash
curl http://localhost:11434
```

Expect `Ollama is running`. If not, launch the Ollama app.

**3. Run the tests**

```bash
pytest tests/unit
```

The 14 unit tests need no network and no models. They cover the core logic and
the API key check, including a server started without a key.

**4. Index a document and ask it something**

```bash
python -m scripts.build_index path/to/your.pdf
python -m scripts.ask_graph "a question your document can answer"
```

You should get an answer with `[source: file.pdf, p.N]` citations. Then test the
refusal gate with something the document cannot answer:

```bash
python -m scripts.ask_graph "how do I configure a Kubernetes cluster?"
```

Expect `REFUSED at gate — LLM never called`.

**5. Launch the UI**

```bash
python -m scripts.run_ui
```

Upload a PDF, chat, and switch the answer engine between local and hosted to
compare them on the same question.

### Note on first-run speed

The first launch downloads the embedding (~80 MB) and reranker (~80 MB) models.
The current retrieval stack uses fastembed with ONNX Runtime rather than
sentence-transformers/PyTorch, which substantially reduces the dependency
footprint and warm import time; see [Runtime optimization](#runtime-optimization).

Once the models are cached, set `HF_OFFLINE=1` in `.env`. This skips Hugging Face
Hub network calls at import time. Tests force offline mode as well, because the
test suite must never depend on the network.

---

## Runtime optimization

The original stack loaded PyTorch through sentence-transformers for both embedding and
reranking. Replacing it with fastembed (ONNX Runtime, using the same model weights)
cut the dependency footprint by **3×** with no change in retrieval quality:

|                     | sentence-transformers | fastembed (ONNX) |
| ------------------- | --------------------- | ---------------- |
| Installed packages  | 199                   | 133              |
| Installed size      | 1,963 MB              | 636 MB           |
| Graph import (warm) | ~6s                   | 1.9s             |
| Retrieval hit rate  | 1.0                   | 1.0              |
| Refusal accuracy    | 1.0                   | 1.0              |
| False refusals      | 0                     | 0                |

Equivalence was verified before migrating: embeddings matched at cosine similarity
**1.000000** and cross-encoder scores differed by **0.0000**, so existing Chroma
indexes remained valid without re-embedding. The golden-set evaluation confirmed
retrieval behaviour end-to-end.

### The container

| | |
|---|---|
| Image size | ≈500 MB compressed (arm64) |
| Memory | 525 MiB after a full answer, under a 1 GB limit |
| Startup | ~5 s until `/health` responds |
| Cross-platform parity | reranker scores agree to six decimal places on Linux amd64 and arm64, so the refusal threshold carries over unchanged |

Two image fixes mattered:

- **`COPY --chown` instead of a later `chown -R`.** Changing ownership in a later
  layer makes Docker store a second copy of every file. The duplicate layer was
  exactly the size of `/app`, models included: 251 MB.
- **No voice models in the image.** The container can't run voice, so
  `models/voices/` (60 MiB) is excluded via `.dockerignore`.

---

## LLM providers

The system talks to any OpenAI-compatible endpoint, so the choice of engine is
pure configuration. Switch it in the UI at runtime, or set the default in `.env`:

| Mode | Model | Trade-off |
|---|---|---|
| `local` | Ollama (default `llama3.2:3b`) | Free and fully private; weaker on multi-step synthesis |
| `hosted` | Any OpenAI-compatible API (the demo uses `openai/gpt-oss-120b` on Groq, through OpenRouter) | More capable; your question and the retrieved excerpts leave your machine |

Local mode needs no API key and is the default.

### Using a hosted model (optional)

1. Get a free API key at <https://console.groq.com>
2. In `.env`:
   ```bash
   LLM_PROVIDER=hosted
   HOSTED_BASE_URL=https://api.groq.com/openai/v1
   HOSTED_MODEL=openai/gpt-oss-120b
   HOSTED_API_KEY=your_key
   ```
3. Verify and launch: `python -m scripts.check_config`, then
   `python -m scripts.run_ui`

**Without the free tier's limits:** Groq's free tier allows 100 requests per model per
day (December 2026). OpenRouter sells the same models pay-as-you-go, served by the same
host when pinned to it:

```bash
HOSTED_BASE_URL=https://openrouter.ai/api/v1
HOSTED_PROVIDERS=groq          # never routed to a different host
HOSTED_API_KEY=your_openrouter_key
```

`python -m scripts.check_provider` tests everything the app needs from a provider
(tools, JSON mode, reasoning effort, error handling) for less than one cent.

Restart after any change — configuration is read once at startup.

> ⚠️ Hosted mode sends your question and the retrieved document excerpts to the
> provider's API. Local mode keeps everything on your machine. The UI states
> which mode is active.

Groq has retired the Llama 3.3 70B model this project first used, which is why
the demo moved to `openai/gpt-oss-120b`. The gpt-oss models write citations with
`【 】` brackets, so the answer step normalizes them to `[source: …]`: every
model produces the same citation format for the UI, the API, and the metrics.

**Troubleshooting:** a 401 mentioning `platform.openai.com` means your values
aren't reaching the app — you're getting the code defaults. Check
`env | grep HOSTED`, since exported shell variables override `.env`.

---

## HTTP API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check; reports the provider and whether demo mode is on |
| `POST /ask` | Answer a question; requires the `X-API-Key` header; 10 requests/minute |
| `GET /docs` | Interactive OpenAPI documentation |
| `/ui` | The Gradio interface |

```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" -H "X-API-Key: $API_KEY" \
  -d '{"question": "What are the four core functions of the AI RMF?"}'
```

The response carries the answer, whether it was refused, the sources (file,
page, chunk), and the top reranker score. A refused question returns a fixed
message with no sources, and the answering model is never called.

Authentication fails closed: a missing or wrong key gets **401**, and a server
started without a key configured refuses every request with **503** instead of
silently running unprotected. The key comparison is constant-time.

The public demo's API key is private; run the demo image locally to use the API
yourself.

---

## MCP server

The agent's tools (`search`, `read_page`, `list_documents`) are also available to any
MCP client, such as Claude Desktop. The server is read-only, runs locally over stdio,
and isn't part of the public deployment.

```bash
CHROMA_DIR=chroma_demo python -m scripts.mcp_check     # try it from a terminal
CHROMA_DIR=chroma_demo python -m app.mcp_server        # the command a client runs
```

An MCP client gets passages, not answers: the refusal gate belongs to the app.

---

## Evaluation & CI

Quality is measured, not assumed. Each golden set has one purpose:

- `evaluation/golden.yaml` — hand-reviewed questions against a real document, for
  measuring answer quality
- `evaluation/ci_golden.yaml` — questions against a synthetic fixture
  (`scripts/make_ci_corpus.py`), for regression detection in CI
- `evaluation/golden_demo.yaml` — questions against the public demo corpus, the
  NIST AI RMF
- `evaluation/golden_hard.yaml` — the demo corpus in everyday words, for the rewrite
- `evaluation/golden_robust.yaml` — 47 harder questions on the demo corpus in six
  categories, for comparing the pipeline with the agent
- `evaluation/ci_agent.yaml` — the agent's cases on the CI fixture

The CI split exists because CI can only test against artifacts the repo is
allowed to contain — hence a fictional handbook generated from committed code.

### Metrics

| Metric | What it measures |
|---|---|
| `retrieval_hit_rate` | Did retrieval surface at least one expected page? |
| `refusal_accuracy` | Refused the unanswerable *and* answered the answerable (a refusal by the gate or by the model both count) |
| `false_refusals` | Answerable questions incorrectly declined, by either layer |
| `citation_presence` | Do answers carry `[source: ...]` markers? |
| `faithfulness` (Ragas) | Fraction of answer claims supported by retrieved context |
| `faithfulness_coverage` | Fraction of cases the judge scored successfully |
| `decline_rate` | Unanswerable questions declined by the gate **or** the model (must be 1.0) |
| `answer_rate` | Answerable questions that got a complete answer |
| `recovery_rate` | Of answerable questions the gate refused on the first pass, how many the rewrite rescued |
| `rewrite_rate`, `avg_steps`, `rewrite_tokens` | How often the rewrite runs, and what it costs |

Faithfulness needs a judge model. Set `JUDGE_BASE_URL`, `JUDGE_MODEL`, and
`JUDGE_API_KEY` in `.env`. A 70B-class judge is required — smaller models fail
Ragas's structured-output format (measured: 25% coverage vs 100%).

### Running evaluation locally

```bash
python -m scripts.build_index path/to/document.pdf   # index the eval corpus
python -m evaluation.run_eval                        # full run, with judge
python -m evaluation.run_eval --no-ragas             # deterministic only, fast
```

Reports land in `evaluation/results/` as JSON, with every answer and its retrieved
pages. Read these when a score moves, before changing anything.

**Baseline** (12 cases): faithfulness 0.92 at full coverage, retrieval hit rate
1.0, refusal accuracy 1.0, false refusals 0.

### The demo corpus

`golden_demo.yaml` covers each kind of question the demo has to handle: direct
lookups, multi-hop synthesis, a paraphrase, a hard paraphrase that shares almost
no vocabulary with the document, and two unanswerable questions — one off-topic,
and one adjacent (*training a transformer* is on-theme, but the document doesn't
cover it).

```bash
LLM_PROVIDER=hosted CHROMA_DIR=chroma_demo python -m evaluation.run_eval \
  --golden evaluation/golden_demo.yaml --no-ragas
```

**Scorecard** (7 cases, hosted `openai/gpt-oss-120b`): retrieval hit rate 1.0,
refusal accuracy 1.0, citation presence 1.0, false refusals 0.

The refusal threshold of −5.0 was re-validated on this corpus, because
cross-encoder scores compress on small corpora:

| Question type | Top rerank score | Distance from −5.0 |
|---|---|---|
| Direct (four functions) | +9.37 | +14.4 |
| Hard paraphrase (who is accountable) | −1.20 | +3.8 |
| Unanswerable, adjacent (transformer training) | −10.25 | −5.3 |
| Unanswerable, off-topic (Kubernetes) | −11.15 | −6.2 |

The deployed system is checked separately, by sending every golden question to
the live URL:

```bash
API_KEY=... python evaluation/smoke_live.py https://52-44-32-240.sslip.io
```

### Pipeline vs agent

Both ran on `golden_robust.yaml` on 23 Dec 2026, with `gpt-oss-120b` writing the
answers and `gpt-oss-20b` searching:

| | Pipeline | Agent |
|---|---|---|
| Unanswerable questions declined | 8/8 | 8/8 |
| Answerable questions answered | 22/39 | 27/39 (25/39 on 27 and 28 Dec) |
| Of those that passed the gate, an expected page was retrieved | 0.74 | 0.97 |
| Seconds per question | 2.6 | 4.6 |
| Tool calls / search tokens per question | – | 4.7 / 5,005 |

By category, answered by pipeline → agent: abbreviations 5 → 7, synonyms 4 → 7, everyday
wording 2 → 3, multi-page 7 → 7, ambiguous 4 → 3 (7 or 8 questions each).

**"Answered" is not "correct".** Reading every answer against the document, about 24 of
the agent's 27 were good, against 18 of the pipeline's 22 (one reader, a small set).
The agent's three bad ones:

- `r-ab-ml-attacks`: names a gap in existing guidance, but not the one asked about
- `r-mp-tevv-who`: says model builders also validate the model; page 16 recommends
  keeping those roles separate
- `r-syn-openness`: describes the open process that produced the framework, not the
  transparency of an AI system

The agent varies between runs. Repeated on 27 Dec 2026, it answered 25, about 23 of them
good, and again declined 8/8. The two it no longer answered were `r-ab-ml-attacks` and
`r-syn-openness`, both wrong answers before; `r-syn-dependable` came back too broad.

```bash
export LLM_PROVIDER=hosted CHROMA_DIR=chroma_demo
python -m evaluation.run_eval --no-ragas --golden evaluation/golden_robust.yaml
python -m evaluation.run_eval --no-ragas --golden evaluation/golden_robust.yaml --agent --pause 0
python -m evaluation.compare_runs PIPELINE_REPORT.json AGENT_REPORT.json
```

### The quality gate

`evaluation/gate.py` runs the same evaluation and exits non-zero if any metric
falls below its threshold (see `THRESHOLDS` at the top of the file):

```bash
python -m scripts.make_ci_corpus
CHROMA_DIR=chroma_ci_db python -m scripts.build_index data/ci/ci_corpus.pdf
CHROMA_DIR=chroma_ci_db python -m evaluation.gate            # the pipeline
CHROMA_DIR=chroma_ci_db python -m evaluation.gate --agent    # the agent
```

### In CI

`.github/workflows/quality-gate.yml` runs on every pull request, cheapest checks
first: **lint → unit tests → quality gate**. A failing metric fails the build and
blocks the merge.

Besides the thresholds, the gate requires `decline_rate` = 1.0 and checks that
the cases marked `expect_route: rewrite` actually took the rewrite route. The CI
set includes unanswerable questions that land in the rewrite band and ones that
pass the score gate on vocabulary alone, so every pull request tests both
refusal layers, not just the first.

The agent has its own gate on 8 cases: everyday wording, two-step questions, and
unanswerable ones that it gets five tries to find evidence for. It must decline all of
them, use its tools on every question, and stay within the tool limit.

CI uses hosted generation (there is no Ollama on GitHub runners) via the provider
switch. Set two repository secrets under *Settings → Secrets and variables → Actions*:
`OPENROUTER_API_KEY` for the answers and the agent, and `GROQ_API_KEY` for the
faithfulness judge.

### When the gate fails

Open the JSON report and audit the failing cases individually **before** adjusting
thresholds. Wrong ground truth in the golden set and over-strict metric
definitions are as common as genuine regressions — check all three.

Both quality drops seen while preparing the demo were measurement problems, not
regressions:

- **Citation presence fell to 0.2** after switching to `gpt-oss-120b`. The answers
  did cite, but in `【 】` brackets the metric's pattern didn't match. The fix
  normalizes the output and keeps the metric strict.
- **Retrieval hit rate fell to 0.8** after a new case was added. Retrieval hadn't
  changed; one existing case's expected pages had been overwritten. The original
  values were recovered from an earlier evaluation report.

### Live benchmark and production metrics

The deployed demo is traced in LangSmith (project `rag-demo-prod`). Every question
becomes one trace, tagged with where it came from (`api`, `ui`, `voice`) and with
the build that served it (`app_version`). Traffic sent on purpose carries a second
tag, `smoke-test` or `benchmark`, so real visitors stay separate.

- `evaluation/benchmark_questions.yaml` — 40 fixed questions: 30 answerable, each
  with the pages that hold the answer, and 10 unanswerable (5 off-topic, 5
  "adjacent" ones that use the framework's vocabulary but aren't answered by it)
- `evaluation/benchmark_live.py` — sends them to the live `/ask` endpoint, spaced
  to stay under the rate limit, and saves every answer to `evaluation/results/`
- `evaluation/live_metrics.py` — reads the production traces back and prints the
  table below

```bash
API_KEY=... python -m evaluation.benchmark_live https://52-44-32-240.sslip.io
LANGSMITH_API_KEY=<read key> python -m evaluation.live_metrics --days 1 --version <build>
```

Each question ends one of four ways: **answered**; refused by the **gate** (the
reranker score is below the threshold, so the model is never called); **declined**
by the model (the gate let it through, and the model gave the prompt's refusal
sentence); or **cut off** at the token limit.

**Build `064e327e`, 3 December 2026** (latency measured on the server, from the
start to the end of each question; p95 is withheld below 20 samples):

| Traffic | Questions | Gate refusals | Model declines | Cut off | Errors | Answer latency p50 / p95 | Refusal latency p50 / p95 | Median tokens per answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| benchmark | 40 | 9 (22%) | 1 (2%) | 0 (0%) | 0 | 2.07 s / 3.02 s | 1.04 s / n<20 | 1325 |
| smoke-test | 7 | 2 (29%) | 0 (0%) | 0 (0%) | 0 | 2.65 s / n<20 | 0.98 s / n<20 | 1455 |

All 30 answerable questions were answered and every answer cited an expected page.
All 10 unanswerable questions were declined: 9 by the gate, and 1 by the model.
That one, *"What does the 2024 Generative AI Profile add to the AI RMF?"*, scored
+2.75 because it is full of the framework's own terms, so the gate let it through;
the model then read the excerpts and declined. Two layers, each covering what the
other can't.

The first benchmark run (2 December, build `671fc786`) looked better than it was:
**9 of 31 model calls had stopped at the 512-token limit**, but 6 of them had
already written a citation, so they were scored as complete. See the engineering
notes for what changed.

---

## Deployment (AWS)

The live demo runs on a single EC2 `t4g.small` (2 Graviton vCPUs, 2 GiB of
memory) for about $17 a month, including the disk and a fixed public address.

**Why EC2.** The original target, AWS App Runner, stopped accepting new customers
on April 30, 2026. Its recommended successor, ECS Express Mode, needs an
Application Load Balancer, which comes to roughly $35–40 a month at this size.
One small instance with Caddy serves the same container for less than half that.

### What runs where

- **ECR** stores the arm64 image, tagged with the git commit it was built from,
  with vulnerability scanning on push.
- **EC2** runs Amazon Linux 2023. `deploy/bootstrap.sh` installs Docker and the
  Compose plugin on first boot.
- **Docker Compose** runs two containers: the app, with a 1 GB memory limit,
  and Caddy, which obtains and renews the HTTPS certificate automatically.
  Both restart on reboot.
- **An Elastic IP** keeps the address fixed, and
  [sslip.io](https://sslip.io) turns it into a hostname, since certificates are
  issued for names rather than raw IPs.
- **`deploy/deploy.sh`** deploys or updates: it finds the newest image in ECR,
  fetches the secrets, writes the Compose and Caddy configuration, and restarts
  only what changed. It's safe to re-run.

### Security

- **No SSH port.** Administrative access goes through Systems Manager Session
  Manager.
- **No stored credentials on the server.** Its IAM role pulls images from ECR
  and reads the secrets.
- **Secrets live in Parameter Store as SecureStrings.** They're written to a
  root-only file at deploy time, and never enter the image.
- **Only ports 80 and 443 are open.** The app's port 8000 isn't reachable from
  the internet.
- **CPU credits run in standard mode,** so a traffic spike slows the server down
  instead of adding charges.

### Deploying a new version

```bash
# On your machine: build and push, tagged with the current commit
docker build --platform linux/arm64 -t rag-demo:local .
REGISTRY=$(aws sts get-caller-identity --query Account --output text).dkr.ecr.us-east-1.amazonaws.com
TAG=$(git rev-parse --short HEAD)
aws ecr get-login-password | docker login --username AWS --password-stdin $REGISTRY
docker tag rag-demo:local $REGISTRY/rag-demo:$TAG
docker push $REGISTRY/rag-demo:$TAG

# On the server, in a Session Manager terminal
sudo curl -fsSL https://raw.githubusercontent.com/CharlieDS05/AI-voice-chat-RAG-system/main/deploy/deploy.sh -o /opt/rag-demo/deploy.sh
sudo bash /opt/rag-demo/deploy.sh    # the search agent is on; prefix AGENT_ENABLED=false to turn it off

# Back on your machine: check the live system
API_KEY=$(aws ssm get-parameter --name /rag-demo/API_KEY --with-decryption \
  --query Parameter.Value --output text) python evaluation/smoke_live.py https://52-44-32-240.sslip.io
```

<details>
<summary><strong>First-time setup</strong></summary>

```bash
# Secrets: a new random API key, and your OpenRouter key
aws ssm put-parameter --name /rag-demo/API_KEY --type SecureString \
  --value="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
aws ssm put-parameter --name /rag-demo/HOSTED_API_KEY --type SecureString --value="your_openrouter_key"

# Image registry
aws ecr create-repository --repository-name rag-demo --image-scanning-configuration scanOnPush=true

# Server identity: pull from ECR, Session Manager, read parameters
aws iam create-role --role-name rag-demo-ec2 --assume-role-policy-document \
  '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name rag-demo-ec2 --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly
aws iam attach-role-policy --role-name rag-demo-ec2 --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam create-instance-profile --instance-profile-name rag-demo-ec2
aws iam add-role-to-instance-profile --instance-profile-name rag-demo-ec2 --role-name rag-demo-ec2

# Firewall: web traffic only, no SSH
SG=$(aws ec2 create-security-group --group-name rag-demo-web \
  --description "rag-demo: HTTP and HTTPS only" --query GroupId --output text)
aws ec2 authorize-security-group-ingress --group-id $SG --protocol tcp --port 80 --cidr 0.0.0.0/0
aws ec2 authorize-security-group-ingress --group-id $SG --protocol tcp --port 443 --cidr 0.0.0.0/0

# Server: Graviton, Amazon Linux 2023, Docker installed on first boot
INSTANCE=$(aws ec2 run-instances \
  --image-id resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-arm64 \
  --instance-type t4g.small --credit-specification CpuCredits=standard \
  --iam-instance-profile Name=rag-demo-ec2 --security-group-ids $SG \
  --block-device-mappings '[{"DeviceName":"/dev/xvda","Ebs":{"VolumeSize":16,"VolumeType":"gp3"}}]' \
  --user-data file://deploy/bootstrap.sh \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=rag-demo}]' \
  --query 'Instances[0].InstanceId' --output text)

# Fixed public address
ALLOC=$(aws ec2 allocate-address --domain vpc --query AllocationId --output text)
aws ec2 associate-address --instance-id $INSTANCE --allocation-id $ALLOC
```

Then push an image and run `deploy.sh` on the server, as in
[Deploying a new version](#deploying-a-new-version).

</details>

### Tearing it down

```bash
aws ec2 terminate-instances --instance-ids <instance-id>
aws ec2 release-address --allocation-id <allocation-id>    # an unattached Elastic IP is still billed
aws ecr delete-repository --repository-name rag-demo --force
aws ssm delete-parameters --names /rag-demo/API_KEY /rag-demo/HOSTED_API_KEY
```

---

## Limitations

- **A right page doesn't guarantee a right answer.** The checks cover the evidence and
  the citations, not whether the answer uses the evidence correctly (see
  [Pipeline vs agent](#pipeline-vs-agent)). A self-check step is planned.
- **On closely related questions, the model is the only guard.** All 8 unanswerable
  questions of the robustness set pass the score gate; the answer model declined them.
- **Scanned PDFs are not supported** (no OCR). Ingestion fails with a clear error.
- **Voice requires a native Apple Silicon run** (MLX Whisper). Docker runs
  text-only.
- **Voice is turn-based, not streaming** — record, wait, then hear the answer.
- **Small local models struggle with synthesis.** Llama 3.2 3B handles fact
  lookup well but can mis-answer multi-step questions and "does X ever happen?"
  questions. Switch to hosted mode for those.
- **No conversational memory** — each question is answered independently.
- **Chunking is tuned for expository documents.** Narrative text may benefit from
  a larger `CHUNK_SIZE`.
- **The public demo is a single small instance** with no autoscaling, and its
  answers depend on the hosted provider's availability and rate limits.
- **The demo URL is derived from its IP address.** Recreating the server with a
  new address changes the URL.
- **Live metrics are mostly benchmark traffic so far.** Organic visitors are still
  few, so their latency percentiles are withheld until there are enough samples.

---

## Privacy

- **Local mode keeps everything on the machine.** Documents, embeddings, the
  vector store, speech recognition, and speech synthesis all run locally; no
  document content is sent anywhere.
- **Hosted mode sends your question and the retrieved excerpts** to the
  configured API provider at query time. The UI states the active mode so the
  trade-off is always visible.
- **Local runs bind to localhost only** and never create a public share link.
- **The public demo runs in hosted mode with uploads disabled.** Questions typed
  into it are sent to the model provider, along with excerpts of the public NIST
  document; the page says so.
- **The public demo is traced.** Each question, its retrieved excerpts, and the
  answer are recorded in LangSmith and kept for 14 days; the page says so. Local
  runs are traced only if you configure a LangSmith key yourself.
- **Uploaded documents and the vector store are git-ignored.** Deleting
  `chroma_db/` removes the derived embeddings along with the documents.
- Note that ChromaDB ships anonymized telemetry enabled by default; set
  `ANONYMIZED_TELEMETRY=False` if you want to disable it.

---

## Engineering notes

What broke on the way from a local app to a public deployment, and what each
problem taught:

- **The container wasn't running the evaluated configuration.** `.env` is
  correctly kept out of the image, so the container fell back to code defaults,
  including a different provider URL and model. A side-by-side dump of the
  effective settings, local versus container, found it. Validated non-secret
  settings are now baked into the image, and secrets are injected at runtime.
- **Authentication failed open.** "No key configured" meant "auth disabled",
  and `compare_digest("", "")` is `True`, so deleting the early return wasn't
  enough. An unconfigured server now returns 503, and tests cover every case.
- **A stale server hid every change.** A process from an earlier test still held
  port 8000, so the new one couldn't start and the browser kept showing the old
  code. Check the port before restarting.
- **`chown -R` stored the models twice.** The duplicate layer was exactly the
  size of `/app` (251 MB). `COPY --chown` stores each file once.
- **A TLS error turned out to be a clock error.** "Certificate is not yet valid"
  inside Docker Desktop came from the Linux VM's clock lagging behind the Mac's.
  The problem was the environment, not the code.
- **Both quality drops were measurement problems.** A citation-format mismatch
  and a damaged answer key — see [When the gate fails](#when-the-gate-fails).
- **The deployment target closed.** App Runner stopped accepting new customers
  during the project, so the same container moved to EC2.
- **A correct answer failed the live smoke test.** The trace showed a normal stop
  after 166 tokens and a citation written `[ source: corpus.pdf, p.42 ]`, with
  spaces. Every consumer looked for `[source:`. One function now rewrites every
  citation form, with tests built from the strings seen live. The first guess,
  a token limit, was wrong; the trace said so before anything was changed.
- **29% of answers were cut off, and the benchmark hid most of it.** `gpt-oss` is a
  reasoning model: hidden reasoning and the visible answer share one token budget.
  At 512 tokens, reasoning used 286–510 in the cut-off calls, while finished
  answers needed at most 439. The limit is now 2048 (a ceiling, billed only as
  used), and any answer that still hits it is marked as cut off. Re-run: 0 of 40
  cut off, and median latency did not rise (2.18 s → 2.07 s on the server).
- **"Tracing on" isn't "traces arriving".** The server's traces were going to a
  separate LangSmith project the whole time. A foreground test that printed the
  upload result proved the key worked before anything was changed.
- **An agentic rewrite loop, and why its gain is small on purpose.** On a 30-question
  set phrased in everyday words (`evaluation/golden_hard.yaml`), the gate refused 7
  answerable questions. A rewrite route (one try, a small model, JSON validated
  against a schema, every failure falling back to a refusal) rescued at most 1 of
  7, and 0 in the confirmation run: the rephrasings vary between runs, and so
  does the evidence they bring in. It never let an unanswerable question through
  (`decline_rate` 1.0 in every run). Three measurements explain the ceiling:
  - *Recall wasn't the problem:* the right page was already in the candidate pool
    in 7 of 7 cases, and the rewrite added it in 3.
  - *Scoring was:* the reranker scored the right page 6–10 points lower against the
    everyday question than against a rephrasing. The gate scores the original
    question on purpose; replaying a relaxed gate showed why. An "equivalence"
    guard based on embedding similarity is backwards (good rewrites change the
    words, so they look less similar), and even a faithful rewrite of an
    unanswerable question cleared the threshold. The rule stayed.
  - *A bigger small reranker didn't help:* MiniLM-L-12 and two Jina rerankers,
    compared at equal safety on 77 questions, saved at most 1 false refusal at
    twice the latency.
  The rewrite floor is −7.0, set from the largest lift any rewrite produced
  (+1.81). Confirmed: 4 rewrites on the hard set instead of 9, none on the
  40-question benchmark, safety unchanged. It stays on as a cheap, guarded
  experiment; its benefit on this corpus is within run-to-run noise.
- **The model in the spec had been retired.** `llama-3.1-8b-instant` was shut down
  on Groq's free tier months before the rewrite was built; the first live call
  returned 404 and the fallback turned it into an ordinary refusal. Its
  replacement, `gpt-oss-20b`, is a reasoning model, so its token cap had to leave
  room for reasoning — the same lesson as the cut-off answers.
- **A rate limit crashed an evaluation run.** Groq's free tier allows 8,000 tokens
  per minute; a burst of answers exceeded it and one failed call aborted the run.
  An unreachable answering model now produces a clear "busy, try again" refusal
  with its own reason, the evaluation runner waits and retries, and CI fails if
  any case was never answered.
- **The agent first did worse than the pipeline: 18 answered against 22.** The rule was
  "a limit hit means refuse", and 17 of 47 questions hit one, usually because the small
  model kept asking for one more search. The evidence it had already found was thrown
  away. Letting the unchanged gate judge that evidence raised it to 26, with no
  unanswerable question let through.
- **Good evidence can pass the gate and still be cut.** The same question was answered in
  one run and declined in another: the agent had picked two irrelevant passages, and the
  one that answered it ranked below the six we showed the model. Showing ten fixed it
  (3 of 3 tries) and raised the set to 27 of 39, with nothing lost.
- **A citation check only covers the formats it can read.** One long answer cited pages as
  `[corpus.pdf, p.43]`, without `source:`, and the check skipped them silently. Loose
  forms found across all saved reports are now normalized first, then checked. A
  third form appeared days later, so the check now reads a file name and page however
  they are written.
- **The document's own page numbers misled the model.** Page 33 of the PDF prints
  "Page 28", and the model cited page 28 in 2 of 5 tries. The citation check caught it, so
  a good answer was refused instead of sending the reader to the wrong page. Printed page
  numbers are now removed from what the models read; the index is unchanged. A single
  7/7 smoke test had missed it: repeated runs showed it.
- **Half of the waiting time was avoidable work.** Traces of the live site showed 2.8 s of
  6.8 s in the agent's searches: each scored 10 passages with the cross-encoder, and the
  gate then scored everything again. Scoring 5 per search gave the same quality; scoring
  none lost three answers. The setting is `AGENT_RERANK_CANDIDATES`.
- **A router hides its host's error codes.** Through OpenRouter, Groq's
  `tool_use_failed` arrives as a plain 400 with only the message left. Tests written from
  the documentation passed; the first live run showed the difference. Errors are now
  recognized by code or by wording, and requests are pinned to one host so that results
  stay comparable.

## Changelog

- **Unreleased** — Optional search agent (LangGraph tool-calling loop, per-chunk gate,
  citation check) and a local MCP server with the same read-only tools; a 47-question
  robustness set; agent cases in the CI gate; OpenRouter pinned to Groq as the hosted
  route. Query-rewrite route for near-miss questions (one try, schema-
  validated, scored against the original question), measured on a new hard set;
  clear refusals when the answering model is unavailable; `decline_rate` as a CI
  gate.
- **v1.3** — Production observability: LangSmith tracing with channel, build and
  synthetic-traffic labels; a 40-question live benchmark and a metrics table read
  from production traces. Fixes found by that measurement: citation-format
  normalization and an answer-length limit that cut off 29% of answers. Redesigned
  page with Hosted and Local modes.
- **v1.2** — Public demo on AWS EC2 (Graviton): NIST AI RMF corpus, FastAPI
  service with fail-closed auth, HTTPS via Caddy, 7/7 on the demo golden set and
  the live smoke test.
- **v1.1** — fastembed (ONNX Runtime) replaces sentence-transformers: 3× smaller
  footprint, identical retrieval.

---

## Licenses

This project is MIT licensed. Notable dependencies:

- **Piper TTS** (`piper1-gpl`) — GPL-3.0
- **Whisper** weights — MIT
- **Llama models** — Llama Community License, via Ollama

The demo corpus, NIST AI 100-1 (AI RMF 1.0), is a U.S. Government work, not
subject to copyright in the United States.
