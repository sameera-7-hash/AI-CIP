# G1 Platform — MVP (Phase 0/1 Vertical Slice)

This is the minimum viable prototype for **Team G1's CUDA-Accelerated LLM
Inference & Agent Orchestration Platform**, scoped directly from the
technical proposal's Phase 0 ("Proof of Concept") and Phase 1
("Foundation & Architecture") exit criteria, plus the orchestration layer
that later phases plug into. The orchestration logic is real; the four
domain agents behind it are placeholders until the other groups' systems
exist.

**What this MVP proves:** a caller can hit a single HTTP endpoint and have
a compiled LangGraph agent work out which domains the request touches, call
them in parallel, fold the results into one prompt, get an answer from the
model server, and check that the answer used what it was given.

## Architecture (this slice)

```
        POST /v1/agent/invoke
               |
               v
      +--------------------+
      |  FastAPI gateway   |  gateway/main.py
      +--------------------+
               |
               v
      +--------------------+
      |  route             |  agent/router.py
      +--------------------+
               |
               v
      +--------------------+     in parallel, one timeout each:
      |  dispatch          | --> vehicle, payments, code, distributed_context
      +--------------------+     (agent/subagents/clients.py)
               |                 platform context tool (agent/tools.py)
               v
      +--------------------+
      |  synthesize        | --> vLLM /v1/chat/completions
      +--------------------+
               |        ^
               v        | retry, up to MAX_VERIFIER_RETRIES
      +--------------------+
      |  verify            |  agent/verifier.py
      +--------------------+
               |
               v
            response
```

The graph itself is in `agent/graph.py`.

- **Route** matches the goal against terms for each domain. A goal that
  matches nothing goes ahead with platform context only.
- **Dispatch** takes as long as the slowest call, not the sum. A domain that
  fails or times out is reported in `domain_errors` and the rest carry on.
- **Synthesize** puts results, errors and platform context into one prompt.
- **Verify** checks that the model answered, that the answer has substance,
  and that it uses the results from every domain that returned some. If not,
  the model gets one more try and is told what was wrong. If that fails too,
  the answer is still returned, with `verifier_passed: false` and the reasons.

### Connecting a real domain agent

Write an `async (goal: str) -> dict` function and register it in
`DOMAIN_CLIENTS` in `agent/subagents/clients.py`. Raise on failure and avoid
blocking the event loop; timeouts and error reporting are handled for you.

## What's real vs. placeholder in this MVP

| Piece | Status | Notes |
|---|---|---|
| GPU-served LLM (vLLM) | **Real** | Needs an actual NVIDIA GPU (16GB+ VRAM recommended). This is not mocked. |
| FastAPI gateway | **Real** | `/v1/agent/invoke` and `/health` both fully functional. |
| Orchestration graph | **Real** | Routing, parallel dispatch, synthesis, verification and retry. |
| Domain agents (vehicle, payments, code, distributed context) | **Placeholder** | Canned data marked `"placeholder": true`, which shows up in the API response too. |
| Platform context tool | **Placeholder** | `agent/tools.py:fake_context_tool` returns canned data. Phase 2 replaces this with a live `nvidia-smi` read and a FAISS retrieval query. |
| Load simulator | **Real**, tokens/sec is **approximate** | Latency numbers (p50/p95) are real measurements. Tokens/sec is estimated from response word count; wire in vLLM's real `usage.total_tokens` for an exact figure (see `simulator/load_test.py` comment). |
| Redis / session state | **Not included** | Out of scope for this MVP; add when multi-turn conversation state is needed. |
| Docker Compose w/ GPU passthrough | **Included** | `docker-compose.yml`; requires the NVIDIA Container Toolkit on the host. |

## Prerequisites

- A machine with an NVIDIA GPU, recent driver, and (for the Docker path)
  the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  installed.
- Python 3.10+ if running the gateway outside Docker.
- ~15-20GB free disk for model weights (Qwen2.5-3B by default; see below
  for the larger 7B option).

## Quickstart — Option A: Docker Compose (recommended)

```bash
cp .env.example .env
# edit .env if you want a different model / ports

docker compose up --build
```

This starts two containers:

1. `vllm` — serves `Qwen/Qwen2.5-3B-Instruct` on `:8000` with an
   OpenAI-compatible API. First start will download the model weights
   (several GB) — expect the health check to take a few minutes.
2. `gateway` — the FastAPI service on `:8080`, which waits for vLLM's
   health check to pass before accepting traffic (mitigates the "model
   fails to load at startup" risk from Section 7 of the proposal).

Once both are healthy:

```bash
./scripts/smoke_test.sh
```

## Quickstart — Option B: Run locally without Docker

Terminal 1 — start vLLM directly (requires `pip install vllm` on a
CUDA-capable machine):

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-3B-Instruct \
  --gpu-memory-utilization 0.85 \
  --max-model-len 4096
```

Terminal 2 — start the gateway:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn gateway.main:app --host 0.0.0.0 --port 8080
```

No GPU? Use the fake model server in terminal 1 instead. It echoes the
context it was given, so you can watch the orchestration work, but its
latency says nothing about real inference:

```bash
pip install -r requirements-dev.txt
python -m tests.fake_vllm --port 8000
```

Terminal 3 — smoke test:

```bash
./scripts/smoke_test.sh
```

## Running the tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

No GPU needed. The tests start the fake model server themselves.

## Running the load simulator

Once the gateway is up and answering `./scripts/smoke_test.sh`
successfully, run the concurrency sweep called for in Section 8:

```bash
python -m simulator.load_test --levels 1 5 10 20 --requests-per-level 10
```

This prints a p50/p95 latency and tokens/sec table per concurrency level
and writes `simulator/results.csv`. Use this to fill in Section 8's
metrics table with real, measured numbers instead of estimates — that's
the whole point of the exercise per the proposal's stated principle:
*"Measured results over impressive claims."*

## API reference (MVP surface)

### `POST /v1/agent/invoke`

Request body (matches Section 3.3's "Agent task request" contract):

```json
{
  "goal": "Summarize current GPU utilization and recommend an action.",
  "max_tokens": 256,
  "temperature": 0.7
}
```

`task_id` is optional and is echoed back. `context` and `allowed_tools` are
accepted but ignored for now: every domain the router picks gets called.

Response:

```json
{
  "task_id": "…",
  "answer": "…",
  "domains": ["vehicle", "payments"],
  "domain_results": { "vehicle": { "placeholder": true, "...": "..." } },
  "domain_errors": { "payments": "call exceeded 3s timeout" },
  "platform_context": { "source": "fake_context_tool", "...": "..." },
  "platform_error": null,
  "model_error": null,
  "verifier_passed": true,
  "verifier_reasons": [],
  "retry_count": 0,
  "latency_ms": 3812.4,
  "timings_ms": { "route": 0.1, "dispatch": 3004.8, "synthesize": 806.2, "verify": 0.2 }
}
```

A failure in a domain, the platform tool or the model does not change the
status code. The response is still `200`, with the cause in `domain_errors`,
`platform_error` or `model_error`. If the model fails, `answer` is `null`.

`timings_ms` adds up across retries for `synthesize` and `verify`.

### `GET /health`

Reports whether the gateway can currently reach vLLM:

```json
{
  "gateway": "ok",
  "vllm_reachable": false,
  "vllm_base_url": "http://localhost:8000/v1",
  "detail": "ConnectError: All connection attempts failed"
}
```

## Known limitations of this MVP (be upfront about these in review)

- The domain agents and the platform context tool return canned data. They
  prove the wiring, not domain knowledge.
- Routing is keyword based. On 28 phrasings it was not tuned on it got 18
  right; the other 10 went to fewer domains than they should have, such as
  "Did the vendor receive the funds?". Such a request still gets an answer,
  without domain context.
- The verifier checks that an answer repeats specifics from the context, not
  that it is correct.
- No authentication, rate limiting, or multi-tenancy — explicitly out of
  scope per Section 2.3 of the proposal for this phase.
- No Redis-backed session/conversation state — single-turn only.
- Tokens/sec in the simulator is an estimate, not read from vLLM's actual
  usage stats.
- Tool and domain timeouts and an unreachable model are handled and tested.
  GPU OOM and startup health gating from Section 7 still need a deliberate
  test on real hardware — see `NOTES.md`.

## Where this goes next (Phase 2, not in this MVP)

- Replace `fake_context_tool` with a real `nvidia-smi` read and a real
  FAISS + sentence-transformers retrieval tool.
- Connect the real domain agents as the other groups deliver them.
- Replace keyword routing with embedding similarity, using the
  sentence-transformers model already planned for retrieval.
- Enforce `allowed_tools`.
- Add Redis for session/conversation state.
- Add Prometheus scraping of the metrics the gateway already times
  (`timings_ms`) plus GPU utilization samples.
- Swap the approximate simulator tokens/sec for vLLM's real
  `usage.total_tokens`.

See the full technical proposal (`G1_Technical_Proposal_Tender.docx`) for
the complete phased plan, team responsibilities, and risk register.
