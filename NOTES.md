# MVP Notes — read before the review / demo

Working notes on what this MVP actually does, what it fakes, and what to
say if someone on the review panel pokes at it. Written to be read
alongside `README.md`, not instead of it.

## What "MVP" means here specifically

This is Phase 0 + a slice of Phase 1 from the proposal — the smallest
thing that proves the full request path end to end:

`HTTP request → gateway validates it → router picks the domains → domain
agents and platform tool run in parallel → one prompt → model answers →
verifier checks it → response comes back with latency numbers.`

It is **not** the vertical slice (Phase 2) and should not be presented as
such. The proposal itself draws this line — Phase 0's whole purpose is to
"prove the hardest part... quickly and cheaply, before the team commits
to building out every subsystem in parallel."

## Decisions made while building this MVP (and why)

- **Qwen2.5-3B as the default model, not 7B.** The proposal lists 7B with
  3B as a VRAM fallback. Default to 3B here so the MVP runs on more GPUs
  (fits comfortably in 16GB) and downloads/starts faster during
  iteration. Bump `VLLM_MODEL` in `.env` to the 7B checkpoint once you're
  on hardware that comfortably fits it and want the stronger
  instruction-following the proposal calls out.
- **Placeholder tools behind the real interface.** The four domain agents
  belong to other groups and do not exist yet, and the real platform tool
  (nvidia-smi / FAISS) is Phase 2 scope. Each placeholder has the signature
  the real one will use, so connecting one means changing one function.
- **Placeholder data says so.** Domain results carry `"placeholder": true`
  into the prompt and the response, so canned numbers cannot pass for real
  ones in a demo.
- **Timeout + fallback is implemented, not just mentioned.** Section 7
  lists "tool call hangs" as a must-handle failure mode for this phase.
  `agent/graph.py:dispatch_node` gives every call its own timeout, and the
  prompt tells the model which domains are missing so it does not guess.
- **The router leans towards including a domain, and the verifier is strict
  about using them.** An extra domain costs one parallel call; a missed one
  costs the answer. The downside is that a domain routed by mistake will
  probably be ignored by the model, which then costs a retry.
- **A rejected answer is still returned.** After the last retry the caller
  gets the answer with `verifier_passed: false` and the reasons, and decides
  what to do with it.
- **Approximate tokens/sec in the simulator.** vLLM's actual response
  includes real usage stats; this MVP estimates from word count instead
  to avoid coupling the simulator to a response field the gateway
  doesn't currently pass through. Flag this honestly if asked for exact
  throughput numbers — it's a known, called-out gap, not a hidden one.
- **No Redis, no auth, no multi-tenancy.** All explicitly out of scope
  per Section 2.3 of the proposal for this phase. Don't build these into
  the MVP even if it looks easy — scope creep here eats the time
  budgeted for the real Phase 2 tools.

## What to demonstrate live (and how)

1. **Happy path.** Run `./scripts/smoke_test.sh` — shows vLLM answering
   directly, the gateway's health check, and a full agent invoke with
   `platform_context` in the response. For the domain agents, send a goal
   that touches two of them, such as "Did the truck driver pay?".
2. **Timeout fallback.** Set `DOMAIN_TOOL_TIMEOUT_SECONDS=0` in `.env`,
   restart the gateway and send the same goal — `domain_errors` lists both
   domains and the model still answers. `TOOL_TIMEOUT_SECONDS=0` does the
   same for the platform tool.
3. **Concurrency numbers.** Run
   `python -m simulator.load_test --levels 1 5 10 20` live, or show a
   pre-run `simulator/results.csv`. This is the "measured, not estimated"
   principle from the proposal's closing section, in practice.

## Gaps to be upfront about (don't get caught flat-footed)

- GPU OOM handling under high concurrency (Section 7, "High — service
  crash") is **not yet demonstrated** in this MVP — vLLM's own
  `--gpu-memory-utilization` cap provides some protection, but no test
  here proves queuing-not-crashing behavior under real pressure. Next
  step: push the simulator to a concurrency level that saturates VRAM
  and confirm requests queue rather than the process dying.
- Startup health gating is implemented at the Compose level (`gateway`
  waits on `vllm`'s health check) but not exercised by an actual "start
  gateway before vLLM is ready" test.
- No streaming responses yet — the proposal's inference contract
  (Section 3.3) includes a `stream` boolean; this MVP always requests
  non-streaming completions for simplicity. Wire up streaming when the
  gateway needs to forward partial tokens to a caller.
- `allowed_tools` is accepted in the request schema but not enforced. With
  four domain agents it now has something to select between, so this should
  be done before a caller relies on it.
- Keyword routing misses phrasings that use none of its terms. See
  `test_known_gaps` in `tests/test_router.py` for examples.
- All testing so far used the fake model server. Whether a 3B model reliably
  quotes the context, and so how often the retry fires, is not known until
  this runs on a GPU. Check `retry_count` there first: each retry is a second
  inference call and will show up in p95.

## Suggested order for extending this into Phase 2

1. Swap `fake_context_tool` for a real `nvidia-smi` read (fast, no new
   dependencies — Python's `subprocess` is enough).
2. Add the FAISS + sentence-transformers retrieval tool to the parallel
   dispatch, and reuse the same embeddings to replace keyword routing.
3. Wire vLLM's real `usage.total_tokens` through the gateway response so
   the simulator's tokens/sec stops being an estimate.
4. Add the GPU-OOM stress test called out above before claiming that
   failure mode as "handled" in the final report.
5. Only then reach for Redis, Prometheus, and the rest of Section 5.4's
   roadmap items — they're explicitly deferred for a reason.
