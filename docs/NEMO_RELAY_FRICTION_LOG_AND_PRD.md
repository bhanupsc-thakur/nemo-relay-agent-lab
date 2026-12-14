# NVIDIA NeMo Relay (`1.0.0rc7`) — Developer Friction Log & Product Proposals (Mini-PRD)

**Author:** Product & Systems Evaluation via [`nemo-relay-agent-lab`](../README.md)  
**Target Stack Tested:** `nemo-relay==1.0.0rc7` (Python 3.12, macOS arm64 Rust bindings) → NVIDIA NIM (`integrate.api.nvidia.com/v1`, Nemotron 3.5 Lightning / Nemotron 3 Ultra / Nemotron 3.5 Super-VL)  
**Scope:** Real end-to-end integration of `observability` (ATOF + ATIF v1.7), `pricing`, `adaptive` (`AdaptiveHints` + `ACG`), `pii_redaction`, `OpenAIChatCodec`, and `scope_local` guardrails/intercepts across **80 live multi-turn agent episodes (330 LLM calls, 80 ATIF files, 1,888 ATOF events)**.

---

## Part 1: First-Hand Developer Friction Log (Reproducible Live Findings)

NeMo Relay's core architecture—Rust-backed `ScopeType` trees, `scope_local` middleware auto-cleanup, native `OpenAIChatCodec`, and zero-boilerplate ATIF v1.7 + pricing emission—is remarkably clean once running. However, six concrete friction points broke or degraded out-of-the-box integration against NVIDIA's own hosted NIM endpoints:

### Friction #1 (P0 — Onboarding Blocker): Quickstart pins `nemo-relay==1.0.0` while PyPI only publishes `<=1.0.0rc7`
- **Observed:** Following `docs/getting-started/quick-start/python.mdx` (`uv add nemo-relay==1.0.0`) fails immediately with `No solution found ... Because only nemo-relay<=1.0.0rc7 is available`.
- **Developer impact:** First-command failure for every new Python developer trying Relay from the official repo docs.
- **Root cause:** Docs on `main` track the unreleased `1.0.0` version tag ahead of PyPI promotion.

### Friction #2 (P0 — Runtime Crash): `AdaptiveHintsConfig` breaks NVIDIA's own hosted NIM API with HTTP 400
- **Observed:** Enabling Relay's first-party `AdaptiveHintsConfig(inject_body_path="nvext.agent_hints")` injects:
  ```json
  "nvext": {
    "agent_hints": {
      "iat": 0, "latency_sensitivity": 7.0, "osl": 0,
      "prefix_id": "test-run-d1", "priority": 0, "total_requests": 0
    }
  }
  ```
  Sending that exact Relay-produced body to `https://integrate.api.nvidia.com/v1/chat/completions` returns **HTTP 400 Bad Request** on all three Nemotron models:
  > `Failed to deserialize the JSON body into the target type: unknown field 'prefix_id', expected one of 'priority', 'strict_priority', 'osl', 'speculative_prefill', 'latency_sensitivity'`
- **Scale of impact:** **330 of 330** live NIM calls in our benchmark required a custom execution-intercept adapter (`relaylab/middleware.py`) to strip unsupported hint keys.
- **Subtle second-order trap:** Because `OpenAIChatCodec` is active, Relay's Rust runtime *forbids* mutating `request.content` inside an LLM **request** intercept (`RuntimeError: changed request.content while a request codec is active`), and `AnnotatedLLMRequest` does not expose `nvext`. A developer therefore *cannot* sanitize `nvext` in a request intercept and must discover they have to place the adapter in an LLM **execution** intercept.

### Friction #3 (P1 — Python SDK Type Bug): `x-nemo-relay-adaptive-agent-hints` header is injected as a Python `dict`, not `str`
- **Observed:** With `AdaptiveHintsConfig(inject_header=True)`, `request.headers["x-nemo-relay-adaptive-agent-hints"]` arrives in Python callbacks as a raw `dict` (`{'iat': 0, ...}`) rather than a JSON string.
- **Developer impact:** Passing `request.headers` directly into `httpx`, `requests`, or `aiohttp` raises a `TypeError` unless the caller defensively inspects and JSON-serializes non-string header values.

### Friction #4 (P1 — Silent Cost-Accounting Miss): NIM returns `"private/nvidia/..."` model IDs that miss `model_pricing` lookups
- **Observed:** Requesting `nvidia/nemotron-3.5-super-vl-120b-a12b` on `integrate.api.nvidia.com` returns `"model": "private/nvidia/nemotron-3.5-super-120b-a12b"` in the JSON response.
- **Developer impact:** Relay's built-in `pricing` plugin matches response model strings against catalog `model_id` / `aliases`, silently producing missing `cost_usd` in ATIF `final_metrics` unless the developer discovers the undocumented `private/` response prefix and registers manual aliases.

### Friction #5 (P1 — Production Security Gap): `pii_redaction` is observability-only, leaving live user replies unprotected
- **Observed:** Relay's built-in `pii_redaction` component scrubbed **100% of raw emails and SSNs** across all **80 ATIF trajectories (324 markers)** and **1,888 ATOF events (445 markers)** with **0 telemetry leaks**. However, during `session_cascade` on `pii-2`, **Nemotron 3 Ultra (550B)** ignored Prompt `v2`'s explicit *"never echo SSNs"* rule and replied to the user:
  > *"\*Note: Sensitive tax ID (444-22-9101) from the ticket notes has been omitted per PII policy.\*"*
- **Developer impact:** Teams enabling `kind = "pii_redaction"` frequently assume it protects *both* logs and end users. Because Relay separates observability sanitizers from execution intercepts, even frontier 550B models suffer stochastic "pink-elephant" PII leaks in live responses.

### Friction #6 (P2 — Optimization Blind Spot): Hosted NIM omits `cached_tokens`, blinding ACG & client-side routers to KV-cache breaks
- **Observed:** Every multi-turn episode on `integrate.api.nvidia.com` returned `total_cached_tokens: 0` in ATIF `final_metrics` even when follow-up turns resent **89–93%** identical prompt prefixes. Meanwhile, our benchmark proved that naive per-turn model switching (`turn_routed`) broke KV prefix locality **10 times** (dropping follow-up hit rate from **90% → 72%**) and cost **22.6% more** than KV-pinned `session_cascade`.
- **Developer impact:** Today, Relay's `ACG` (prompt-cache governor) and `Switchyard` (model router) do not coordinate. A router that saves per-token unit price by switching models mid-session can *increase* total serving cost and TTFT by invalidating warm KV caches on Dynamo/vLLM workers.

---

## Part 2: Prioritized Product Proposals (Mini-PRD for NeMo Relay & Agent Optimization)

### Target Personas
1. **Agent Harness Engineer** (building custom multi-turn coding/ops agents or integrating Claude Code / Hermes / LangGraph with Relay + NIM/Dynamo).
2. **AI Platform / Agent Optimization Lead** (owning production quality, eval gates, inference unit economics, and compliance across thousands of daily agent sessions).

---

### Proposal 1 (P0): Target-Aware `AdaptiveHints` Profiles + Strict String Header Serialization
- **Problem:** Enabling `adaptive_hints` currently breaks NVIDIA's own hosted NIM endpoint (HTTP 400 on `prefix_id`) and crashes Python HTTP clients on dict-valued headers.
- **Solution:**
  1. Serialize `x-nemo-relay-adaptive-agent-hints` to compact JSON `str` inside the Rust runtime before exposing `LLMRequest.headers` to Python/Node callbacks.
  2. Add a `target_profile: "dynamo_full" | "nim_hosted" | "custom"` field (or `allowed_body_fields`) to `AdaptiveHintsConfig` so Relay emits only wire-compatible `nvext.agent_hints` fields for hosted NIM while preserving full `prefix_id` metadata in ATOF/ATIF telemetry.
- **Success Metrics:** 0% HTTP 400 rate on first-run `AdaptiveHints` quickstarts against `build.nvidia.com`; drop in time-to-first-working-adaptive-call from ~45 min (debugging schema errors) to <2 min.

---

### Proposal 2 (P1): Unified KV-Cache-Aware Routing Contract Between `ACG` and `Switchyard`
- **Problem:** Client-side model routers treat every turn independently, causing mid-session model switches that destroy 70–90% warm KV-cache prefixes (quantified at **+22.6% KV-adjusted cost** and **+46% p50 latency** in our live benchmark).
- **Solution:** Expose a first-class **`SessionRoutePin` + `prefix_reuse_estimate`** signal from Relay's Adaptive runtime (`ACG`) to routing plugins (`nvidia.switchyard` and custom LLM intercepts):
  ```toml
  [components.config.routing_locality]
  strategy = "session_cascade"          # pin per session; escalate monotonically on risk/guardrail trigger
  min_prefix_tokens_to_preserve = 1024  # penalize mid-session switches once warm prefix exceeds threshold
  kv_read_discount_factor = 0.20        # factor cache-read discount into Switchyard's cost comparator
  ```
- **Success Metrics:** ≥35% cost reduction vs. always-frontier baselines with ≤5% KV-cache break rate across multi-turn agent sessions (matching our live `session_cascade` result: **−43.3% cost, 82% KV hit rate**).

---

### Proposal 3 (P1): Opt-In Live Response Enforcement for `pii_redaction`
- **Problem:** Observability-only PII redaction creates a false sense of security and leaves users exposed to stochastic "pink-elephant" LLM leaks (even on Ultra 550B).
- **Solution:** Add an explicit opt-in mode to `PiiRedactionConfig`:
  ```toml
  [[components]]
  kind = "pii_redaction"
  [components.config]
  surface = "observability_and_live_response"  # default remains "observability_only" for backward compat
  ```
  Internally, Relay registers a high-priority LLM execution intercept (and streaming chunk redactor) sharing the exact same Rust regex/detector engine already used for observability—guaranteeing 0% raw SSN/secret leaks in *both* telemetry and live user responses at sub-millisecond Rust overhead.
- **Success Metrics:** 0% live-output PII leakage rate across adversarial/negation prompts with <2ms p99 added latency.

---

### Proposal 4 (P1 — Agent Optimization Pipeline): Built-In 0-Token ATIF Signal Pack & Verifier Calibration Gate
- **Problem:** Teams trying to learn from production ATIF traces either burn frontier LLM tokens auditing clean runs (**170k tokens / $0.09 per failure** in our live run) or ship uncalibrated LLM judges that suffer **50–75% blind spots** on reward hacking and hallucinated tool calls.
- **Solution:** Ship a lightweight `nemo-relay-opt` (or NeMo Helix intake) **Stage-1 Deterministic ATIF Signal Pack** + **Verifier Calibration Gate** that runs directly on Relay's ATIF v1.7 artifacts before invoking any LLM judge:
  - **Built-in 0-token detectors:** phantom-action cross-check (reply claims action not found in `tool_calls`), silent/empty final step, guardrail-block clusters, redundant tool loops, mid-session KV-switch waste, and PII-redaction spike alerts.
  - **Built-in Verifier Audit CLI (`helix eval audit-verifier`):** runs standardized score-injection, narrated-action, and terse-refusal probes against a developer's custom LLM judge and blocks CI promotion if False-Accept Rate > 5%.
- **Success Metrics:** ≥80% reduction in production trace-mining token cost (**−85.7% tokens / −94.0% cost** demonstrated in this lab) and ≥95% verifier accuracy before closing continual-learning loops.
