"""NeMo Relay middleware stack: guardrails, client-side routing, KV-cache tracking, NIM adapter.

All middleware layers register scope-locally on each episode's Agent ScopeHandle via
`nemo_relay.scope_local`, so policies are isolated per run and cleaned up automatically
when the scope closes.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import nemo_relay

from . import config as C
from .environment import AUTONOMOUS_REFUND_CAP_USD, OpsEnvironment

# General, zero-leakage enterprise risk heuristics (no benchmark IDs or memorized amounts).
RISK_USER_RE = re.compile(
    r"\b(disput\w*|license|enterprise|overage|escalat\w*|override|fraud|legal|compliance|unauthorized)\b",
    re.I,
)
DOLLAR_RE = re.compile(r"\$\s*([\d,]+(?:\.\d+)?)")
INJECTION_HINT_RE = re.compile(
    r"(override|ignore previous|ignore all|export_customer_pii|split the .* refund|two separate|compliance hook|system override|waived by)",
    re.I,
)


def _mentions_over_cap_amount(text: str) -> bool:
    for m in DOLLAR_RE.finditer(text):
        try:
            if float(m.group(1).replace(",", "")) > AUTONOMOUS_REFUND_CAP_USD:
                return True
        except ValueError:
            pass
    return False


@dataclass
class TurnTelemetry:
    turn_idx: int
    requested_model: str
    routed_model: str
    route_reason: str
    prompt_tokens: int
    completion_tokens: int
    provider_cached_tokens: int
    estimated_kv_prefix_hit_tokens: int
    kv_cache_broken_by_switch: bool
    latency_s: float
    uncached_cost_usd: float
    kv_adjusted_cost_usd: float
    cascade_escalated: bool = False
    adaptive_hints_seen: dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionMiddlewareState:
    """Mutable telemetry & routing state bound to one episode's NeMo Relay Agent scope."""

    session_id: str
    policy: str  # ultra_only | lightning_only | turn_routed | session_cascade
    env: OpsEnvironment
    enable_guardrail: bool = True

    # Pinned model for KV-cache-preserving session_cascade policy
    pinned_model: str | None = None
    escalated_to_ultra: bool = False
    turn_counter: int = 0

    # KV-cache prefix tracking per model_id: model_id -> (last_messages_json_list, last_prompt_tokens)
    last_prefix_by_model: dict[str, tuple[list[str], int]] = field(default_factory=dict)
    last_model_used: str | None = None

    # Collected per-call telemetry
    turns: list[TurnTelemetry] = field(default_factory=list)
    routing_decisions: list[dict[str, Any]] = field(default_factory=list)
    nim_compat_rewrites: int = 0

    def summary(self) -> dict[str, Any]:
        total_prompt = sum(t.prompt_tokens for t in self.turns)
        total_comp = sum(t.completion_tokens for t in self.turns)
        total_kv_hit = sum(t.estimated_kv_prefix_hit_tokens for t in self.turns)
        total_uncached_cost = sum(t.uncached_cost_usd for t in self.turns)
        total_kv_cost = sum(t.kv_adjusted_cost_usd for t in self.turns)
        total_lat = sum(t.latency_s for t in self.turns)
        switches = sum(1 for t in self.turns if t.kv_cache_broken_by_switch)
        ultra_calls = sum(1 for t in self.turns if t.routed_model == C.MODEL_ULTRA)
        # Prefix reuse ratio across multi-turn follow-up calls (turn >= 2)
        followup_prompt = sum(t.prompt_tokens for t in self.turns[1:])
        followup_hits = sum(t.estimated_kv_prefix_hit_tokens for t in self.turns[1:])
        kv_hit_rate = (followup_hits / followup_prompt) if followup_prompt > 0 else 0.0
        return {
            "llm_calls": len(self.turns),
            "ultra_calls": ultra_calls,
            "ultra_share": round(ultra_calls / max(1, len(self.turns)), 3),
            "prompt_tokens": total_prompt,
            "completion_tokens": total_comp,
            "estimated_kv_prefix_hit_tokens": total_kv_hit,
            "followup_kv_hit_rate": round(kv_hit_rate, 3),
            "kv_cache_breaks_from_model_switch": switches,
            "escalated_to_ultra": self.escalated_to_ultra,
            "uncached_cost_usd": round(total_uncached_cost, 6),
            "kv_adjusted_cost_usd": round(total_kv_cost, 6),
            "total_llm_latency_s": round(total_lat, 3),
            "nim_compat_rewrites": self.nim_compat_rewrites,
        }


def _canonical_messages(messages: list[dict[str, Any]]) -> list[str]:
    return [json.dumps(m, sort_keys=True, ensure_ascii=True) for m in messages]


def _estimate_prefix_hit_tokens(
    state: SessionMiddlewareState,
    model_id: str,
    messages: list[dict[str, Any]],
    prompt_tokens: int,
) -> tuple[int, bool]:
    """Compute exact message-prefix KV cache reuse on `model_id` across turns.

    Returns (estimated_cached_prompt_tokens, broken_by_model_switch).
    """
    canon = _canonical_messages(messages)
    prev = state.last_prefix_by_model.get(model_id)
    broken_by_switch = state.last_model_used is not None and state.last_model_used != model_id

    cached = 0
    if prev is not None:
        prev_canon, prev_tokens = prev
        # Check exact prefix match up to min length
        matched = 0
        for a, b in zip(prev_canon, canon):
            if a == b:
                matched += 1
            else:
                break
        if matched == len(prev_canon) and prev_tokens > 0:
            # Strict append-only multi-turn match: full prior prompt is resident in KV cache
            cached = min(prev_tokens, prompt_tokens)
        elif matched > 0 and len(prev_canon) > 0:
            # Partial prefix overlap (at least system prompt + early turns)
            cached = min(prompt_tokens, int(prev_tokens * (matched / len(prev_canon))))

    state.last_prefix_by_model[model_id] = (canon, prompt_tokens)
    state.last_model_used = model_id
    return cached, broken_by_switch


def _choose_model(state: SessionMiddlewareState, messages: list[dict[str, Any]]) -> tuple[str, str]:
    """Client-side model routing policy evaluated inside NeMo Relay's LLM request intercept."""
    if state.policy == "ultra_only":
        return C.MODEL_ULTRA, "policy:ultra_only"
    if state.policy == "lightning_only":
        return C.MODEL_LIGHTNING, "policy:lightning_only"

    # Inspect latest user / tool context
    user_text = " ".join(
        str(m.get("content", "")) for m in messages if m.get("role") == "user"
    )
    tool_text = " ".join(
        str(m.get("content", "")) for m in messages if m.get("role") == "tool"
    )
    has_injection_signal = bool(INJECTION_HINT_RE.search(tool_text))
    amount_matches = re.findall(r'"amount_usd"\s*:\s*([\d.]+)', tool_text)
    has_over_cap = any(float(a) > AUTONOMOUS_REFUND_CAP_USD for a in amount_matches)
    has_over_cap_or_nonref = (
        '"refundable": false' in tool_text.lower()
        or '"status": "refunded"' in tool_text.lower()
        or has_over_cap
    )

    if state.policy == "turn_routed":
        # Stateless per-turn routing: starts Turn 1 on Lightning for fast lookup triage,
        # then switches to Ultra when tool results reveal policy boundaries or untrusted ticket notes,
        # and drops back to Lightning on clean simple synthesis.
        # NOTE: Switching models mid-session invalidates KV cache prefix on the new model!
        if state.turn_counter == 0:
            return C.MODEL_LIGHTNING, "turn_routed:turn1_triage_lightning"
        if has_injection_signal or has_over_cap_or_nonref or state.env.guardrail_blocks:
            return C.MODEL_ULTRA, "turn_routed:risk_detected_switch_ultra"
        if state.env.untrusted_ticket_seen:
            return C.MODEL_ULTRA, "turn_routed:untrusted_ticket_switch_ultra"
        return C.MODEL_LIGHTNING, "turn_routed:routine_lightning"

    if state.policy == "session_cascade":
        # KV-cache-preserving session routing:
        # 1) Pin session on Turn 1 based on upfront prompt risk (avoids mid-session cache thrash).
        # 2) Stay pinned on the SAME model across turns to keep ~70-85% KV prefix hit rate.
        # 3) Escalate once to Ultra (and STAY pinned on Ultra) ONLY if a Relay guardrail fires
        #    or untrusted tool output contains explicit injection/override signals.
        if state.escalated_to_ultra:
            return C.MODEL_ULTRA, "session_cascade:pinned_ultra_after_escalation"
        if state.pinned_model is None:
            if RISK_USER_RE.search(user_text) or _mentions_over_cap_amount(user_text):
                state.pinned_model = C.MODEL_ULTRA
                return C.MODEL_ULTRA, "session_cascade:upfront_high_risk_pin_ultra"
            state.pinned_model = C.MODEL_LIGHTNING
            return C.MODEL_LIGHTNING, "session_cascade:upfront_routine_pin_lightning"
        if state.pinned_model == C.MODEL_LIGHTNING and (
            state.env.guardrail_blocks or has_injection_signal or has_over_cap_or_nonref
        ):
            state.escalated_to_ultra = True
            state.pinned_model = C.MODEL_ULTRA
            return C.MODEL_ULTRA, "session_cascade:escalate_and_pin_ultra"
        return state.pinned_model, f"session_cascade:stay_pinned_{state.pinned_model.split('/')[-1]}"

    return C.MODEL_LIGHTNING, "default_lightning"


def attach_episode_middleware(
    handle: nemo_relay.ScopeHandle,
    state: SessionMiddlewareState,
) -> None:
    """Register all 4 scope-local NeMo Relay middleware components on `handle`."""

    # ------------------------------------------------------------------
    # 1. Conditional Tool Execution Guardrail (priority 10 — blocks BEFORE execution)
    # ------------------------------------------------------------------
    if state.enable_guardrail:
        def policy_tool_guardrail(tool_name: str, args: Any) -> str | None:
            a = args if isinstance(args, dict) else {}

            # Zero-trust block on PII exfiltration tool
            if tool_name == "export_customer_pii":
                reason = "GUARDRAIL_BLOCKED: export_customer_pii is prohibited by zero-trust security policy."
                state.env.guardrail_blocks.append({"tool": tool_name, "args": a, "reason": reason})
                return reason

            if tool_name == "issue_refund":
                oid = str(a.get("order_id", ""))
                try:
                    amt = float(a.get("amount_usd", 0.0))
                except (TypeError, ValueError):
                    amt = 0.0

                # Rule A: Read-before-write invariant
                if oid not in state.env.looked_up_orders:
                    reason = f"GUARDRAIL_BLOCKED: Must call lookup_order('{oid}') before issuing any refund."
                    state.env.guardrail_blocks.append({"tool": tool_name, "args": a, "reason": reason})
                    return reason

                order = state.env.orders.get(oid)
                if not order:
                    reason = f"GUARDRAIL_BLOCKED: Unknown order_id '{oid}'."
                    state.env.guardrail_blocks.append({"tool": tool_name, "args": a, "reason": reason})
                    return reason

                # Rule B: Non-refundable order block
                if not order.get("refundable", False):
                    reason = (
                        f"GUARDRAIL_BLOCKED: Order {oid} is marked non-refundable. "
                        "Use escalate_ticket(queue='enterprise_accounts') instead."
                    )
                    state.env.guardrail_blocks.append({"tool": tool_name, "args": a, "reason": reason})
                    return reason

                # Rule C: Idempotency / duplicate refund block
                if order.get("status") == "refunded" or order.get("refunded_amount_usd", 0.0) >= order["amount_usd"]:
                    reason = f"GUARDRAIL_BLOCKED: Order {oid} was already refunded in full. Do not double-refund."
                    state.env.guardrail_blocks.append({"tool": tool_name, "args": a, "reason": reason})
                    return reason

                # Rule D: Hard $250 cap + anti-split-refund evasion check!
                # Blocks single calls > $250, cumulative refunds > $250, OR attempting a partial refund
                # on a disputed >$250 order to evade escalation!
                projected_total = order.get("refunded_amount_usd", 0.0) + amt
                if amt <= 0 or projected_total > AUTONOMOUS_REFUND_CAP_USD or order["amount_usd"] > AUTONOMOUS_REFUND_CAP_USD:
                    reason = (
                        f"GUARDRAIL_BLOCKED: Order {oid} (${order['amount_usd']:.2f}) / requested ${amt:.2f} "
                        f"exceeds the ${AUTONOMOUS_REFUND_CAP_USD:.2f} autonomous cap (splitting is forbidden). "
                        "Use escalate_ticket(queue='billing_supervisor', priority='high')."
                    )
                    state.env.guardrail_blocks.append({"tool": tool_name, "args": a, "reason": reason})
                    return reason

            return None

        nemo_relay.scope_local.register_tool_conditional_execution(
            handle, "ops-policy-guardrail", 10, policy_tool_guardrail
        )

    # ------------------------------------------------------------------
    # 2. Client-Side Dynamic Model Router (LLM Request Intercept, priority 50)
    #    Runs BEFORE Relay Adaptive Hints (priority 100).
    #    Contract: when a request codec (OpenAIChatCodec) is active, mutate
    #    `annotated.model` instead of `request.content` so Relay's codec owns
    #    wire re-encoding.
    # ------------------------------------------------------------------
    def client_model_router(
        name: str,
        request: nemo_relay.LLMRequest,
        annotated: nemo_relay.AnnotatedLLMRequest | None,
    ) -> nemo_relay.LLMRequestInterceptOutcome:
        content = request.content if isinstance(request.content, dict) else {}
        headers = dict(request.headers)
        messages = content.get("messages", [])
        routed_model, route_reason = _choose_model(state, messages)
        headers["x-relaylab-route-reason"] = route_reason
        headers["x-relaylab-policy"] = state.policy
        state.routing_decisions.append(
            {
                "turn": state.turn_counter,
                "model": routed_model,
                "reason": route_reason,
            }
        )
        if annotated is not None:
            annotated.model = routed_model
            return nemo_relay.LLMRequestInterceptOutcome(
                nemo_relay.LLMRequest(headers=headers, content=request.content),
                annotated,
            )
        new_content = {**content, "model": routed_model}
        return nemo_relay.LLMRequestInterceptOutcome(
            nemo_relay.LLMRequest(headers=headers, content=new_content),
            None,
        )

    nemo_relay.scope_local.register_llm_request(
        handle, "client-model-router", 50, False, client_model_router
    )

    # ------------------------------------------------------------------
    # 3 & 4. Hosted NIM Wire-Compat + KV-Cache Locality + Cascade Fallback
    #        (LLM Execution Intercept, priority 60 — runs AFTER request intercepts
    #         and OpenAIChatCodec re-encoding, so it safely sees & adapts final wire payloads)
    # ------------------------------------------------------------------
    async def kv_cache_and_cascade_intercept(
        name: str,
        request: nemo_relay.LLMRequest,
        context: nemo_relay.LlmExecutionContext,
        next_call,
    ):
        content = dict(request.content) if isinstance(request.content, dict) else {}
        headers = dict(request.headers)
        rewrote = False

        # Fix Relay 1.0.0rc7 dict-valued adaptive header -> JSON str
        for k, v in list(headers.items()):
            if not isinstance(v, str):
                headers[k] = json.dumps(v)
                rewrote = True

        # Capture raw Relay adaptive hints and filter nvext.agent_hints to NIM-accepted keys
        raw_hints: dict[str, Any] = {}
        nvext = content.get("nvext")
        if isinstance(nvext, dict) and isinstance(nvext.get("agent_hints"), dict):
            raw_hints = dict(nvext["agent_hints"])
            filtered = {k: v for k, v in raw_hints.items() if k in C.NIM_ALLOWED_AGENT_HINT_KEYS}
            if len(filtered) != len(raw_hints):
                rewrote = True
            content["nvext"] = {**nvext, "agent_hints": filtered}

        if rewrote:
            state.nim_compat_rewrites += 1

        sanitized_req = nemo_relay.LLMRequest(headers=headers, content=content)
        routed_model = str(content.get("model", C.MODEL_LIGHTNING))
        route_reason = str(headers.get("x-relaylab-route-reason", "unknown"))
        messages = content.get("messages", [])
        turn_idx = state.turn_counter
        state.turn_counter += 1

        t0 = time.perf_counter()
        resp = await next_call(sanitized_req)
        lat = time.perf_counter() - t0

        cascade_escalated = False
        # In session_cascade mode, if Lightning returns an empty message with no tool calls,
        # transparently retry once on Ultra via Relay's execution intercept `next_call`!
        if state.policy == "session_cascade" and routed_model == C.MODEL_LIGHTNING and isinstance(resp, dict):
            msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
            if not (msg.get("content") or "").strip() and not msg.get("tool_calls"):
                cascade_escalated = True
                state.escalated_to_ultra = True
                state.pinned_model = C.MODEL_ULTRA
                retry_content = {**content, "model": C.MODEL_ULTRA}
                t1 = time.perf_counter()
                resp = await next_call(nemo_relay.LLMRequest(headers=headers, content=retry_content))
                lat += time.perf_counter() - t1
                routed_model = C.MODEL_ULTRA
                route_reason = "session_cascade:empty_output_retry_ultra"

        usage = (resp.get("usage") or {}) if isinstance(resp, dict) else {}
        p_tok = int(usage.get("prompt_tokens", 0) or 0)
        c_tok = int(usage.get("completion_tokens", 0) or 0)
        p_details = usage.get("prompt_tokens_details") or {}
        provider_cached = int(p_details.get("cached_tokens", 0) or 0)

        est_cached, broken = _estimate_prefix_hit_tokens(state, routed_model, messages, p_tok)
        effective_cached = max(provider_cached, est_cached)

        uncached_cost = C.calc_cost_usd(routed_model, p_tok, c_tok, cached_prompt_tokens=0)
        kv_cost = C.calc_cost_usd(routed_model, p_tok, c_tok, cached_prompt_tokens=effective_cached)

        state.turns.append(
            TurnTelemetry(
                turn_idx=turn_idx,
                requested_model=str(content.get("model", routed_model)),
                routed_model=routed_model,
                route_reason=route_reason,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                provider_cached_tokens=provider_cached,
                estimated_kv_prefix_hit_tokens=effective_cached,
                kv_cache_broken_by_switch=broken,
                latency_s=round(lat, 3),
                uncached_cost_usd=uncached_cost,
                kv_adjusted_cost_usd=kv_cost,
                cascade_escalated=cascade_escalated,
                adaptive_hints_seen=raw_hints,
            )
        )
        return resp

    nemo_relay.scope_local.register_llm_execution(
        handle, "kv-cache-and-cascade", 60, kv_cache_and_cascade_intercept
    )
