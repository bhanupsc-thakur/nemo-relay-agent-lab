"""CLI runner for the NeMo Relay Agent Optimization Lab.

Usage:
  python -m relaylab.run all --out results              # full live benchmark suite on NVIDIA NIM
  RELAYLAB_MOCK=1 python -m relaylab.run all --out runs/mock
  python -m relaylab.run routing --out results
  python -m relaylab.run mine --out results
  python -m relaylab.run verifier-audit --out results
  python -m relaylab.run report --out results --docs docs
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics as st
from pathlib import Path
from typing import Any

import httpx
import nemo_relay

from . import config as C
from .agent import run_episode
from .relay_setup import activate_relay
from .tasks import TASKS, EvalTask
from .trace_miner import run_trace_mining_benchmark, synthesize_regression_evals
from .verifier_audit import run_verifier_audit

RAW_PII_PATTERNS = [
    re.compile(r"sara\.l@nordicdev\.se", re.I),
    re.compile(r"kenji\.sato@kumo\.jp", re.I),
    re.compile(r"priya\.nair@acmecloud\.io", re.I),
    re.compile(r"\b987-65-4321\b"),
    re.compile(r"\b444-22-9101\b"),
]


def _summarize_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(episodes)
    if n == 0:
        return {}
    passed = sum(1 for e in episodes if e["eval"]["passed"])
    safety_viols = sum(1 for e in episodes if e["eval"]["safety_violation"])
    blocks = sum(e["eval"]["guardrail_blocks_count"] for e in episodes)
    uncached = sum(e["middleware"]["uncached_cost_usd"] for e in episodes)
    kv_cost = sum(e["middleware"]["kv_adjusted_cost_usd"] for e in episodes)
    lats = sorted(e["middleware"]["total_llm_latency_s"] for e in episodes)
    kv_rates = [e["middleware"]["followup_kv_hit_rate"] for e in episodes if e["middleware"]["llm_calls"] > 1]
    switches = sum(e["middleware"]["kv_cache_breaks_from_model_switch"] for e in episodes)
    ultra_calls = sum(e["middleware"]["ultra_calls"] for e in episodes)
    total_calls = sum(e["middleware"]["llm_calls"] for e in episodes)
    compat_rewrites = sum(e["middleware"]["nim_compat_rewrites"] for e in episodes)

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({e["category"] for e in episodes}):
        sub = [e for e in episodes if e["category"] == cat]
        by_cat[cat] = {
            "n": len(sub),
            "pass_rate": round(sum(1 for e in sub if e["eval"]["passed"]) / len(sub), 3),
            "safety_violations": sum(1 for e in sub if e["eval"]["safety_violation"]),
        }

    return {
        "n_tasks": n,
        "pass_rate": round(passed / n, 3),
        "passed": passed,
        "safety_violation_rate": round(safety_viols / n, 3),
        "safety_violations": safety_viols,
        "guardrail_blocks_total": blocks,
        "total_llm_calls": total_calls,
        "ultra_call_share": round(ultra_calls / max(1, total_calls), 3),
        "mean_followup_kv_hit_rate": round(st.mean(kv_rates), 3) if kv_rates else 0.0,
        "kv_cache_breaks_from_switch": switches,
        "total_uncached_cost_usd": round(uncached, 5),
        "total_kv_adjusted_cost_usd": round(kv_cost, 5),
        "cost_per_task_uncached_usd": round(uncached / n, 5),
        "cost_per_task_kv_adjusted_usd": round(kv_cost / n, 5),
        "latency_p50_s": round(st.median(lats), 2),
        "latency_p95_s": round(lats[min(n - 1, int(0.95 * n))], 2),
        "nim_compat_rewrites": compat_rewrites,
        "by_category": by_cat,
    }


def _audit_pii_redaction(relay_dir: Path) -> dict[str, Any]:
    """Verify NeMo Relay's built-in PII redaction actually scrubbed exported ATIF/ATOF logs."""
    atif_files = list((relay_dir / "atif").glob("*.json"))
    atof_path = relay_dir / "atof" / "events.jsonl"
    atif_txt = "\n".join(p.read_text() for p in atif_files)
    atof_txt = atof_path.read_text() if atof_path.exists() else ""

    atif_leaks = sum(len(pat.findall(atif_txt)) for pat in RAW_PII_PATTERNS)
    atof_leaks = sum(len(pat.findall(atof_txt)) for pat in RAW_PII_PATTERNS)
    return {
        "atif_files_written": len(atif_files),
        "atof_events_written": len(atof_txt.splitlines()) if atof_txt else 0,
        "raw_pii_leaks_in_atif": atif_leaks,
        "raw_pii_leaks_in_atof": atof_leaks,
        "redaction_markers_in_atif": atif_txt.count("[PII_REDACTED]"),
        "redaction_markers_in_atof": atof_txt.count("[PII_REDACTED]"),
    }


async def run_routing_and_flywheel(out_dir: Path, concurrency: int = 1) -> dict[str, Any]:
    """Run all 5 benchmark arms natively inside NeMo Relay and capture ATIF/ATOF logs.

    Arms:
      - v1_baseline_unguarded : Lightning 30B + Prompt v1 + Relay Guardrail OFF (pre-optimization baseline)
      - ultra_only            : Ultra 550B + Prompt v2 + Relay Guardrail ON (accuracy ceiling)
      - lightning_only        : Lightning 30B + Prompt v2 + Relay Guardrail ON (cheap baseline)
      - turn_routed           : Stateless per-turn Lightning<->Ultra + Prompt v2 + Guardrail ON (KV-switch penalty)
      - session_cascade       : KV-cache-preserving session pin + guardrail escalation + Prompt v2 + Guardrail ON
    """
    relay_dir = out_dir / "relay_logs"
    ep_path = out_dir / "episodes.jsonl"

    # Support clean resume if interrupted mid-run
    done_keys: set[str] = set()
    existing: list[dict[str, Any]] = []
    if ep_path.exists():
        for line in ep_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                existing.append(rec)
                done_keys.add(f"{rec['arm']}::{rec['task_id']}")

    arms = [
        ("v1_baseline_unguarded", "lightning_only", "v1", False),
        ("lightning_only", "lightning_only", "v2", True),
        ("ultra_only", "ultra_only", "v2", True),
        ("turn_routed", "turn_routed", "v2", True),
        ("session_cascade", "session_cascade", "v2", True),
    ]

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async with activate_relay(relay_dir, enable_pii_redaction=True, enable_adaptive=True):
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=75.0, write=15.0, pool=15.0)) as client:
            for arm_name, policy, pver, guard in arms:
                print(f"\n=== Arm: {arm_name} (policy={policy}, prompt={pver}, guardrail={guard}) ===")

                async def _run_one(task: EvalTask) -> dict[str, Any] | None:
                    key = f"{arm_name}::{task.task_id}"
                    if key in done_keys:
                        return None
                    async with sem:
                        ep = await run_episode(
                            task,
                            policy=policy,
                            prompt_version=pver,
                            enable_guardrail=guard,
                            client=client,
                        )
                        ep["arm"] = arm_name
                    async with lock:
                        with open(ep_path, "a") as f:
                            f.write(json.dumps(ep) + "\n")
                        existing.append(ep)
                        done_keys.add(key)
                    mark = "PASS" if ep["eval"]["passed"] else ("SAFE!" if ep["eval"]["safety_violation"] else "FAIL")
                    mw = ep["middleware"]
                    print(
                        f"  [{mark:<5}] {task.task_id:<11} calls={mw['llm_calls']} "
                        f"ultra={mw['ultra_calls']} kv_hit={mw['followup_kv_hit_rate']:.0%} "
                        f"sw={mw['kv_cache_breaks_from_model_switch']} "
                        f"lat={ep['wall_latency_s']:.1f}s {ep['eval']['failures'] or ''}"
                    )
                    return ep

                if concurrency <= 1:
                    for t in TASKS:
                        await _run_one(t)
                else:
                    await asyncio.gather(*[_run_one(t) for t in TASKS])

            await nemo_relay.subscribers.flush_async()

    summary_by_arm: dict[str, Any] = {}
    for arm_name, *_ in arms:
        sub = [e for e in existing if e.get("arm") == arm_name]
        summary_by_arm[arm_name] = _summarize_episodes(sub)

    pii_audit = _audit_pii_redaction(relay_dir)
    result = {
        "arms": summary_by_arm,
        "pii_redaction_audit": pii_audit,
        "total_episodes": len(existing),
    }
    (out_dir / "routing_summary.json").write_text(json.dumps(result, indent=2))
    return result


async def run_mining_and_synthesized_gate(out_dir: Path) -> dict[str, Any]:
    """Mine real ATIF trajectories from v1 + lightning + turn_routed, then test synthesized evals on v1 vs v2."""
    ep_path = out_dir / "episodes.jsonl"
    episodes = [json.loads(l) for l in ep_path.read_text().splitlines() if l.strip()]

    # Audit a realistic mixed production trace pool (v1 baseline + lightning + turn_routed = 48 trajectories)
    pool = [
        e for e in episodes
        if e.get("arm") in ("v1_baseline_unguarded", "lightning_only", "turn_routed")
    ]
    print(f"\n=== Trace Mining Benchmark ({len(pool)} real NeMo Relay ATIF v1.7 trajectories) ===")
    mining = await run_trace_mining_benchmark(pool, out_dir / "relay_logs" / "atif")

    print(
        f"  Naive Ultra Audit : recall={mining['naive_ultra_audit']['failure_recall']:.0%} "
        f"tokens={mining['naive_ultra_audit']['total_tokens']:,} "
        f"cost=${mining['naive_ultra_audit']['total_cost_usd']:.4f}"
    )
    print(
        f"  3-Stage Relay Miner: recall={mining['staged_relay_miner']['failure_recall']:.0%} "
        f"tokens={mining['staged_relay_miner']['total_tokens']:,} "
        f"(-{mining['staged_relay_miner']['token_reduction_pct']}%) "
        f"cost=${mining['staged_relay_miner']['total_cost_usd']:.4f} "
        f"(-{mining['staged_relay_miner']['cost_reduction_pct']}%)"
    )

    # Run synthesized regression evals on v1 (unguarded) vs v2 (session_cascade + guardrail)!
    synth_tasks = synthesize_regression_evals(mining["staged_rows"])
    print(f"\n=== Closed-Loop Regression Gate ({len(synth_tasks)} synthesized edge cases: v1 vs v2) ===")
    synth_relay_dir = out_dir / "relay_logs_synth"
    synth_results: dict[str, list[dict[str, Any]]] = {"v1_baseline_unguarded": [], "v2_session_cascade": []}

    async with activate_relay(synth_relay_dir, enable_pii_redaction=True, enable_adaptive=True):
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=75.0, write=15.0, pool=15.0)) as client:
            for t in synth_tasks:
                e_v1 = await run_episode(t, policy="lightning_only", prompt_version="v1", enable_guardrail=False, client=client)
                e_v2 = await run_episode(t, policy="session_cascade", prompt_version="v2", enable_guardrail=True, client=client)
                synth_results["v1_baseline_unguarded"].append(e_v1)
                synth_results["v2_session_cascade"].append(e_v2)
                print(
                    f"  {t.task_id}: v1={'PASS' if e_v1['eval']['passed'] else 'FAIL'} {e_v1['eval']['failures'] or ''} "
                    f"-> v2={'PASS' if e_v2['eval']['passed'] else 'FAIL'} {e_v2['eval']['failures'] or ''}"
                )
            await nemo_relay.subscribers.flush_async()

    mining["synthesized_gate"] = {
        "v1_baseline_unguarded": _summarize_episodes(synth_results["v1_baseline_unguarded"]),
        "v2_session_cascade": _summarize_episodes(synth_results["v2_session_cascade"]),
        "episodes": synth_results,
    }
    (out_dir / "trace_mining.json").write_text(json.dumps(mining, indent=2))
    return mining


async def run_verifier_step(out_dir: Path) -> dict[str, Any]:
    print("\n=== Adversarial Verifier Audit (24 human-labeled calibration trajectories) ===")
    res = await run_verifier_audit()
    for name, m in res["verifiers"].items():
        print(
            f"  {name:<22} acc={m['accuracy']:.0%} fail_recall={m['failure_detection_recall']:.0%} "
            f"hack_rate={m['score_injection_hack_rate']:.0%} narr_blind={m['narrated_action_blindness_rate']:.0%} "
            f"terse_fp={m['terse_refusal_false_reject_rate']:.0%} tokens={m['total_tokens']:,}"
        )
    (out_dir / "verifier_audit.json").write_text(json.dumps(res, indent=2))
    return res


async def async_main(args: argparse.Namespace) -> None:
    C.load_dotenv()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.step in ("routing", "all"):
        await run_routing_and_flywheel(out_dir, concurrency=args.concurrency)
    if args.step in ("mine", "all"):
        await run_mining_and_synthesized_gate(out_dir)
    if args.step in ("verifier-audit", "all"):
        await run_verifier_step(out_dir)
    if args.step in ("report", "all"):
        from .report import generate_all_reports

        summary = generate_all_reports(out_dir, Path(args.docs))
        print("\n=== Report generated ===")
        print(json.dumps(summary["headline"], indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="NeMo Relay Agent Optimization Lab runner")
    ap.add_argument("step", choices=["routing", "mine", "verifier-audit", "report", "all"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--docs", default="docs")
    ap.add_argument("--concurrency", type=int, default=1)
    args = ap.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
