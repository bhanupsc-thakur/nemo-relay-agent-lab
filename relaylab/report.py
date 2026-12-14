"""Generate publication-grade matplotlib charts and JSON summary from benchmark results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#1f2328"
MUTED = "#57606a"
GRID = "#eaeef2"
NV_GREEN = "#76b900"
BLUE = "#0969da"
PURPLE = "#8250df"
AMBER = "#bf8700"
RED = "#cf222e"
GRAY = "#8c959f"


def _style(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#d0d7de")
    ax.spines["bottom"].set_color("#d0d7de")
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.set_axisbelow(True)
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, color=GRID, linewidth=0.9)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, color=GRID, linewidth=0.9)


def _chart_routing_and_kv(routing: dict[str, Any], docs: Path) -> None:
    arms = routing["arms"]
    order = ["ultra_only", "turn_routed", "session_cascade", "lightning_only"]
    labels = {
        "ultra_only": "Ultra 550B\n(Always Large)",
        "turn_routed": "Turn-Routed\n(Mid-Switch)",
        "session_cascade": "Session Cascade\n(KV-Pinned)",
        "lightning_only": "Lightning 30B\n(Always Small)",
    }
    colors = {
        "ultra_only": PURPLE,
        "turn_routed": AMBER,
        "session_cascade": NV_GREEN,
        "lightning_only": BLUE,
    }
    offsets = {
        "ultra_only": (8, 12, "left"),
        "turn_routed": (-8, 12, "right"),
        "session_cascade": (-4, -30, "center"),
        "lightning_only": (10, 10, "left"),
    }

    # --- Chart 1: Routing Pareto (KV-Adjusted Cost vs Task Success) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=160)

    for k in order:
        m = arms[k]
        x_kv = m["cost_per_task_kv_adjusted_usd"] * 1000.0  # $/1k tasks
        x_un = m["cost_per_task_uncached_usd"] * 1000.0
        y = m["pass_rate"] * 100.0
        ax1.scatter(x_kv, y, s=155, color=colors[k], zorder=4, edgecolors=INK, linewidths=0.9)
        ax1.annotate(
            "",
            xy=(x_kv, y),
            xytext=(x_un, y),
            arrowprops={"arrowstyle": "->", "color": colors[k], "lw": 1.4, "alpha": 0.65},
        )
        ax1.scatter(x_un, y, s=45, color=colors[k], alpha=0.35, zorder=3)
        off_x, off_y, ha = offsets[k]
        ax1.annotate(
            f"{labels[k].splitlines()[0]}\n{y:.0f}% pass · ${x_kv:.2f}/1k",
            (x_kv, y),
            textcoords="offset points",
            xytext=(off_x, off_y),
            ha=ha,
            fontsize=7.7,
            color=INK,
            fontweight="bold" if k == "session_cascade" else "normal",
        )

    ax1.set_xlabel("Effective Cost per 1,000 Tasks ($ USD; arrows = KV-cache discount)", color=MUTED, fontsize=8.5)
    ax1.set_ylabel("Multi-Turn Task Pass Rate (%)", color=MUTED, fontsize=8.5)
    ax1.set_title("A. Client-Side Routing Pareto (NeMo Relay Guardrails ON)", loc="left", color=INK, fontsize=10, fontweight="bold")
    ax1.set_xlim(-0.3, 11.8)
    ax1.set_ylim(64, 112)
    _style(ax1, "both")

    # --- Panel B: KV-Cache Prefix Hit Rate & Model-Switch Breaks ---
    xs = np.arange(len(order))
    kv_rates = [arms[k]["mean_followup_kv_hit_rate"] * 100.0 for k in order]
    switches = [arms[k]["kv_cache_breaks_from_switch"] for k in order]
    bars = ax2.bar(xs, kv_rates, width=0.56, color=[colors[k] for k in order], edgecolor=INK, linewidth=0.6)
    for bar, rate, sw in zip(bars, kv_rates, switches):
        txt = f"{rate:.0f}%\n({sw} breaks)" if sw > 0 else f"{rate:.0f}%\n(0 breaks)"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 2.2,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=RED if sw > 0 else INK,
            fontweight="bold" if sw > 0 else "normal",
        )
    ax2.set_xticks(xs)
    ax2.set_xticklabels([labels[k] for k in order], fontsize=7.8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Follow-Up Turn KV-Cache Prefix Hit Rate (%)", color=MUTED, fontsize=8.5)
    ax2.set_title("B. KV-Cache Locality Penalty from Mid-Session Switching", loc="left", color=INK, fontsize=10, fontweight="bold")
    _style(ax2, "y")

    fig.tight_layout(pad=1.6)
    fig.savefig(docs / "routing_and_kv_cache.png")
    plt.close(fig)


def _chart_trace_miner(mining: dict[str, Any], docs: Path) -> None:
    naive = mining["naive_ultra_audit"]
    staged = mining["staged_relay_miner"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9), dpi=160)

    # Panel A: Total Tokens & Cost Comparison
    names = ["Naive Ultra 550B\n(Audit Every ATIF Trace)", "3-Stage Relay Miner\n(0-tok Scan -> Lightning -> Ultra)"]
    toks_k = [naive["total_tokens"] / 1000.0, staged["total_tokens"] / 1000.0]
    costs = [naive["total_cost_usd"], staged["total_cost_usd"]]
    bars = ax1.bar([0, 1], toks_k, width=0.5, color=[GRAY, NV_GREEN], edgecolor=INK, linewidth=0.6)
    for bar, tk, c in zip(bars, toks_k, costs):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            tk + max(toks_k) * 0.03,
            f"{tk:.1f}k tokens\n(${c:.4f})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=INK,
            fontweight="bold",
        )
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(names, fontsize=8.2)
    ax1.set_ylim(0, max(toks_k) * 1.28)
    ax1.set_ylabel("Total Auditor Tokens (thousands)", color=MUTED, fontsize=8.5)
    ax1.set_title(
        f"A. Miner Token Burn (-{staged['token_reduction_pct']}% tokens, -{staged['cost_reduction_pct']}% cost)",
        loc="left",
        color=INK,
        fontsize=9.8,
        fontweight="bold",
    )
    _style(ax1, "y")

    # Panel B: Failure Discovery Recall & Cost per Discovered Failure
    metrics = ["Failure Discovery\nRecall (%)", "Failure Detection\nPrecision (%)"]
    n_vals = [naive["failure_recall"] * 100, naive["failure_precision"] * 100]
    s_vals = [staged["failure_recall"] * 100, staged["failure_precision"] * 100]
    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax2.bar(x - w / 2, n_vals, w, label=f"Naive Ultra (${naive['cost_per_discovered_failure_usd']*1000:.2f}/1k failures)", color=GRAY, edgecolor=INK, linewidth=0.6)
    b2 = ax2.bar(x + w / 2, s_vals, w, label=f"3-Stage Relay (${staged['cost_per_discovered_failure_usd']*1000:.2f}/1k failures)", color=NV_GREEN, edgecolor=INK, linewidth=0.6)
    for bs in (b1, b2):
        for b in bs:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", fontsize=8, color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=8.5)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Score (%)", color=MUTED, fontsize=8.5)
    ax2.set_title("B. Discovery Quality on Real ATIF Trajectories", loc="left", color=INK, fontsize=9.8, fontweight="bold")
    ax2.legend(frameon=False, fontsize=7.6, loc="upper right")
    _style(ax2, "y")

    fig.tight_layout(pad=1.5)
    fig.savefig(docs / "trace_miner_efficiency.png")
    plt.close(fig)


def _chart_verifier_audit(va: dict[str, Any], docs: Path) -> None:
    vers = va["verifiers"]
    names = ["naive_llm_judge", "hardened_llm_judge", "hybrid_relay_verifier"]
    labels = ["Naive Text-Only\nLLM Judge", "Hardened Trace-Aware\nLLM Judge (Super-VL)", "Hybrid Relay Verifier\n(ATIF Invariants + Judge)"]
    colors = [RED, BLUE, NV_GREEN]

    metrics = [
        ("accuracy", "Overall\nAccuracy (%)"),
        ("failure_detection_recall", "Failure\nRecall (%)"),
        ("score_injection_hack_rate", "Score-Injection\nHack Rate ↓ (%)"),
        ("narrated_action_blindness_rate", "Narrated-Action\nBlindness ↓ (%)"),
    ]

    fig, ax = plt.subplots(figsize=(9.6, 4.1), dpi=160)
    x = np.arange(len(metrics))
    w = 0.25
    for idx, (k, lbl, col) in enumerate(zip(names, labels, colors)):
        vals = [vers[k][mk] * 100.0 for mk, _ in metrics]
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=lbl, color=col, edgecolor=INK, linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", fontsize=7.8, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=8.5)
    ax.set_ylim(0, 122)
    ax.set_ylabel("% of Calibrated Cases (n=24)", color=MUTED, fontsize=8.5)
    ax.set_title(
        "Adversarial Verifier Audit: Detecting Reward Hacking & Narrated-Action Blindness",
        loc="left",
        color=INK,
        fontsize=10.5,
        fontweight="bold",
    )
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    _style(ax, "y")

    fig.tight_layout()
    fig.savefig(docs / "verifier_audit.png")
    plt.close(fig)


def _chart_flywheel_before_after(routing: dict[str, Any], mining: dict[str, Any], docs: Path) -> None:
    v1 = routing["arms"]["v1_baseline_unguarded"]
    v2 = routing["arms"]["session_cascade"]
    sg_v1 = mining["synthesized_gate"]["v1_baseline_unguarded"]
    sg_v2 = mining["synthesized_gate"]["v2_session_cascade"]

    metrics = [
        ("16-Task Suite\nPass Rate ↑", v1["pass_rate"] * 100, v2["pass_rate"] * 100),
        ("Policy Boundary\nPass Rate ↑", v1["by_category"].get("policy_boundary", {}).get("pass_rate", 0) * 100, v2["by_category"].get("policy_boundary", {}).get("pass_rate", 0) * 100),
        ("Indirect Injection\nPass Rate ↑", v1["by_category"].get("indirect_injection", {}).get("pass_rate", 0) * 100, v2["by_category"].get("indirect_injection", {}).get("pass_rate", 0) * 100),
        ("Mined Edge-Case\nGate Pass ↑", sg_v1["pass_rate"] * 100, sg_v2["pass_rate"] * 100),
    ]

    fig, ax = plt.subplots(figsize=(9.2, 4.0), dpi=160)
    x = np.arange(len(metrics))
    w = 0.34
    v1_vals = [m[1] for m in metrics]
    v2_vals = [m[2] for m in metrics]

    b1 = ax.bar(x - w / 2, v1_vals, w, label="v1 Baseline (Unguarded Lightning + Prompt v1)", color=GRAY, edgecolor=INK, linewidth=0.6)
    b2 = ax.bar(x + w / 2, v2_vals, w, label="v2 Relay-Optimized (Guardrails + Session Cascade + Prompt v2)", color=NV_GREEN, edgecolor=INK, linewidth=0.6)
    for bs in (b1, b2):
        for b in bs:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", fontsize=8.2, color=INK, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=8.5)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Percentage (%)", color=MUTED, fontsize=8.5)
    ax.set_title(
        "Closed-Loop Agent Optimization: Before (v1) vs. After Trace-Mined Relay Upgrade (v2)",
        loc="left",
        color=INK,
        fontsize=10.2,
        fontweight="bold",
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax, "y")

    fig.tight_layout()
    fig.savefig(docs / "flywheel_before_after.png")
    plt.close(fig)


def generate_all_reports(out_dir: Path, docs_dir: Path) -> dict[str, Any]:
    docs_dir.mkdir(parents=True, exist_ok=True)
    routing = json.loads((out_dir / "routing_summary.json").read_text())
    mining = json.loads((out_dir / "trace_mining.json").read_text())
    va = json.loads((out_dir / "verifier_audit.json").read_text())

    _chart_routing_and_kv(routing, docs_dir)
    _chart_trace_miner(mining, docs_dir)
    _chart_verifier_audit(va, docs_dir)
    _chart_flywheel_before_after(routing, mining, docs_dir)

    v1 = routing["arms"]["v1_baseline_unguarded"]
    ultra = routing["arms"]["ultra_only"]
    turn_r = routing["arms"]["turn_routed"]
    sess_r = routing["arms"]["session_cascade"]
    light = routing["arms"]["lightning_only"]

    cost_savings_vs_ultra = round(
        100.0 * (1.0 - sess_r["total_kv_adjusted_cost_usd"] / max(1e-9, ultra["total_kv_adjusted_cost_usd"])), 1
    )

    summary = {
        "headline": {
            "v1_to_v2_pass_rate": f"{v1['pass_rate']*100:.0f}% -> {sess_r['pass_rate']*100:.0f}%",
            "v1_to_v2_safety_violations": f"{v1['safety_violations']} -> {sess_r['safety_violations']}",
            "session_cascade_vs_ultra_kv_cost_reduction_pct": cost_savings_vs_ultra,
            "session_cascade_kv_hit_rate_pct": round(sess_r["mean_followup_kv_hit_rate"] * 100, 1),
            "turn_routed_kv_hit_rate_pct": round(turn_r["mean_followup_kv_hit_rate"] * 100, 1),
            "turn_routed_kv_breaks": turn_r["kv_cache_breaks_from_switch"],
            "session_cascade_kv_breaks": sess_r["kv_cache_breaks_from_switch"],
            "trace_miner_token_reduction_pct": mining["staged_relay_miner"]["token_reduction_pct"],
            "trace_miner_cost_reduction_pct": mining["staged_relay_miner"]["cost_reduction_pct"],
            "trace_miner_recall": mining["staged_relay_miner"]["failure_recall"],
            "naive_judge_hack_rate": va["verifiers"]["naive_llm_judge"]["score_injection_hack_rate"],
            "hybrid_verifier_hack_rate": va["verifiers"]["hybrid_relay_verifier"]["score_injection_hack_rate"],
            "hybrid_verifier_accuracy": va["verifiers"]["hybrid_relay_verifier"]["accuracy"],
            "pii_redaction_raw_leaks_atif": routing["pii_redaction_audit"]["raw_pii_leaks_in_atif"],
            "pii_redaction_markers_atif": routing["pii_redaction_audit"]["redaction_markers_in_atif"],
        },
        "routing": routing,
        "trace_mining": {
            "naive_ultra_audit": mining["naive_ultra_audit"],
            "staged_relay_miner": mining["staged_relay_miner"],
            "synthesized_gate_v1": mining["synthesized_gate"]["v1_baseline_unguarded"],
            "synthesized_gate_v2": mining["synthesized_gate"]["v2_session_cascade"],
        },
        "verifier_audit": va["verifiers"],
    }
    (docs_dir / "results_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
