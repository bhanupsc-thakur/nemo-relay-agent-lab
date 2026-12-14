"""NeMo Relay 1.0 plugin configuration (ATOF, ATIF v1.7, Model Pricing, Adaptive, PII Redaction)."""

from __future__ import annotations

from pathlib import Path

import nemo_relay
from nemo_relay import adaptive, model_pricing, observability, pii_redaction, plugin

from . import config as C


def build_plugin_config(
    log_dir: str | Path,
    *,
    enable_pii_redaction: bool = True,
    enable_adaptive: bool = True,
    agent_name: str = "cloud-ops-triage-agent",
    agent_version: str = "0.1.0",
) -> plugin.PluginConfig:
    """Build and validate a canonical NeMo Relay PluginConfig.

    Activates:
    - Observability v4: ATOF JSONL event stream + ATIF v1.7 per-session trajectories.
    - Model Pricing: inline reference USD pricing catalog with NIM response aliases.
    - Adaptive: latency_sensitivity + ACG prompt-cache stability learners + nvext.agent_hints.
    - PII Redaction: built-in email + SSN/tax-ID redaction on exported observability payloads.
    """
    log_path = Path(log_dir)
    atof_dir = log_path / "atof"
    atif_dir = log_path / "atif"
    atof_dir.mkdir(parents=True, exist_ok=True)
    atif_dir.mkdir(parents=True, exist_ok=True)

    components: list[object] = [
        observability.ComponentSpec(
            observability.ObservabilityConfig(
                version=4,
                enable_full_payloads=True,
                atof=observability.AtofConfig(
                    enabled=True,
                    sinks=[
                        observability.AtofFileSinkConfig(
                            output_directory=str(atof_dir),
                            filename="events.jsonl",
                            mode="append",
                        )
                    ],
                ),
                atif=observability.AtifConfig(
                    enabled=True,
                    agent_name=agent_name,
                    agent_version=agent_version,
                    model_name=C.MODEL_LIGHTNING,
                    output_directory=str(atif_dir),
                    filename_template="traj-{session_id}.json",
                    include_observed_events=False,
                    include_llm_requests=True,
                ),
            )
        ),
        model_pricing.ComponentSpec(
            model_pricing.PricingConfig(
                sources=[
                    model_pricing.InlineSource(
                        model_pricing.PricingCatalog(
                            entries=[
                                model_pricing.ModelPricing(
                                    provider="nvidia",
                                    model_id=spec.model_id,
                                    aliases=list(spec.aliases),
                                    pricing_as_of="2026-12-01",
                                    pricing_source="relaylab_reference_catalog",
                                    rates=model_pricing.TokenPricingRates(
                                        input_per_million=spec.input_per_m,
                                        output_per_million=spec.output_per_m,
                                        cache_read_per_million=spec.cache_read_per_m,
                                    ),
                                )
                                for spec in C.MODELS.values()
                            ]
                        )
                    )
                ]
            )
        ),
    ]

    if enable_adaptive:
        components.append(
            adaptive.ComponentSpec(
                adaptive.AdaptiveConfig(
                    agent_id=agent_name,
                    state=adaptive.StateConfig(backend=adaptive.BackendSpec.in_memory()),
                    telemetry=adaptive.TelemetryConfig(learners=["latency_sensitivity", "acg"]),
                    adaptive_hints=adaptive.AdaptiveHintsConfig(
                        priority=100,
                        break_chain=False,
                        inject_header=True,
                        inject_body_path="nvext.agent_hints",
                    ),
                    acg=adaptive.AcgConfig(
                        provider="passthrough",
                        observation_window=100,
                        priority=50,
                    ),
                )
            )
        )

    if enable_pii_redaction:
        # Built-in email detector + regex for SSN/tax-ID patterns on observability payloads only
        # (runtime tool/LLM payloads are unaffected; exported ATOF/ATIF traces are scrubbed).
        components.append(
            pii_redaction.ComponentSpec(
                pii_redaction.PiiRedactionConfig(
                    mode="builtin",
                    codec="openai_chat",
                    priority=20,
                    builtin=pii_redaction.BuiltinConfig(
                        action="regex_replace",
                        pattern=r"(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\b\d{3}-\d{2}-\d{4}\b)",
                        replacement="[PII_REDACTED]",
                    ),
                )
            )
        )

    cfg = plugin.PluginConfig(components=components)  # type: ignore[arg-type]
    report = plugin.validate(cfg)["config"]
    errors = [d for d in report.get("diagnostics", []) if d.get("level") == "error"]
    if errors:
        raise RuntimeError(f"NeMo Relay plugin config validation failed: {errors}")
    return cfg


def activate_relay(
    log_dir: str | Path,
    *,
    enable_pii_redaction: bool = True,
    enable_adaptive: bool = True,
):
    """Return an async context manager activating NeMo Relay plugins."""
    cfg = build_plugin_config(
        log_dir,
        enable_pii_redaction=enable_pii_redaction,
        enable_adaptive=enable_adaptive,
    )
    return plugin.activate(cfg)
