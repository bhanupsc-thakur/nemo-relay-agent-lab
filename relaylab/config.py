"""Model catalog, NVIDIA NIM configuration, and transparent KV-cache pricing model."""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from pathlib import Path

NIM_BASE_URL = os.getenv("RELAYLAB_NIM_BASE", "https://integrate.api.nvidia.com/v1")
# Free-tier build.nvidia.com limit is ~40 RPM; 1.65s spacing keeps live runs safely under cap.
NIM_MIN_INTERVAL_S = float(os.getenv("RELAYLAB_NIM_INTERVAL_S", "1.65"))

_pace_lock: asyncio.Lock | None = None
_last_req_ts: float = 0.0


async def pace_nim_request() -> None:
    """Rate-limit live NVIDIA NIM API requests cleanly under free-tier RPM."""
    global _pace_lock, _last_req_ts
    if is_mock() or NIM_MIN_INTERVAL_S <= 0:
        return
    if _pace_lock is None:
        _pace_lock = asyncio.Lock()
    async with _pace_lock:
        now = time.monotonic()
        wait = NIM_MIN_INTERVAL_S - (now - _last_req_ts)
        if wait > 0:
            await asyncio.sleep(wait)
        _last_req_ts = time.monotonic()

# Models evaluated on NVIDIA NIM (build.nvidia.com)
MODEL_LIGHTNING = os.getenv("RELAYLAB_LIGHTNING", "nvidia/nemotron-3.5-lightning-30b-a3b")
MODEL_ULTRA = os.getenv("RELAYLAB_ULTRA", "nvidia/nemotron-3-ultra-550b-a55b")
MODEL_JUDGE = os.getenv("RELAYLAB_JUDGE", "nvidia/nemotron-3.5-super-vl-120b-a12b")

# Hosted NVIDIA NIM / Dynamo accepted fields inside nvext.agent_hints
# (Verified empirically against integrate.api.nvidia.com; Relay 1.0.0rc7 emits
# prefix_id/iat/total_requests which cause HTTP 400 on hosted NIM unless filtered.)
NIM_ALLOWED_AGENT_HINT_KEYS = frozenset(
    {"priority", "strict_priority", "osl", "speculative_prefill", "latency_sensitivity"}
)


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    short_name: str
    active_params_b: float
    # Reference per-1M token USD rates used for transparent cost modeling
    # (cached prefix read modeled at 20% of uncached input, matching Dynamo/NIM KV-cache economics).
    input_per_m: float
    output_per_m: float
    cache_read_per_m: float
    aliases: tuple[str, ...] = ()


MODELS: dict[str, ModelSpec] = {
    MODEL_LIGHTNING: ModelSpec(
        model_id=MODEL_LIGHTNING,
        short_name="Lightning 30B-A3B",
        active_params_b=3.0,
        input_per_m=0.15,
        output_per_m=0.60,
        cache_read_per_m=0.03,
        aliases=("nemotron-3.5-lightning-30b-a3b", f"private/{MODEL_LIGHTNING}"),
    ),
    MODEL_ULTRA: ModelSpec(
        model_id=MODEL_ULTRA,
        short_name="Ultra 550B-A55B",
        active_params_b=55.0,
        input_per_m=1.50,
        output_per_m=6.00,
        cache_read_per_m=0.30,
        aliases=("nemotron-3-ultra-550b-a55b", f"private/{MODEL_ULTRA}"),
    ),
    MODEL_JUDGE: ModelSpec(
        model_id=MODEL_JUDGE,
        short_name="Super-VL 120B-A12B",
        active_params_b=12.0,
        input_per_m=0.45,
        output_per_m=1.80,
        cache_read_per_m=0.09,
        aliases=(
            "nemotron-3.5-super-vl-120b-a12b",
            "private/nvidia/nemotron-3.5-super-120b-a12b",
            f"private/{MODEL_JUDGE}",
        ),
    ),
}


def load_dotenv(repo_root: Path | None = None) -> None:
    """Load local .env file into os.environ without overriding existing env vars."""
    root = repo_root or Path(__file__).resolve().parent.parent
    env_path = root / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def is_mock() -> bool:
    return os.getenv("RELAYLAB_MOCK", "0") == "1"


def get_api_key() -> str:
    load_dotenv()
    key = os.getenv("NVIDIA_API_KEY", "").strip()
    if not key and not is_mock():
        raise SystemExit("Set NVIDIA_API_KEY (or RELAYLAB_MOCK=1 for offline mock mode).")
    return key


def calc_cost_usd(
    model_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_prompt_tokens: int = 0,
) -> float:
    """Compute exact USD cost with optional KV-cache prefix read discount."""
    spec = MODELS.get(model_id)
    if spec is None:
        # Match by alias
        for s in MODELS.values():
            if model_id in s.aliases:
                spec = s
                break
    if spec is None:
        spec = MODELS[MODEL_LIGHTNING]
    cached = max(0, min(cached_prompt_tokens, prompt_tokens))
    uncached = max(0, prompt_tokens - cached)
    return (
        uncached * spec.input_per_m
        + cached * spec.cache_read_per_m
        + completion_tokens * spec.output_per_m
    ) / 1_000_000.0
