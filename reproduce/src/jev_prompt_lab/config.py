"""Model registry, prices, env loading. Prices are USD per million tokens (plan, Nov 2026)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_env(path: Path | None = None) -> None:
    """Minimal .env loader (no dependency). Existing environment variables win."""
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.split(" #")[0].strip().strip('"').strip("'")
        if v and k.strip() not in os.environ:
            os.environ[k.strip()] = v


def data_dir() -> Path:
    d = os.environ.get("JPL_DATA_DIR")
    if not d:
        # Home dir, not %LOCALAPPDATA%: the Claude desktop app virtualises LOCALAPPDATA, so a cache
        # written from there is invisible to the user's own terminal. Also keeps SQLite out of OneDrive.
        d = str(Path.home() / ".jev-prompt-lab" / "data")
    p = Path(d)
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    backend: str            # typesafe | perplexity | openai | laya
    model_id: str
    price_in: float         # $/M input tokens
    price_out: float = 0.0  # $/M output tokens
    key_env: str | None = None
    check_returned_id: bool = False   # fail the run if the response reports a different ID
    images: bool = False
    box: bool = False


def models() -> dict[str, ModelSpec]:
    """Built lazily so env overrides (LLM_MODEL etc.) are picked up after load_env()."""
    return {
        "jev-1.13": ModelSpec("jev-1.13", "typesafe", "jev-1.13.0", 0.042, key_env="TYPESAFE_API_KEY",
                              check_returned_id=True, images=True),
        "jev-1.14": ModelSpec("jev-1.14", "typesafe", "jev-1.14.0", 0.042, key_env="TYPESAFE_API_KEY",
                              check_returned_id=True, images=True, box=True),
        # Perplexity echoes the name you sent, so the returned-ID check cannot apply.
        "decider": ModelSpec("decider", "perplexity", "pplx-decider-v1.2", 0.02, key_env="PERPLEXITY_API_KEY",
                             images=True),
        "decider-flash": ModelSpec("decider-flash", "perplexity", "pplx-decider-flash-v1.2", 0.01,
                                   key_env="PERPLEXITY_API_KEY", images=True),
        "llm": ModelSpec("llm", "openai", os.environ.get("LLM_MODEL", "gpt-6-luna"), 0.05, 0.25,
                         key_env="OPENAI_API_KEY"),
        "vlm": ModelSpec("vlm", "openai", os.environ.get("VLM_MODEL", ""), 0.125, 0.75,
                         key_env="VLM_API_KEY", images=True),
        "laya": ModelSpec("laya", "laya", "convaiinnovations/laya", 0.0),
    }


# Budget (USD). Plan: planned $90.69, ceiling $136.97, hard stop $150.
FREEZE_USD = float(os.environ.get("JPL_FREEZE_USD", 137))
HARD_STOP_USD = float(os.environ.get("JPL_HARD_STOP_USD", 150))

# Crude pre-send token estimate; S0 measures the real ratio and reports it.
CHARS_PER_TOKEN = 3.6


def estimate_image_tokens(w: int, h: int) -> int:
    """Third-party Jev formula from the plan: 2 * ceil(w/28) * ceil(h/28). Verify in S0."""
    import math
    return 2 * math.ceil(w / 28) * math.ceil(h / 28)
