from __future__ import annotations

from ..config import ModelSpec
from .base import Backend, BackendError, LogprobsUnavailable, ModelIdMismatch  # noqa: F401
from .laya import LayaBackend
from .mock import MockBackend
from .openai_compat import OpenAICompatBackend
from .perplexity import PerplexityBackend
from .typesafe import TypeSafeBackend

_BY_KIND = {"typesafe": TypeSafeBackend, "perplexity": PerplexityBackend,
            "openai": OpenAICompatBackend, "laya": LayaBackend}


def make_backend(spec: ModelSpec, mock: bool = False) -> Backend:
    # Mock records reuse the real model ID, so every --mock entry point MUST use cache_mock.sqlite, never cache.sqlite.
    return MockBackend(spec) if mock else _BY_KIND[spec.backend](spec)
