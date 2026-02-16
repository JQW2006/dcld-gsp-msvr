"""LLM client factory."""

from __future__ import annotations

from ..config import ProgressiveConfig
from .openrouter_client import OpenRouterClient
from .replay_client import ReplayLLMClient


def build_llm_client(config: ProgressiveConfig):
    backend = (config.llm_backend or "openrouter").lower()
    if backend == "openrouter":
        return OpenRouterClient(config)
    if backend == "replay":
        if not config.replay_path:
            raise ValueError("llm_backend=replay requires replay_path")
        return ReplayLLMClient.from_path(config.replay_path)
    raise ValueError(f"Unsupported llm_backend: {backend}")
