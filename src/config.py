"""Global configuration for dcld-gsp-msvr backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = Path(os.getenv("DCLD_DATA_ROOT", str(PROJECT_ROOT / "data")))
CASE_LABELS_CSV = Path(os.getenv("DCLD_CASE_LABELS", str(DATA_ROOT / "case_labels.csv")))
CT_DIR = Path(os.getenv("DCLD_CT_DIR", str(DATA_ROOT / "ct")))
LABELMASK_DIR = Path(os.getenv("DCLD_LABELMASK_DIR", str(DATA_ROOT / "labelmask")))

RUNS_DIR = PROJECT_ROOT / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

LABEL_SET = ("BHD", "LAM", "PLCH", "LIP")

SUPPORTED_MODELS: Dict[str, Dict[str, Any]] = {
    "gemini_2_5_pro": {
        "name": "Gemini 2.5 Pro",
        "model_id": "google/gemini-2.5-pro",
        "requires_reasoning_preservation": False,
    },
    "gemini_2_5_flash": {
        "name": "Gemini 2.5 Flash",
        "model_id": "google/gemini-2.5-flash-preview-09-2025",
        "requires_reasoning_preservation": False,
    },
    "gemini_3_pro": {
        "name": "Gemini 3 Pro Preview",
        "model_id": "google/gemini-3-pro-preview",
        "requires_reasoning_preservation": False,
    },
    "gemini_3_flash": {
        "name": "Gemini 3 Flash Preview",
        "model_id": "google/gemini-3-flash-preview",
        "requires_reasoning_preservation": False,
    },
    "gpt_4_1": {
        "name": "GPT-4.1",
        "model_id": "openai/gpt-4.1",
        "requires_reasoning_preservation": False,
    },
    "gpt_5_2": {
        "name": "GPT-5.2",
        "model_id": "openai/gpt-5.2",
        "requires_reasoning_preservation": True,
    },
    "claude_sonnet_4_5": {
        "name": "Claude Sonnet 4.5",
        "model_id": "anthropic/claude-sonnet-4.5",
        "requires_reasoning_preservation": True,
    },
    "claude_opus_4_5": {
        "name": "Claude Opus 4.5",
        "model_id": "anthropic/claude-opus-4.5",
        "requires_reasoning_preservation": True,
    },
    "grok_4_fast": {
        "name": "Grok 4 Fast",
        "model_id": "x-ai/grok-4-fast",
        "requires_reasoning_preservation": True,
    },
    "qwen3_vl_235b": {
        "name": "Qwen3 VL 235B A22B Thinking",
        "model_id": "qwen/qwen3-vl-235b-a22b-thinking",
        "requires_reasoning_preservation": False,
    },
    "qwen3_vl_30b": {
        "name": "Qwen3 VL 30B A3B Thinking",
        "model_id": "qwen/qwen3-vl-30b-a3b-thinking",
        "requires_reasoning_preservation": False,
    },
}
DEFAULT_MODEL = "gemini_3_flash"


@dataclass
class ProgressiveConfig:
    model_choice: str = DEFAULT_MODEL
    temperature: float = 0.1
    max_tokens: int = 4096
    max_slices_per_round: int = 4
    max_rounds: int = 2
    confidence_threshold: float = 0.9
    max_retries: int = 8
    llm_backend: str = "openrouter"  # openrouter | replay
    replay_path: str = ""
    seed: int = 42


def get_model_id(model_choice: str) -> str:
    if model_choice not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {model_choice}. Available: {list(SUPPORTED_MODELS)}")
    return SUPPORTED_MODELS[model_choice]["model_id"]


def requires_reasoning_preservation(model_choice: str) -> bool:
    if model_choice not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {model_choice}. Available: {list(SUPPORTED_MODELS)}")
    return bool(SUPPORTED_MODELS[model_choice].get("requires_reasoning_preservation", False))
