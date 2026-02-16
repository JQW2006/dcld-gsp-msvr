"""Utilities for robust JSON extraction from model outputs."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional


_JSON_BLOCK_RE = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> Dict[str, Any]:
    """Extract the first valid JSON object from free-form text."""
    text = (text or "").strip()
    if not text:
        raise ValueError("Empty model output")

    match = _JSON_BLOCK_RE.search(text)
    if match:
        candidate = match.group(1).strip()
        return json.loads(candidate)

    # Direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: find first {...} block
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        return json.loads(candidate)

    raise ValueError(f"No JSON object found in output: {text[:200]}")


def try_get_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {}


def try_get_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    return []


def try_get_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def try_get_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip().replace("%", "")
        try:
            return float(s)
        except ValueError:
            return default
    return default
