"""Utility helpers for the GSP+MSVR reasoning pipeline."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from ..config import LABEL_SET
from ..llm.json_parser import try_get_float


def normalize_posterior(raw: Dict[str, Any]) -> Dict[str, float]:
    posterior: Dict[str, float] = {k: 0.0 for k in LABEL_SET}
    for label in LABEL_SET:
        value = try_get_float(raw.get(label, 0.0), 0.0)
        if value > 1.0:
            value = value / 100.0
        posterior[label] = max(value, 0.0)

    total = sum(posterior.values())
    if total <= 0:
        return {k: 1.0 / len(LABEL_SET) for k in LABEL_SET}
    return {k: v / total for k, v in posterior.items()}


def confidence_level(conf: float) -> str:
    if conf >= 0.8:
        return "high"
    if conf >= 0.6:
        return "medium"
    return "low"


def normalize_diagnosis(name: str, posterior: Dict[str, float]) -> str:
    candidate = (name or "").strip().upper()
    if candidate in LABEL_SET:
        return candidate
    return max(posterior.items(), key=lambda x: x[1])[0]


def safe_indices(raw_indices: List[Any], max_slice: int, max_pick: int, history: List[int]) -> List[int]:
    picked: List[int] = []
    seen = set()

    for val in raw_indices:
        try:
            idx = int(val)
        except (TypeError, ValueError):
            continue
        idx = max(0, min(max_slice, idx))
        if idx in seen:
            continue
        seen.add(idx)
        picked.append(idx)

    fresh = [i for i in picked if i not in history]
    replay = [i for i in picked if i in history]
    ordered = (fresh + replay)[:max_pick]
    used = set(ordered)

    anchors = [0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9]
    for ratio in anchors:
        if len(ordered) >= max_pick:
            break
        idx = int(max_slice * ratio)
        if idx in used or idx in history:
            continue
        ordered.append(idx)
        used.add(idx)

    for base in list(ordered):
        if len(ordered) >= max_pick:
            break
        for delta in (6, -6, 12, -12):
            if len(ordered) >= max_pick:
                break
            idx = max(0, min(max_slice, base + delta))
            if idx in used:
                continue
            ordered.append(idx)
            used.add(idx)

    if len(ordered) < max_pick:
        for idx in np.linspace(0, max_slice, num=max_pick * 3, dtype=int):
            if len(ordered) >= max_pick:
                break
            idx_i = int(idx)
            if idx_i in used:
                continue
            ordered.append(idx_i)
            used.add(idx_i)

    return ordered[:max_pick]

