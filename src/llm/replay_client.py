"""Replay LLM responses from a JSON/JSONL file for reproducibility."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .client_base import ChatResult


@dataclass
class ReplayLLMClient:
    responses: List[Dict[str, Any]]

    @classmethod
    def from_path(cls, path: str) -> "ReplayLLMClient":
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Replay file not found: {file_path}")
        if file_path.suffix.lower() == ".jsonl":
            records: List[Dict[str, Any]] = []
            with file_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    records.append(json.loads(line))
        else:
            records = json.loads(file_path.read_text(encoding="utf-8"))
            if isinstance(records, dict):
                records = records.get("responses", [])
        if not isinstance(records, list):
            raise ValueError("Replay file must contain a list of response objects")
        return cls(responses=records)

    def chat(self, messages: List[Dict[str, Any]], temperature: Optional[float] = None) -> ChatResult:
        if not self.responses:
            raise RuntimeError("ReplayLLMClient has no more responses.")
        record = self.responses.pop(0)
        content = record.get("content") or record.get("response") or record.get("text")
        if content is None:
            content = json.dumps(record, ensure_ascii=False)
        usage = record.get("usage", {}) if isinstance(record, dict) else {}
        return ChatResult(content=str(content), usage=usage)
