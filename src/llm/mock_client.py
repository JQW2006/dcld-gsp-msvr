"""Mock LLM clients for deterministic tests and offline runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .client_base import ChatResult


@dataclass
class ScriptedLLMClient:
    """Return pre-scripted JSON responses in order."""

    responses: List[Dict[str, Any]]

    def chat(self, messages: List[Dict[str, Any]], temperature: Optional[float] = None) -> ChatResult:
        if not self.responses:
            raise RuntimeError("ScriptedLLMClient has no more responses.")
        payload = self.responses.pop(0)
        return ChatResult(content=json.dumps(payload, ensure_ascii=False), usage={})
