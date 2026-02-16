"""Base LLM client types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol


@dataclass
class ChatResult:
    content: str
    usage: Dict[str, Any]


class BaseLLMClient(Protocol):
    def chat(self, messages: List[Dict[str, Any]], temperature: Optional[float] = None) -> ChatResult:
        ...
