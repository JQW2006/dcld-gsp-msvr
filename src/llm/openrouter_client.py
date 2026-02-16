"""OpenRouter client wrapper for structured multimodal calls."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openai import APIError, OpenAI

from .client_base import ChatResult
from ..config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    ProgressiveConfig,
    get_model_id,
    requires_reasoning_preservation,
)

logger = logging.getLogger(__name__)


class OpenRouterClient:
    def __init__(self, config: ProgressiveConfig):
        if not OPENROUTER_API_KEY:
            raise ValueError("OPENROUTER_API_KEY is not set")

        self.config = config
        self.model_id = get_model_id(config.model_choice)
        self.requires_reasoning = requires_reasoning_preservation(config.model_choice)
        self.client = OpenAI(
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL,
            default_headers={
                "HTTP-Referer": "https://dcld-gsp-msvr.local",
                "X-Title": "dcld-gsp-msvr",
            },
        )

    @staticmethod
    def _usage_to_dict(usage_obj: Any) -> Dict[str, Any]:
        if usage_obj is None:
            return {}
        if hasattr(usage_obj, "model_dump"):
            return usage_obj.model_dump()
        return {
            "prompt_tokens": getattr(usage_obj, "prompt_tokens", None),
            "completion_tokens": getattr(usage_obj, "completion_tokens", None),
            "total_tokens": getattr(usage_obj, "total_tokens", None),
        }

    @staticmethod
    def _is_retryable_provider_error_text(text: str) -> bool:
        t = (text or "").lower()
        retry_signals = [
            "user location is not supported",
            "not available in your region",
            "provider returned error",
            "failed_precondition",
            "no endpoints found",
        ]
        return any(s in t for s in retry_signals)

    def chat(self, messages: List[Dict[str, Any]], temperature: Optional[float] = None) -> ChatResult:
        kwargs: Dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens,
        }

        if self.requires_reasoning:
            reasoning_budget = min(max(self.config.max_tokens - 1024, 1024), 8000)
            kwargs["extra_body"] = {"reasoning": {"max_tokens": reasoning_budget}}

        last_error: Optional[Exception] = None
        for attempt in range(self.config.max_retries):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                if not getattr(resp, "choices", None):
                    err = getattr(resp, "error", None)
                    err_text = str(err) if err is not None else str(resp)
                    if self._is_retryable_provider_error_text(err_text):
                        last_error = RuntimeError(err_text)
                        sleep_s = min((attempt + 1) * 3, 20)
                        logger.warning(
                            "OpenRouter provider routing issue, retrying (%s/%s), wait=%ss, err=%s",
                            attempt + 1,
                            self.config.max_retries,
                            sleep_s,
                            err_text[:200],
                        )
                        time.sleep(sleep_s)
                        continue
                    raise RuntimeError(f"OpenRouter returned empty choices: {resp}")
                choice0 = resp.choices[0]
                message = getattr(choice0, "message", None)
                content = ""
                if message is not None:
                    content = getattr(message, "content", "") or ""
                else:
                    content = getattr(choice0, "text", "") or ""
                if isinstance(content, list):
                    # Some providers return a list of content blocks.
                    text_parts = []
                    for item in content:
                        if isinstance(item, dict):
                            text_parts.append(str(item.get("text", "")))
                        else:
                            text_parts.append(str(item))
                    content = "\n".join([p for p in text_parts if p])
                return ChatResult(
                    content=content,
                    usage=self._usage_to_dict(getattr(resp, "usage", None)),
                )
            except APIError as e:
                last_error = e
                e_text = str(e)
                if e.status_code in (429, 502, 503) or self._is_retryable_provider_error_text(e_text):
                    sleep_s = (attempt + 1) * 2
                    logger.warning(
                        "OpenRouter temporarily unavailable (status=%s), retry in %ss, err=%s",
                        e.status_code,
                        sleep_s,
                        e_text[:200],
                    )
                    time.sleep(sleep_s)
                    continue
                raise
            except RuntimeError as e:
                last_error = e
                if self._is_retryable_provider_error_text(str(e)):
                    sleep_s = min((attempt + 1) * 3, 20)
                    logger.warning(
                        "OpenRouter runtime provider error, retrying (%s/%s), wait=%ss, err=%s",
                        attempt + 1,
                        self.config.max_retries,
                        sleep_s,
                        str(e)[:200],
                    )
                    time.sleep(sleep_s)
                    continue
                raise
            except Exception as e:
                last_error = e
                e_text = str(e)
                # Fallback: provider may return truncated/non-JSON outputs.
                if ("jsondecodeerror" in e.__class__.__name__.lower()) or self._is_retryable_provider_error_text(e_text):
                    sleep_s = min((attempt + 1) * 3, 20)
                    logger.warning(
                        "OpenRouter abnormal response, retrying (%s/%s), wait=%ss, err=%s",
                        attempt + 1,
                        self.config.max_retries,
                        sleep_s,
                        e_text[:200],
                    )
                    time.sleep(sleep_s)
                    continue
                raise

        if last_error:
            raise last_error
        raise RuntimeError("Unknown OpenRouter error")
