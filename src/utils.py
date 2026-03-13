"""Utility functions for neural-layer interactions and shared helpers.

This module defines the LLM wrapper interface. Implementations must preserve
the math/neural boundary by returning text or structured outputs without
mutating Ground Truth state.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import openai

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Container for LLM outputs and metadata."""

    content: str
    model: str
    retries: int
    fallback_used: bool


class LLMClient:
    """Wrapper for OpenAI-style completions with retry/fallback hooks.

    Concrete implementations should live here to keep neural calls isolated.
    """

    def __init__(
        self,
        model: str | None = None,
        timeout_seconds: int = 30,
        validator: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self.model = model or os.getenv("ARL_LLM_MODEL", "gpt-5.1")
        self.timeout_seconds = timeout_seconds
        self.validator = validator
        self._client = openai.OpenAI()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_retries: int = 2,
        json_mode: bool = False,  # Enables native JSON mode.
    ) -> LLMResponse:
        """Generate text from the LLM with optional retries and fallback.

        The method enforces math/neural separation by returning text and
        metadata only; callers decide how to apply outputs to Perceived State.
        """

        attempts = 0
        last_error: Optional[Exception] = None
        started = time.time()

        while attempts <= max_retries:
            attempts += 1
            try:
                content = self._completion(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    json_mode=json_mode,
                )
                if self.validator and not self.validator(content):
                    raise ValueError("LLM output failed validation.")
                return LLMResponse(
                    content=content,
                    model=self.model,
                    retries=attempts - 1,
                    fallback_used=False,
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.warning("LLM attempt %s failed: %s", attempts, exc)
                if attempts > max_retries:
                    break

        elapsed = time.time() - started
        logger.error(
            "LLM failed after %s attempts in %.2fs. Last error: %s",
            attempts,
            elapsed,
            last_error,
        )
        raise last_error or RuntimeError("LLM failed without specific error.")

    def _completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        """Low-level completion call isolated for testability."""

        # Configure response format for strict JSON output when requested.
        kwargs = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = self._client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            timeout=self.timeout_seconds,
            **kwargs,
        )
        message = response.choices[0].message.content
        if message is None:
            raise ValueError("LLM returned empty content.")
        return message.strip()
