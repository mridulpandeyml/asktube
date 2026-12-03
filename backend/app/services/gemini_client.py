"""Module 3: Google Gemini client (google-genai) with typed errors + retries.

Notes on the current Gemini 3 API (e.g. gemini-3.8-flash):
- ``temperature``/``top_p``/``top_k`` are deprecated sampling parameters
  (ignored, or rejected on newer models), so they are deliberately not sent.
- Reasoning is controlled with ``thinking_level`` (LOW/MEDIUM/HIGH).
- Thinking tokens count toward ``max_output_tokens``, so the budget is generous.

Resilience (Module 4): transient capacity failures (429/503, "overloaded",
"high demand", timeouts) are retried with exponential backoff + jitter, then
raised as ``GeminiOverloadedError`` (503). Non-transient failures become
``GeminiRequestError`` (502). If a secondary model is configured and the
primary stays overloaded, it is tried once as a fallback.
"""

from __future__ import annotations

import logging
import random
import time
from functools import lru_cache
from typing import Any

from ..config import get_settings
from ..exceptions import (
    GeminiNotConfiguredError,
    GeminiOverloadedError,
    GeminiRequestError,
)

logger = logging.getLogger(__name__)

DETAIL_MAX_CHARS = 500
_TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}
_TRANSIENT_MARKERS = (
    "unavailable",
    "overloaded",
    "rate limit",
    "rate_limit",
    "resource exhausted",
    "quota",
    "deadline",
    "timeout",
    "timed out",
    "temporarily",
    "high demand",
    "503",
    "429",
)


def _is_transient(exc: Exception) -> bool:
    """True for capacity/rate/timeouts (worth retrying), False for fatal errors."""
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in _TRANSIENT_HTTP_CODES:
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    message = str(exc).lower()
    return any(marker in message for marker in _TRANSIENT_MARKERS)


class GeminiClient:
    """Thin wrapper over ``google-genai``'s synchronous ``generate_content``."""

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        max_output_tokens: int = 8192,
        thinking_level: str = "",
        max_attempts: int = 3,
        retry_delay: float = 0.7,
        fallback_model: str = "",
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.thinking_level = thinking_level.strip().upper()
        self.max_attempts = max(1, int(max_attempts))
        self.retry_delay = float(retry_delay)
        self.fallback_model = (fallback_model or "").strip()
        self._client: Any = None  # created lazily (no network at construction)

    @property
    def client(self) -> Any:
        """The underlying ``genai.Client`` (built on first use)."""
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _build_config(self, system: str | None, max_output_tokens: int | None):
        from google.genai import types

        kwargs: dict[str, Any] = {
            "max_output_tokens": max_output_tokens or self.max_output_tokens,
        }
        if system:
            kwargs["system_instruction"] = system
        if self.thinking_level:
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=self.thinking_level
            )
        return types.GenerateContentConfig(**kwargs)

    def _backoff(self, attempt: int) -> float:
        """Exponential backoff with +/-25% jitter (seconds)."""
        base = self.retry_delay * (2 ** (attempt - 1))
        return base * random.uniform(0.75, 1.25)

    def _run(self, model: str, prompt: str, config: Any) -> str:
        """One completion with retries; returns text or raises a typed error."""
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self.client.models.generate_content(
                    model=model, contents=prompt, config=config
                )
                text = (response.text or "").strip()
                if not text:
                    raise GeminiRequestError(
                        "Gemini returned an empty response",
                        detail=f"model={model}",
                    )
                return text
            except GeminiRequestError:
                raise  # empty response / already typed: do not retry
            except Exception as exc:  # noqa: BLE001 - classified below
                transient = _is_transient(exc)
                logger.warning(
                    "Gemini %s attempt %d/%d failed (%s): %s",
                    model,
                    attempt,
                    self.max_attempts,
                    "transient" if transient else "fatal",
                    exc,
                )
                if not transient:
                    raise GeminiRequestError(
                        f"Gemini request failed for model {model!r}",
                        detail=str(exc)[:DETAIL_MAX_CHARS],
                    ) from exc
                if attempt == self.max_attempts:
                    raise GeminiOverloadedError(
                        "The Gemini model is temporarily overloaded; try again shortly.",
                        detail=str(exc)[:DETAIL_MAX_CHARS],
                    ) from exc
                time.sleep(self._backoff(attempt))
        raise GeminiRequestError(  # pragma: no cover - loop always returns/raises
            f"Gemini request failed for model {model!r}", detail="no attempts made"
        )

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        """Run one completion (with retries) and return the stripped text.

        Raises:
            GeminiOverloadedError: the model stayed rate-limited/overloaded.
            GeminiRequestError: any other API failure or empty/blocked response.
        """
        config = self._build_config(system, max_output_tokens)
        try:
            return self._run(self.model, prompt, config)
        except GeminiOverloadedError as primary:
            if self.fallback_model and self.fallback_model != self.model:
                logger.warning(
                    "Model %s overloaded; trying fallback %s once",
                    self.model,
                    self.fallback_model,
                )
                try:
                    return self._run(self.fallback_model, prompt, config)
                except GeminiOverloadedError:
                    raise primary  # keep the original overload error
            raise


@lru_cache
def get_gemini_client() -> GeminiClient:
    """Cached client built from settings.

    Raises:
        GeminiNotConfiguredError: while GEMINI_API_KEY is still the placeholder.
    """
    settings = get_settings()
    if not settings.gemini_configured:
        raise GeminiNotConfiguredError(
            "GEMINI_API_KEY is not configured",
            detail="Replace the placeholder value in .env with a real Google Gemini API key.",
        )
    return GeminiClient(
        settings.gemini_api_key,
        settings.gemini_model,
        max_output_tokens=settings.gemini_max_output_tokens,
        thinking_level=settings.gemini_thinking_level,
        max_attempts=settings.gemini_max_attempts,
        retry_delay=settings.gemini_retry_delay,
        fallback_model=settings.gemini_fallback_model,
    )


__all__ = ["GeminiClient", "get_gemini_client", "_is_transient"]
