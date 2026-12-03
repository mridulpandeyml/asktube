"""Tests for the Gemini client wrapper (no network: the SDK client is faked)."""

from types import SimpleNamespace

import pytest

from backend.app.config import Settings
from backend.app.exceptions import (
    GeminiNotConfiguredError,
    GeminiOverloadedError,
    GeminiRequestError,
)
from backend.app.services import gemini_client
from backend.app.services.gemini_client import GeminiClient, _is_transient

PLACEHOLDER_KEY = "your-gemini-api-key-here"


class ApiError(Exception):
    """Mimics google.genai.errors.APIError (carries an integer ``code``)."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"{code} {message}")
        self.code = code


def _client_with(handler) -> tuple[GeminiClient, dict]:
    """Build a client whose faked SDK counts calls and delegates to handler."""
    calls = {"count": 0}

    def generate_content(**kwargs):
        calls["count"] += 1
        return handler(kwargs, calls)

    client = GeminiClient("fake-key", "gemini-3.8-flash", max_attempts=1, retry_delay=0)
    client._client = SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)
    )
    return client, calls


def test_generate_sends_model_system_and_budget() -> None:
    captured: dict = []

    def handler(kwargs, _calls):
        captured.append(kwargs)
        return SimpleNamespace(text="  hello there  ")

    client = GeminiClient(
        "fake-key",
        "gemini-3.8-flash",
        max_output_tokens=4096,
        thinking_level="low",
        max_attempts=1,
        retry_delay=0,
    )
    client._client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: (captured.append(kwargs) or SimpleNamespace(text="  hello there  "))
        )
    )

    text = client.generate("the prompt", system="system text")

    assert text == "hello there"  # stripped
    call = captured[0]
    assert call["model"] == "gemini-3.8-flash"
    assert call["contents"] == "the prompt"
    config = call["config"]
    assert config.system_instruction == "system text"
    assert config.max_output_tokens == 4096
    # thinking_level is normalized to the Gemini 3 enum (temperature is never sent)
    assert config.thinking_config.thinking_level.value == "LOW"


def test_generate_without_system_omits_system_instruction() -> None:
    captured: dict = []

    def handler(kwargs, _calls):
        captured.append(kwargs)
        return SimpleNamespace(text="ok")

    client, _calls = _client_with(handler)
    client.generate("prompt")

    assert captured[0]["config"].system_instruction is None
    assert captured[0]["config"].thinking_config is None  # no level configured


def test_generate_maps_fatal_failure_to_typed_error() -> None:
    def handler(kwargs, _calls):
        raise ApiError(400, "INVALID_ARGUMENT bad prompt")

    client, calls = _client_with(handler)

    with pytest.raises(GeminiRequestError) as excinfo:
        client.generate("prompt")

    assert excinfo.value.status_code == 502
    assert excinfo.value.code == "gemini_request_failed"
    assert "bad prompt" in (excinfo.value.detail or "")
    assert calls["count"] == 1  # fatal errors are not retried


def test_generate_rejects_empty_response() -> None:
    client, calls = _client_with(lambda kwargs, _calls: SimpleNamespace(text=None))

    with pytest.raises(GeminiRequestError) as excinfo:
        client.generate("prompt")

    assert "empty response" in excinfo.value.message
    assert calls["count"] == 1  # not retried


def test_retries_transient_then_succeeds() -> None:
    def handler(kwargs, calls):
        if calls["count"] < 3:
            raise ApiError(503, "UNAVAILABLE high demand")
        return SimpleNamespace(text="recovered")

    client = GeminiClient("fake-key", "m", max_attempts=3, retry_delay=0)
    calls = {"count": 0}

    def generate_content(**kwargs):
        calls["count"] += 1
        return handler(kwargs, calls)

    client._client = SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)
    )

    assert client.generate("prompt") == "recovered"
    assert calls["count"] == 3


def test_transient_exhaustion_raises_overloaded_503() -> None:
    def handler(kwargs, calls):
        raise ApiError(503, "UNAVAILABLE high demand")

    client = GeminiClient("fake-key", "m", max_attempts=3, retry_delay=0)
    calls = {"count": 0}

    def generate_content(**kwargs):
        calls["count"] += 1
        return handler(kwargs, calls)

    client._client = SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)
    )

    with pytest.raises(GeminiOverloadedError) as excinfo:
        client.generate("prompt")

    assert excinfo.value.status_code == 503
    assert excinfo.value.code == "gemini_overloaded"
    assert "high demand" in (excinfo.value.detail or "")
    assert calls["count"] == 3  # every attempt used


def test_fallback_model_used_when_primary_overloaded() -> None:
    def handler(kwargs, calls):
        if kwargs["model"] == "primary":
            raise ApiError(503, "UNAVAILABLE")
        return SimpleNamespace(text="from fallback")

    client = GeminiClient(
        "fake-key", "primary", max_attempts=1, retry_delay=0, fallback_model="lite"
    )
    calls = {"count": 0}

    def generate_content(**kwargs):
        calls["count"] += 1
        return handler(kwargs, calls)

    client._client = SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)
    )

    assert client.generate("prompt") == "from fallback"
    assert calls["count"] == 2  # primary then fallback


def test_overloaded_raised_when_fallback_also_overloaded() -> None:
    def handler(kwargs, calls):
        raise ApiError(503, "UNAVAILABLE")

    client = GeminiClient(
        "fake-key", "primary", max_attempts=1, retry_delay=0, fallback_model="lite"
    )
    calls = {"count": 0}

    def generate_content(**kwargs):
        calls["count"] += 1
        return handler(kwargs, calls)

    client._client = SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)
    )

    with pytest.raises(GeminiOverloadedError):
        client.generate("prompt")
    assert calls["count"] == 2


def test_is_transient_classification() -> None:
    assert _is_transient(ApiError(503, "x"))
    assert _is_transient(ApiError(429, "x"))
    assert _is_transient(ApiError(500, "x"))
    assert _is_transient(TimeoutError("timed out"))
    assert _is_transient(ConnectionError("refused"))
    assert _is_transient(RuntimeError("rate limit exceeded"))
    assert _is_transient(RuntimeError("503 UNAVAILABLE"))
    assert not _is_transient(ApiError(400, "bad request"))
    assert not _is_transient(RuntimeError("invalid argument"))


def test_client_is_lazy_until_first_generate() -> None:
    client = GeminiClient("fake-key", "gemini-3.8-flash")

    assert client._client is None  # no google.genai client, no network yet


def test_get_gemini_client_requires_a_real_key(monkeypatch) -> None:
    settings = Settings(gemini_api_key=PLACEHOLDER_KEY)
    monkeypatch.setattr(gemini_client, "get_settings", lambda: settings)
    gemini_client.get_gemini_client.cache_clear()

    try:
        with pytest.raises(GeminiNotConfiguredError) as excinfo:
            gemini_client.get_gemini_client()
        assert excinfo.value.status_code == 503
        assert excinfo.value.code == "gemini_not_configured"
    finally:
        gemini_client.get_gemini_client.cache_clear()


def test_get_gemini_client_builds_from_settings(monkeypatch) -> None:
    settings = Settings(
        gemini_api_key="real-key-123",
        gemini_model="gemini-3.5-flash-lite",
        gemini_thinking_level="high",
        gemini_max_attempts=5,
        gemini_retry_delay=0.25,
        gemini_fallback_model="gemini-3.5-flash",
    )
    monkeypatch.setattr(gemini_client, "get_settings", lambda: settings)
    gemini_client.get_gemini_client.cache_clear()

    try:
        client = gemini_client.get_gemini_client()
        assert client.api_key == "real-key-123"
        assert client.model == "gemini-3.5-flash-lite"
        assert client.thinking_level == "HIGH"
        assert client.max_attempts == 5
        assert client.retry_delay == 0.25
        assert client.fallback_model == "gemini-3.5-flash"
        assert client._client is None  # still lazy
    finally:
        gemini_client.get_gemini_client.cache_clear()
