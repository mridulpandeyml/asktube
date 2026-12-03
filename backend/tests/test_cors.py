"""CORS tests: explicit origins from ALLOWED_ORIGIN + any chrome-extension ID."""

from fastapi.testclient import TestClient

from backend.app.config import get_settings
from backend.app.main import app

client = TestClient(app)


def test_cors_origins_parsed_from_env() -> None:
    origins = get_settings().cors_origins
    assert isinstance(origins, list)
    assert all(origin for origin in origins)  # no empty entries
    # The default/env value must at least cover the local backend itself.
    assert any(origin.startswith("http://localhost") for origin in origins)


def test_preflight_allows_local_origin() -> None:
    response = client.options(
        "/api/ask",
        headers={
            "Origin": "http://localhost:8000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:8000"


def test_preflight_allows_chrome_extension_origin() -> None:
    """The side panel must work before its ID is added to ALLOWED_ORIGIN."""
    origin = "chrome-extension://" + "a" * 32
    response = client.options(
        "/api/ask",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


def test_preflight_rejects_malformed_extension_origin() -> None:
    """Only well-formed 32-char extension IDs are auto-allowed."""
    for origin in (
        "chrome-extension://too-short",
        "chrome-extension://" + "A" * 32,  # uppercase not valid
        "chrome-extension://" + "a" * 33,  # too long
    ):
        response = client.options(
            "/api/ask",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-origin" not in response.headers, origin


def test_preflight_rejects_arbitrary_web_origin() -> None:
    response = client.options(
        "/api/ask",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in response.headers


def test_simple_get_carries_cors_headers_for_extension() -> None:
    origin = "chrome-extension://" + "b" * 32
    response = client.get("/api/health", headers={"Origin": origin})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
