"""Sanity checks for the deployment files (compose, Dockerfile, Caddy)."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def read(name: str) -> str:
    return (REPO_ROOT / name).read_text(encoding="utf-8")


def test_compose_defines_the_stack() -> None:
    data = yaml.safe_load(read("docker-compose.yml"))
    services = data["services"]

    assert {"qdrant", "backend", "caddy"} <= set(services)
    assert services["caddy"]["profiles"] == ["tls"]

    backend = services["backend"]
    assert backend["environment"]["QDRANT_HOST"] == "qdrant"
    assert backend["environment"]["QDRANT_PORT"] == "6333"
    assert backend["environment"]["QDRANT_PATH"] == ""
    assert backend["env_file"] == [".env"]
    assert "127.0.0.1:8000:8000" in backend["ports"]

    # Qdrant is reachable on the host loopback only (never the internet).
    assert services["qdrant"]["ports"] == ["127.0.0.1:6333:6333"]
    assert "healthcheck" in services["qdrant"]
    assert services["backend"]["depends_on"]["qdrant"]["condition"] == "service_healthy"

    # The embedding model is baked into the image; mounting a volume at
    # /models would shadow it and break HF_HUB_OFFLINE=1.
    assert "volumes" not in backend
    assert "models" not in data["volumes"]


def test_compose_contains_no_secrets() -> None:
    text = read("docker-compose.yml")
    assert "GEMINI_API_KEY=" not in text
    assert "AIza" not in text


def test_dockerfile_is_safe_and_healthy() -> None:
    text = read("Dockerfile")

    assert "HEALTHCHECK" in text
    assert "USER appuser" in text
    assert "--workers" in text
    assert "COPY .env" not in text
    assert "all-MiniLM-L6-v2" in text  # embedding model pre-downloaded


def test_dockerignore_excludes_secrets_and_dev_artifacts() -> None:
    entries = {line.strip() for line in read(".dockerignore").splitlines()}
    assert ".env" in entries
    assert ".env.*" in entries
    assert "venv" in entries
    assert "qdrant_data" in entries
    assert "backend/tests" in entries


def test_caddyfile_reverse_proxies_the_backend() -> None:
    text = read("deploy/Caddyfile")
    assert "reverse_proxy backend:8000" in text
    assert "{$DOMAIN}" in text
    assert "{$ACME_EMAIL}" in text


def test_env_example_has_deployment_settings() -> None:
    text = read(".env.example")
    assert "DOMAIN=" in text
    assert "ACME_EMAIL=" in text
