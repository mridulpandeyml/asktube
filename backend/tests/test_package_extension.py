"""Tests for the Chrome Web Store packaging script."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from scripts.package_extension import (
    build_manifest,
    normalize_base_url,
    package,
    rewrite_sidepanel,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_normalize_base_url_accepts_https_and_local_http() -> None:
    assert normalize_base_url("https://api.example.com/") == "https://api.example.com"
    assert normalize_base_url("http://localhost:8000") == "http://localhost:8000"
    assert normalize_base_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"


def test_normalize_base_url_rejects_insecure_public_hosts() -> None:
    with pytest.raises(ValueError, match="https"):
        normalize_base_url("http://api.example.com")
    with pytest.raises(ValueError, match="Invalid"):
        normalize_base_url("ftp://api.example.com")
    with pytest.raises(ValueError, match="Invalid"):
        normalize_base_url("api.example.com")
    with pytest.raises(ValueError, match="query"):
        normalize_base_url("https://api.example.com?x=1")


def test_build_manifest_points_host_permissions_at_the_backend() -> None:
    source = {
        "version": "1.0.0",
        "host_permissions": ["http://localhost:8000/*"],
    }

    manifest = build_manifest(source, "https://api.example.com", "1.0.1")

    assert manifest["version"] == "1.0.1"
    assert manifest["host_permissions"] == [
        "https://www.youtube.com/*",
        "https://api.example.com/*",
    ]
    # the source manifest is not mutated
    assert source["host_permissions"] == ["http://localhost:8000/*"]


def test_rewrite_sidepanel_replaces_the_default_url() -> None:
    source = 'const DEFAULT_BASE_URL = "http://127.0.0.1:8000";\n'

    rewritten = rewrite_sidepanel(source, "https://api.example.com")

    assert 'const DEFAULT_BASE_URL = "https://api.example.com";' in rewritten
    with pytest.raises(ValueError, match="DEFAULT_BASE_URL"):
        rewrite_sidepanel("nothing to replace", "https://api.example.com")


def test_package_creates_a_store_ready_zip(tmp_path) -> None:
    output = package(
        "https://api.example.com",
        output=tmp_path / "asktube.zip",
        version="1.2.3",
    )

    assert output.exists()
    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        assert {
            "manifest.json",
            "background.js",
            "content.js",
            "sidepanel.html",
            "sidepanel.css",
            "sidepanel.js",
        } <= names
        assert any(name.startswith("icons/") for name in names)
        # store assets are not shipped
        assert not any(name.startswith("store/") for name in names)
        assert "README.md" not in names

        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["version"] == "1.2.3"
        assert manifest["host_permissions"] == [
            "https://www.youtube.com/*",
            "https://api.example.com/*",
        ]

        sidepanel = archive.read("sidepanel.js").decode("utf-8")
        assert 'const DEFAULT_BASE_URL = "https://api.example.com";' in sidepanel


def test_icons_are_valid_square_pngs() -> None:
    for size in (16, 32, 48, 128):
        data = (REPO_ROOT / "extension" / "icons" / f"icon{size}.png").read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        width = int.from_bytes(data[16:20], "big")
        height = int.from_bytes(data[20:24], "big")
        assert (width, height) == (size, size)
