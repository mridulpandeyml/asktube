"""Build a Chrome Web Store zip for askTube.

The packaged extension is pointed at your hosted backend:
- ``host_permissions`` becomes ``https://www.youtube.com/*`` + ``<base-url>/*``
- ``DEFAULT_BASE_URL`` in ``sidepanel.js`` becomes ``<base-url>``

Usage:
    python -m scripts.package_extension --base-url https://api.example.com
    python -m scripts.package_extension --base-url https://api.example.com --version 1.0.1
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXTENSION_DIR = REPO_ROOT / "extension"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "dist"

# Runtime files shipped to users (README/store assets are not part of the zip).
EXTENSION_FILES = (
    "manifest.json",
    "background.js",
    "content.js",
    "sidepanel.html",
    "sidepanel.css",
    "sidepanel.js",
)
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
BASE_URL_PATTERN = re.compile(r'const DEFAULT_BASE_URL = "[^"]*";')


def normalize_base_url(value: str) -> str:
    """Validate the backend URL used by the extension (HTTPS for public hosts)."""
    url = value.strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Invalid backend URL: {value!r}")
    if parsed.scheme == "http" and parsed.hostname not in LOCAL_HOSTS:
        raise ValueError(
            "Use an https:// backend URL for a published extension "
            f"(got {value!r})"
        )
    if parsed.query or parsed.fragment:
        raise ValueError("Backend URL must not contain a query or fragment")
    return url


def build_manifest(
    source: dict, base_url: str, version: str | None = None
) -> dict:
    """Return the packaged manifest pointed at the hosted backend."""
    manifest = json.loads(json.dumps(source))
    if version:
        manifest["version"] = version
    manifest["host_permissions"] = [
        "https://www.youtube.com/*",
        f"{base_url}/*",
    ]
    return manifest


def rewrite_sidepanel(source: str, base_url: str) -> str:
    """Point the side panel's default backend URL at the hosted backend."""
    if not BASE_URL_PATTERN.search(source):
        raise ValueError("sidepanel.js does not define DEFAULT_BASE_URL")
    return BASE_URL_PATTERN.sub(
        f'const DEFAULT_BASE_URL = "{base_url}";', source, count=1
    )


def package(
    base_url: str,
    *,
    extension_dir: str | Path = DEFAULT_EXTENSION_DIR,
    output: str | Path | None = None,
    version: str | None = None,
) -> Path:
    """Build the zip and return its path."""
    backend_url = normalize_base_url(base_url)
    extension = Path(extension_dir)

    manifest_path = extension / "manifest.json"
    manifest = build_manifest(
        json.loads(manifest_path.read_text(encoding="utf-8")),
        backend_url,
        version,
    )

    output_path = (
        Path(output)
        if output
        else DEFAULT_OUTPUT_DIR / f"asktube-extension-{manifest['version']}.zip"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    missing = [name for name in EXTENSION_FILES if not (extension / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing extension files: {', '.join(missing)}")

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "manifest.json", json.dumps(manifest, indent=2) + "\n"
        )
        for name in EXTENSION_FILES:
            if name == "manifest.json":
                continue
            data = (extension / name).read_text(encoding="utf-8")
            if name == "sidepanel.js":
                data = rewrite_sidepanel(data, backend_url)
            archive.writestr(name, data)

        icon_dir = extension / "icons"
        if icon_dir.is_dir():
            for icon in sorted(icon_dir.glob("*.png")):
                archive.write(icon, f"icons/{icon.name}")

    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package the askTube Chrome extension for the Web Store"
    )
    parser.add_argument(
        "--base-url",
        required=True,
        help="Public HTTPS URL of the askTube backend (e.g. https://api.example.com)",
    )
    parser.add_argument("--version", default=None, help="Override the manifest version")
    parser.add_argument("--output", default=None, help="Output zip path")
    parser.add_argument(
        "--extension-dir",
        default=str(DEFAULT_EXTENSION_DIR),
        help="Extension source directory",
    )
    args = parser.parse_args(argv)

    path = package(
        args.base_url,
        extension_dir=args.extension_dir,
        output=args.output,
        version=args.version,
    )
    manifest = json.loads((Path(args.extension_dir) / "manifest.json").read_text("utf-8"))
    print(f"Packaged askTube extension -> {path}")
    print(f"  version: {args.version or manifest['version']}")
    print(f"  backend: {normalize_base_url(args.base_url)}")
    print("  Upload this zip at https://chrome.google.com/webstore/devconsole")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
