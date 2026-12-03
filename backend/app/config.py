"""Application configuration loaded from environment variables / the .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

APP_VERSION = "0.1.0"

# Repository root (backend/app/config.py -> parents[2])
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings for askTube, sourced from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM (placeholder until a real key is provided) ---
    gemini_api_key: str = "your-gemini-api-key-here"
    # Gemini model for Module 3 Q&A (gemini-3.8-flash is Google's current
    # recommendation for new projects; gemini-3.5-flash-lite is the cheap option).
    gemini_model: str = "gemini-3.8-flash"
    # Thinking headroom: thinking tokens count toward the output budget, so keep
    # this generous enough for reasoning + the final answer.
    gemini_max_output_tokens: int = 8192
    # Optional Gemini 3 thinking level: LOW / MEDIUM / HIGH.
    # Empty (default) = let the model use its own default (MEDIUM for 3.8 Flash).
    gemini_thinking_level: str = ""

    # --- Gemini resilience (Module 4) ---
    # Total attempts for a single call (1 = no retry). Transient capacity errors
    # (429/503, "overloaded", timeouts) are retried with exponential backoff.
    gemini_max_attempts: int = 3
    # Base backoff delay in seconds (doubled per retry, with jitter).
    gemini_retry_delay: float = 0.7
    # Optional secondary model tried once when the primary model stays overloaded.
    gemini_fallback_model: str = ""

    # --- CORS ---
    # Comma-separated list, e.g. "chrome-extension://<id>,http://localhost:8000"
    allowed_origin: str = "chrome-extension://your-extension-id-here"

    # --- Qdrant ---
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    # Optional embedded/local mode (no Docker server needed): ":memory:" or a folder
    # path. Empty (default) = use QDRANT_HOST/QDRANT_PORT (Docker server).
    qdrant_path: str = ""

    # --- Embeddings ---
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # --- Chunking (Module 2) ---
    chunk_size_chars: int = 1200
    chunk_overlap_chars: int = 180

    # --- Vector store (Module 2) ---
    qdrant_collection: str = "asktube_transcripts"

    # --- Retrieval (Module 2/3) ---
    top_k: int = 6
    retrieval_score_threshold: float | None = None

    @property
    def cors_origins(self) -> list[str]:
        """CORS origins as a list (comma-separated env value is split)."""
        return [
            origin.strip()
            for origin in self.allowed_origin.split(",")
            if origin.strip()
        ]

    @property
    def gemini_configured(self) -> bool:
        """True only when a real Gemini key has replaced the placeholder."""
        key = self.gemini_api_key.strip()
        return bool(key) and not key.lower().startswith("your-")

    @property
    def qdrant_url(self) -> str:
        return f"http://{self.qdrant_host}:{self.qdrant_port}"


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor (avoids re-reading .env on every request)."""
    return Settings()
