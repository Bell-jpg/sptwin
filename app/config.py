"""Central configuration, loaded from environment / .env."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


class Settings:
    # --- Web server ---
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = _int("PORT", 8000)
    PUBLIC_BASE_URL: str = os.getenv("PUBLIC_BASE_URL", "").rstrip("/") or f"http://{HOST}:{PORT}"

    # --- Storage ---
    DB_PATH: Path = Path(os.getenv("DB_PATH", str(BASE_DIR / "audio_twin.db")))

    # --- Gemini ---
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    GEMINI_MIN_INTERVAL_SECONDS: float = _float("GEMINI_MIN_INTERVAL_SECONDS", 4.5)
    GEMINI_MAX_CALLS_PER_SCAN: int = _int("GEMINI_MAX_CALLS_PER_SCAN", 40)
    GEMINI_DAILY_LIMIT: int = _int("GEMINI_DAILY_LIMIT", 200)

    # --- Gmail SMTP ---
    SMTP_HOST: str = os.getenv("SMTP_HOST", "smtp.gmail.com")
    SMTP_PORT: int = _int("SMTP_PORT", 465)
    SMTP_USER: str = os.getenv("SMTP_USER", "").strip()
    SMTP_APP_PASSWORD: str = os.getenv("SMTP_APP_PASSWORD", "").replace(" ", "").strip()
    SMTP_FROM: str = os.getenv("SMTP_FROM", "").strip() or SMTP_USER

    # --- Scanning ---
    SCAN_INTERVAL_MINUTES: int = max(5, _int("SCAN_INTERVAL_MINUTES", 15))
    WEB_SCAN_INTERVAL_MINUTES: int = max(15, _int("WEB_SCAN_INTERVAL_MINUTES", 60))
    FIRST_SCAN_DELAY_SECONDS: int = _int("FIRST_SCAN_DELAY_SECONDS", 20)
    REDDIT_USER_AGENT: str = os.getenv(
        "REDDIT_USER_AGENT",
        "python:audio-twin-finder:v1.0 (local personal tool)",
    )
    # Optional free Reddit "script" app for app-only OAuth (more reliable than anonymous JSON)
    REDDIT_CLIENT_ID: str = os.getenv("REDDIT_CLIENT_ID", "").strip()
    REDDIT_CLIENT_SECRET: str = os.getenv("REDDIT_CLIENT_SECRET", "").strip()
    REDDIT_POSTS_PER_SUB: int = _int("REDDIT_POSTS_PER_SUB", 50)
    REDDIT_MAX_MEGATHREADS_PER_SUB: int = _int("REDDIT_MAX_MEGATHREADS_PER_SUB", 3)
    REDDIT_REQUEST_DELAY_SECONDS: float = _float("REDDIT_REQUEST_DELAY_SECONDS", 2.0)
    BLUESKY_RESULTS_PER_QUERY: int = _int("BLUESKY_RESULTS_PER_QUERY", 50)
    WEB_RESULTS_PER_QUERY: int = _int("WEB_RESULTS_PER_QUERY", 20)
    MAX_IMAGES_PER_ITEM: int = _int("MAX_IMAGES_PER_ITEM", 3)
    MAX_IMAGE_BYTES: int = _int("MAX_IMAGE_BYTES", 7 * 1024 * 1024)

    @property
    def gemini_configured(self) -> bool:
        return bool(self.GEMINI_API_KEY)

    @property
    def reddit_oauth_configured(self) -> bool:
        return bool(self.REDDIT_CLIENT_ID and self.REDDIT_CLIENT_SECRET)

    @property
    def smtp_configured(self) -> bool:
        return bool(self.SMTP_USER and self.SMTP_APP_PASSWORD)


settings = Settings()
