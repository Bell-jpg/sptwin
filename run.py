"""Single entry point: `python run.py` starts the web GUI + background scanner."""
from __future__ import annotations

import sys

if sys.version_info < (3, 11):
    sys.exit("Python 3.11+ is required (found %d.%d)." % sys.version_info[:2])

# Windows consoles / redirected output may not be UTF-8; never crash on emoji.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import uvicorn  # noqa: E402

from app.config import settings  # noqa: E402


def main() -> None:
    print("=" * 62)
    print("  🎧  Spotify Wrapped 2026 · Audio Twin Finder")
    print(f"  Dashboard : http://{settings.HOST}:{settings.PORT}")
    print(f"  Database  : {settings.DB_PATH}")
    print(f"  Gemini    : {'configured ✔' if settings.gemini_configured else 'MISSING GEMINI_API_KEY ✘'}")
    print(f"  Gmail SMTP: {'configured ✔' if settings.smtp_configured else 'not configured (alerts off)'}")
    print(f"  Scan every: {settings.SCAN_INTERVAL_MINUTES} min   (Ctrl+C to stop)")
    print("=" * 62)
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, log_level="info", reload=False)


if __name__ == "__main__":
    main()
