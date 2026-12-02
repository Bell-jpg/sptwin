"""FastAPI app: JSON API + single-page dashboard (Jinja2 + Tailwind + Alpine)."""
from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator

from . import db, engine
from .config import settings
from .extractor import GeminiExtractor
from .notifier import send_test_email
from .scoring import FIELD_LABELS, PERSON_WEIGHTS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    if os.getenv("DISABLE_SCHEDULER") != "1":
        engine.start_scheduler()
        db.log("info", f"Scheduler started: scanning every {settings.SCAN_INTERVAL_MINUTES} min")
    yield
    engine.stop_scheduler()


app = FastAPI(title="Spotify Wrapped 2026 Audio Twin Finder", lifespan=lifespan)


# --------------------------------------------------------------------------- #
# schemas
# --------------------------------------------------------------------------- #
class Info(BaseModel):
    age: Optional[int] = Field(default=None, ge=18, le=120)
    city: Optional[str] = None
    country: Optional[str] = None
    star_sign: Optional[str] = None
    listening_time: Optional[str] = None
    spotify_join_date: Optional[str] = None
    extra_notes: Optional[str] = None

    @field_validator("age", mode="before")
    @classmethod
    def blank_age(cls, v):
        return None if v in ("", None) else v


class Connection(BaseModel):
    """The shared "How you're connected" card (identical for both twins)."""

    shared_artists: Optional[str] = None
    shared_artist_count: Optional[int] = Field(default=None, ge=0, le=10000)
    shared_track: Optional[str] = None
    shared_track_plays: Optional[int] = Field(default=None, ge=0, le=100000)
    story_song: Optional[str] = None

    @field_validator("shared_artist_count", "shared_track_plays", mode="before")
    @classmethod
    def blank_number(cls, v):
        return None if v in ("", None) else v


class ProfileIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    alert_email: str = ""
    alert_threshold: int = Field(default=75, ge=0, le=100)
    gallery_threshold: int = Field(default=40, ge=0, le=100)
    is_active: bool = True
    my_info: Info = Info()
    twin_info: Info = Info()
    connection_info: Connection = Connection()

    @field_validator("alert_email")
    @classmethod
    def check_email(cls, v: str) -> str:
        v = (v or "").strip()
        if v and ("@" not in v or " " in v):
            raise ValueError("invalid email address")
        return v


class StatusIn(BaseModel):
    status: Literal["pending", "starred", "contacted", "dismissed"]


class SourceIn(BaseModel):
    kind: Literal["subreddit", "bluesky", "web"]
    value: str = Field(min_length=1, max_length=300)


class SourceToggle(BaseModel):
    enabled: bool


class TestEmailIn(BaseModel):
    to: str = Field(min_length=3)


def _profile_payload(p: ProfileIn) -> dict:
    d = p.model_dump()
    d["my_info"] = p.my_info.model_dump(exclude_none=True)
    d["twin_info"] = p.twin_info.model_dump(exclude_none=True)
    d["connection_info"] = p.connection_info.model_dump(exclude_none=True)
    return d


def _rescore_async(profile_id: int) -> None:
    threading.Thread(target=engine.rescore_profile, args=(profile_id,), daemon=True).start()


# --------------------------------------------------------------------------- #
# page
# --------------------------------------------------------------------------- #
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    fields = [{"key": k, "label": FIELD_LABELS[k]} for k in PERSON_WEIGHTS] + [
        {"key": "extra_notes", "label": "Extra notes"}
    ]
    connection_fields = [{"key": k, "label": FIELD_LABELS[k]} for k in db.CONNECTION_FIELDS]
    return TEMPLATES.TemplateResponse(
        request,
        "index.html",
        {"fields": fields, "connection_fields": connection_fields, "scan_interval": settings.SCAN_INTERVAL_MINUTES},
    )


@app.get("/healthz")
def healthz():
    return {"ok": True}


# --------------------------------------------------------------------------- #
# profiles
# --------------------------------------------------------------------------- #
@app.get("/api/profiles")
def api_profiles():
    return db.list_profiles()


@app.post("/api/profiles", status_code=201)
def api_create_profile(p: ProfileIn):
    profile = db.create_profile(_profile_payload(p))
    _rescore_async(profile["id"])
    return profile


@app.put("/api/profiles/{profile_id}")
def api_update_profile(profile_id: int, p: ProfileIn):
    profile = db.update_profile(profile_id, _profile_payload(p))
    if not profile:
        raise HTTPException(404, "profile not found")
    _rescore_async(profile_id)
    return profile


@app.delete("/api/profiles/{profile_id}")
def api_delete_profile(profile_id: int):
    if not db.delete_profile(profile_id):
        raise HTTPException(404, "profile not found")
    return {"ok": True}


@app.post("/api/profiles/{profile_id}/rescore")
def api_rescore(profile_id: int):
    if not db.get_profile(profile_id):
        raise HTTPException(404, "profile not found")
    return {"new_matches": engine.rescore_profile(profile_id)}


# --------------------------------------------------------------------------- #
# matches
# --------------------------------------------------------------------------- #
@app.get("/api/matches")
def api_matches(
    profile_id: Optional[int] = None,
    status: str = "pending",
    platform: str = "all",
    direction: str = "all",
    min_confidence: int = Query(0, ge=0, le=100),
    sort: Literal["confidence", "newest"] = "confidence",
    limit: int = Query(300, ge=1, le=2000),
):
    return {
        "matches": db.list_matches(profile_id, status, platform, direction, min_confidence, sort, limit),
        "counts": db.match_counts(),
    }


@app.get("/api/matches/{match_id}")
def api_match(match_id: int):
    m = db.get_match(match_id)
    if not m:
        raise HTTPException(404, "match not found")
    return m


@app.patch("/api/matches/{match_id}")
def api_set_status(match_id: int, body: StatusIn):
    res = db.set_match_status(match_id, body.status)
    if not res:
        raise HTTPException(404, "match not found")
    previous, match = res
    return {"previous_status": previous, "match": match}


# --------------------------------------------------------------------------- #
# sources
# --------------------------------------------------------------------------- #
@app.get("/api/sources")
def api_sources():
    return db.list_sources()


@app.post("/api/sources", status_code=201)
def api_add_source(s: SourceIn):
    try:
        return db.add_source(s.kind, s.value)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.patch("/api/sources/{source_id}")
def api_toggle_source(source_id: int, body: SourceToggle):
    if not db.set_source_enabled(source_id, body.enabled):
        raise HTTPException(404, "source not found")
    return {"ok": True}


@app.delete("/api/sources/{source_id}")
def api_delete_source(source_id: int):
    if not db.delete_source(source_id):
        raise HTTPException(404, "source not found")
    return {"ok": True}


# --------------------------------------------------------------------------- #
# status / scan / logs / email
# --------------------------------------------------------------------------- #
@app.get("/api/status")
def api_status():
    meta = db.all_meta()
    return {
        "posts_scanned": int(meta.get("posts_scanned") or 0),
        "images_analyzed": int(meta.get("images_analyzed") or 0),
        "gemini_calls": int(meta.get("gemini_calls") or 0),
        "gemini_calls_today": GeminiExtractor.calls_today(),
        "gemini_daily_limit": settings.GEMINI_DAILY_LIMIT,
        "last_scan_at": meta.get("last_scan_at"),
        "last_web_scan_at": meta.get("last_web_scan_at"),
        "next_scan_at": engine.next_scan_at(),
        "scan_interval_minutes": settings.SCAN_INTERVAL_MINUTES,
        "scan": engine.scan_state(),
        "gemini_configured": settings.gemini_configured,
        "smtp_configured": settings.smtp_configured,
        "smtp_user": settings.SMTP_USER,
        "counts": db.match_counts(),
    }


@app.post("/api/scan")
def api_scan_now():
    started = engine.run_scan_in_background("manual")
    return {"started": started, "message": "Scan started" if started else "A scan is already running"}


@app.get("/api/logs")
def api_logs(limit: int = Query(150, ge=1, le=1000)):
    return db.recent_logs(limit)


@app.post("/api/test-email")
def api_test_email(body: TestEmailIn):
    try:
        send_test_email(body.to.strip())
    except Exception as e:                                          # noqa: BLE001
        db.log("error", f"Test email to {body.to} failed: {e}")
        raise HTTPException(400, f"Email failed: {e}") from e
    db.log("info", f"Test email sent to {body.to}")
    return {"ok": True}
