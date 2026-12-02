"""Scan orchestration + APScheduler wiring.

scan cycle:  scanners -> dedup -> prefilter -> images -> Gemini -> score (all
active profiles) -> store matches -> immediate email alerts.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone

from apscheduler.schedulers.background import BackgroundScheduler

from . import db
from .config import settings
from .extractor import GeminiExtractor, QuotaExceeded, download_images, prefilter
from .models import Item
from .notifier import EmailNotConfigured, send_match_alert
from .scanners import BlueskyScanner, RedditScanner, WebScanner
from .scoring import score_item

log = logging.getLogger(__name__)

_scan_lock = threading.Lock()
_state = {"running": False, "started_at": None, "phase": "idle"}
scheduler: BackgroundScheduler | None = None
JOB_ID = "audio_twin_scan"


def scan_state() -> dict:
    return dict(_state)


def _set_phase(phase: str) -> None:
    _state["phase"] = phase


# --------------------------------------------------------------------------- #
# per-item processing
# --------------------------------------------------------------------------- #
def score_and_store(record: dict, extraction: dict, profiles: list[dict], send_alerts: bool = True) -> int:
    """Score one extracted item against profiles; store + alert. Returns #new matches."""
    new = 0
    for profile in profiles:
        result = score_item(extraction, profile)
        if result["confidence"] < profile["gallery_threshold"]:
            continue
        match_id = db.insert_match(profile["id"], record, extraction, result)
        if not match_id:
            continue
        new += 1
        db.log(
            "match",
            f"[{profile['name']}] {result['confidence']}% {result['direction']} on {record['platform']} "
            f"by {record.get('author') or '?'}: {extraction.get('raw_summary') or record.get('title') or ''}",
        )
        if send_alerts and profile.get("alert_email") and result["confidence"] >= profile["alert_threshold"]:
            maybe_alert(match_id, profile)
    return new


def maybe_alert(match_id: int, profile: dict) -> None:
    match = db.get_match(match_id)
    if not match or match["emailed"]:
        return
    try:
        send_match_alert(match, profile)
        db.mark_emailed(match_id)
        db.log("info", f"Email alert sent to {profile['alert_email']} for match #{match_id} ({match['confidence']}%)")
    except EmailNotConfigured as e:
        db.log("warn", f"Match #{match_id} qualifies for an alert but email is not configured: {e}")
    except Exception as e:                                          # noqa: BLE001
        db.log("error", f"Email alert for match #{match_id} failed: {e}")


def rescore_profile(profile_id: int) -> int:
    """Score every cached relevant extraction against one profile (no emails)."""
    profile = db.get_profile(profile_id)
    if not profile:
        return 0
    new = 0
    for row in db.relevant_seen_items():
        new += score_and_store(row, row["extraction"], [profile], send_alerts=False)
    if new:
        db.log("info", f"Re-scored history for '{profile['name']}': {new} new match(es)")
    return new


# --------------------------------------------------------------------------- #
# the scan cycle
# --------------------------------------------------------------------------- #
def _collect(include_web: bool) -> list[Item]:
    def on_error(msg: str) -> None:
        db.log("error", msg)

    items: list[Item] = []
    subs = [s["value"] for s in db.list_sources("subreddit", enabled_only=True)]
    if subs:
        _set_phase(f"scanning {len(subs)} subreddit(s)")
        try:
            items += RedditScanner().scan(subs, on_error)
        except Exception as e:                                      # noqa: BLE001
            on_error(f"Reddit scanner crashed: {e}")
    bsky = [s["value"] for s in db.list_sources("bluesky", enabled_only=True)]
    if bsky:
        _set_phase(f"searching Bluesky ({len(bsky)} queries)")
        try:
            items += BlueskyScanner().scan(bsky, on_error)
        except Exception as e:                                      # noqa: BLE001
            on_error(f"Bluesky scanner crashed: {e}")
    web = [s["value"] for s in db.list_sources("web", enabled_only=True)]
    if web and include_web:
        _set_phase(f"web search ({len(web)} queries)")
        try:
            items += WebScanner().scan(web, on_error)
            db.set_meta("last_web_scan_at", db.utcnow())
        except Exception as e:                                      # noqa: BLE001
            on_error(f"Web scanner crashed: {e}")

    # de-duplicate within the cycle, MyAudioTwins first, then newest first
    uniq: dict[str, Item] = {}
    for it in items:
        uniq.setdefault(it.source_key, it)
    return sorted(
        uniq.values(),
        key=lambda i: (i.community.lower() in ("myaudiotwins", "myaudiotwin"), i.posted_at or ""),
        reverse=True,
    )


def _web_due() -> bool:
    last = db.get_meta("last_web_scan_at")
    if not last:
        return True
    try:
        return datetime.now(timezone.utc) - datetime.fromisoformat(last) >= timedelta(
            minutes=settings.WEB_SCAN_INTERVAL_MINUTES
        )
    except ValueError:
        return True


def run_scan(trigger: str = "scheduled", force_web: bool = False) -> dict:
    if not _scan_lock.acquire(blocking=False):
        return {"started": False, "reason": "a scan is already running"}
    _state.update(running=True, started_at=db.utcnow(), phase="starting")
    stats = {"collected": 0, "new": 0, "filtered": 0, "analyzed": 0, "relevant": 0, "matches": 0, "errors": 0}
    try:
        profiles = db.list_profiles(active_only=True)
        if not profiles:
            db.log("warn", "Scan skipped: no active profiles. Create one on the Profiles tab.")
            return {"started": True, **stats}
        if not settings.gemini_configured:
            db.log("error", "Scan skipped: GEMINI_API_KEY is not set in .env")
            return {"started": True, **stats}

        db.log("info", f"Scan started ({trigger}) for {len(profiles)} active profile(s)")
        items = _collect(include_web=force_web or _web_due())
        stats["collected"] = len(items)

        extractor = GeminiExtractor()
        budget = settings.GEMINI_MAX_CALLS_PER_SCAN
        deferred = 0
        for idx, item in enumerate(items):
            if db.is_seen(item.source_key):
                continue
            if not prefilter(item):
                stats["new"] += 1
                stats["filtered"] += 1
                db.incr_meta("posts_scanned")
                db.mark_seen(item, "filtered")
                continue
            if stats["analyzed"] >= budget:
                deferred += 1          # left unseen -> picked up next cycle
                continue
            stats["new"] += 1
            db.incr_meta("posts_scanned")
            _set_phase(f"analysing item {idx + 1}/{len(items)} ({item.platform})")
            images = download_images(item.image_urls) if item.image_urls else []
            if images:
                db.incr_meta("images_analyzed", len(images))
            try:
                extraction = extractor.extract(item, images)
            except QuotaExceeded as e:
                db.log("warn", f"Stopping analysis for this cycle: {e}")
                break
            except Exception as e:                                  # noqa: BLE001
                stats["errors"] += 1
                db.mark_seen(item, "error")
                db.log("error", f"Extraction failed for {item.url}: {e}")
                continue
            stats["analyzed"] += 1
            db.mark_seen(item, "done", extraction)
            if extraction["is_relevant"]:
                stats["relevant"] += 1
                stats["matches"] += score_and_store(item.as_record(), extraction, profiles)

        db.set_meta("last_scan_at", db.utcnow())
        db.log(
            "info",
            f"Scan finished: {stats['collected']} fetched, {stats['new']} new, {stats['filtered']} pre-filtered, "
            f"{stats['analyzed']} analysed by Gemini, {stats['relevant']} relevant, {stats['matches']} new match(es)"
            + (f", {deferred} deferred to next cycle (per-scan Gemini budget)" if deferred else ""),
        )
        return {"started": True, **stats}
    except Exception as e:                                          # noqa: BLE001
        log.exception("scan crashed")
        db.log("error", f"Scan crashed: {e}")
        return {"started": True, "error": str(e), **stats}
    finally:
        _state.update(running=False, phase="idle")
        _scan_lock.release()


def run_scan_in_background(trigger: str = "manual") -> bool:
    if _scan_lock.locked():
        return False
    threading.Thread(target=run_scan, kwargs={"trigger": trigger, "force_web": True}, daemon=True).start()
    return True


# --------------------------------------------------------------------------- #
# scheduler
# --------------------------------------------------------------------------- #
def start_scheduler() -> BackgroundScheduler:
    global scheduler
    if scheduler and scheduler.running:
        return scheduler
    scheduler = BackgroundScheduler(daemon=True, timezone="UTC")
    scheduler.add_job(
        run_scan,
        "interval",
        minutes=settings.SCAN_INTERVAL_MINUTES,
        id=JOB_ID,
        kwargs={"trigger": "scheduled"},
        next_run_time=datetime.now(timezone.utc) + timedelta(seconds=settings.FIRST_SCAN_DELAY_SECONDS),
        max_instances=1,
        coalesce=True,
        misfire_grace_time=300,
    )
    scheduler.start()
    return scheduler


def stop_scheduler() -> None:
    global scheduler
    if scheduler and scheduler.running:
        scheduler.shutdown(wait=False)
    scheduler = None


def next_scan_at() -> str | None:
    if not scheduler:
        return None
    job = scheduler.get_job(JOB_ID)
    if not job or not job.next_run_time:
        return None
    return job.next_run_time.astimezone(timezone.utc).replace(microsecond=0).isoformat()
