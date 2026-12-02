"""SQLite persistence layer (WAL mode, one short-lived connection per operation).

Every public function opens its own connection, so it is safe to call from the
FastAPI request threads and the APScheduler / manual-scan background threads.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from .config import settings

# Facts about ONE person, as shown on the Wrapped 2026 Audio Twin card:
#   "Your audio twin is close to <City, Region>" · Age · Star sign · Usually listens · Joined Spotify
PERSON_FIELDS = [
    "age",
    "city",
    "country",
    "star_sign",
    "listening_time",
    "spotify_join_date",
    "extra_notes",
]
# Facts SHARED by both twins, from the "How you're connected" card. Both twins see the
# same card: "You two hop from <A> to <B> ... 32 of your top artists are the same. And you
# each played <song> by <artist> more than 23 times." (+ the song playing on the story).
CONNECTION_FIELDS = [
    "shared_artists",
    "shared_artist_count",
    "shared_track",
    "shared_track_plays",
    "story_song",
]
INFO_FIELDS = PERSON_FIELDS  # backwards-compatible alias

MATCH_STATUSES = ("pending", "starred", "contacted", "dismissed")
SOURCE_KINDS = ("subreddit", "bluesky", "web")

DEFAULT_SOURCES: dict[str, list[str]] = {
    "subreddit": [
        "MyAudioTwins",
        "MyAudioTwin",
        "spotifywrapped",
        "spotify",
        "truespotify",
        "popheads",
        "Music",
        "MusicRecommendations",
        "GenZ",
    ],
    "bluesky": [
        '"audio twin"',
        "audio twin spotify wrapped",
        "my audio twin",
        "#audiotwin",
    ],
    "web": [
        'site:x.com "audio twin" "spotify wrapped"',
        'site:threads.net "audio twin" spotify',
        'site:tiktok.com "audio twin" "spotify wrapped"',
        '"my audio twin" "spotify wrapped" 2026',
    ],
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id           INTEGER,               -- reserved for future multi-user hosting
    name              TEXT NOT NULL,
    alert_email       TEXT DEFAULT '',
    alert_threshold   INTEGER NOT NULL DEFAULT 75,
    gallery_threshold INTEGER NOT NULL DEFAULT 40,
    is_active         INTEGER NOT NULL DEFAULT 1,
    my_info           TEXT NOT NULL DEFAULT '{}',
    twin_info         TEXT NOT NULL DEFAULT '{}',
    connection_info   TEXT NOT NULL DEFAULT '{}',
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS seen_items (
    source_key      TEXT PRIMARY KEY,
    platform        TEXT NOT NULL,
    url             TEXT,
    author          TEXT,
    title           TEXT,
    snippet         TEXT,
    image_url       TEXT,
    posted_at       TEXT,
    status          TEXT NOT NULL DEFAULT 'done',   -- done | filtered | error
    attempts        INTEGER NOT NULL DEFAULT 0,
    is_relevant     INTEGER NOT NULL DEFAULT 0,
    extraction_json TEXT,
    first_seen      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS matches (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_id  INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    source_key  TEXT NOT NULL,
    platform    TEXT NOT NULL,
    url         TEXT,
    author      TEXT,
    title       TEXT,
    snippet     TEXT,
    image_url   TEXT,
    ai_summary  TEXT,
    direction   TEXT NOT NULL,
    confidence  INTEGER NOT NULL,
    breakdown   TEXT NOT NULL DEFAULT '{}',
    status      TEXT NOT NULL DEFAULT 'pending',
    emailed     INTEGER NOT NULL DEFAULT 0,
    posted_at   TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    UNIQUE(profile_id, source_key)
);
CREATE INDEX IF NOT EXISTS idx_matches_profile ON matches(profile_id, status);
CREATE INDEX IF NOT EXISTS idx_matches_conf ON matches(confidence);

CREATE TABLE IF NOT EXISTS sources (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    kind       TEXT NOT NULL,
    value      TEXT NOT NULL,
    enabled    INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    UNIQUE(kind, value)
);

CREATE TABLE IF NOT EXISTS scan_logs (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    level   TEXT NOT NULL,      -- info | match | warn | error
    message TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

LOG_RETENTION = 1000


def utcnow() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(settings.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(seed: bool = True) -> None:
    settings.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        conn.executescript(SCHEMA)
        # v1.1 migration: shared "How you're connected" card facts
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(profiles)")}
        if "connection_info" not in cols:
            conn.execute("ALTER TABLE profiles ADD COLUMN connection_info TEXT NOT NULL DEFAULT '{}'")
        if seed:
            seeded = conn.execute("SELECT value FROM app_meta WHERE key='sources_seeded'").fetchone()
            if not seeded:
                now = utcnow()
                for kind, values in DEFAULT_SOURCES.items():
                    for v in values:
                        conn.execute(
                            "INSERT OR IGNORE INTO sources(kind, value, enabled, created_at) VALUES (?,?,1,?)",
                            (kind, v, now),
                        )
                conn.execute("INSERT OR REPLACE INTO app_meta(key, value) VALUES ('sources_seeded','1')")
        for key in ("posts_scanned", "images_analyzed", "gemini_calls"):
            conn.execute("INSERT OR IGNORE INTO app_meta(key, value) VALUES (?, '0')", (key,))


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _clean_info(info: dict | None, fields: list[str] = PERSON_FIELDS) -> dict:
    out: dict[str, Any] = {}
    for f in fields:
        v = (info or {}).get(f)
        if v is None:
            continue
        if isinstance(v, str):
            v = v.strip()
            if not v:
                continue
        out[f] = v
    return out


def _profile_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["is_active"] = bool(d["is_active"])
    d["my_info"] = json.loads(d.get("my_info") or "{}")
    d["twin_info"] = json.loads(d.get("twin_info") or "{}")
    d["connection_info"] = json.loads(d.get("connection_info") or "{}")
    return d


def _match_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["emailed"] = bool(d["emailed"])
    d["breakdown"] = json.loads(d.get("breakdown") or "{}")
    return d


# --------------------------------------------------------------------------- #
# profiles
# --------------------------------------------------------------------------- #
def list_profiles(active_only: bool = False) -> list[dict]:
    sql = "SELECT * FROM profiles"
    if active_only:
        sql += " WHERE is_active=1"
    sql += " ORDER BY id"
    with connect() as conn:
        return [_profile_row(r) for r in conn.execute(sql).fetchall()]


def get_profile(profile_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM profiles WHERE id=?", (profile_id,)).fetchone()
        return _profile_row(row) if row else None


def create_profile(data: dict) -> dict:
    now = utcnow()
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO profiles(name, alert_email, alert_threshold, gallery_threshold, is_active,
                                    my_info, twin_info, connection_info, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                data["name"].strip(),
                (data.get("alert_email") or "").strip(),
                int(data.get("alert_threshold", 75)),
                int(data.get("gallery_threshold", 40)),
                1 if data.get("is_active", True) else 0,
                json.dumps(_clean_info(data.get("my_info"))),
                json.dumps(_clean_info(data.get("twin_info"))),
                json.dumps(_clean_info(data.get("connection_info"), CONNECTION_FIELDS)),
                now,
                now,
            ),
        )
        pid = cur.lastrowid
    return get_profile(pid)  # type: ignore[arg-type]


def update_profile(profile_id: int, data: dict) -> dict | None:
    with connect() as conn:
        cur = conn.execute(
            """UPDATE profiles SET name=?, alert_email=?, alert_threshold=?, gallery_threshold=?,
                   is_active=?, my_info=?, twin_info=?, connection_info=?, updated_at=? WHERE id=?""",
            (
                data["name"].strip(),
                (data.get("alert_email") or "").strip(),
                int(data.get("alert_threshold", 75)),
                int(data.get("gallery_threshold", 40)),
                1 if data.get("is_active", True) else 0,
                json.dumps(_clean_info(data.get("my_info"))),
                json.dumps(_clean_info(data.get("twin_info"))),
                json.dumps(_clean_info(data.get("connection_info"), CONNECTION_FIELDS)),
                utcnow(),
                profile_id,
            ),
        )
        if cur.rowcount == 0:
            return None
    return get_profile(profile_id)


def delete_profile(profile_id: int) -> bool:
    with connect() as conn:
        conn.execute("DELETE FROM matches WHERE profile_id=?", (profile_id,))
        cur = conn.execute("DELETE FROM profiles WHERE id=?", (profile_id,))
        return cur.rowcount > 0


# --------------------------------------------------------------------------- #
# seen items (dedup + cached extraction for re-scoring)
# --------------------------------------------------------------------------- #
MAX_EXTRACTION_ATTEMPTS = 3


def is_seen(source_key: str) -> bool:
    with connect() as conn:
        row = conn.execute(
            "SELECT status, attempts FROM seen_items WHERE source_key=?", (source_key,)
        ).fetchone()
    if not row:
        return False
    if row["status"] == "error":
        return row["attempts"] >= MAX_EXTRACTION_ATTEMPTS
    return True


def mark_seen(item: Any, status: str, extraction: dict | None = None) -> None:
    """Record an item. status: done | filtered | error."""
    now = utcnow()
    relevant = 1 if (extraction and extraction.get("is_relevant")) else 0
    with connect() as conn:
        conn.execute(
            """INSERT INTO seen_items(source_key, platform, url, author, title, snippet, image_url, posted_at,
                                      status, attempts, is_relevant, extraction_json, first_seen, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(source_key) DO UPDATE SET
                   status=excluded.status,
                   attempts=seen_items.attempts + CASE WHEN excluded.status='error' THEN 1 ELSE 0 END,
                   is_relevant=excluded.is_relevant,
                   extraction_json=COALESCE(excluded.extraction_json, seen_items.extraction_json),
                   image_url=COALESCE(excluded.image_url, seen_items.image_url),
                   updated_at=excluded.updated_at""",
            (
                item.source_key,
                item.platform,
                item.url,
                item.author,
                item.title,
                item.snippet,
                item.primary_image,
                item.posted_at,
                status,
                1 if status == "error" else 0,
                relevant,
                json.dumps(extraction) if extraction is not None else None,
                now,
                now,
            ),
        )


def relevant_seen_items() -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM seen_items WHERE is_relevant=1 AND extraction_json IS NOT NULL"
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["extraction"] = json.loads(d.pop("extraction_json"))
        out.append(d)
    return out


# --------------------------------------------------------------------------- #
# matches
# --------------------------------------------------------------------------- #
def insert_match(profile_id: int, item: dict, extraction: dict, score: dict) -> int | None:
    """Insert a match; returns new id, or None if this profile already has it."""
    now = utcnow()
    with connect() as conn:
        cur = conn.execute(
            """INSERT OR IGNORE INTO matches(profile_id, source_key, platform, url, author, title, snippet,
                    image_url, ai_summary, direction, confidence, breakdown, status, emailed, posted_at,
                    created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'pending',0,?,?,?)""",
            (
                profile_id,
                item["source_key"],
                item["platform"],
                item.get("url"),
                item.get("author"),
                item.get("title"),
                item.get("snippet"),
                item.get("image_url"),
                extraction.get("raw_summary"),
                score["direction"],
                int(score["confidence"]),
                json.dumps(score["breakdown"]),
                item.get("posted_at"),
                now,
                now,
            ),
        )
        return cur.lastrowid if cur.rowcount else None


def get_match(match_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT m.*, p.name AS profile_name FROM matches m JOIN profiles p ON p.id=m.profile_id WHERE m.id=?",
            (match_id,),
        ).fetchone()
        return _match_row(row) if row else None


def list_matches(
    profile_id: int | None = None,
    status: str | None = None,
    platform: str | None = None,
    direction: str | None = None,
    min_confidence: int = 0,
    sort: str = "confidence",
    limit: int = 500,
) -> list[dict]:
    where = ["m.confidence >= ?"]
    params: list[Any] = [min_confidence]
    if profile_id:
        where.append("m.profile_id = ?")
        params.append(profile_id)
    if status and status != "all":
        where.append("m.status = ?")
        params.append(status)
    if platform and platform != "all":
        where.append("m.platform = ?")
        params.append(platform)
    if direction and direction != "all":
        where.append("m.direction = ?")
        params.append(direction)
    order = "m.created_at DESC, m.id DESC" if sort == "newest" else "m.confidence DESC, m.created_at DESC"
    sql = f"""SELECT m.*, p.name AS profile_name FROM matches m
              JOIN profiles p ON p.id = m.profile_id
              WHERE {' AND '.join(where)} ORDER BY {order} LIMIT ?"""
    params.append(limit)
    with connect() as conn:
        return [_match_row(r) for r in conn.execute(sql, params).fetchall()]


def set_match_status(match_id: int, status: str) -> tuple[str, dict] | None:
    """Returns (previous_status, updated_match) or None if not found."""
    if status not in MATCH_STATUSES:
        raise ValueError(f"invalid status {status!r}")
    with connect() as conn:
        row = conn.execute("SELECT status FROM matches WHERE id=?", (match_id,)).fetchone()
        if not row:
            return None
        conn.execute("UPDATE matches SET status=?, updated_at=? WHERE id=?", (status, utcnow(), match_id))
    return row["status"], get_match(match_id)  # type: ignore[return-value]


def mark_emailed(match_id: int) -> None:
    with connect() as conn:
        conn.execute("UPDATE matches SET emailed=1, updated_at=? WHERE id=?", (utcnow(), match_id))


def match_counts() -> dict:
    with connect() as conn:
        rows = conn.execute("SELECT status, COUNT(*) c FROM matches GROUP BY status").fetchall()
    out = {s: 0 for s in MATCH_STATUSES}
    out.update({r["status"]: r["c"] for r in rows})
    out["total"] = sum(out[s] for s in MATCH_STATUSES)
    return out


# --------------------------------------------------------------------------- #
# sources
# --------------------------------------------------------------------------- #
def list_sources(kind: str | None = None, enabled_only: bool = False) -> list[dict]:
    where, params = [], []
    if kind:
        where.append("kind=?")
        params.append(kind)
    if enabled_only:
        where.append("enabled=1")
    sql = "SELECT * FROM sources" + (f" WHERE {' AND '.join(where)}" if where else "") + " ORDER BY kind, id"
    with connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [{**dict(r), "enabled": bool(r["enabled"])} for r in rows]


def add_source(kind: str, value: str) -> dict:
    if kind not in SOURCE_KINDS:
        raise ValueError(f"invalid source kind {kind!r}")
    value = value.strip()
    if kind == "subreddit":
        value = value.removeprefix("/").removeprefix("r/").strip("/ ")
    if not value:
        raise ValueError("value is empty")
    with connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO sources(kind, value, enabled, created_at) VALUES (?,?,1,?)",
            (kind, value, utcnow()),
        )
        row = conn.execute("SELECT * FROM sources WHERE kind=? AND value=?", (kind, value)).fetchone()
    return {**dict(row), "enabled": bool(row["enabled"])}


def set_source_enabled(source_id: int, enabled: bool) -> bool:
    with connect() as conn:
        return conn.execute("UPDATE sources SET enabled=? WHERE id=?", (1 if enabled else 0, source_id)).rowcount > 0


def delete_source(source_id: int) -> bool:
    with connect() as conn:
        return conn.execute("DELETE FROM sources WHERE id=?", (source_id,)).rowcount > 0


# --------------------------------------------------------------------------- #
# logs + meta
# --------------------------------------------------------------------------- #
def log(level: str, message: str) -> None:
    with connect() as conn:
        conn.execute("INSERT INTO scan_logs(ts, level, message) VALUES (?,?,?)", (utcnow(), level, message[:2000]))
        conn.execute(
            "DELETE FROM scan_logs WHERE id <= (SELECT MAX(id) FROM scan_logs) - ?", (LOG_RETENTION,)
        )


def recent_logs(limit: int = 100) -> list[dict]:
    with connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM scan_logs ORDER BY id DESC LIMIT ?", (limit,))]


def get_meta(key: str, default: str | None = None) -> str | None:
    with connect() as conn:
        row = conn.execute("SELECT value FROM app_meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(key: str, value: Any) -> None:
    with connect() as conn:
        conn.execute("INSERT OR REPLACE INTO app_meta(key, value) VALUES (?,?)", (key, str(value)))


def incr_meta(key: str, amount: int = 1) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO app_meta(key, value) VALUES (?, ?)
               ON CONFLICT(key) DO UPDATE SET value = CAST(COALESCE(value,'0') AS INTEGER) + ?""",
            (key, str(amount), amount),
        )


def all_meta() -> dict:
    with connect() as conn:
        return {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM app_meta")}
