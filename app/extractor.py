"""Text + screenshot extraction with Gemini (google-genai SDK).

Pipeline per item:
  1. `prefilter()`  – cheap local keyword check (no API cost)
  2. `download_images()` – size / content-type checked image bytes
  3. `GeminiExtractor.extract()` – paced, retried, strict-JSON vision call
  4. `normalize_extraction()` – coerce the model output to our schema
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from datetime import date
from typing import Any

import requests

from .config import settings
from .db import CONNECTION_FIELDS, PERSON_FIELDS
from .models import Item

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# 1. local pre-filter
# --------------------------------------------------------------------------- #
ALWAYS_PASS_COMMUNITIES = {"myaudiotwins", "myaudiotwin"}
STRONG_KEYWORDS = (
    "audio twin", "audiotwin", "audio-twin", "audio twins", "my twin", "listening twin",
    "music twin", "spotify twin", "sound twin", "find my twin", "found my twin", "your twin",
    "how you're connected", "how youre connected", "top artists are the same", "parallel lives",
)
WRAPPED_KEYWORDS = ("wrapped", "spotify")
TWIN_HINTS = ("twin", "match", "same stats", "is this you", "looking for", "are you")


def prefilter(item: Item) -> bool:
    if item.platform == "reddit" and item.community.lower() in ALWAYS_PASS_COMMUNITIES:
        return True
    text = f"{item.title}\n{item.text}\n{item.context}".lower()
    if any(k in text for k in STRONG_KEYWORDS):
        return True
    if any(k in text for k in WRAPPED_KEYWORDS) and any(h in text for h in TWIN_HINTS):
        return True
    # A comment inside a detected Audio Twin megathread is in-context even if terse,
    # as long as it carries some content (a screenshot or a few words of stats).
    if "megathread" in item.context.lower() or "audio twin" in item.context.lower():
        return bool(item.image_urls) or len(item.text.strip()) >= 25
    return False


# --------------------------------------------------------------------------- #
# 2. image download
# --------------------------------------------------------------------------- #
IMAGE_MIME_OK = ("image/jpeg", "image/png", "image/webp", "image/heic", "image/heif", "image/gif")
_http = requests.Session()
_http.headers.update({"User-Agent": settings.REDDIT_USER_AGENT})


def download_image(url: str) -> tuple[bytes, str] | None:
    try:
        with _http.get(url, stream=True, timeout=20) as r:
            if r.status_code != 200:
                return None
            ctype = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype not in IMAGE_MIME_OK:
                return None
            declared = int(r.headers.get("Content-Length") or 0)
            if declared and declared > settings.MAX_IMAGE_BYTES:
                return None
            buf = bytearray()
            for chunk in r.iter_content(64 * 1024):
                buf.extend(chunk)
                if len(buf) > settings.MAX_IMAGE_BYTES:
                    return None
            if len(buf) < 1024:          # tracking pixels / broken images
                return None
            return bytes(buf), ctype
    except requests.RequestException as e:
        log.debug("image download failed %s: %s", url, e)
        return None


def download_images(urls: list[str], limit: int | None = None) -> list[tuple[bytes, str]]:
    limit = limit or settings.MAX_IMAGES_PER_ITEM
    out = []
    for u in urls:
        if len(out) >= limit:
            break
        got = download_image(u)
        if got:
            out.append(got)
    return out


# --------------------------------------------------------------------------- #
# 3. Gemini call
# --------------------------------------------------------------------------- #
PROMPT = """You analyse social-media posts about Spotify Wrapped 2026's "Audio Twin" feature.
Spotify pairs each listener with an anonymous stranger (their "Audio Twin") whose listening is most similar.
Wrapped shows two story cards about the twin, which people screenshot and post hoping to find each other:

CARD 1 (the twin card, green text on dark background) reads like:
  "Your audio twin is close to  Oxford, England"
  Age 23 | Star sign Aquarius | Usually listens Afternoon | Joined Spotify February 2017
  -> every value on this card describes THE TWIN (not the poster). Location is approximate ("close to").

CARD 2 ("How you're connected", artist photos around a two-faces logo) reads like:
  "You two hop from Childish Gambino to Gigi Masin without missing a beat. 32 of your top artists are the same.
   And you each played 9 by Dean Blunt, Panda Bear more than 23 times. Parallel lives."
  plus a "now playing" bar at the top of the story, e.g. "Call Me • Gigi Masin".
  -> these facts are SHARED: both twins see the identical card.

Extract three groups of facts:

- "self_info": facts about THE POSTER THEMSELVES (e.g. "I'm 24, Leo, from Austin", "I joined in 2014",
  "I mostly listen at night").
- "seeking_twin_info": facts about THE POSTER'S AUDIO TWIN, i.e. the person they are looking for. Every value on
  a CARD 1 screenshot goes here. Text like "my twin is a 27 y/o Virgo near Berlin" or "looking for a Scorpio in
  Toronto who joined March 2016" also goes here.
- "connection_info": facts from a CARD 2 screenshot or text describing it:
    shared_artists       – every artist named on the card (the "hop from X to Y" artists and the artists of the
                           played song), comma-separated, e.g. "Childish Gambino, Gigi Masin, Dean Blunt, Panda Bear"
    shared_artist_count  – the number in "N of your top artists are the same", digits only, e.g. "32"
    shared_track         – the song both played, as "Song - Artist(s)", e.g. "9 - Dean Blunt, Panda Bear"
    shared_track_plays   – the number in "more than N times", digits only, e.g. "23"
    story_song           – the song in the now-playing bar, as "Song - Artist", e.g. "Call Me - Gigi Masin"

Rules:
- NEVER guess, infer or invent. If a field is not explicitly stated or clearly visible, use null.
- Normalise: age as a number string ("23") or a range ("24-26"); city as just the city/town ("Oxford");
  country as the country/region shown after the comma ("England"); star_sign as one zodiac word;
  listening_time as one of "morning", "afternoon", "evening", "night"; spotify_join_date as "Month YYYY" or "YYYY".
- extra_notes: other distinctive identifying clues (short), else null.
- is_relevant = true only if the post is about Spotify Wrapped Audio Twins (finding/sharing a twin or
  twin stats). Memes, complaints, or generic Wrapped posts with no twin info are false.
- raw_summary: ONE concise sentence describing what the post says, e.g.
  "Poster shares their Audio Twin card: 23-year-old Aquarius near Oxford, England, afternoon listener, joined Feb 2017."
- Output JSON only, matching the schema.

POST METADATA
Platform: {platform}
Community: {community}
Context: {context}
Author: {author}
Title: {title}

POST TEXT
{text}

{image_note}
"""


def _response_schema():
    from google.genai import types

    def obj(fields):
        return types.Schema(
            type=types.Type.OBJECT,
            nullable=True,
            properties={f: types.Schema(type=types.Type.STRING, nullable=True) for f in fields},
        )

    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "is_relevant": types.Schema(type=types.Type.BOOLEAN),
            "raw_summary": types.Schema(type=types.Type.STRING),
            "self_info": obj(PERSON_FIELDS),
            "seeking_twin_info": obj(PERSON_FIELDS),
            "connection_info": obj(CONNECTION_FIELDS),
        },
        required=["is_relevant", "raw_summary", "self_info", "seeking_twin_info", "connection_info"],
    )


class QuotaExceeded(RuntimeError):
    pass


class GeminiExtractor:
    """Thread-safe, globally paced Gemini client."""

    _lock = threading.Lock()
    _last_call = 0.0

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.model = model or settings.GEMINI_MODEL
        self._client = None

    @property
    def client(self):
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    # ---- daily budget tracking (persisted in app_meta) ----
    @staticmethod
    def calls_today() -> int:
        from . import db

        if db.get_meta("gemini_calls_date") != date.today().isoformat():
            return 0
        return int(db.get_meta("gemini_calls_today", "0") or 0)

    @staticmethod
    def _count_call() -> None:
        from . import db

        today = date.today().isoformat()
        if db.get_meta("gemini_calls_date") != today:
            db.set_meta("gemini_calls_date", today)
            db.set_meta("gemini_calls_today", 0)
        db.incr_meta("gemini_calls_today")
        db.incr_meta("gemini_calls")

    def _pace(self) -> None:
        with GeminiExtractor._lock:
            wait = settings.GEMINI_MIN_INTERVAL_SECONDS - (time.monotonic() - GeminiExtractor._last_call)
            if wait > 0:
                time.sleep(wait)
            GeminiExtractor._last_call = time.monotonic()

    def extract(self, item: Item, images: list[tuple[bytes, str]]) -> dict:
        from google.genai import errors, types

        if self.calls_today() >= settings.GEMINI_DAILY_LIMIT:
            raise QuotaExceeded(f"daily Gemini budget of {settings.GEMINI_DAILY_LIMIT} calls reached")

        image_note = (
            f"{len(images)} attached image(s) follow — read all visible text in them carefully."
            if images else "No images attached."
        )
        prompt = PROMPT.format(
            platform=item.platform,
            community=item.community or "-",
            context=item.context or "-",
            author=item.author or "-",
            title=item.title or "-",
            text=(item.text or "")[:6000] or "-",
            image_note=image_note,
        )
        contents: list[Any] = [prompt]
        contents += [types.Part.from_bytes(data=b, mime_type=m) for b, m in images]
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_response_schema(),
            temperature=0.1,
        )

        last_err: Exception | None = None
        for attempt in range(3):
            self._pace()
            try:
                self._count_call()
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                return normalize_extraction(parse_json(resp.text or ""))
            except errors.APIError as e:
                last_err = e
                code = getattr(e, "code", None)
                if code == 429:
                    delay = _retry_delay(str(e)) or 20 * (attempt + 1)
                    if "PerDay" in str(e) or "per day" in str(e).lower():
                        raise QuotaExceeded(f"Gemini daily quota exhausted: {e}") from e
                    log.warning("Gemini 429; sleeping %ss", delay)
                    time.sleep(min(delay, 90))
                    continue
                if code and 500 <= int(code) < 600:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise
            except (ValueError, json.JSONDecodeError) as e:
                last_err = e
                continue
        raise RuntimeError(f"Gemini extraction failed after retries: {last_err}")


def _retry_delay(msg: str) -> int | None:
    m = re.search(r"retry(?:Delay)?['\"]?\s*[:=]?\s*['\"]?(\d+)(?:\.\d+)?s", msg, re.I)
    return int(m.group(1)) + 1 if m else None


# --------------------------------------------------------------------------- #
# 4. output normalisation
# --------------------------------------------------------------------------- #
NULLISH = {"", "null", "none", "n/a", "na", "unknown", "not specified", "not mentioned", "unspecified", "-", "?"}


def parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    data = json.loads(text)
    if isinstance(data, list):
        data = data[0] if data else {}
    if not isinstance(data, dict):
        raise ValueError("model did not return a JSON object")
    return data


def _clean_value(v: Any) -> str | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (list, tuple)):
        v = ", ".join(str(x) for x in v if x not in (None, ""))
    s = str(v).strip()
    return None if s.lower() in NULLISH else s


NUMERIC_FIELDS = {"shared_artist_count", "shared_track_plays"}


def _clean_info(info: Any, fields: list[str] = PERSON_FIELDS) -> dict:
    if not isinstance(info, dict):
        return {}
    out = {}
    for f in fields:
        v = _clean_value(info.get(f))
        if v is None:
            continue
        if f == "age":
            nums = [int(n) for n in re.findall(r"\d{1,3}", v)]
            if not nums or not all(10 <= n <= 110 for n in nums):
                continue
        if f in NUMERIC_FIELDS:
            m = re.search(r"\d+", v)
            if not m:
                continue
            v = m.group(0)
        out[f] = v
    return out


def normalize_extraction(data: dict) -> dict:
    self_info = _clean_info(data.get("self_info"))
    seeking = _clean_info(data.get("seeking_twin_info"))
    connection = _clean_info(data.get("connection_info"), CONNECTION_FIELDS)
    relevant = bool(data.get("is_relevant")) and bool(self_info or seeking or connection)
    return {
        "is_relevant": relevant,
        "raw_summary": (_clean_value(data.get("raw_summary")) or "")[:400],
        "self_info": self_info,
        "seeking_twin_info": seeking,
        "connection_info": connection,
    }
