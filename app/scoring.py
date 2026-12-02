"""Audio Twin scoring engine, built around the real Wrapped 2026 cards.

Direction A  (matches_my_twin):  poster.self_info          vs profile.twin_info
Direction B  (matches_me):       poster.seeking_twin_info  vs profile.my_info
Connection   (same_connection):  poster.connection_info    vs profile.connection_info
             ("How you're connected" card: both twins see the identical card)
Mutual       (mutual):           two or more of the above >= MUTUAL_MIN -> noisy-OR boost

Each field comparator returns a FieldResult with a similarity in [0, 1] and a
`contradiction` flag for evidence that the two people *cannot* be the same
(wrong star sign, age off by 2+, different country, different join year,
different "N of your top artists are the same" count, different play count).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Callable

# --------------------------------------------------------------------------- #
# tunables
# --------------------------------------------------------------------------- #
HIGH, MED = 3.0, 1.5
# Card 1 ("Your audio twin is close to …"): facts about one person
PERSON_WEIGHTS: dict[str, float] = {
    "city": HIGH,
    "age": HIGH,
    "star_sign": HIGH,
    "spotify_join_date": HIGH,
    "country": MED,
    "listening_time": MED,
}
# Card 2 ("How you're connected"): facts shared by both twins
CONNECTION_WEIGHTS: dict[str, float] = {
    "shared_artist_count": HIGH,
    "shared_track": HIGH,
    "shared_artists": HIGH,
    "shared_track_plays": MED,
    "story_song": MED,
}
FIELD_WEIGHTS = {**PERSON_WEIGHTS, **CONNECTION_WEIGHTS}
FIELD_LABELS = {
    "age": "Age",
    "city": "Close to",
    "country": "Country / region",
    "star_sign": "Star sign",
    "listening_time": "Usually listens",
    "spotify_join_date": "Joined Spotify",
    "shared_artists": "Shared artists",
    "shared_artist_count": "Top artists in common",
    "shared_track": "Song you both played",
    "shared_track_plays": "Played more than (times)",
    "story_song": "Story song",
}
# Compared weight needed for full confidence (≈ 3 high + 1 medium field).
# With these values a single perfect high-weight field scores ~37%, two ~64%,
# three ~91%, and three high + one medium field can reach 100%.
FULL_COVERAGE_WEIGHT = 10.0
COVERAGE_FLOOR = 0.1          # damping applied when coverage -> 0
CONTRADICTION_FACTOR = 0.4    # multiplier per explicit contradiction
MATCHED_THRESHOLD = 0.5       # field similarity that counts as a "matched" pill
MUTUAL_MIN = 40               # 2+ directions must reach this for a mutual match

DIRECTION_MY_TWIN = "matches_my_twin"
DIRECTION_ME = "matches_me"
DIRECTION_CONNECTION = "same_connection"
DIRECTION_MUTUAL = "mutual"


@dataclass
class FieldResult:
    score: float
    contradiction: bool = False


# --------------------------------------------------------------------------- #
# normalisation helpers
# --------------------------------------------------------------------------- #
def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def norm(s: Any) -> str:
    if s is None:
        return ""
    s = _strip_accents(str(s)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


STOPWORDS = {"the", "a", "an", "and", "of", "by", "ft", "feat", "featuring", "with", "music", "x", "s"}


def tokens(s: Any) -> set[str]:
    return {t for t in norm(s).split() if t not in STOPWORDS and len(t) > 1}


def is_blank(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, str):
        if not v.strip() or v.strip() in {"-", "?", "—"}:
            return True
        # symbol-only values (e.g. a zodiac glyph) are NOT blank; comparators decide
        return norm(v) in {"null", "none", "unknown", "n a", "na", "not specified", "not mentioned", "unspecified"}
    if isinstance(v, (list, tuple, set)):
        return len(v) == 0
    return False


# --------------------------------------------------------------------------- #
# age
# --------------------------------------------------------------------------- #
def parse_age(v: Any) -> tuple[int, int] | None:
    """Returns an inclusive (low, high) age range."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        n = int(v)
        return (n, n) if 10 <= n <= 110 else None
    s = norm(v)
    if not s:
        return None
    decade = re.search(r"\b(early|mid|late)?\s*(\d)0s\b", s)
    nums = [int(n) for n in re.findall(r"(?<!\d)(\d{2,3})(?!\d)", s) if 10 <= int(n) <= 110]
    if len(nums) >= 2 and re.search(r"\d{2}\s*(?:-|to|\s)\s*\d{2}", str(v).lower()):
        lo, hi = sorted(nums[:2])
        if hi - lo <= 10:
            return lo, hi
    if nums:
        return nums[0], nums[0]
    if decade:
        base = int(decade.group(2)) * 10
        part = decade.group(1)
        if part == "early":
            return base, base + 3
        if part == "mid":
            return base + 3, base + 6
        if part == "late":
            return base + 6, base + 9
        return base, base + 9
    return None


def compare_age(a: Any, b: Any) -> FieldResult | None:
    ra, rb = parse_age(a), parse_age(b)
    if not ra or not rb:
        return None
    # distance between the two ranges (0 if they overlap)
    gap = max(0, max(ra[0], rb[0]) - min(ra[1], rb[1]))
    exact = ra[0] == ra[1] and rb[0] == rb[1]
    if gap == 0:
        return FieldResult(1.0 if exact else 0.85)
    if gap == 1:
        return FieldResult(0.75)
    return FieldResult(0.0, contradiction=True)


# --------------------------------------------------------------------------- #
# location
# --------------------------------------------------------------------------- #
CITY_ALIASES = {
    "nyc": "new york", "new york city": "new york", "ny": "new york", "manhattan": "new york",
    "brooklyn": "new york", "queens": "new york", "bronx": "new york",
    "la": "los angeles", "l a": "los angeles", "sf": "san francisco", "san fran": "san francisco",
    "dc": "washington", "washington dc": "washington", "washington d c": "washington",
    "philly": "philadelphia", "chi": "chicago", "chitown": "chicago", "atl": "atlanta",
    "vegas": "las vegas", "nola": "new orleans", "htx": "houston", "pdx": "portland",
    "cdmx": "mexico city", "ciudad de mexico": "mexico city", "sao paulo": "sao paulo",
    "muenchen": "munich", "munchen": "munich", "koln": "cologne", "koeln": "cologne",
    "wien": "vienna", "roma": "rome", "milano": "milan", "lisboa": "lisbon", "praha": "prague",
    "kobenhavn": "copenhagen", "bombay": "mumbai", "bengaluru": "bangalore", "tlv": "tel aviv",
    "tel aviv yafo": "tel aviv", "ldn": "london", "mcr": "manchester", "the bay": "san francisco",
    "bay area": "san francisco",
}
CITY_NOISE = {"city", "metro", "area", "greater", "downtown"}

COUNTRY_ALIASES = {
    "us": "united states", "usa": "united states", "u s": "united states", "u s a": "united states",
    "united states of america": "united states", "america": "united states", "the us": "united states",
    "the states": "united states",
    "uk": "united kingdom", "u k": "united kingdom", "great britain": "united kingdom", "britain": "united kingdom",
    "england": "united kingdom", "scotland": "united kingdom", "wales": "united kingdom",
    "northern ireland": "united kingdom", "gb": "united kingdom",
    "uae": "united arab emirates", "deutschland": "germany", "espana": "spain", "brasil": "brazil",
    "nederland": "netherlands", "the netherlands": "netherlands", "holland": "netherlands",
    "south korea": "korea", "republic of korea": "korea", "rok": "korea",
    "aus": "australia", "oz": "australia", "nz": "new zealand", "aotearoa": "new zealand",
    "ph": "philippines", "pinas": "philippines", "mx": "mexico", "ca": "canada", "can": "canada",
    "de": "germany", "fr": "france", "it": "italy", "ie": "ireland", "in": "india", "il": "israel",
    "türkiye": "turkey", "turkiye": "turkey", "czechia": "czech republic",
}


def norm_city(v: Any) -> str:
    s = norm(v)
    # "Austin, TX" -> "austin tx" ; keep only the first comma-separated chunk for alias lookup too
    first = norm(str(v).split(",")[0]) if v is not None else ""
    for cand in (s, first):
        if cand in CITY_ALIASES:
            return CITY_ALIASES[cand]
    words = [w for w in first.split() if w not in CITY_NOISE]
    return " ".join(words) or first


def compare_city(a: Any, b: Any) -> FieldResult | None:
    if is_blank(a) or is_blank(b):
        return None
    ca, cb = norm_city(a), norm_city(b)
    fa, fb = norm(a), norm(b)
    if ca == cb:
        return FieldResult(1.0)
    # substring either way (e.g. "brooklyn new york" vs "new york")
    if (len(ca) >= 3 and ca in fb) or (len(cb) >= 3 and cb in fa):
        return FieldResult(0.85)
    r = ratio(ca, cb)
    if r >= 0.85:          # typo-level difference, e.g. "Pittsburg" / "Pittsburgh"
        return FieldResult(0.8)
    if r >= 0.7:
        return FieldResult(0.4)
    return FieldResult(0.0)


def norm_country(v: Any) -> str:
    s = norm(v)
    return COUNTRY_ALIASES.get(s, s)


def compare_country(a: Any, b: Any) -> FieldResult | None:
    if is_blank(a) or is_blank(b):
        return None
    ca, cb = norm_country(a), norm_country(b)
    if ca == cb or ratio(ca, cb) >= 0.88:
        return FieldResult(1.0)
    if (len(ca) > 3 and ca in cb) or (len(cb) > 3 and cb in ca):
        return FieldResult(0.9)
    return FieldResult(0.0, contradiction=True)


# --------------------------------------------------------------------------- #
# star sign
# --------------------------------------------------------------------------- #
SIGNS = ["aries", "taurus", "gemini", "cancer", "leo", "virgo", "libra",
         "scorpio", "sagittarius", "capricorn", "aquarius", "pisces"]
SIGN_GLYPHS = dict(zip("♈♉♊♋♌♍♎♏♐♑♒♓", SIGNS))
SIGN_ALIASES = {"sag": "sagittarius", "sagg": "sagittarius", "cap": "capricorn", "scorp": "scorpio",
                "aqua": "aquarius", "cancerian": "cancer", "leonine": "leo", "virgoan": "virgo",
                "taurean": "taurus", "arian": "aries", "piscean": "pisces", "libran": "libra",
                "capricornian": "capricorn", "sagittarian": "sagittarius", "geminian": "gemini",
                "aquarian": "aquarius", "scorpion": "scorpio"}


def norm_sign(v: Any) -> str | None:
    if v is None:
        return None
    raw = str(v)
    for glyph, sign in SIGN_GLYPHS.items():
        if glyph in raw:
            return sign
    if is_blank(v):
        return None
    s = norm(raw)
    for word in s.split():
        if word in SIGNS:
            return word
        if word in SIGN_ALIASES:
            return SIGN_ALIASES[word]
    best = max(SIGNS, key=lambda sg: ratio(s, sg))
    return best if ratio(s, best) >= 0.8 else None


def compare_star_sign(a: Any, b: Any) -> FieldResult | None:
    sa, sb = norm_sign(a), norm_sign(b)
    if not sa or not sb:
        return None
    return FieldResult(1.0) if sa == sb else FieldResult(0.0, contradiction=True)


# --------------------------------------------------------------------------- #
# listening time
# --------------------------------------------------------------------------- #
# The Wrapped card shows one word under "Usually listens" (e.g. "Afternoon").
TIME_BUCKETS = ["morning", "afternoon", "evening", "night"]


def norm_listening_time(v: Any) -> str | None:
    s = norm(v)
    if not s:
        return None
    if "tonight" not in s and any(k in s for k in (
            "night", "midnight", "after dark", "overnight", "early hours", "small hours",
            "3am", "2am", "1am", "nocturnal")):
        return "night"
    if any(k in s for k in ("evening", "dusk", "sunset", "after work")):
        return "evening"
    if any(k in s for k in ("afternoon", "midday", "lunch", "noon")):
        return "afternoon"
    if any(k in s for k in ("morning", "sunrise", "dawn", "am commute", "breakfast")):
        return "morning"
    return None


def compare_listening_time(a: Any, b: Any) -> FieldResult | None:
    ta, tb = norm_listening_time(a), norm_listening_time(b)
    if not ta or not tb:
        return None
    if ta == tb:
        return FieldResult(1.0)
    if abs(TIME_BUCKETS.index(ta) - TIME_BUCKETS.index(tb)) == 1:
        return FieldResult(0.4)
    return FieldResult(0.0)


# --------------------------------------------------------------------------- #
# spotify join date
# --------------------------------------------------------------------------- #
MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1)}


def parse_join_date(v: Any) -> tuple[int | None, int | None]:
    if v is None:
        return None, None
    s = norm(v)
    year = None
    m = re.search(r"\b(20[0-3]\d)\b", s)
    if m:
        year = int(m.group(1))
    else:
        m2 = re.search(r"\b'?(0[6-9]|[12]\d)\b", str(v))  # '14 -> 2014
        if m2 and ("'" in str(v) or "/" in str(v)):
            year = 2000 + int(m2.group(1))
    month = None
    for word in s.split():
        for name, num in MONTHS.items():
            if len(word) >= 3 and name.startswith(word):
                month = num
                break
        if month:
            break
    if month is None:
        mm = re.search(r"\b(0?[1-9]|1[0-2])\s*[/\-.]\s*(?:20)?\d{2}\b", str(v))
        if mm:
            month = int(mm.group(1))
    return year, month


def compare_join_date(a: Any, b: Any) -> FieldResult | None:
    ya, ma = parse_join_date(a)
    yb, mb = parse_join_date(b)
    if not ya or not yb:
        return None
    if ya != yb:
        return FieldResult(0.0, contradiction=True)
    if ma and mb:
        if ma == mb:
            return FieldResult(1.0)
        return FieldResult(0.5 if abs(ma - mb) <= 1 else 0.3)
    return FieldResult(0.85)


# --------------------------------------------------------------------------- #
# music: tracks, genres, artists
# --------------------------------------------------------------------------- #
def split_track(v: Any) -> tuple[str, str]:
    raw = str(v or "")
    raw = re.sub(r"[\"“”]", "", raw)
    for sep in (" - ", " – ", " — ", " by ", " BY ", " By "):
        if sep in raw:
            song, artist = raw.split(sep, 1)
            return norm(song), norm(artist)
    return norm(raw), ""


def compare_track(a: Any, b: Any) -> FieldResult | None:
    if is_blank(a) or is_blank(b):
        return None
    sa, aa = split_track(a)
    sb, ab = split_track(b)
    song_r = ratio(sa, sb)
    if sa and sb and (sa == sb or song_r >= 0.88 or (len(sa) > 4 and sa in sb) or (len(sb) > 4 and sb in sa)):
        if aa and ab and ratio(aa, ab) < 0.5 and not (tokens(aa) & tokens(ab)):
            return FieldResult(0.6)          # same title, different artist (cover / same-name song)
        return FieldResult(1.0)
    # fall back to token overlap over the whole string
    ta, tb = tokens(a), tokens(b)
    if ta and tb:
        overlap = len(ta & tb) / min(len(ta), len(tb))
        if overlap >= 0.75:
            return FieldResult(0.7)
        if overlap >= 0.5:
            return FieldResult(0.4)
    return FieldResult(0.0)


def split_artists(v: Any) -> list[str]:
    if isinstance(v, (list, tuple)):
        parts = [str(x) for x in v]
    else:
        parts = re.split(r",|;|\n|/|\||&| and |\+", str(v or ""))
    out = []
    for p in parts:
        n = norm(re.sub(r"^\s*\d+[.)]\s*", "", p))
        if n and n not in out:
            out.append(n)
    return out


def compare_artists(a: Any, b: Any) -> FieldResult | None:
    la, lb = split_artists(a), split_artists(b)
    if not la or not lb:
        return None
    hits = 0
    used: set[int] = set()
    for x in la:
        for j, y in enumerate(lb):
            if j in used:
                continue
            if x == y or ratio(x, y) >= 0.88 or (len(x) > 3 and len(y) > 3 and (x in y or y in x)):
                hits += 1
                used.add(j)
                break
    if hits == 0:
        return FieldResult(0.0)
    return FieldResult(min(1.0, 0.5 + 0.5 * hits / min(len(la), len(lb))))


def parse_count(v: Any) -> int | None:
    m = re.search(r"\d+", str(v or ""))
    return int(m.group(0)) if m else None


def compare_count(a: Any, b: Any) -> FieldResult | None:
    """Numbers printed on the shared "How you're connected" card must be identical for both twins."""
    na, nb = parse_count(a), parse_count(b)
    if na is None or nb is None:
        return None
    return FieldResult(1.0) if na == nb else FieldResult(0.0, contradiction=True)


COMPARATORS: dict[str, Callable[[Any, Any], FieldResult | None]] = {
    "age": compare_age,
    "city": compare_city,
    "country": compare_country,
    "star_sign": compare_star_sign,
    "listening_time": compare_listening_time,
    "spotify_join_date": compare_join_date,
    "shared_artists": compare_artists,
    "shared_artist_count": compare_count,
    "shared_track": compare_track,
    "shared_track_plays": compare_count,
    "story_song": compare_track,
}


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def score_direction(found: dict | None, expected: dict | None, side: str = "",
                    weights: dict[str, float] | None = None) -> dict:
    """Compare what a post says (`found`) against what we know (`expected`)."""
    found, expected = found or {}, expected or {}
    matched, mismatched = [], []
    weight_sum = weighted = 0.0
    contradictions = 0

    for field, weight in (weights or PERSON_WEIGHTS).items():
        fv, ev = found.get(field), expected.get(field)
        if is_blank(fv) or is_blank(ev):
            continue
        res = COMPARATORS[field](fv, ev)
        if res is None:
            continue
        weight_sum += weight
        weighted += weight * res.score
        contradictions += int(res.contradiction)
        pill = {
            "field": field,
            "label": FIELD_LABELS[field],
            "expected": str(ev),
            "found": str(fv),
            "score": round(res.score, 2),
            "contradiction": res.contradiction,
            "side": side,
        }
        (matched if res.score >= MATCHED_THRESHOLD else mismatched).append(pill)

    if weight_sum == 0:
        return {"confidence": 0, "matched": [], "mismatched": [], "compared_weight": 0.0, "contradictions": 0}

    avg = weighted / weight_sum
    coverage = min(1.0, weight_sum / FULL_COVERAGE_WEIGHT)
    damping = COVERAGE_FLOOR + (1 - COVERAGE_FLOOR) * coverage
    conf = avg * damping * (CONTRADICTION_FACTOR ** contradictions)
    return {
        "confidence": int(round(max(0.0, min(1.0, conf)) * 100)),
        "matched": matched,
        "mismatched": mismatched,
        "compared_weight": weight_sum,
        "contradictions": contradictions,
    }


def score_item(extraction: dict, profile: dict) -> dict:
    """Score one extracted post against one profile: two person directions + the shared card."""
    results = {
        DIRECTION_MY_TWIN: score_direction(extraction.get("self_info"), profile.get("twin_info"), side="twin"),
        DIRECTION_ME: score_direction(extraction.get("seeking_twin_info"), profile.get("my_info"), side="me"),
        DIRECTION_CONNECTION: score_direction(
            extraction.get("connection_info"), profile.get("connection_info"),
            side="connection", weights=CONNECTION_WEIGHTS,
        ),
    }
    scores = {d: r["confidence"] for d, r in results.items()}
    strong = [d for d, c in scores.items() if c >= MUTUAL_MIN]

    if len(strong) >= 2:
        direction = DIRECTION_MUTUAL
        # noisy-OR: independent pieces of evidence reinforce each other
        miss = 1.0
        for d in strong:
            miss *= (100 - scores[d]) / 100
        confidence = int(round(100 * (1 - miss)))
        used = strong
    else:
        direction = max(scores, key=lambda d: scores[d])   # ties -> dict order (my_twin first)
        confidence = scores[direction]
        used = [direction]

    return {
        "confidence": max(0, min(100, confidence)),
        "direction": direction,
        "breakdown": {
            "matched": [p for d in used for p in results[d]["matched"]],
            "mismatched": [p for d in used for p in results[d]["mismatched"]],
            "direction_scores": scores,
        },
    }
