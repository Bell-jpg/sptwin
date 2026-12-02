# 🎧 Spotify Wrapped 2026 · Audio Twin Finder

A local-first web app that keeps scanning **Reddit** (posts *and* megathread comments), **Bluesky**, and **public web search** (X, Threads, TikTok, open web). It reads both the text and any uploaded screenshots to find your **Spotify Wrapped 2026 Audio Twin**. Possible matches show up in an interactive gallery, and strong ones send you an email straight away through Gmail.

- **$0 to run:** free Gemini tier, free public endpoints, Gmail SMTP.
- **One process, one command:** `python run.py` starts the FastAPI dashboard *and* the APScheduler background scanner.
- **Local-first:** everything lives in `audio_twin.db` (SQLite, WAL mode).

---

## How matching works

Spotify Wrapped 2026 shows two Audio Twin story cards, and the app is built around exactly what they show:

| Card | What it shows |
|---|---|
| **Your audio twin** | "Your audio twin is close to **Oxford, England**" · **Age** 23 · **Star sign** Aquarius · **Usually listens** Afternoon · **Joined Spotify** February 2017 |
| **How you're connected** | "You two hop from **Childish Gambino** to **Gigi Masin** … **32** of your top artists are the same. And you each played **9** by **Dean Blunt, Panda Bear** more than **23** times." plus the song in the now-playing bar |

Each **profile** has three sets of facts:

| Field set | Fill it from | Catches posts where… | Match type |
|---|---|---|---|
| **My Info** | your own stats (as they'd appear on *your twin's* card) | someone shares *their* twin card and it describes **you** | `Describes me` |
| **My Twin's Info** | your "Your audio twin is close to…" card | someone shares *their own* stats and they fit **your twin** | `Describes my twin` |
| **How you're connected** | your "How you're connected" card | someone shares a connection card with the same artists and numbers. Both twins see the **identical** card, so this is the strongest signal | `Same connection card` |

When two or more of these score at least 40%, the item becomes a **Mutual** match and the scores are combined with a noisy-OR boost.

Scoring is fuzzy. It allows age off by 1, the same join year, city aliases and typos (NYC = Brooklyn = New York; England = UK), and overlapping artist lists. On the twin card, city, age, star sign and join date carry the most weight. On the connection card, the "N top artists in common" count, the shared song and the artists carry the most weight. Because the card only says "close to", a different town counts as a mismatch but not as proof against a match. Fields missing from a post are skipped, but **coverage damping** stops a single matching field from scoring high (one perfect field ≈ 37%). **Explicit contradictions** cut the score by ×0.4 each: wrong star sign, age off by 2 or more, a different country, a different join year, or a different count on the connection card.

```
scanners ─► dedup (seen_items) ─► keyword pre-filter ─► image download ─► Gemini 2.5 Flash (strict JSON)
        ─► score vs every active profile (twin card both ways + connection card) ─► matches ─► Gmail alert (once)
```

---

## Setup (step by step)

### 1. Python 3.11+ and a virtual environment

```bash
cd audio-twin-finder
python -m venv .venv            # Windows: py -3 -m venv .venv

# activate it
source .venv/bin/activate       # macOS / Linux
.venv\Scripts\activate          # Windows (PowerShell / cmd)

pip install -r requirements.txt
```

### 2. Get a free Gemini API key

1. Go to **https://aistudio.google.com/apikey** and sign in with a Google account.
2. Click **Create API key** (accept the terms and pick or create a project if asked).
3. Copy the key.

> The free tier for `gemini-2.5-flash` has per-minute and per-day request limits, and Google changes them now and then. The app spaces calls about 4.5 s apart and also caps them per scan (`GEMINI_MAX_CALLS_PER_SCAN`) and per day (`GEMINI_DAILY_LIMIT`). If you hit `429` errors, lower those numbers in `.env`. A cheap local keyword filter drops most irrelevant posts **before** any Gemini call.

### 3. Create a Gmail App Password (for alerts)

1. Turn on **2-Step Verification** for your Google account: https://myaccount.google.com/security
2. Open **https://myaccount.google.com/apppasswords**.
3. Create an app password (name it e.g. "Audio Twin Finder") and copy the 16-character code.

### 4. Configure `.env`

```bash
cp .env.example .env            # Windows: copy .env.example .env
```

Fill in at least:

```ini
GEMINI_API_KEY=your-gemini-key
SMTP_USER=you@gmail.com
SMTP_APP_PASSWORD=abcd efgh ijkl mnop
```

### 5. Run it

```bash
python run.py
```

Open **http://127.0.0.1:8000**:

1. **Profiles** tab: create a profile, fill in *My Info* and *My Twin's Info*, set an alert email, and save.
2. **Sources & Status** tab: click **Send Test Email** to check Gmail, then **Scan Now**.
3. **Matches** tab: triage results with ☆ Star / ✉ Contacted / ✕ Dismiss. Use **Undo / Redo** (Ctrl+Z / Ctrl+Y) to reverse a click.

The first automatic scan starts about 20 s after launch, then repeats every `SCAN_INTERVAL_MINUTES` (default 15). Web search runs at most once per `WEB_SCAN_INTERVAL_MINUTES` (default 60) so DuckDuckGo doesn't rate-limit you. **Scan Now** always includes it.

---

## Features

- **Reddit:** public JSON (`/r/<sub>/new.json`, stickied posts from `hot.json`, and `/comments/<id>.json?sort=new` for megathreads), a custom User-Agent, polite request spacing, `429` backoff with `Retry-After`, and an `old.reddit.com` fallback. Images are pulled from direct posts, previews, galleries (`media_metadata`), crossposts, and image links or embeds inside comments (including imgur).
- **Bluesky:** the open `app.bsky.feed.searchPosts` endpoint, with post text and embedded images.
- **Web:** `ddgs` (DuckDuckGo) dork queries such as `site:x.com "audio twin" "spotify wrapped"`. These use only the search snippet.
- **Error isolation:** each subreddit or query fails on its own, gets logged, and the cycle carries on.
- **Dedup:** each post or comment is analysed once (`seen_items.source_key`). Failed extractions are retried up to 3 times.
- **Re-scoring:** extractions are cached, so creating or editing a profile instantly re-scores all past relevant posts (no new Gemini calls, and no emails for old posts).
- **Alerts:** a match at or above a profile's `alert_threshold` sends one email with the confidence, direction, AI summary, matched and mismatched fields, a link to the post, and a link to the gallery. It never sends twice for the same match.
- **Multi-profile:** track yourself and friends. A `profiles.user_id` column is already reserved in case you later host this with logins.

## Project layout

```
run.py                 # single entry point (uvicorn + scheduler via FastAPI lifespan)
app/
  config.py            # .env settings
  db.py                # SQLite schema + data access (WAL)
  models.py            # Item dataclass
  scanners.py          # Reddit / Bluesky / Web scanners
  extractor.py         # pre-filter, image download, Gemini vision+text JSON extraction
  scoring.py           # bidirectional fuzzy scoring engine
  notifier.py          # Gmail SMTP alerts
  engine.py            # scan cycle orchestration + APScheduler
  main.py              # FastAPI routes
  templates/index.html # Tailwind + Alpine.js dashboard
tests/
  test_scoring.py      # scoring engine unit tests
  test_app.py          # API, pipeline (fake Gemini), scanner parsing tests
```

## Tests

```bash
pytest -q
```

## Configuration reference

See `.env.example`. Useful knobs: `SCAN_INTERVAL_MINUTES`, `WEB_SCAN_INTERVAL_MINUTES`, `GEMINI_MIN_INTERVAL_SECONDS`, `GEMINI_MAX_CALLS_PER_SCAN`, `GEMINI_DAILY_LIMIT`, `REDDIT_USER_AGENT`, `PUBLIC_BASE_URL` (used for gallery links in emails), `PORT`.

## Notes and limits

- **Reddit access:** Reddit increasingly blocks anonymous JSON requests (HTTP 403, or a redirect to its login page). The scanner then switches to the public **RSS feeds** for posts and megathread comments, and logs that it did so. RSS is more heavily rate-limited, though, and doesn't include gallery metadata. For the most reliable access, create a free Reddit **"script" app** at https://www.reddit.com/prefs/apps and put its ID and secret in `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET`. The scanner then uses app-only OAuth (`oauth.reddit.com`). Reddit may ask you to agree to its API terms or register the app before it works.
- DuckDuckGo sometimes returns no results or rate-limits you. The scanner retries once and logs any errors.
- Web search results are snippets only. Open the link to see the full post.
- Respect people's privacy: only reach out to someone through the platform where they posted.
