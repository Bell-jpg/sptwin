"""Pragmatic, $0 multi-platform scanners.

Every scanner exposes `scan(values, on_error) -> list[Item]`. Each individual
source (subreddit / query) is wrapped in its own try/except, so one failing
source only produces a logged error and never aborts the cycle.
"""
from __future__ import annotations

import html
import logging
import re
import time
from datetime import datetime, timezone
from typing import Callable, Iterable
from urllib.parse import urlparse

import requests

from .config import settings
from .models import Item

log = logging.getLogger(__name__)
ErrorCb = Callable[[str], None]

IMAGE_EXT_RE = re.compile(r"\.(?:jpe?g|png|webp|gif|heic)(?:\?|$)", re.I)
URL_RE = re.compile(r"https?://[^\s\)\]\"'<>]+", re.I)


def _iso(ts: float | int | None) -> str | None:
    if not ts:
        return None
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).replace(microsecond=0).isoformat()


def _dedupe(urls: Iterable[str]) -> list[str]:
    out: list[str] = []
    for u in urls:
        u = html.unescape(u).strip()
        if u and u not in out:
            out.append(u)
    return out


def image_urls_from_text(text: str) -> list[str]:
    """Find direct image links / known image-host links inside free text (comments)."""
    found = []
    for raw in URL_RE.findall(text or ""):
        url = raw.rstrip(".,;!?")
        host = urlparse(url).netloc.lower()
        if IMAGE_EXT_RE.search(url) or host in ("i.redd.it", "preview.redd.it", "i.imgur.com"):
            found.append(url)
        elif host in ("imgur.com", "www.imgur.com"):
            path = urlparse(url).path.strip("/")
            if path and "/" not in path:           # single image page, not album/gallery
                found.append(f"https://i.imgur.com/{path}.jpg")
    return _dedupe(found)


# --------------------------------------------------------------------------- #
# Reddit
# --------------------------------------------------------------------------- #
MEGATHREAD_KEYWORDS = ("audio twin", "wrapped", "megathread", "find your twin")
ALWAYS_COMMENT_SUBS = {"myaudiotwins", "myaudiotwin"}


class RedditBlocked(RuntimeError):
    """Anonymous JSON access refused (403 / redirect to login)."""


class RedditScanner:
    """Reddit via (1) app-only OAuth if configured, else (2) public JSON, else (3) public RSS/Atom."""

    HOSTS = ("https://www.reddit.com", "https://old.reddit.com")
    OAUTH_HOST = "https://oauth.reddit.com"
    _token: tuple[str, float] | None = None          # (access_token, expires_at) shared across instances

    def __init__(self, session: requests.Session | None = None):
        self.s = session or requests.Session()
        self.s.headers.update({"User-Agent": settings.REDDIT_USER_AGENT})
        self._last = 0.0
        self.json_blocked = False                    # remembered for the rest of this cycle
        self.mode = "oauth" if settings.reddit_oauth_configured else "json"

    # -- HTTP with polite pacing + 429 backoff --
    def _request(self, url: str, params: dict | None = None, headers: dict | None = None) -> requests.Response:
        last_exc: Exception | None = None
        for attempt in range(4):
            wait = settings.REDDIT_REQUEST_DELAY_SECONDS - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.s.get(url, params=params, headers=headers, timeout=20, allow_redirects=False)
            except requests.RequestException as e:
                last_exc = e
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After") or r.headers.get("x-ratelimit-reset")
                try:
                    delay = int(float(retry_after)) if retry_after else 10 * 2 ** attempt
                except ValueError:
                    delay = 10 * 2 ** attempt
                delay = max(delay, 5)
                log.warning("reddit 429 on %s, backing off %ss", url, delay)
                time.sleep(min(delay, 120))
                last_exc = RuntimeError("HTTP 429 (rate limited)")
                continue
            return r
        raise RuntimeError(f"reddit request failed for {url}: {last_exc}")

    def _oauth_token(self) -> str:
        tok = RedditScanner._token
        if tok and tok[1] > time.time() + 60:
            return tok[0]
        r = self.s.post(
            "https://www.reddit.com/api/v1/access_token",
            data={"grant_type": "client_credentials"},
            auth=(settings.REDDIT_CLIENT_ID, settings.REDDIT_CLIENT_SECRET),
            timeout=20,
        )
        r.raise_for_status()
        data = r.json()
        if "access_token" not in data:
            raise RuntimeError(f"Reddit OAuth failed: {data}")
        RedditScanner._token = (data["access_token"], time.time() + float(data.get("expires_in", 3600)))
        return data["access_token"]

    def _get_json(self, path: str, params: dict) -> object:
        if self.mode == "oauth":
            r = self._request(
                f"{self.OAUTH_HOST}{path.removesuffix('.json')}",
                params,
                headers={"Authorization": f"bearer {self._oauth_token()}"},
            )
            if r.status_code == 404:
                raise RuntimeError(f"not found (404): {path}")
            if r.status_code >= 300:
                raise RuntimeError(f"OAuth HTTP {r.status_code} for {path}")
            return r.json()

        if self.json_blocked:
            raise RedditBlocked("anonymous JSON blocked")
        statuses = []
        for host in self.HOSTS:
            r = self._request(f"{host}{path}", params, headers={"Accept": "application/json"})
            if r.status_code == 404:
                raise RuntimeError(f"not found (404): {path}")
            if r.status_code in (301, 302, 303, 307, 308, 401, 403, 451):
                statuses.append(r.status_code)
                continue                                     # blocked here, try next host
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code} for {path}")
            try:
                return r.json()
            except ValueError:
                statuses.append("non-JSON")
        self.json_blocked = True
        raise RedditBlocked(f"anonymous JSON blocked ({statuses})")

    # -- RSS / Atom fallback --
    ATOM = "{http://www.w3.org/2005/Atom}"

    def _get_feed(self, path: str, params: dict | None = None) -> list[dict]:
        import xml.etree.ElementTree as ET

        r = self._request(f"https://www.reddit.com{path}", params, headers={"Accept": "application/atom+xml"})
        if r.status_code >= 300:
            raise RuntimeError(
                f"RSS HTTP {r.status_code} for {path} (subreddit missing, or Reddit is blocking anonymous access "
                "from this network; set REDDIT_CLIENT_ID/SECRET)"
            )
        root = ET.fromstring(r.content)
        out = []
        for e in root.findall(f"{self.ATOM}entry"):
            content_html = html.unescape(e.findtext(f"{self.ATOM}content") or "")
            link = e.find(f"{self.ATOM}link")
            out.append(
                {
                    "id": e.findtext(f"{self.ATOM}id") or "",
                    "title": e.findtext(f"{self.ATOM}title") or "",
                    "author": (e.findtext(f"{self.ATOM}author/{self.ATOM}name") or "").removeprefix("/u/"),
                    "url": link.get("href") if link is not None else "",
                    "published": e.findtext(f"{self.ATOM}published") or e.findtext(f"{self.ATOM}updated"),
                    "html": content_html,
                }
            )
        return out

    @staticmethod
    def feed_text_and_images(content_html: str) -> tuple[str, list[str]]:
        imgs = re.findall(r'(?:src|href)="(https?://[^"]+)"', content_html)
        imgs = [u for u in (html.unescape(x) for x in imgs)
                if IMAGE_EXT_RE.search(u) or urlparse(u).netloc in ("i.redd.it", "preview.redd.it", "i.imgur.com")]
        # selftext / comment body lives in <div class="md">…</div>
        md = re.search(r'<div class="md">(.*?)</div>', content_html, re.S)
        body = md.group(1) if md else ""
        text = html.unescape(re.sub(r"<[^>]+>", " ", body))
        text = re.sub(r"[ \t]+", " ", text).strip()
        return text, _dedupe(imgs)

    def scan_subreddit_rss(self, sub: str) -> list[Item]:
        entries = self._get_feed(f"/r/{sub}/new/.rss", {"limit": settings.REDDIT_POSTS_PER_SUB})
        items: list[Item] = []
        threads = []
        for e in entries:
            text, imgs = self.feed_text_and_images(e["html"])
            pid = e["id"] if e["id"].startswith("t3_") else "t3_" + e["id"].rsplit("/", 1)[-1]
            items.append(
                Item(
                    source_key=f"reddit:{pid}",
                    platform="reddit",
                    url=e["url"],
                    author=f"u/{e['author']}",
                    title=e["title"],
                    text=text,
                    image_urls=imgs,
                    community=sub,
                    posted_at=e["published"],
                    context=f"post in r/{sub}",
                )
            )
            title = e["title"].lower()
            if ("twin" in title or "megathread" in title) and any(k in title for k in MEGATHREAD_KEYWORDS + ("twin",)):
                threads.append((pid.removeprefix("t3_"), e["title"]))
        for tid, title in threads[: settings.REDDIT_MAX_MEGATHREADS_PER_SUB]:
            for c in self._get_feed(f"/r/{sub}/comments/{tid}/.rss", {"sort": "new", "limit": 100}):
                if not c["id"].startswith("t1_"):
                    continue
                text, imgs = self.feed_text_and_images(c["html"])
                items.append(
                    Item(
                        source_key=f"reddit:{c['id']}",
                        platform="reddit",
                        url=c["url"],
                        author=f"u/{c['author']}",
                        title=f"Re: {title}",
                        text=text,
                        image_urls=imgs,
                        community=sub,
                        posted_at=c["published"],
                        context=f'comment in r/{sub} thread "{title}" (Audio Twin megathread)',
                    )
                )
        return items

    # -- image extraction --
    @staticmethod
    def post_images(d: dict) -> list[str]:
        urls: list[str] = []
        # galleries
        meta = d.get("media_metadata") or {}
        order = [g.get("media_id") for g in (d.get("gallery_data") or {}).get("items", [])] or list(meta)
        for mid in order:
            m = meta.get(mid) or {}
            if m.get("status") not in (None, "valid"):
                continue
            src = m.get("s") or {}
            if src.get("u") or src.get("gif"):
                urls.append(src.get("u") or src.get("gif"))
        # direct image posts
        u = d.get("url_overridden_by_dest") or d.get("url") or ""
        if d.get("post_hint") == "image" or IMAGE_EXT_RE.search(u) or urlparse(u).netloc == "i.redd.it":
            urls.append(u)
        # previews (link posts, videos, crossposts)
        for img in (d.get("preview") or {}).get("images", []):
            src = (img.get("source") or {}).get("url")
            if src:
                urls.append(src)
        for xp in d.get("crosspost_parent_list") or []:
            urls += RedditScanner.post_images(xp)
        urls += image_urls_from_text(d.get("selftext") or "")
        return _dedupe(urls)

    @staticmethod
    def comment_images(c: dict) -> list[str]:
        urls = []
        for m in (c.get("media_metadata") or {}).values():
            src = m.get("s") or {}
            if src.get("u") or src.get("gif"):
                urls.append(src.get("u") or src.get("gif"))
        urls += image_urls_from_text(c.get("body") or "")
        return _dedupe(urls)

    @staticmethod
    def is_megathread(d: dict, sub: str) -> bool:
        if int(d.get("num_comments") or 0) <= 0:
            return False
        title = (d.get("title") or "").lower()
        if sub.lower() in ALWAYS_COMMENT_SUBS and int(d.get("num_comments") or 0) >= 3:
            return True
        return any(k in title for k in MEGATHREAD_KEYWORDS) and (
            "twin" in title or "megathread" in title or d.get("stickied") or int(d.get("num_comments") or 0) >= 20
        )

    def _walk_comments(self, children: list, post: dict, sub: str, out: list[Item]) -> None:
        for ch in children:
            if ch.get("kind") != "t1":
                continue
            c = ch.get("data") or {}
            body = c.get("body") or ""
            removed = body in ("[deleted]", "[removed]") and not c.get("media_metadata")
            if not removed:
                out.append(
                    Item(
                        source_key=f"reddit:{c.get('name') or 't1_' + str(c.get('id'))}",
                        platform="reddit",
                        url=f"https://www.reddit.com{c.get('permalink', '')}",
                        author=f"u/{c.get('author', '')}",
                        title=f"Re: {post.get('title', '')}",
                        text=body,
                        image_urls=self.comment_images(c),
                        community=sub,
                        posted_at=_iso(c.get("created_utc")),
                        context=f'comment in r/{sub} thread "{post.get("title", "")}"'
                        + (" (Audio Twin megathread)" if "twin" in (post.get("title") or "").lower() else " (megathread)"),
                    )
                )
            replies = c.get("replies")
            if isinstance(replies, dict):
                self._walk_comments(replies.get("data", {}).get("children", []), post, sub, out)

    def scan_subreddit(self, sub: str) -> list[Item]:
        sub = sub.removeprefix("r/").strip("/ ")
        listing = self._get_json(f"/r/{sub}/new.json", {"limit": settings.REDDIT_POSTS_PER_SUB, "raw_json": 1})
        posts = [c.get("data", {}) for c in (listing or {}).get("data", {}).get("children", [])]  # type: ignore[union-attr]
        # also pick up stickied megathreads that may not be in /new
        try:
            hot = self._get_json(f"/r/{sub}/hot.json", {"limit": 5, "raw_json": 1})
        except RedditBlocked:
            hot = None
        except Exception as e:                                      # noqa: BLE001
            log.debug("hot listing failed for r/%s: %s", sub, e)
            hot = None
        if hot:
            for c in (hot or {}).get("data", {}).get("children", []):  # type: ignore[union-attr]
                d = c.get("data", {})
                if d.get("stickied") and d.get("id") not in {p.get("id") for p in posts}:
                    posts.append(d)

        items: list[Item] = []
        megathreads: list[dict] = []
        for d in posts:
            items.append(
                Item(
                    source_key=f"reddit:{d.get('name') or 't3_' + str(d.get('id'))}",
                    platform="reddit",
                    url=f"https://www.reddit.com{d.get('permalink', '')}",
                    author=f"u/{d.get('author', '')}",
                    title=d.get("title") or "",
                    text=d.get("selftext") or "",
                    image_urls=self.post_images(d),
                    community=d.get("subreddit") or sub,
                    posted_at=_iso(d.get("created_utc")),
                    context=f"post in r/{d.get('subreddit') or sub}",
                )
            )
            if self.is_megathread(d, sub):
                megathreads.append(d)

        megathreads.sort(key=lambda d: (bool(d.get("stickied")), int(d.get("num_comments") or 0)), reverse=True)
        for d in megathreads[: settings.REDDIT_MAX_MEGATHREADS_PER_SUB]:
            data = self._get_json(f"/comments/{d['id']}.json", {"sort": "new", "limit": 100, "raw_json": 1})
            if isinstance(data, list) and len(data) > 1:
                self._walk_comments(data[1].get("data", {}).get("children", []), d, sub, items)
        return items

    def scan(self, subreddits: list[str], on_error: ErrorCb) -> list[Item]:
        items: list[Item] = []
        warned = False
        rss_failures = 0
        for sub in subreddits:
            sub = sub.removeprefix("r/").strip("/ ")
            try:
                try:
                    got = self.scan_subreddit(sub)
                except RedditBlocked as e:
                    if not warned:
                        on_error(f"Reddit {e}; falling back to RSS feeds (add REDDIT_CLIENT_ID/SECRET for full access)")
                        warned = True
                    try:
                        got = self.scan_subreddit_rss(sub)
                        rss_failures = 0
                    except Exception:
                        rss_failures += 1
                        raise
                items += got
                log.info("reddit r/%s -> %d items", sub, len(got))
            except Exception as e:                                  # noqa: BLE001
                on_error(f"Reddit r/{sub}: {e}")
                if rss_failures >= 2:
                    on_error("Reddit RSS also unavailable; skipping remaining subreddits this cycle")
                    break
        return items


# --------------------------------------------------------------------------- #
# Bluesky
# --------------------------------------------------------------------------- #
class BlueskyScanner:
    ENDPOINTS = (
        "https://public.api.bsky.app/xrpc/app.bsky.feed.searchPosts",
        "https://api.bsky.app/xrpc/app.bsky.feed.searchPosts",
    )

    def __init__(self, session: requests.Session | None = None):
        self.s = session or requests.Session()
        self.s.headers.update({"User-Agent": settings.REDDIT_USER_AGENT, "Accept": "application/json"})

    @staticmethod
    def embed_images(embed: dict | None) -> list[str]:
        if not embed:
            return []
        t = embed.get("$type", "")
        urls = []
        if t.startswith("app.bsky.embed.images"):
            urls += [i.get("fullsize") or i.get("thumb") for i in embed.get("images", [])]
        elif t.startswith("app.bsky.embed.recordWithMedia"):
            urls += BlueskyScanner.embed_images(embed.get("media"))
        elif t.startswith("app.bsky.embed.external"):
            thumb = (embed.get("external") or {}).get("thumb")
            if thumb:
                urls.append(thumb)
        return [u for u in urls if u]

    @staticmethod
    def post_url(uri: str, handle: str) -> str:
        rkey = uri.rsplit("/", 1)[-1]
        return f"https://bsky.app/profile/{handle}/post/{rkey}"

    def search(self, query: str) -> list[Item]:
        params = {"q": query, "limit": min(100, settings.BLUESKY_RESULTS_PER_QUERY), "sort": "latest"}
        last_err = None
        data = None
        for ep in self.ENDPOINTS:
            try:
                r = self.s.get(ep, params=params, timeout=20)
                if r.status_code == 429:
                    time.sleep(15)
                    r = self.s.get(ep, params=params, timeout=20)
                if r.status_code == 200:
                    data = r.json()
                    break
                last_err = f"HTTP {r.status_code}: {r.text[:150]}"
            except requests.RequestException as e:
                last_err = str(e)
        if data is None:
            raise RuntimeError(last_err or "no response")

        items = []
        for p in data.get("posts", []):
            author = p.get("author") or {}
            handle = author.get("handle") or author.get("did", "")
            record = p.get("record") or {}
            items.append(
                Item(
                    source_key=f"bluesky:{p.get('uri')}",
                    platform="bluesky",
                    url=self.post_url(p.get("uri", ""), handle),
                    author=f"@{handle}",
                    title=(author.get("displayName") or "")[:120],
                    text=record.get("text") or "",
                    image_urls=self.embed_images(p.get("embed")),
                    community=f"search: {query}",
                    posted_at=record.get("createdAt"),
                    context="Bluesky post",
                )
            )
        return items

    def scan(self, queries: list[str], on_error: ErrorCb) -> list[Item]:
        items: list[Item] = []
        seen: set[str] = set()
        for q in queries:
            try:
                for it in self.search(q):
                    if it.source_key not in seen:
                        seen.add(it.source_key)
                        items.append(it)
            except Exception as e:                                  # noqa: BLE001
                on_error(f"Bluesky '{q}': {e}")
            time.sleep(1.0)
        return items


# --------------------------------------------------------------------------- #
# Web search (DuckDuckGo via ddgs) — covers X, Threads, TikTok, open web
# --------------------------------------------------------------------------- #
def normalize_web_url(url: str) -> str:
    p = urlparse(url)
    host = p.netloc.lower().removeprefix("www.").removeprefix("mobile.")
    if host == "twitter.com":
        host = "x.com"
    return f"https://{host}{p.path.rstrip('/')}"


class WebScanner:
    def __init__(self, ddgs_factory: Callable | None = None):
        self._factory = ddgs_factory

    def _ddgs(self):
        if self._factory:
            return self._factory()
        from ddgs import DDGS

        return DDGS()

    def _text(self, query: str) -> list[dict]:
        # DuckDuckGo intermittently answers "No results found"; retry once after a pause.
        for attempt in range(2):
            try:
                return self._ddgs().text(query, max_results=settings.WEB_RESULTS_PER_QUERY, timelimit="m") or []
            except Exception as e:                                  # noqa: BLE001
                if attempt == 0 and "no results" in str(e).lower():
                    time.sleep(4)
                    continue
                if "no results" in str(e).lower():
                    return []
                raise
        return []

    def search(self, query: str) -> list[Item]:
        results = self._text(query)
        items = []
        for r in results:
            href = r.get("href") or r.get("url") or ""
            if not href:
                continue
            norm_url = normalize_web_url(href)
            host = urlparse(norm_url).netloc
            items.append(
                Item(
                    source_key=f"web:{norm_url}",
                    platform="web",
                    url=href,
                    author=host,
                    title=r.get("title") or "",
                    text=r.get("body") or "",
                    image_urls=[],
                    community=host,
                    context=f"web search result for {query!r} (snippet only)",
                )
            )
        return items

    def scan(self, queries: list[str], on_error: ErrorCb) -> list[Item]:
        items: list[Item] = []
        seen: set[str] = set()
        for q in queries:
            try:
                for it in self.search(q):
                    if it.source_key not in seen:
                        seen.add(it.source_key)
                        items.append(it)
            except Exception as e:                                  # noqa: BLE001
                on_error(f"Web search '{q}': {e}")
            time.sleep(3.0)
        return items
