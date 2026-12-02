"""Shared data structures."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Item:
    """A single post or comment discovered by a scanner."""

    source_key: str                 # globally unique, e.g. "reddit:t3_abc123"
    platform: str                   # reddit | bluesky | web
    url: str
    author: str = ""
    title: str = ""
    text: str = ""
    image_urls: list[str] = field(default_factory=list)
    community: str = ""             # subreddit name / site domain / bluesky query
    posted_at: str | None = None    # ISO timestamp if known
    context: str = ""               # e.g. 'comment in megathread "Find your Audio Twin"'

    @property
    def primary_image(self) -> str | None:
        return self.image_urls[0] if self.image_urls else None

    @property
    def snippet(self) -> str:
        body = (self.text or "").strip()
        return body[:600] + ("…" if len(body) > 600 else "")

    def as_record(self) -> dict:
        return {
            "source_key": self.source_key,
            "platform": self.platform,
            "url": self.url,
            "author": self.author,
            "title": self.title,
            "snippet": self.snippet,
            "image_url": self.primary_image,
            "posted_at": self.posted_at,
        }
