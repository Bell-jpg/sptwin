"""Integration-style tests: API, pipeline (with a fake Gemini), scanner parsing, extraction cleanup."""
from __future__ import annotations

from app import engine
from app.extractor import normalize_extraction, prefilter
from app.models import Item
from app.scanners import BlueskyScanner, RedditScanner, image_urls_from_text, normalize_web_url

PROFILE = {
    "name": "Me",
    "alert_email": "me@example.com",
    "alert_threshold": 75,
    "gallery_threshold": 40,
    "is_active": True,
    "my_info": {"age": 24, "city": "Berlin", "star_sign": "Leo"},
    "twin_info": {"age": 26, "city": "Austin", "star_sign": "Virgo", "spotify_join_date": "2014"},
}


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
def test_api_end_to_end(temp_db, monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app

    monkeypatch.setattr(engine, "rescore_profile", lambda pid: 0)
    with TestClient(app) as c:
        assert c.get("/").status_code == 200
        assert "Audio Twin Finder" in c.get("/").text

        r = c.post("/api/profiles", json=PROFILE)
        assert r.status_code == 201, r.text
        pid = r.json()["id"]
        assert r.json()["twin_info"]["city"] == "Austin"

        bad = c.post("/api/profiles", json={**PROFILE, "my_info": {"age": 15}})
        assert bad.status_code == 422

        upd = c.put(f"/api/profiles/{pid}", json={**PROFILE, "name": "Renamed", "alert_threshold": 80})
        assert upd.json()["name"] == "Renamed" and upd.json()["alert_threshold"] == 80

        srcs = c.get("/api/sources").json()
        assert any(s["kind"] == "subreddit" and s["value"] == "MyAudioTwins" for s in srcs)
        new = c.post("/api/sources", json={"kind": "subreddit", "value": "r/TestSub"}).json()
        assert new["value"] == "TestSub"
        assert c.patch(f"/api/sources/{new['id']}", json={"enabled": False}).status_code == 200
        assert c.delete(f"/api/sources/{new['id']}").status_code == 200

        status = c.get("/api/status").json()
        assert {"posts_scanned", "images_analyzed", "gemini_calls", "last_scan_at", "next_scan_at"} <= status.keys()
        assert isinstance(c.get("/api/logs").json(), list)
        assert c.get("/api/matches").json()["matches"] == []
        assert c.delete(f"/api/profiles/{pid}").status_code == 200


# --------------------------------------------------------------------------- #
# pipeline with fake scanners + fake Gemini
# --------------------------------------------------------------------------- #
class FakeExtractor:
    calls = 0

    def extract(self, item, images):
        FakeExtractor.calls += 1
        if "twin" not in item.text.lower():
            return {"is_relevant": False, "raw_summary": "", "self_info": {}, "seeking_twin_info": {}}
        return {
            "is_relevant": True,
            "raw_summary": "Poster (26, Virgo, Austin) is looking for a 24yo Leo in Berlin.",
            "self_info": {"age": "26", "city": "Austin", "star_sign": "Virgo"},
            "seeking_twin_info": {"age": "24", "city": "Berlin", "star_sign": "Leo"},
        }


def test_scan_pipeline_dedups_scores_and_alerts_once(temp_db, monkeypatch):
    from app.config import settings

    profile = temp_db.create_profile(PROFILE)
    items = [
        Item("reddit:t3_a", "reddit", "https://reddit.com/a", "u/x", "My audio twin?", "Audio twin hunt! 26 Virgo",
             community="MyAudioTwins"),
        Item("reddit:t3_b", "reddit", "https://reddit.com/b", "u/y", "Cat pics", "my cat is cute", community="Music"),
    ]
    sent = []
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    monkeypatch.setattr(engine, "_collect", lambda include_web: list(items))
    monkeypatch.setattr(engine, "GeminiExtractor", FakeExtractor)
    monkeypatch.setattr(engine, "send_match_alert", lambda m, p: sent.append(m["id"]))
    FakeExtractor.calls = 0

    res = engine.run_scan("test")
    assert res["filtered"] == 1 and res["analyzed"] == 1 and res["matches"] == 1
    matches = temp_db.list_matches(profile["id"], status="all")
    assert len(matches) == 1
    m = matches[0]
    assert m["direction"] == "mutual" and m["confidence"] >= 90 and m["emailed"]
    assert sent == [m["id"]]

    # second cycle: nothing re-analysed, nothing re-alerted
    res2 = engine.run_scan("test")
    assert res2["analyzed"] == 0 and FakeExtractor.calls == 1 and sent == [m["id"]]

    # triage + undo semantics at the DB level
    prev, updated = temp_db.set_match_status(m["id"], "dismissed")
    assert prev == "pending" and updated["status"] == "dismissed"
    prev, updated = temp_db.set_match_status(m["id"], prev)
    assert updated["status"] == "pending"

    # a new profile gets history re-scored from cached extractions
    p2 = temp_db.create_profile({**PROFILE, "name": "Friend"})
    assert engine.rescore_profile(p2["id"]) == 1


# --------------------------------------------------------------------------- #
# scanners / extraction helpers
# --------------------------------------------------------------------------- #
def test_reddit_image_extraction():
    gallery = {
        "is_gallery": True,
        "gallery_data": {"items": [{"media_id": "m1"}, {"media_id": "m2"}]},
        "media_metadata": {"m1": {"status": "valid", "s": {"u": "https://preview.redd.it/m1.jpg?a=1&amp;b=2"}},
                           "m2": {"status": "valid", "s": {"u": "https://preview.redd.it/m2.png"}}},
        "url": "https://www.reddit.com/gallery/xyz",
    }
    assert RedditScanner.post_images(gallery) == ["https://preview.redd.it/m1.jpg?a=1&b=2", "https://preview.redd.it/m2.png"]
    direct = {"post_hint": "image", "url": "https://i.redd.it/abc.jpeg",
              "preview": {"images": [{"source": {"url": "https://preview.redd.it/abc.jpeg?s=1"}}]}}
    assert RedditScanner.post_images(direct)[0] == "https://i.redd.it/abc.jpeg"
    comment = {"body": "here's my card https://imgur.com/AbC12 and [pic](https://i.redd.it/zz.png)."}
    assert RedditScanner.comment_images(comment) == ["https://i.imgur.com/AbC12.jpg", "https://i.redd.it/zz.png"]


def test_reddit_rss_fallback_parsing():
    content = (
        '&lt;table&gt;&lt;tr&gt;&lt;td&gt;&lt;a href="https://i.redd.it/card.png"&gt;img&lt;/a&gt;&lt;/td&gt;'
        '&lt;td&gt;&lt;div class="md"&gt;&lt;p&gt;My twin is a 26 y/o Virgo &amp;amp; Austin&lt;/p&gt;&lt;/div&gt;'
        '&lt;/td&gt;&lt;/tr&gt;&lt;/table&gt;'
    )
    atom = f"""<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom">
      <entry><author><name>/u/someone</name></author><content type="html">{content}</content>
      <id>t3_abc12</id><link href="https://www.reddit.com/r/spotify/comments/abc12/x/"/>
      <published>2026-12-01T10:00:00+00:00</published><title>Audio Twin megathread</title></entry></feed>"""

    class Resp:
        status_code = 200
        content = atom.encode()

    sc = RedditScanner()
    calls = []
    sc._request = lambda url, params=None, headers=None: (calls.append(url), Resp())[1]
    items = sc.scan_subreddit_rss("spotify")
    post = items[0]
    assert post.source_key == "reddit:t3_abc12" and post.author == "u/someone"
    assert post.image_urls == ["https://i.redd.it/card.png"]
    assert "26 y/o Virgo & Austin" in post.text
    assert any("/comments/abc12/.rss" in u for u in calls)      # megathread comments requested


def test_megathread_detection():
    assert RedditScanner.is_megathread({"title": "Audio Twin Megathread", "num_comments": 50}, "spotify")
    assert not RedditScanner.is_megathread({"title": "Audio Twin Megathread", "num_comments": 0}, "spotify")
    assert not RedditScanner.is_megathread({"title": "my wrapped lol", "num_comments": 4}, "spotify")
    assert RedditScanner.is_megathread({"title": "anyone?", "num_comments": 5}, "MyAudioTwins")


def test_bluesky_helpers():
    embed = {"$type": "app.bsky.embed.recordWithMedia#view",
             "media": {"$type": "app.bsky.embed.images#view", "images": [{"fullsize": "https://cdn.bsky.app/x.jpg"}]}}
    assert BlueskyScanner.embed_images(embed) == ["https://cdn.bsky.app/x.jpg"]
    assert BlueskyScanner.post_url("at://did:plc:1/app.bsky.feed.post/3kabc", "me.bsky.social") == \
        "https://bsky.app/profile/me.bsky.social/post/3kabc"


def test_web_url_normalization_and_text_images():
    assert normalize_web_url("https://twitter.com/u/status/1/") == "https://x.com/u/status/1"
    assert normalize_web_url("https://www.threads.net/@u/post/1") == "https://threads.net/@u/post/1"
    assert image_urls_from_text("nothing here") == []


def test_prefilter():
    assert prefilter(Item("k", "reddit", "u", community="MyAudioTwins", text="hi"))
    assert prefilter(Item("k", "reddit", "u", community="spotify", title="Found my audio twin!"))
    assert prefilter(Item("k", "bluesky", "u", text="Spotify wrapped twin: 25, Leo, Denver, is this you?"))
    assert not prefilter(Item("k", "reddit", "u", community="Music", title="New Taylor album", text="thoughts?"))


def test_normalize_extraction_never_keeps_placeholders():
    out = normalize_extraction({
        "is_relevant": True,
        "raw_summary": "summary",
        "self_info": {"age": "unknown", "city": "null", "star_sign": "Leo", "not_a_field": "x"},
        "seeking_twin_info": None,
        "connection_info": {"shared_artists": ["Dean Blunt", "Panda Bear"], "shared_artist_count": "32 artists",
                            "shared_track_plays": "more than 23 times", "story_song": "N/A"},
    })
    assert out["self_info"] == {"star_sign": "Leo"}
    assert out["seeking_twin_info"] == {}
    assert out["connection_info"] == {"shared_artists": "Dean Blunt, Panda Bear", "shared_artist_count": "32",
                                      "shared_track_plays": "23"}
    assert out["is_relevant"] is True
    empty = normalize_extraction({"is_relevant": True, "raw_summary": "x", "self_info": {}, "seeking_twin_info": {}})
    assert empty["is_relevant"] is False
    only_card2 = normalize_extraction({"is_relevant": True, "raw_summary": "x", "self_info": {},
                                       "seeking_twin_info": {}, "connection_info": {"shared_artist_count": "32"}})
    assert only_card2["is_relevant"] is True
