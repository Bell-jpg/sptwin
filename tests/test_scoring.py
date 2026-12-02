"""Unit tests for the scoring engine, using data shaped like the real Wrapped 2026 cards.

Card 1: "Your audio twin is close to Oxford, England" · Age 23 · Star sign Aquarius ·
        Usually listens Afternoon · Joined Spotify February 2017
Card 2: "How you're connected": "You two hop from Childish Gambino to Gigi Masin ... 32 of your top
        artists are the same. And you each played 9 by Dean Blunt, Panda Bear more than 23 times."
"""
from __future__ import annotations

import pytest

from app.scoring import (
    DIRECTION_CONNECTION,
    DIRECTION_ME,
    DIRECTION_MUTUAL,
    DIRECTION_MY_TWIN,
    CONNECTION_WEIGHTS,
    compare_age,
    compare_artists,
    compare_city,
    compare_count,
    compare_country,
    compare_join_date,
    compare_listening_time,
    compare_star_sign,
    compare_track,
    score_direction,
    score_item,
)

TWIN = {  # copied from my "Your audio twin is close to…" card
    "age": 23,
    "city": "Oxford",
    "country": "England",
    "star_sign": "Aquarius",
    "listening_time": "Afternoon",
    "spotify_join_date": "February 2017",
}
ME = {
    "age": 25,
    "city": "Tel Aviv",
    "country": "Israel",
    "star_sign": "Leo",
    "listening_time": "Night",
    "spotify_join_date": "June 2015",
}
CONNECTION = {
    "shared_artists": "Childish Gambino, Gigi Masin, Dean Blunt, Panda Bear",
    "shared_artist_count": 32,
    "shared_track": "9 - Dean Blunt, Panda Bear",
    "shared_track_plays": 23,
    "story_song": "Call Me - Gigi Masin",
}
PROFILE = {"id": 1, "name": "Me", "my_info": ME, "twin_info": TWIN, "connection_info": CONNECTION}


def extraction(self_info=None, seeking=None, connection=None):
    return {"is_relevant": True, "raw_summary": "x", "self_info": self_info or {},
            "seeking_twin_info": seeking or {}, "connection_info": connection or {}}


# --------------------------------------------------------------------------- #
# exact matches
# --------------------------------------------------------------------------- #
def test_exact_match_my_twin_hits_100():
    post = extraction(self_info={"age": "23", "city": "Oxford", "country": "UK", "star_sign": "aquarius",
                                 "listening_time": "afternoons", "spotify_join_date": "Feb 2017"})
    res = score_item(post, PROFILE)
    assert res["direction"] == DIRECTION_MY_TWIN
    assert res["confidence"] == 100
    assert len(res["breakdown"]["matched"]) == 6
    assert res["breakdown"]["mismatched"] == []


def test_their_twin_card_describes_me():
    """Someone posts their own twin card; the card's values are about ME."""
    card = {"city": "Tel Aviv", "country": "Israel", "age": "25", "star_sign": "Leo",
            "listening_time": "Night", "spotify_join_date": "June 2015"}
    res = score_item(extraction(seeking=card), PROFILE)
    assert res["direction"] == DIRECTION_ME
    assert res["confidence"] == 100
    assert all(p["side"] == "me" for p in res["breakdown"]["matched"])


def test_same_connection_card_is_a_match():
    """Both twins see the identical 'How you're connected' card."""
    post_card = {"shared_artists": "Childish Gambino, Gigi Masin, Dean Blunt, Panda Bear",
                 "shared_artist_count": "32", "shared_track": "9 by Dean Blunt, Panda Bear",
                 "shared_track_plays": "23", "story_song": "Call Me - Gigi Masin"}
    res = score_item(extraction(connection=post_card), PROFILE)
    assert res["direction"] == DIRECTION_CONNECTION
    assert res["confidence"] == 100
    assert all(p["side"] == "connection" for p in res["breakdown"]["matched"])


def test_connection_count_and_artists_alone_are_strong():
    post_card = {"shared_artists": "Childish Gambino, Gigi Masin", "shared_artist_count": "32"}
    res = score_direction(post_card, CONNECTION, weights=CONNECTION_WEIGHTS)
    assert res["confidence"] >= 60


def test_no_overlapping_fields_scores_zero():
    res = score_item(extraction(self_info={"extra_notes": "loves cats"}), PROFILE)
    assert res["confidence"] == 0
    assert res["breakdown"]["matched"] == [] and res["breakdown"]["mismatched"] == []


def test_empty_profile_scores_zero():
    res = score_item(extraction(self_info=TWIN, seeking=ME, connection=CONNECTION),
                     {"my_info": {}, "twin_info": {}, "connection_info": {}})
    assert res["confidence"] == 0


def test_profile_without_connection_field_still_scores():
    legacy = {"my_info": ME, "twin_info": TWIN}          # profiles saved before connection_info existed
    res = score_item(extraction(self_info={"age": "23", "city": "Oxford", "star_sign": "Aquarius"}), legacy)
    assert res["direction"] == DIRECTION_MY_TWIN and res["confidence"] >= 85


# --------------------------------------------------------------------------- #
# mutual matches
# --------------------------------------------------------------------------- #
def test_mutual_match_boosts_combined_score():
    self_info = {"age": "23", "city": "Oxford", "star_sign": "Aquarius"}
    seeking = {"age": "25", "city": "Tel Aviv", "star_sign": "Leo"}
    res = score_item(extraction(self_info, seeking), PROFILE)
    scores = res["breakdown"]["direction_scores"]
    assert scores[DIRECTION_MY_TWIN] >= 40 and scores[DIRECTION_ME] >= 40
    assert res["direction"] == DIRECTION_MUTUAL
    assert res["confidence"] > max(scores.values()) - 1
    assert {p["side"] for p in res["breakdown"]["matched"]} == {"me", "twin"}


def test_twin_card_plus_connection_card_is_mutual():
    card = {"city": "Tel Aviv", "age": "25", "star_sign": "Leo"}
    conn = {"shared_artist_count": "32", "shared_artists": "Dean Blunt, Panda Bear, Gigi Masin"}
    res = score_item(extraction(seeking=card, connection=conn), PROFILE)
    assert res["direction"] == DIRECTION_MUTUAL
    assert res["confidence"] >= 95


def test_no_mutual_when_one_direction_is_weak():
    self_info = {"age": "23", "city": "Oxford", "star_sign": "Aquarius", "spotify_join_date": "2017"}
    seeking = {"listening_time": "night"}              # single medium field -> damped well below 40
    res = score_item(extraction(self_info, seeking), PROFILE)
    assert res["breakdown"]["direction_scores"][DIRECTION_ME] < 40
    assert res["direction"] == DIRECTION_MY_TWIN


# --------------------------------------------------------------------------- #
# partial posts & coverage damping
# --------------------------------------------------------------------------- #
def test_single_field_match_cannot_hit_100():
    res = score_direction({"star_sign": "Aquarius"}, TWIN)
    assert 0 < res["confidence"] < 40


def test_more_matching_fields_increase_confidence():
    one = score_direction({"city": "Oxford"}, TWIN)["confidence"]
    two = score_direction({"city": "Oxford", "age": "23"}, TWIN)["confidence"]
    three = score_direction({"city": "Oxford", "age": "23", "star_sign": "Aquarius"}, TWIN)["confidence"]
    four = score_direction({"city": "Oxford", "age": "23", "star_sign": "Aquarius", "listening_time": "afternoon"},
                           TWIN)["confidence"]
    assert one < two < three < four
    assert four == 100


def test_missing_fields_do_not_penalize_partial_post():
    partial = score_direction({"city": "Oxford", "age": "23", "star_sign": "Aquarius"}, TWIN)
    assert partial["confidence"] >= 85
    assert partial["mismatched"] == []


def test_blank_and_null_like_values_are_ignored():
    res = score_direction({"city": "Oxford", "age": "unknown", "star_sign": None, "country": ""}, TWIN)
    assert [p["field"] for p in res["matched"]] == ["city"]
    assert res["mismatched"] == []


# --------------------------------------------------------------------------- #
# fuzzy city / age / dates
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "a,b,minimum",
    [
        ("Oxford, England", "Oxford", 1.0),
        ("NYC", "New York", 1.0),
        ("Brooklyn", "New York City", 1.0),
        ("Pittsburg", "Pittsburgh", 0.8),
        ("São Paulo", "Sao Paulo", 1.0),
        ("Greater London Area", "London", 0.85),
    ],
)
def test_fuzzy_city(a, b, minimum):
    assert compare_city(a, b).score >= minimum


def test_different_city_is_mismatch_not_contradiction():
    """The card says 'close to', so a different town is weak evidence, not proof."""
    r = compare_city("Oxford", "Reading")
    assert r.score == 0 and not r.contradiction


@pytest.mark.parametrize("a,b,expected", [(23, "23", 1.0), ("22", 23, 0.75), ("24yo", "23", 0.75)])
def test_fuzzy_age_off_by_one(a, b, expected):
    assert compare_age(a, b).score == pytest.approx(expected)


def test_age_range_overlap():
    r = compare_age("22-24", 23)
    assert r.score >= 0.8 and not r.contradiction


def test_age_off_by_one_in_full_score_still_high():
    res = score_direction({"age": "24", "city": "Oxford", "star_sign": "Aquarius"}, TWIN)
    assert res["confidence"] >= 75
    assert any(p["field"] == "age" for p in res["matched"])


def test_join_date_fuzzy():
    assert compare_join_date("2017", "February 2017").score == pytest.approx(0.85)
    assert compare_join_date("Feb 2017", "february 2017").score == 1.0
    assert compare_join_date("02/2017", "February 2017").score == 1.0
    assert compare_join_date("June 2017", "February 2017").score < 0.85


def test_listening_time_buckets():
    assert compare_listening_time("Afternoon", "afternoons").score == 1.0
    assert compare_listening_time("late night", "Night").score == 1.0
    assert compare_listening_time("evening", "night").score == pytest.approx(0.4)
    assert compare_listening_time("morning", "night").score == 0


def test_connection_music_fields():
    assert compare_artists("Panda Bear, Dean Blunt", CONNECTION["shared_artists"]).score == 1.0
    assert compare_artists("Drake", CONNECTION["shared_artists"]).score == 0
    assert compare_track("9 by Dean Blunt & Panda Bear", "9 - Dean Blunt, Panda Bear").score == 1.0
    assert compare_track('"Call Me" by Gigi Masin', "Call Me - Gigi Masin").score == 1.0
    assert compare_count("32 of your top artists", 32).score == 1.0


# --------------------------------------------------------------------------- #
# contradictions
# --------------------------------------------------------------------------- #
def test_wrong_star_sign_is_contradiction():
    r = compare_star_sign("Leo", "Aquarius")
    assert r.contradiction and r.score == 0
    assert compare_star_sign("♒", "aquarius").score == 1.0
    assert compare_star_sign("sag", "Sagittarius").score == 1.0


def test_age_off_by_two_is_contradiction():
    assert compare_age("25", 23).contradiction
    assert compare_age("21", 23).contradiction


def test_different_country_is_contradiction():
    assert compare_country("Scotland", "Ireland").contradiction
    assert not compare_country("UK", "England").contradiction
    assert compare_country("England", "United Kingdom").score == 1.0


def test_different_join_year_is_contradiction():
    assert compare_join_date("2019", "February 2017").contradiction


def test_different_connection_numbers_are_contradictions():
    assert compare_count("31", 32).contradiction
    res = score_direction({"shared_artist_count": "31", "shared_artists": "Childish Gambino, Gigi Masin",
                           "shared_track_plays": "23"}, CONNECTION, weights=CONNECTION_WEIGHTS)
    assert res["confidence"] < 40
    assert any(p["contradiction"] and p["field"] == "shared_artist_count" for p in res["mismatched"])


def test_contradictions_penalize_heavily():
    base = {"city": "Oxford", "age": "23", "listening_time": "afternoon"}
    clean = score_direction({**base, "star_sign": "Aquarius"}, TWIN)
    wrong_sign = score_direction({**base, "star_sign": "Leo"}, TWIN)
    two_wrong = score_direction({**base, "star_sign": "Leo", "age": "30"}, TWIN)
    assert clean["confidence"] == 100
    assert wrong_sign["confidence"] < 40
    assert two_wrong["confidence"] < wrong_sign["confidence"]
    assert two_wrong["confidence"] < 15
    assert any(p["contradiction"] for p in wrong_sign["mismatched"])


def test_contradiction_beats_many_soft_matches():
    post = {**TWIN, "country": "Canada"}           # everything matches except an explicit country contradiction
    res = score_direction(post, TWIN)
    assert res["confidence"] <= 40
    assert {p["field"] for p in res["mismatched"]} == {"country"}
