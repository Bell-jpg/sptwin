"""Unit tests for the bidirectional scoring engine."""
from __future__ import annotations

import pytest

from app.scoring import (
    DIRECTION_ME,
    DIRECTION_MUTUAL,
    DIRECTION_MY_TWIN,
    compare_age,
    compare_artists,
    compare_city,
    compare_country,
    compare_join_date,
    compare_listening_time,
    compare_star_sign,
    compare_track,
    score_direction,
    score_item,
)

TWIN = {
    "age": 26,
    "city": "Austin",
    "country": "United States",
    "star_sign": "Virgo",
    "listening_time": "Late night",
    "spotify_join_date": "March 2014",
    "top_genre": "indie pop",
    "top_artists": "Phoebe Bridgers, Mitski, Clairo",
    "sample_top_track": "Motion Sickness - Phoebe Bridgers",
}
ME = {
    "age": 24,
    "city": "Berlin",
    "country": "Germany",
    "star_sign": "Leo",
    "listening_time": "Morning",
    "spotify_join_date": "2016",
    "top_genre": "techno",
    "top_artists": "Fred again.., Bicep",
    "sample_top_track": "Glue - Bicep",
}
PROFILE = {"id": 1, "name": "Me", "my_info": ME, "twin_info": TWIN}


def extraction(self_info=None, seeking=None):
    return {"is_relevant": True, "raw_summary": "x", "self_info": self_info or {}, "seeking_twin_info": seeking or {}}


# --------------------------------------------------------------------------- #
# exact matches
# --------------------------------------------------------------------------- #
def test_exact_match_my_twin_hits_100():
    post = extraction(self_info={**TWIN, "age": "26", "country": "USA"})
    res = score_item(post, PROFILE)
    assert res["direction"] == DIRECTION_MY_TWIN
    assert res["confidence"] == 100
    assert len(res["breakdown"]["matched"]) == 9
    assert res["breakdown"]["mismatched"] == []


def test_exact_match_describes_me():
    post = extraction(seeking={"age": "24", "city": "Berlin, Germany", "star_sign": "leo ♌",
                               "spotify_join_date": "2016", "listening_time": "mornings"})
    res = score_item(post, PROFILE)
    assert res["direction"] == DIRECTION_ME
    assert res["confidence"] >= 90
    fields = {p["field"] for p in res["breakdown"]["matched"]}
    assert fields == {"age", "city", "star_sign", "spotify_join_date", "listening_time"}
    assert all(p["side"] == "me" for p in res["breakdown"]["matched"])


def test_no_overlapping_fields_scores_zero():
    res = score_item(extraction(self_info={"extra_notes": "loves cats"}), PROFILE)
    assert res["confidence"] == 0
    assert res["breakdown"]["matched"] == [] and res["breakdown"]["mismatched"] == []


def test_empty_profile_scores_zero():
    res = score_item(extraction(self_info=TWIN, seeking=ME), {"my_info": {}, "twin_info": {}})
    assert res["confidence"] == 0


# --------------------------------------------------------------------------- #
# mutual matches
# --------------------------------------------------------------------------- #
def test_mutual_match_boosts_combined_score():
    self_info = {"age": "26", "city": "Austin", "star_sign": "Virgo"}
    seeking = {"age": "24", "city": "Berlin", "star_sign": "Leo"}
    res = score_item(extraction(self_info, seeking), PROFILE)
    a = res["breakdown"]["direction_scores"][DIRECTION_MY_TWIN]
    b = res["breakdown"]["direction_scores"][DIRECTION_ME]
    assert a >= 40 and b >= 40
    assert res["direction"] == DIRECTION_MUTUAL
    assert res["confidence"] > max(a, b)
    sides = {p["side"] for p in res["breakdown"]["matched"]}
    assert sides == {"me", "twin"}


def test_no_mutual_when_one_direction_is_weak():
    self_info = {"age": "26", "city": "Austin", "star_sign": "Virgo", "spotify_join_date": "2014"}
    seeking = {"top_genre": "techno"}               # single medium field -> damped well below 40
    res = score_item(extraction(self_info, seeking), PROFILE)
    assert res["breakdown"]["direction_scores"][DIRECTION_ME] < 40
    assert res["direction"] == DIRECTION_MY_TWIN


# --------------------------------------------------------------------------- #
# partial posts & coverage damping
# --------------------------------------------------------------------------- #
def test_single_field_match_cannot_hit_100():
    res = score_direction({"star_sign": "Virgo"}, TWIN)
    assert 0 < res["confidence"] < 65


def test_more_matching_fields_increase_confidence():
    one = score_direction({"city": "Austin"}, TWIN)["confidence"]
    two = score_direction({"city": "Austin", "age": "26"}, TWIN)["confidence"]
    three = score_direction({"city": "Austin", "age": "26", "star_sign": "Virgo"}, TWIN)["confidence"]
    four = score_direction({"city": "Austin", "age": "26", "star_sign": "Virgo", "top_genre": "indie pop"}, TWIN)[
        "confidence"]
    assert one < two < three < four
    assert four == 100


def test_missing_fields_do_not_penalize_partial_post():
    partial = score_direction({"city": "Austin", "age": "26", "star_sign": "Virgo"}, TWIN)
    assert partial["confidence"] >= 85
    assert partial["mismatched"] == []


def test_blank_and_null_like_values_are_ignored():
    res = score_direction({"city": "Austin", "age": "unknown", "star_sign": None, "country": ""}, TWIN)
    assert [p["field"] for p in res["matched"]] == ["city"]
    assert res["mismatched"] == []


# --------------------------------------------------------------------------- #
# fuzzy city / age
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "a,b,minimum",
    [
        ("Austin", "austin, tx", 0.85),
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
    r = compare_city("Austin", "Seattle")
    assert r.score == 0 and not r.contradiction


@pytest.mark.parametrize("a,b,expected", [(26, "26", 1.0), ("25", 26, 0.75), ("27yo", "26", 0.75)])
def test_fuzzy_age_off_by_one(a, b, expected):
    assert compare_age(a, b).score == pytest.approx(expected)


def test_age_range_overlap():
    r = compare_age("25-27", 26)
    assert r.score >= 0.8 and not r.contradiction


def test_age_off_by_one_in_full_score_still_high():
    res = score_direction({"age": "27", "city": "Austin", "star_sign": "Virgo"}, TWIN)
    assert res["confidence"] >= 75
    assert any(p["field"] == "age" for p in res["matched"])


def test_join_year_fuzzy():
    assert compare_join_date("2014", "March 2014").score == pytest.approx(0.85)
    assert compare_join_date("Mar 2014", "march 2014").score == 1.0
    assert compare_join_date("03/2014", "March 2014").score == 1.0
    assert compare_join_date("June 2014", "March 2014").score < 0.85


def test_music_overlap():
    assert compare_artists("Mitski, Lorde, SZA", "Phoebe Bridgers, Mitski, Clairo").score >= 0.6
    assert compare_artists("Drake", "Phoebe Bridgers, Mitski").score == 0
    assert compare_track('"Motion Sickness" by Phoebe Bridgers', "Motion Sickness - Phoebe Bridgers").score == 1.0
    assert compare_listening_time("late-night", "Late night").score == 1.0
    assert compare_listening_time("evening", "late night").score == pytest.approx(0.4)


# --------------------------------------------------------------------------- #
# contradictions
# --------------------------------------------------------------------------- #
def test_wrong_star_sign_is_contradiction():
    r = compare_star_sign("Leo", "Virgo")
    assert r.contradiction and r.score == 0
    assert compare_star_sign("♍", "virgo").score == 1.0
    assert compare_star_sign("sag", "Sagittarius").score == 1.0


def test_age_off_by_two_is_contradiction():
    assert compare_age("28", 26).contradiction
    assert compare_age("24", 26).contradiction


def test_different_country_is_contradiction():
    assert compare_country("Canada", "United States").contradiction
    assert not compare_country("USA", "United States").contradiction
    assert compare_country("UK", "England").score == 1.0


def test_different_join_year_is_contradiction():
    assert compare_join_date("2019", "March 2014").contradiction


def test_contradictions_penalize_heavily():
    clean = score_direction({"city": "Austin", "age": "26", "star_sign": "Virgo", "top_genre": "indie pop"}, TWIN)
    wrong_sign = score_direction({"city": "Austin", "age": "26", "star_sign": "Leo", "top_genre": "indie pop"}, TWIN)
    two_wrong = score_direction({"city": "Austin", "age": "30", "star_sign": "Leo", "top_genre": "indie pop"}, TWIN)
    assert clean["confidence"] == 100
    assert wrong_sign["confidence"] < 40
    assert two_wrong["confidence"] < wrong_sign["confidence"]
    assert two_wrong["confidence"] < 15
    assert any(p["contradiction"] for p in wrong_sign["mismatched"])


def test_contradiction_beats_many_soft_matches():
    post = {**TWIN, "country": "Canada"}           # everything matches except an explicit country contradiction
    res = score_direction(post, TWIN)
    assert res["confidence"] <= 40
    mism = {p["field"] for p in res["mismatched"]}
    assert mism == {"country"}
