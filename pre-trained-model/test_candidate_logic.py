"""Tests for candidate_logic.py (issue #8). Run: python -m pytest test_candidate_logic.py -v"""
import pytest

from candidate_logic import (Candidate, SearchTracker, StoppingRule, detections_in_region,
                             select_candidate, verify_candidate)

REGION = (0, 0, 100, 100)
DETS = [
    [10, 10, 30, 50, 0.40],     # inside, tall box (h/w = 2)
    [40, 40, 60, 90, 0.80],     # inside, tall box (h/w = 2.5)
    [150, 150, 170, 190, 0.95], # outside the region
    [70, 70, 72, 72, 0.90],     # inside but a tiny 2x2 speck
]


# ---------------------------------------------------------------- processing detections
def test_detections_in_region_uses_box_center():
    cands = detections_in_region(DETS, REGION)
    assert [c.conf for c in cands] == [0.40, 0.80, 0.90]


def test_detections_in_region_empty():
    assert detections_in_region([], REGION) == []


# ---------------------------------------------------------------- verification
def test_verify_rejects_low_confidence():
    assert not verify_candidate(Candidate((0, 0, 10, 20), 0.2), min_conf=0.25)


def test_verify_rejects_tiny_box():
    assert not verify_candidate(Candidate((0, 0, 2, 2), 0.9), min_side=8)


def test_verify_rejects_wrong_shape():
    wide = Candidate((0, 0, 100, 10), 0.9)  # h/w = 0.1, far too flat for Waldo
    assert not verify_candidate(wide, aspect_range=(0.5, 5.0))


def test_verify_rejects_empty_box():
    assert not verify_candidate(Candidate((5, 5, 5, 20), 0.9))


def test_verify_accepts_plausible_box():
    assert verify_candidate(Candidate((0, 0, 20, 50), 0.6), min_conf=0.25, min_side=8, aspect_range=(0.5, 5.0))


# ---------------------------------------------------------------- candidate selection
def test_select_picks_most_confident_verified():
    best = select_candidate(DETS, REGION, min_side=8, cell=3)
    assert best.conf == 0.80 and best.cell == 3   # the 0.90 speck is filtered out


def test_select_without_verification_takes_highest():
    assert select_candidate(DETS, REGION).conf == 0.90


def test_select_returns_none_when_nothing_qualifies():
    assert select_candidate(DETS, REGION, min_conf=0.99) is None
    assert select_candidate([], REGION) is None


# ---------------------------------------------------------------- stopping rules
def run(rule, confs):
    t = SearchTracker(rule, len(confs))
    for cell, c in enumerate(confs):
        if t.observe(cell, c):
            break
    return t.result()


def test_early_stops_at_first_confident_region():
    r = run(StoppingRule("early", stop_conf=0.7), [0.1, 0.8, 0.95, 0.0])
    assert r.status == "stopped_early" and r.cell == 1 and r.regions_checked == 2 and not r.all_searched


def test_early_reports_none_when_nothing_confident():
    r = run(StoppingRule("early", stop_conf=0.7), [0.1, 0.5, 0.3, 0.0])
    assert r.status == "none" and r.cell == -1 and r.all_searched


def test_hybrid_keeps_searching_and_declares_best():
    r = run(StoppingRule("hybrid", stop_conf=0.7, min_conf=0.25), [0.1, 0.5, 0.3, 0.0])
    assert r.status == "best_after_search" and r.cell == 1 and r.all_searched


def test_hybrid_still_stops_early_when_very_confident():
    r = run(StoppingRule("hybrid", stop_conf=0.7, min_conf=0.25), [0.3, 0.9, 0.5, 0.0])
    assert r.status == "stopped_early" and r.cell == 1 and r.regions_checked == 2


def test_exhaustive_searches_every_region():
    r = run(StoppingRule("exhaustive", stop_conf=0.7, min_conf=0.25), [0.9, 0.3, 0.95, 0.0])
    assert r.all_searched and r.regions_checked == 4 and r.cell == 2


def test_no_waldo_after_all_regions_searched():
    for mode in ("early", "hybrid", "exhaustive"):
        r = run(StoppingRule(mode, stop_conf=0.7, min_conf=0.25), [0.0, 0.1, 0.2, 0.0])
        assert r.status == "none" and r.cell == -1 and r.conf == 0.0 and r.all_searched, mode


def test_rule_validation():
    with pytest.raises(ValueError):
        StoppingRule("sometimes")
    with pytest.raises(ValueError):
        StoppingRule("hybrid", stop_conf=0.3, min_conf=0.5)
