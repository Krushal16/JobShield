"""Week 8: threshold trade-off and missed-scam helpers (no real data needed)."""
import numpy as np

from src.evaluation.threshold_analysis import compare_misses, counts, operating_point, threshold_table

def test_counts_match_hand_calculation():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.6, 0.2, 0.7, 0.1, 0.1, 0.1, 0.1])
    r = counts(y, p, 0.5)
    assert (r["caught"], r["missed"], r["false_alarms"]) == (2, 1, 1)
    assert round(r["precision"], 3) == 0.667 and round(r["recall"], 3) == 0.667

def test_threshold_table_lower_threshold_never_catches_fewer():
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.1).astype(int)
    p = np.clip(y * 0.4 + rng.random(300) * 0.6, 0, 1)
    tab = threshold_table(y, p)
    assert list(tab["caught"]) == sorted(tab["caught"], reverse=True)
    assert set(tab.columns) >= {"precision", "recall", "f1", "caught", "missed", "false_alarms"}

def test_operating_point_respects_minimum_recall():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.3, 0.6, 0.2, 0.1, 0.1, 0.1, 0.1])
    op = operating_point(y, p, min_recall=0.75)
    assert op["recall"] >= 0.75 and op["false_alarms"] == 0

def test_compare_misses_counts_overlap():
    y = np.array([1, 1, 1, 0, 0])
    a = np.array([0.1, 0.1, 0.9, 0.9, 0.1])     # A misses scams 0 and 1, one false alarm
    b = np.array([0.9, 0.1, 0.9, 0.1, 0.1])     # B misses scam 1 only, no false alarm
    r = compare_misses(y, a, 0.5, b, 0.5)
    assert (r["recovered_by_B"], r["new_misses_B"], r["missed_by_both"]) == (1, 0, 1)
    assert (r["false_alarms_A"], r["false_alarms_B"]) == (1, 0)


def test_operating_point_exact_threshold_reproduces_its_counts():
    y = np.array([1, 1, 1, 0, 0, 0])
    p = np.array([0.99853, 0.99854, 0.9986, 0.001, 0.002, 0.003])   # rounding to 3 decimals would lose every scam
    op = operating_point(y, p, min_recall=0.8)
    again = counts(y, p, op["threshold_exact"])
    assert (again["caught"], again["false_alarms"]) == (op["caught"], op["false_alarms"]) == (3, 0)
