"""SHAP explanation helpers (no real data or model needed)."""
import numpy as np

from src.evaluation.explain_xgb import global_importance, pick_examples, red_flag_share, top_reasons

NAMES = np.array(["earn", "home", "missing_company_profile", "team"])
SOURCES = np.array(["word", "word", "red flag", "word"])
SV = np.array([[0.5, 0.1, 1.0, -0.2],
               [0.3, 0.0, 0.8, -0.4],
               [-0.1, 0.2, -0.6, -0.3]])


def test_global_importance_ranks_by_mean_absolute_shap():
    t = global_importance(SV, NAMES, SOURCES, n=4)
    assert t.iloc[0]["feature"] == "missing_company_profile" and t.iloc[0]["source"] == "red flag"
    assert list(t["mean_abs_shap"]) == sorted(t["mean_abs_shap"], reverse=True)


def test_red_flag_share_is_fraction_of_total():
    assert round(red_flag_share(SV, SOURCES), 4) == round(2.4 / np.abs(SV).sum(), 4)


def test_top_reasons_sorted_and_signed():
    r = top_reasons(SV[0], NAMES, SOURCES, k=2)
    assert [f for f, _, _ in r] == ["missing_company_profile", "earn"] and r[0][2] > 0


def test_pick_examples_finds_each_case():
    ex = pick_examples(np.array([1, 1, 0, 0]), np.array([0.9, 0.1, 0.8, 0.05]), 0.5)
    assert ex == {"caught scam": 0, "missed scam": 1, "false alarm": 2}
