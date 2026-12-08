"""Week 8: threshold trade-off and missed-scam analysis for the Week 7 models (no training, under a minute).

Uses the validation predictions saved by `python -m src.training.train_xgb`
(results/predictions/val_xgb_predictions.csv) and the validation split.

Run from the project root:
    python -m src.evaluation.threshold_analysis

Outputs (results/experiments/)
    week8_threshold_table.csv    precision / recall / F1 / caught / missed / false alarms at several thresholds
    week8_missed_scams.csv       every scam the best model still misses, with its red-flag profile
"""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.data.loader import TARGET
from src.utils.config import load_config, project_path

THRESHOLDS = (0.1, 0.15, 0.2, 0.274, 0.3, 0.4, 0.5, 0.6, 0.7)
PROFILE_COLS = ("missing_company_profile", "has_company_logo", "telecommuting", "missing_salary_range",
                "missing_requirements", "missing_benefits")


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)]) if len(thr) else 0.5


def counts(y, p, t):
    """Scores of one threshold, in words a non-technical reader understands."""
    y, p = np.asarray(y), np.asarray(p)
    pred = p >= t
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(threshold=round(float(t), 3), precision=round(prec, 3), recall=round(rec, 3), f1=round(f1, 3),
                caught=tp, missed=fn, false_alarms=fp)


def threshold_table(y, p, thresholds=THRESHOLDS):
    return pd.DataFrame([counts(y, p, t) for t in thresholds])


def operating_point(y, p, min_recall=0.80):
    """Threshold with recall >= min_recall and the fewest false alarms (None if impossible)."""
    ok = []
    for t in np.unique(np.asarray(p, dtype=float)):            # every score is a candidate threshold
        r = counts(y, p, t)
        if r["recall"] >= min_recall:
            r["threshold_exact"] = float(t)                    # "threshold" is rounded for display only
            ok.append(r)
    return min(ok, key=lambda r: (r["false_alarms"], -r["recall"])) if ok else None


def compare_misses(y, p_a, t_a, p_b, t_b):
    y = np.asarray(y)
    ma, mb = (y == 1) & (np.asarray(p_a) < t_a), (y == 1) & (np.asarray(p_b) < t_b)
    fa, fb = (y == 0) & (np.asarray(p_a) >= t_a), (y == 0) & (np.asarray(p_b) >= t_b)
    return {"missed_A": int(ma.sum()), "missed_B": int(mb.sum()), "recovered_by_B": int((ma & ~mb).sum()),
            "new_misses_B": int((~ma & mb).sum()), "missed_by_both": int((ma & mb).sum()),
            "false_alarms_A": int(fa.sum()), "false_alarms_B": int(fb.sum()), "shared_false_alarms": int((fa & fb).sum())}


def main():
    cfg = load_config()
    pred_path = project_path(cfg["paths"]["predictions_dir"]) / "val_xgb_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"{pred_path} not found – run `python -m src.training.train_xgb` first.")
    d = pd.read_csv(pred_path)
    y, pb, px = d[TARGET].values, d["prob_baseline"].values, d["prob_xgb_flags"].values
    tb, tx = best_f1_threshold(y, pb), best_f1_threshold(y, px)
    exp = project_path("results/experiments"); exp.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"1) MISSED SCAMS – baseline (A, threshold {tb:.3f}) vs red flags + XGBoost (B, threshold {tx:.3f})")
    for k, v in compare_misses(y, pb, tb, px, tx).items():
        print(f"   {k:<22} {v}")

    print("=" * 72)
    print("2) THRESHOLD TABLE – red flags + XGBoost (validation)")
    tab = threshold_table(y, px)
    print(tab.to_string(index=False))
    tab.to_csv(exp / "week8_threshold_table.csv", index=False)
    op = operating_point(y, px)
    print(f"   Operating point (recall >= 0.80, fewest false alarms): {op}")

    print("=" * 72)
    print("3) MISSED vs CAUGHT SCAMS – red flags + XGBoost (% of postings)")
    val = pd.read_csv(project_path(cfg["paths"]["processed_dir"]) / "val.csv", keep_default_na=False)
    v = val.merge(d[["job_id", "prob_xgb_flags"]], on="job_id")
    fake = v[v[TARGET] == 1].copy()
    fake["status"] = np.where(fake["prob_xgb_flags"] >= tx, "caught", "missed")
    cols = [c for c in PROFILE_COLS if c in fake]
    prof = fake.groupby("status")[cols].apply(lambda g: (g.apply(pd.to_numeric, errors="coerce").mean() * 100).round(1))
    prof.insert(0, "n", fake.groupby("status").size())
    print(prof.to_string())
    miss = fake[fake["status"] == "missed"][["job_id", "title", "prob_xgb_flags"] + cols].sort_values("prob_xgb_flags")
    miss.to_csv(exp / "week8_missed_scams.csv", index=False)
    print("   Missed titles:", "; ".join(miss["title"].astype(str).str[:40]))
    print("=" * 72)
    print("Saved results/experiments/week8_threshold_table.csv and week8_missed_scams.csv")


if __name__ == "__main__":
    main()
