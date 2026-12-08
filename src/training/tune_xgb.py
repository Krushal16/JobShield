"""Week 8: tune XGBoost (TF-IDF + red flags) with stratified k-fold cross-validation on the TRAINING set.

Selection metric: PR-AUC of the fraudulent class (mean over folds). The validation set is used only once,
to score the best setting against the Week 7 model; the test set is not touched.

Run from the project root:
    python -m src.training.tune_xgb              # 5 folds, 4 settings  (about 30–60 minutes)
    python -m src.training.tune_xgb --folds 3    # quicker check
    python -m src.training.tune_xgb --save       # also save the tuned model to models/final/xgb_tuned.joblib

Outputs
    results/experiments/xgb_tuning.csv           one row per setting (mean and std PR-AUC over folds)
    results/metrics/results.csv                  tuned model on validation (0.5 and F1-best threshold)
"""
import argparse
import itertools
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from src.data.loader import TARGET
from src.data.split import load_splits
from src.evaluation.metrics import evaluate, log_result, print_report
from src.models.xgb import build_xgb_pipeline, fit_xgb
from src.training.train_baseline import best_f1_threshold, save_model
from src.utils.config import load_config, project_path, set_seed

DEFAULT_GRID = {"max_depth": [4, 6], "n_estimators": [200, 400], "learning_rate": [0.1]}
WEEK7 = {"pr_auc": 0.854, "f1": 0.796, "recall": 0.841, "fp": 29}     # TF-IDF + red flags + XGBoost (Week 7)


def settings(grid):
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def cv_score(train_df, params, cfg, folds=5):
    """Mean and std PR-AUC over stratified folds of the training set."""
    y = train_df[TARGET].values
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cfg["seed"])
    scores = []
    for k, (tr, va) in enumerate(skf.split(train_df, y), start=1):
        pipe = build_xgb_pipeline(cfg, use_red_flags=True)
        pipe.set_params(**{f"clf__{p}": v for p, v in params.items()})
        fit_xgb(pipe, train_df.iloc[tr], y[tr], cfg)
        prob = pipe.predict_proba(train_df.iloc[va])[:, 1]
        scores.append(average_precision_score(y[va], prob))
        print(f"    fold {k}/{folds}: PR-AUC {scores[-1]:.3f}", flush=True)
    return float(np.mean(scores)), float(np.std(scores))


def tune(train_df, cfg=None, grid=None, folds=5):
    cfg = cfg or load_config()
    grid = grid or cfg.get("xgb_grid", DEFAULT_GRID)
    rows = []
    combos = settings(grid)
    for i, params in enumerate(combos, start=1):
        t0 = time.time()
        print(f"[{i}/{len(combos)}] {params}", flush=True)
        mean, std = cv_score(train_df, params, cfg, folds)
        rows.append({**params, "cv_pr_auc_mean": round(mean, 4), "cv_pr_auc_std": round(std, 4),
                     "minutes": round((time.time() - t0) / 60, 1)})
        print(f"  -> mean PR-AUC {mean:.3f} (± {std:.3f})", flush=True)
    return pd.DataFrame(rows).sort_values("cv_pr_auc_mean", ascending=False).reset_index(drop=True)


def evaluate_best(train_df, val_df, params, cfg, log=True):
    """Refit the best setting on the full training set and score it once on validation."""
    y_tr, y_va = train_df[TARGET].values, val_df[TARGET].values
    pipe = build_xgb_pipeline(cfg, use_red_flags=True)
    pipe.set_params(**{f"clf__{p}": v for p, v in params.items()})
    fit_xgb(pipe, train_df, y_tr, cfg)
    prob = pipe.predict_proba(val_df)[:, 1]
    thr, _ = best_f1_threshold(y_va, prob)
    name = "TF-IDF + red flags + XGBoost (tuned)"
    out = []
    for t, note in ((0.5, "threshold=0.5"), (thr, f"F1-best threshold={thr:.3f}; {params}")):
        r = evaluate(y_va, (prob >= t).astype(int), y_score=prob, model_name=name, split="val", notes=note)
        out.append(r)
        if log:
            log_result(r)
        print_report(r)
    return pipe, thr, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--save", action="store_true", help="save the tuned model to models/final/xgb_tuned.joblib")
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    train_df, val_df, _ = load_splits()            # the test set is not used
    print(f"Tuning on {len(train_df):,} training postings with {args.folds}-fold CV", flush=True)

    table = tune(train_df, cfg, folds=args.folds)
    exp = project_path("results/experiments"); exp.mkdir(parents=True, exist_ok=True)
    table.to_csv(exp / "xgb_tuning.csv", index=False)
    print("\nCV results (training set):\n" + table.to_string(index=False))

    best = {k: table.iloc[0][k] for k in DEFAULT_GRID if k in table}
    best = {k: (int(v) if k in ("max_depth", "n_estimators") else float(v)) for k, v in best.items()}
    print(f"\nBest setting: {best} – scoring once on validation", flush=True)
    pipe, thr, res = evaluate_best(train_df, val_df, best, cfg)
    if args.save:
        print("Saved:", save_model(pipe, thr, path="models/final/xgb_tuned.joblib", cfg=cfg, kind="xgb",
                                   extra={"xgboost": {**cfg["xgboost"], **best}, "cv_folds": args.folds}))
    r = res[1]
    print(f"\nWeek 7 model : PR-AUC {WEEK7['pr_auc']:.3f} | F1 {WEEK7['f1']:.3f} | recall {WEEK7['recall']:.3f} | false alarms {WEEK7['fp']}")
    print(f"Tuned model  : PR-AUC {r['pr_auc']:.3f} | F1 {r['f1']:.3f} | recall {r['recall']:.3f} | false alarms {r['fp']}")


if __name__ == "__main__":
    main()
