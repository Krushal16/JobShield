"""Week 8: compare ways of handling class imbalance (only 4.5% of postings are fake).

Logistic Regression (TF-IDF):  no weighting | class weights (balanced) | SMOTE
XGBoost (TF-IDF + red flags):  no weighting (scale_pos_weight = 1) | weighted (scale_pos_weight = #real / #fake)

SMOTE is inside an imbalanced-learn Pipeline, so synthetic fake postings are created from the TRAINING data
only – never from validation. Every model is scored on validation at threshold 0.5 and at its F1-best threshold.

Run from the project root:
    python -m src.training.compare_imbalance             # all five models (XGBoost takes a few minutes)
    python -m src.training.compare_imbalance --skip-xgb  # Logistic Regression only (about 2 minutes)

Outputs
    results/experiments/imbalance_comparison.csv
    results/metrics/results.csv   (one row per model and threshold)
"""
import argparse

import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data.loader import TARGET
from src.data.split import load_splits
from src.evaluation.metrics import evaluate, log_result, print_report
from src.models.baseline import build_tfidf
from src.models.xgb import build_xgb_pipeline, fit_xgb
from src.training.train_baseline import best_f1_threshold
from src.utils.config import load_config, project_path, set_seed


def lr_model(cfg, method):
    """method: 'none', 'class_weight' or 'smote'."""
    from sklearn.pipeline import Pipeline
    lr = cfg["logistic_regression"]
    clf = LogisticRegression(class_weight="balanced" if method == "class_weight" else None, C=lr["C"],
                             max_iter=lr["max_iter"], solver="liblinear", random_state=cfg["seed"])
    if method == "smote":
        from imblearn.over_sampling import SMOTE          # pip install imbalanced-learn
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline([("tfidf", build_tfidf(cfg)), ("smote", SMOTE(random_state=cfg["seed"])), ("clf", clf)])
    return Pipeline([("tfidf", build_tfidf(cfg)), ("clf", clf)])


def score(name, method, y_va, prob, log=True):
    thr, _ = best_f1_threshold(y_va, prob)
    rows = []
    for t, note in ((0.5, "threshold=0.5"), (thr, f"F1-best threshold={thr:.3f}")):
        r = evaluate(y_va, (prob >= t).astype(int), y_score=prob, model_name=name, split="val",
                     notes=f"imbalance={method}; {note}")
        print_report(r)
        if log:
            log_result(r)
        rows.append({"model": name, "imbalance": method, "threshold": round(float(t), 3),
                     **{k: round(float(r[k]), 3) for k in ("precision", "recall", "f1", "pr_auc")},
                     "caught": r["tp"], "missed": r["fn"], "false_alarms": r["fp"]})
    return rows


def compare(train_df, val_df, cfg=None, skip_xgb=False, log=True):
    cfg = cfg or load_config()
    col = cfg["text_column"]
    y_tr, y_va = train_df[TARGET].values, val_df[TARGET].values
    rows = []
    for method in ("none", "class_weight", "smote"):
        print(f"\n== Logistic Regression – {method}", flush=True)
        try:
            pipe = lr_model(cfg, method).fit(train_df[col].fillna(""), y_tr)
        except ImportError:
            print("   SMOTE skipped: run  pip install imbalanced-learn  and try again")
            continue
        rows += score("TF-IDF + Logistic Regression", method, y_va, pipe.predict_proba(val_df[col].fillna(""))[:, 1], log)
    if not skip_xgb:
        for method in ("none", "scale_pos_weight"):
            print(f"\n== XGBoost (text + red flags) – {method}", flush=True)
            xcfg = {**cfg, "xgboost": {**cfg["xgboost"], "scale_pos_weight": 1 if method == "none" else "auto"}}
            pipe = fit_xgb(build_xgb_pipeline(xcfg, use_red_flags=True), train_df, y_tr, xcfg)
            rows += score("TF-IDF + red flags + XGBoost", method, y_va, pipe.predict_proba(val_df)[:, 1], log)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-xgb", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    train_df, val_df, _ = load_splits()                # the test set is not used
    table = compare(train_df, val_df, cfg, skip_xgb=args.skip_xgb)
    exp = project_path("results/experiments"); exp.mkdir(parents=True, exist_ok=True)
    table.to_csv(exp / "imbalance_comparison.csv", index=False)
    print("\nImbalance comparison (validation):\n" + table.to_string(index=False))


if __name__ == "__main__":
    main()
