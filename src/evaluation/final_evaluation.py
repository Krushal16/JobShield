"""Final evaluation: choose the model and threshold on VALIDATION, then score the untouched TEST set once.

Protocol (agreed in Week 10)
  1. Candidates: TF-IDF + Logistic Regression (Week 3) and TF-IDF + red flags + XGBoost
     (models/final/xgb_tuned.joblib if it exists, otherwise the Week 4 model).
  2. On validation, each candidate's threshold is the one that keeps recall >= 0.80 with the fewest
     false alarms (if no threshold reaches 0.80, the F1-best threshold is used).
  3. The final model is the candidate with the higher validation PR-AUC.
  4. Every candidate is scored ONCE on the test set at its validation threshold.

Run from the project root:
    python -m src.evaluation.final_evaluation

Outputs
    results/experiments/final_test_results.csv   validation + test scores of every candidate
    results/experiments/final_results.md         the same as a Markdown table (paste into README / report)
    results/figures/17_final_test_confusion.png  confusion matrix of the final model on the test set
    results/figures/18_final_test_pr_curves.png  PR curves of the candidates on the test set
    results/metrics/results.csv                  one row per candidate (split = "test")
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.data.loader import TARGET
from src.data.split import load_splits
from src.evaluation.metrics import evaluate, log_result, print_report
from src.evaluation.threshold_analysis import counts, operating_point
from src.training.train_baseline import best_f1_threshold
from src.utils.config import load_config, project_path, set_seed

MIN_RECALL = 0.80
NAMES = {"baseline": "TF-IDF + Logistic Regression", "xgb": "TF-IDF + red flags + XGBoost"}


def candidates(cfg):
    out = {}
    base = project_path(cfg["model_files"]["baseline"])
    if base.exists():
        out["baseline"] = base
    tuned, week4 = project_path("models/final/xgb_tuned.joblib"), project_path(cfg["model_files"]["xgb"])
    if tuned.exists() or week4.exists():
        out["xgb"] = tuned if tuned.exists() else week4
    return out


def scores(bundle, df, text_col):
    kind = bundle.get("kind") or bundle.get("metadata", {}).get("kind", "baseline")
    X = df if kind == "xgb" else df[text_col].fillna("")
    return bundle["model"].predict_proba(X)[:, 1]


def choose_threshold(y, p, min_recall=MIN_RECALL):
    op = operating_point(y, p, min_recall)
    if op is not None:
        return op["threshold_exact"], f"recall >= {min_recall:.2f}, fewest false alarms"
    t, _ = best_f1_threshold(y, p)
    return float(t), "F1-best (recall target not reachable)"


def markdown_table(df):
    cols = ["model", "split", "threshold", "precision", "recall", "f1", "pr_auc", "caught", "missed", "false_alarms"]
    head = "| " + " | ".join(c.replace("_", " ").title() for c in cols) + " |"
    sep = "|" + "---|" * len(cols)
    lines = [head, sep] + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df[cols].iterrows()]
    return "\n".join(lines)


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    _, val_df, test_df = load_splits()
    text_col = cfg["text_column"]
    cands = candidates(cfg)
    if not cands:
        raise FileNotFoundError("No saved models – run train_baseline / train_xgb (and tune_xgb --save) first.")
    y_val, y_test = val_df[TARGET].values, test_df[TARGET].values

    rows, test_probs, chosen = [], {}, {}
    for key, path in cands.items():
        bundle = joblib.load(path)
        p_val = scores(bundle, val_df, text_col)
        thr, rule = choose_threshold(y_val, p_val)
        chosen[key] = {"path": path, "threshold": thr, "rule": rule, "val_pr_auc": average_precision_score(y_val, p_val)}
        rows.append({"model": NAMES[key], "split": "validation", **counts(y_val, p_val, thr),
                     "pr_auc": round(chosen[key]["val_pr_auc"], 3), "file": path.name, "rule": rule})
    final_key = max(chosen, key=lambda k: chosen[k]["val_pr_auc"])

    print("=" * 76)
    print(f"Validation choice: {NAMES[final_key]} (highest validation PR-AUC). Thresholds fixed on validation:")
    for k, c in chosen.items():
        print(f"   {NAMES[k]:<32} threshold {c['threshold']:.3f}  ({c['rule']})  val PR-AUC {c['val_pr_auc']:.3f}  [{c['path'].name}]")
    print("=" * 76)
    print(f"TEST SET – scored once ({len(test_df):,} postings, {int(y_test.sum())} fake)")

    final_res = None
    for key, c in chosen.items():
        bundle = joblib.load(c["path"])
        p_test = scores(bundle, test_df, text_col)
        test_probs[key] = p_test
        res = evaluate(y_test, (p_test >= c["threshold"]).astype(int), y_score=p_test,
                       model_name=NAMES[key] + (" (final)" if key == final_key else ""), split="test",
                       notes=f"threshold={c['threshold']:.3f} chosen on validation ({c['rule']}); {c['path'].name}")
        print_report(res)
        log_result(res)
        rows.append({"model": NAMES[key] + (" (final)" if key == final_key else ""), "split": "test",
                     **counts(y_test, p_test, c["threshold"]), "pr_auc": round(float(res["pr_auc"]), 3),
                     "file": c["path"].name, "rule": c["rule"]})
        if key == final_key:
            final_res = res

    table = pd.DataFrame(rows)
    exp = project_path("results/experiments"); exp.mkdir(parents=True, exist_ok=True)
    fig_dir = project_path(cfg["paths"]["figures_dir"]); fig_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(exp / "final_test_results.csv", index=False)
    (exp / "final_results.md").write_text(markdown_table(table) + "\n", encoding="utf-8")

    from src.evaluation.metrics import plot_confusion
    plot_confusion(final_res, save_as="17_final_test_confusion.png")
    plt.close("all")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for key, p in test_probs.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        ax.plot(rec, prec, label=f"{NAMES[key]} (PR-AUC {average_precision_score(y_test, p):.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Test set – precision-recall curves", fontsize=10)
    ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(fig_dir / "18_final_test_pr_curves.png", dpi=200); plt.close(fig)

    print("=" * 76)
    print(table.drop(columns=["file", "rule"]).to_string(index=False))
    print("=" * 76)
    print("Saved results/experiments/final_test_results.csv, final_results.md, figures 17 and 18")


if __name__ == "__main__":
    main()
