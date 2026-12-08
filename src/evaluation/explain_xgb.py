"""Explain the red flags + XGBoost model with SHAP values (research question 4).

SHAP values are computed by XGBoost itself (TreeSHAP, `pred_contribs=True`), so no extra package is needed.
For each posting, a feature's SHAP value says how much it pushed the score towards "fake" (positive) or
"real" (negative). We explain:
  * globally – which words and red flags matter most on validation postings;
  * locally  – a caught scam, a missed scam and a false alarm, the cases the app must explain to users.

Run from the project root (uses models/final/xgb_tuned.joblib if it exists, else the Week 4 model):
    python -m src.evaluation.explain_xgb

Outputs
    results/experiments/shap_top_features.csv    top 25 features by mean |SHAP|
    results/experiments/shap_examples.csv        top reasons for the three example postings
    results/figures/16_shap_top_features.png     bar chart of the top 20 features
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loader import TARGET
from src.data.split import load_splits
from src.utils.config import load_config, project_path, set_seed

MAX_REAL_SAMPLE = 300          # real postings sampled for the global view (keeps memory small)


def shap_values(pipe, df):
    """Return (SHAP matrix n x F, base value per row, feature names, sources) for the rows of df."""
    import xgboost as xgb
    feats = pipe.named_steps["features"]
    X = feats.transform(df)
    raw = feats.get_feature_names_out()
    names = np.array([n.split("__", 1)[-1] for n in raw])
    sources = np.array(["red flag" if n.startswith("flags__") else "word" for n in raw])
    contrib = pipe.named_steps["clf"].get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return contrib[:, :-1], contrib[:, -1], names, sources


def global_importance(sv, names, sources, n=25):
    mean_abs = np.abs(sv).mean(axis=0)
    mean_signed = sv.mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:n]
    return pd.DataFrame({"feature": names[order], "source": sources[order],
                         "mean_abs_shap": np.round(mean_abs[order], 4),
                         "direction": np.where(mean_signed[order] >= 0, "towards fake", "towards real")})


def red_flag_share(sv, sources):
    """Share of the total |SHAP| that comes from the red-flag features."""
    tot = np.abs(sv).sum()
    return float(np.abs(sv[:, sources == "red flag"]).sum() / tot) if tot else 0.0


def top_reasons(sv_row, names, sources, k=5):
    order = np.argsort(np.abs(sv_row))[::-1][:k]
    return [(names[i], sources[i], round(float(sv_row[i]), 3)) for i in order if sv_row[i] != 0]


def pick_examples(y, prob, thr):
    """Index of the most confident caught scam, the hardest missed scam and the strongest false alarm."""
    y, prob = np.asarray(y), np.asarray(prob)
    out = {}
    caught, missed = np.where((y == 1) & (prob >= thr))[0], np.where((y == 1) & (prob < thr))[0]
    fa = np.where((y == 0) & (prob >= thr))[0]
    if len(caught): out["caught scam"] = int(caught[np.argmax(prob[caught])])
    if len(missed): out["missed scam"] = int(missed[np.argmin(prob[missed])])
    if len(fa): out["false alarm"] = int(fa[np.argmax(prob[fa])])
    return out


def plot_top(table, path, n=20):
    t = table.head(n)[::-1]
    colors = ["#C55A11" if s == "red flag" else "#2E74B5" for s in t["source"]]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(t["feature"], t["mean_abs_shap"], color=colors)
    ax.set_xlabel("mean |SHAP value| (impact on the fake score)")
    ax.set_title("Top features – red flags + XGBoost (orange = red flag, blue = word)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close(fig)


def model_path(cfg):
    tuned = project_path("models/final/xgb_tuned.joblib")
    return tuned if tuned.exists() else project_path(cfg["model_files"]["xgb"])


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    path = model_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found – run `python -m src.training.train_xgb` first.")
    bundle = joblib.load(path)
    pipe, thr = bundle["model"], bundle["threshold"]
    _, val_df, _ = load_splits()                       # the test set is not used
    y = val_df[TARGET].values
    prob = pipe.predict_proba(val_df)[:, 1]

    rng = np.random.default_rng(cfg["seed"])
    fake = np.where(y == 1)[0]
    fa = np.where((y == 0) & (prob >= thr))[0]
    other = np.setdiff1d(np.where(y == 0)[0], fa)
    rows = np.sort(np.concatenate([fake, fa, rng.choice(other, min(MAX_REAL_SAMPLE, len(other)), replace=False)]))
    sub = val_df.iloc[rows].reset_index(drop=True)
    sv, _, names, sources = shap_values(pipe, sub)

    exp = project_path("results/experiments"); exp.mkdir(parents=True, exist_ok=True)
    fig_dir = project_path(cfg["paths"]["figures_dir"]); fig_dir.mkdir(parents=True, exist_ok=True)
    table = global_importance(sv, names, sources)
    table.to_csv(exp / "shap_top_features.csv", index=False)
    plot_top(table, fig_dir / "16_shap_top_features.png")

    print("=" * 72)
    print(f"Model: {path.name} | SHAP on {len(rows)} validation postings ({len(fake)} fake, {len(fa)} false alarms, rest random real); threshold {thr:.3f}")
    print(f"Red flags give {red_flag_share(sv, sources):.1%} of the total |SHAP| ({int((sources == 'red flag').sum())} of {len(names):,} features)")
    print(f"Red flags in the top 20 features: {int((table.head(20)['source'] == 'red flag').sum())}")
    print("\nTop 15 features:\n" + table.head(15).to_string(index=False))

    print("\n" + "=" * 72)
    ex_rows = []
    for label, i in pick_examples(sub[TARGET].values, prob[rows], thr).items():
        title = str(sub.iloc[i].get("title", ""))[:60]
        print(f"{label.upper()}: '{title}'  (fake probability {prob[rows][i]:.3f})")
        for feat, src, val in top_reasons(sv[i], names, sources):
            print(f"     {feat:<35} {src:<9} {val:+.3f} {'-> fake' if val > 0 else '-> real'}")
            ex_rows.append({"example": label, "job_id": sub.iloc[i].get("job_id"), "title": title,
                            "prob_fake": round(float(prob[rows][i]), 3), "feature": feat, "source": src, "shap": val})
    pd.DataFrame(ex_rows).to_csv(exp / "shap_examples.csv", index=False)
    print("=" * 72)
    print("Saved results/experiments/shap_top_features.csv, shap_examples.csv and results/figures/16_shap_top_features.png")


if __name__ == "__main__":
    main()
