"""Error analysis helpers: missed scams, false alarms, threshold trade-offs and top model words."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src.data.loader import TARGET
from src.utils.config import load_config, project_path


def error_table(df, y_prob, threshold=0.5, kind="fn", n=15, text_col="text_bert", snippet=250):
    """kind='fn': fake postings the model missed; kind='fp': real postings wrongly flagged."""
    d = df[["job_id", "title", TARGET]].copy()
    d["prob_fake"] = np.round(y_prob, 3)
    d["snippet"] = df[text_col].fillna("").astype(str).str[:snippet]
    for c in ("missing_company_profile", "has_company_logo", "telecommuting"):
        if c in df:
            d[c] = df[c]
    pred = (y_prob >= threshold).astype(int)
    if kind == "fn":
        d = d[(d[TARGET] == 1) & (pred == 0)].sort_values("prob_fake")
    else:
        d = d[(d[TARGET] == 0) & (pred == 1)].sort_values("prob_fake", ascending=False)
    return d.head(n).reset_index(drop=True)


def threshold_table(y_true, y_prob, thresholds=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)):
    """Precision / recall / F1 at several decision thresholds (the trade-off the app must choose)."""
    rows = []
    for t in thresholds:
        p = (y_prob >= t).astype(int)
        rows.append({"threshold": t, "precision": precision_score(y_true, p, zero_division=0),
                     "recall": recall_score(y_true, p, zero_division=0), "f1": f1_score(y_true, p, zero_division=0),
                     "flagged": int(p.sum())})
    return pd.DataFrame(rows).round(3)


def missed_scam_profile(df, y_prob, threshold=0.5):
    """Compare caught vs missed fake postings on simple signals."""
    fake = df[df[TARGET] == 1].copy()
    fake["caught"] = (np.asarray(y_prob)[df[TARGET].values == 1] >= threshold)
    cols = [c for c in ("missing_company_profile", "has_company_logo", "telecommuting", "missing_salary_range",
                        "n_words_clean") if c in fake]
    return fake.groupby("caught")[cols].mean().round(3).rename(index={True: "caught", False: "missed"})


def compare_misses(y_true, prob_a, thr_a, prob_b, thr_b):
    """How many scams model A misses that model B catches, and the reverse (Week 4 ablation)."""
    y = np.asarray(y_true) == 1
    miss_a, miss_b = y & (np.asarray(prob_a) < thr_a), y & (np.asarray(prob_b) < thr_b)
    return {"missed_by_A": int(miss_a.sum()), "missed_by_B": int(miss_b.sum()),
            "fixed_by_B": int((miss_a & ~miss_b).sum()), "new_misses_B": int((~miss_a & miss_b).sum())}


def plot_top_features(top_df, n=15, save_as=None, weight_col="weight", label_col="word",
                      titles=("Words pushing towards FAKE", "Words pushing towards REAL")):
    """Horizontal bar chart of the features pushing predictions towards fake (orange) and real (blue)."""
    fake = top_df[top_df.direction == "fake"].head(n)
    real = top_df[top_df.direction == "real"].head(n)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].barh(fake[label_col][::-1], fake[weight_col][::-1], color="#C55A11")
    axes[0].set_title(titles[0])
    axes[1].barh(real[label_col][::-1], real[weight_col][::-1].abs(), color="#2E74B5")
    axes[1].set_title(titles[1])
    for ax in axes:
        ax.set_xlabel("weight (absolute)")
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    if save_as:
        fig_dir = project_path(load_config()["paths"]["figures_dir"]); fig_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig_dir / save_as, dpi=200)
    return fig
