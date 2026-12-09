"""Fine-tune DistilBERT on the case-preserving posting text and evaluate it like the classical models.

Protocol (same as src/evaluation/final_evaluation.py)
  * train on the training split; pick the best epoch by validation PR-AUC;
  * choose the threshold on validation (recall >= 0.80 with the fewest false alarms, else F1-best);
  * score the untouched test set ONCE, and the reviewed 2026 postings (data/external/2026_test_set.csv);
  * explain three test postings (caught scam, missed scam, false alarm) with LIME.

Run on a GPU (Google Colab: Runtime -> Change runtime type -> T4 GPU), from the project root:
    python -m src.training.train_distilbert                 # about 10-20 minutes on a T4
    python -m src.training.train_distilbert --dry-run       # quick pipeline check without torch (TF-IDF stand-in)

Outputs (results/experiments/ and results/figures/)
    distilbert_results.csv          validation / test / 2026 scores (same columns as final_test_results.csv)
    distilbert_2026_predictions.csv one row per 2026 posting
    lime_examples.csv               top LIME words for the three example postings
    19_distilbert_test_pr_curve.png PR curves on the test set: DistilBERT vs the two classical models (if saved)
    20_lime_examples.png            LIME word weights for the three examples
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.data.loader import TARGET
from src.data.split import load_splits
from src.evaluation.threshold_analysis import counts, operating_point
from src.utils.config import load_config, project_path, set_seed

MODEL_NAME = "distilbert-base-uncased"
TEXT_COL = "text_bert"
NAME = "DistilBERT (fine-tuned)"
DEFAULTS = dict(max_len=256, epochs=3, batch_size=16, lr=2e-5, weight_decay=0.01, warmup=0.1)


# ----------------------------------------------------------------------------------------------- helpers
def texts(df):
    return df[TEXT_COL].fillna("").astype(str).tolist()


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)]) if len(thr) else 0.5


def choose_threshold(y, p, min_recall=0.80):
    op = operating_point(y, p, min_recall)
    if op is not None:
        return op["threshold_exact"], f"recall >= {min_recall:.2f}, fewest false alarms"
    return best_f1_threshold(y, p), "F1-best (recall target not reachable)"


def row(split, y, p, thr, rule):
    r = counts(y, p, thr)
    both = len(np.unique(y)) == 2
    r.update(model=NAME, split=split, pr_auc=round(float(average_precision_score(y, p)), 3) if both else None,
             rule=rule, n=int(len(y)), n_fake=int(np.sum(y)))
    return r


# ----------------------------------------------------------------------------------------------- model
class BertScorer:
    """Wraps tokenizer + model; fit() fine-tunes, predict_proba(list_of_texts) returns P(fake)."""

    def __init__(self, cfg, params):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.p = torch, params
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(self.device)
        torch.manual_seed(cfg["seed"])

    def _batches(self, items, labels=None, shuffle=False, seed=0):
        idx = np.arange(len(items))
        if shuffle:
            np.random.default_rng(seed).shuffle(idx)
        bs = self.p["batch_size"]
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            enc = self.tok([items[i] for i in b], truncation=True, max_length=self.p["max_len"],
                           padding=True, return_tensors="pt").to(self.device)
            yield enc, (self.torch.tensor(labels[b], dtype=self.torch.long, device=self.device) if labels is not None else None)

    def predict_proba(self, items):
        torch = self.torch
        self.model.eval()
        out = []
        with torch.no_grad():
            for enc, _ in self._batches(list(items)):
                with torch.autocast(device_type="cuda", enabled=self.device == "cuda"):
                    logits = self.model(**enc).logits
                out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    def fit(self, tr_texts, y_tr, va_texts, y_va, seed=42):
        """Weighted cross-entropy for the 4.5% fake class; keep the epoch with the best validation PR-AUC."""
        torch = self.torch
        from transformers import get_linear_schedule_with_warmup
        pos = max(int(y_tr.sum()), 1)
        w = torch.tensor([1.0, min((len(y_tr) - pos) / pos, 20.0) ** 0.5], device=self.device)   # sqrt-balanced
        loss_fn = torch.nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.p["lr"], weight_decay=self.p["weight_decay"])
        steps = self.p["epochs"] * int(np.ceil(len(tr_texts) / self.p["batch_size"]))
        sched = get_linear_schedule_with_warmup(opt, int(self.p["warmup"] * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=self.device == "cuda")
        best, best_state, history = -1.0, None, []
        for ep in range(1, self.p["epochs"] + 1):
            self.model.train(); t0, tot, nb = time.time(), 0.0, 0
            for enc, yb in self._batches(tr_texts, y_tr, shuffle=True, seed=seed + ep):
                opt.zero_grad()
                with torch.autocast(device_type="cuda", enabled=self.device == "cuda"):
                    loss = loss_fn(self.model(**enc).logits.float(), yb)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                tot += float(loss); nb += 1
                if nb % 100 == 0:
                    print(f"   epoch {ep} step {nb}: loss {tot / nb:.4f}", flush=True)
            p_tr_sample = self.predict_proba(tr_texts[:2000]); p_va = self.predict_proba(va_texts)
            ap_tr, ap_va = average_precision_score(y_tr[:2000], p_tr_sample), average_precision_score(y_va, p_va)
            history.append({"epoch": ep, "train_loss": round(tot / nb, 4), "train_pr_auc_2000": round(ap_tr, 3),
                            "val_pr_auc": round(ap_va, 3), "minutes": round((time.time() - t0) / 60, 1)})
            print(f"epoch {ep}: loss {tot / nb:.4f} | train PR-AUC (2,000 sample) {ap_tr:.3f} | val PR-AUC {ap_va:.3f}", flush=True)
            if ap_va > best:
                best = ap_va
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(best_state)
        return history


class DryRunScorer:
    """Stand-in with the same interface (TF-IDF + Logistic Regression) to test the pipeline without torch."""

    def __init__(self, cfg, params):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        self.m = make_pipeline(TfidfVectorizer(max_features=5000), LogisticRegression(class_weight="balanced", max_iter=500))

    def fit(self, tr_texts, y_tr, va_texts, y_va, seed=42):
        self.m.fit(tr_texts, y_tr)
        return [{"epoch": 1, "train_loss": None, "train_pr_auc_2000": round(average_precision_score(y_tr, self.predict_proba(tr_texts)), 3),
                 "val_pr_auc": round(average_precision_score(y_va, self.predict_proba(va_texts)), 3), "minutes": 0}]

    def predict_proba(self, items):
        return self.m.predict_proba(list(items))[:, 1]


# ----------------------------------------------------------------------------------------------- 2026 + LIME
def texts_2026(path):
    """Build text_bert for the reviewed 2026 postings exactly like the app does (posting_frame + preprocess)."""
    from src.evaluation.evaluate_2026 import _flag, load_2026
    from src.inference.predict import posting_frame
    df = load_2026(path)
    rows = []
    for _, r in df.iterrows():
        f = posting_frame(r["title"], r.get("company_profile", ""), r.get("description", ""), r.get("requirements", ""),
                          r.get("benefits", ""), _flag(r.get("has_company_logo"), 1), _flag(r.get("telecommuting")), 0,
                          r.get("salary_range", ""))
        rows.append(f[TEXT_COL].iloc[0])
    return df, rows


def lime_explain(scorer, test_df, p_test, thr, out_dir, fig_dir, num_samples=400):
    from lime.lime_text import LimeTextExplainer
    y = test_df[TARGET].values
    pick = {}
    caught, missed, fa = np.where((y == 1) & (p_test >= thr))[0], np.where((y == 1) & (p_test < thr))[0], np.where((y == 0) & (p_test >= thr))[0]
    if len(caught): pick["caught scam"] = int(caught[np.argmax(p_test[caught])])
    if len(missed): pick["missed scam"] = int(missed[np.argmin(p_test[missed])])
    if len(fa): pick["false alarm"] = int(fa[np.argmax(p_test[fa])])
    explainer = LimeTextExplainer(class_names=["real", "fake"], random_state=42)
    fn = lambda xs: np.column_stack([1 - scorer.predict_proba(xs), scorer.predict_proba(xs)])
    rows, figs = [], []
    for label, i in pick.items():
        text = texts(test_df.iloc[[i]])[0][:3000]
        exp = explainer.explain_instance(text, fn, num_features=8, num_samples=num_samples)
        for word, w in exp.as_list():
            rows.append({"example": label, "job_id": test_df.iloc[i].get("job_id"), "title": str(test_df.iloc[i].get("title", ""))[:60],
                         "prob_fake": round(float(p_test[i]), 3), "word": word, "weight": round(float(w), 4)})
        figs.append((label, str(test_df.iloc[i].get("title", ""))[:40], exp.as_list()))
    pd.DataFrame(rows).to_csv(out_dir / "lime_examples.csv", index=False)
    if figs:
        fig, axes = plt.subplots(1, len(figs), figsize=(5 * len(figs), 4))
        axes = np.atleast_1d(axes)
        for ax, (label, title, items) in zip(axes, figs):
            items = items[::-1]
            ax.barh([w for w, _ in items], [v for _, v in items], color=["#C55A11" if v > 0 else "#2E74B5" for _, v in items])
            ax.set_title(f"{label}\n{title}", fontsize=9); ax.axvline(0, color="#595959", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("LIME: words pushing DistilBERT towards fake (orange) or real (blue)", fontsize=10)
        plt.tight_layout(); plt.savefig(fig_dir / "20_lime_examples.png", dpi=200); plt.close(fig)
    return rows


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="TF-IDF stand-in instead of DistilBERT (no torch needed)")
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--max-len", type=int, default=DEFAULTS["max_len"])
    args = ap.parse_args()
    cfg = load_config(); set_seed(cfg["seed"])
    params = {**DEFAULTS, "epochs": args.epochs, "max_len": args.max_len}
    train_df, val_df, test_df = load_splits()
    y_tr, y_va, y_te = (d[TARGET].values for d in (train_df, val_df, test_df))
    print(f"train {len(train_df):,} ({y_tr.sum()} fake) | val {len(val_df):,} ({y_va.sum()} fake) | test {len(test_df):,} ({y_te.sum()} fake)")

    scorer = (DryRunScorer if args.dry_run else BertScorer)(cfg, params)
    print(f"Model: {'TF-IDF stand-in (dry run)' if args.dry_run else MODEL_NAME} | params {params}", flush=True)
    history = scorer.fit(texts(train_df), y_tr, texts(val_df), y_va, seed=cfg["seed"])

    p_va = scorer.predict_proba(texts(val_df))
    thr, rule = choose_threshold(y_va, p_va)
    p_te = scorer.predict_proba(texts(test_df))             # test set scored once
    rows = [row("validation", y_va, p_va, thr, rule), row("test", y_te, p_te, thr, rule)]

    exp = project_path("results/experiments"); exp.mkdir(parents=True, exist_ok=True)
    fig_dir = project_path(cfg["paths"]["figures_dir"]); fig_dir.mkdir(parents=True, exist_ok=True)
    p2026 = project_path("data/external/2026_test_set.csv")
    if p2026.exists():
        df26, t26 = texts_2026("data/external/2026_test_set.csv")
        if len(df26):
            pr26 = scorer.predict_proba(t26)
            rows.append(row("2026", df26["label"].values, pr26, thr, rule))
            pd.DataFrame({"id": df26["id"], "title": df26["title"], "label": df26["label"], "prob_distilbert": np.round(pr26, 4),
                          "pred_distilbert": (pr26 >= thr).astype(int)}).to_csv(exp / "distilbert_2026_predictions.csv", index=False)
    else:
        print("data/external/2026_test_set.csv not found – 2026 scoring skipped (upload the reviewed sheet to include it).")

    table = pd.DataFrame(rows)[["model", "split", "threshold", "precision", "recall", "f1", "pr_auc", "caught", "missed",
                                "false_alarms", "n", "n_fake", "rule"]]
    table.to_csv(exp / "distilbert_results.csv", index=False)
    if not args.dry_run:                                  # leaderboard rows, like the classical models
        from src.evaluation.metrics import evaluate, log_result
        for split, y, p in (("val", y_va, p_va), ("test", y_te, p_te)):
            log_result(evaluate(y, (p >= thr).astype(int), p, NAME, split,
                                f"threshold={thr:.3f} chosen on validation ({rule}); max_len={params['max_len']}, epochs={params['epochs']}"))
    pd.DataFrame(history).to_csv(exp / "distilbert_training_history.csv", index=False)

    # PR curves on the test set, with the saved classical models when they are available
    fig, ax = plt.subplots(figsize=(6, 4.5))
    prec, rec, _ = precision_recall_curve(y_te, p_te)
    ax.plot(rec, prec, label=f"{NAME} (PR-AUC {average_precision_score(y_te, p_te):.3f})", color="#7030A0")
    try:
        import joblib
        for key, path, color in (("TF-IDF + Logistic Regression", cfg["model_files"]["baseline"], "#A5A5A5"),
                                 ("TF-IDF + red flags + XGBoost", cfg["model_files"]["xgb"], "#2E74B5")):
            if project_path(path).exists():
                b = joblib.load(project_path(path)); kind = b.get("kind") or b.get("metadata", {}).get("kind", "baseline")
                pc = b["model"].predict_proba(test_df if kind == "xgb" else test_df[cfg["text_column"]].fillna(""))[:, 1]
                pr, rc, _ = precision_recall_curve(y_te, pc)
                ax.plot(rc, pr, label=f"{key} (PR-AUC {average_precision_score(y_te, pc):.3f})", color=color)
    except Exception as e:                               # classical models are optional in Colab
        print("classical models not plotted:", e)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Test set – precision-recall curves", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(fig_dir / "19_distilbert_test_pr_curve.png", dpi=200); plt.close(fig)

    if not args.dry_run:
        lime_explain(scorer, test_df, p_te, thr, exp, fig_dir)
    else:
        print("dry run: LIME skipped")

    print("=" * 76)
    print(pd.DataFrame(history).to_string(index=False))
    print("=" * 76)
    print(table.drop(columns=["rule"]).to_string(index=False))
    print("=" * 76)
    print("Saved results/experiments/distilbert_results.csv, distilbert_training_history.csv, distilbert_2026_predictions.csv,")
    print("      lime_examples.csv, results/figures/19_distilbert_test_pr_curve.png and 20_lime_examples.png")
    print(json.dumps({"threshold": round(thr, 4), "rule": rule}))


if __name__ == "__main__":
    main()
