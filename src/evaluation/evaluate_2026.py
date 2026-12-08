"""Score the team's 2026 test set with the saved models (research question 3 – dataset drift).

Input:  data/external/2026_test_set.csv  – same columns as docs/2026_test_set_template.csv
        (rows with label 'exclude', empty label, or agreed != 'yes' are left out; the example row is skipped)
Models: Week 3 baseline and red flags + XGBoost (tuned model if it exists), with their saved thresholds.

Run from the project root:
    python -m src.evaluation.evaluate_2026

Outputs
    results/experiments/2026_predictions.csv     one row per posting with both scores and red flags
    results/metrics/results.csv                  one row per model (split = "2026") when both classes exist
"""
import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate, log_result, print_report
from src.inference.predict import load_model, predict_posting
from src.utils.config import project_path

INPUT = "data/external/2026_test_set.csv"
MODELS = {"baseline": "models/final/baseline_tfidf_logreg.joblib",
          "xgb": "models/final/xgb_tuned.joblib", "xgb_week4": "models/final/xgb_tfidf_redflags.joblib"}


def load_2026(path=INPUT):
    df = pd.read_csv(project_path(path), dtype=str, keep_default_na=False)
    df = df[~df["collector"].str.contains("Example", case=False, na=False)]
    df = df[df["label"].isin(["0", "1"])]
    if "agreed" in df:
        df = df[df["agreed"].str.strip().str.lower().isin(["yes", "y", "true", "1"])]
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def _flag(v, default=0):
    v = str(v).strip().lower()
    return 1 if v in ("1", "yes", "y", "true") else (0 if v in ("0", "no", "n", "false") else default)


def available_models():
    out = {}
    if project_path(MODELS["baseline"]).exists():
        out["baseline"] = MODELS["baseline"]
    for k in ("xgb", "xgb_week4"):
        if project_path(MODELS[k]).exists():
            out["xgb"] = MODELS[k]
            break
    return out


def score(df, models):
    rows = []
    bundles = {k: load_model(path=p) for k, p in models.items()}
    for _, r in df.iterrows():
        out = {"id": r["id"], "title": r["title"], "source": r.get("source", ""), "label": r["label"]}
        for k, b in bundles.items():
            p = predict_posting(title=r["title"], company_profile=r.get("company_profile", ""),
                                description=r.get("description", ""), requirements=r.get("requirements", ""),
                                benefits=r.get("benefits", ""), salary_range=r.get("salary_range", ""),
                                has_company_logo=_flag(r.get("has_company_logo"), 1), telecommuting=_flag(r.get("telecommuting")),
                                has_questions=0, model_bundle=b)
            out[f"prob_{k}"], out[f"pred_{k}"] = p["probability_fake"], int(p["label"] == "fraudulent")
            if k == "xgb":
                out["red_flags_found"] = "; ".join(p["red_flags"])
        rows.append(out)
    return pd.DataFrame(rows)


def main():
    path = project_path(INPUT)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found – save the team's 2026 sheet there (same columns as docs/2026_test_set_template.csv).")
    df = load_2026()
    print(f"2026 test set: {len(df)} reviewed postings ({int(df['label'].sum())} fake, {int((df['label'] == 0).sum())} real)")
    if df.empty:
        return
    models = available_models()
    pred = score(df, models)
    exp = project_path("results/experiments"); exp.mkdir(parents=True, exist_ok=True)
    pred.to_csv(exp / "2026_predictions.csv", index=False)
    y = pred["label"].values
    names = {"baseline": "TF-IDF + Logistic Regression (Week 3 baseline)", "xgb": "TF-IDF + red flags + XGBoost"}
    for k in models:
        both = len(np.unique(y)) == 2
        res = evaluate(y, pred[f"pred_{k}"].values, y_score=pred[f"prob_{k}"].values if both else None,
                       model_name=names[k], split="2026", notes=f"{len(df)} reviewed 2026 postings")
        print_report(res)
        if both:
            log_result(res)
    print("Saved results/experiments/2026_predictions.csv")


if __name__ == "__main__":
    main()
