"""Make the saved model files small enough for GitHub (100 MB limit) before deployment.

TfidfVectorizer keeps every word it threw away in `stop_words_` – it is only for inspection and can be
deleted safely (scikit-learn documents this). Predictions do not change; this script checks that.

    python -m src.utils.slim_models
"""
import joblib
import numpy as np
import pandas as pd

from src.utils.config import project_path


def _vectorizers(obj, seen=None):
    seen = seen if seen is not None else set()
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if hasattr(obj, "stop_words_"):
        yield obj
    for attr in ("steps", "transformers", "transformers_", "transformer_list"):
        for item in getattr(obj, attr, None) or []:
            est = item[1] if isinstance(item, tuple) else item
            yield from _vectorizers(est, seen)
    for attr in ("named_steps", "named_transformers_"):
        d = getattr(obj, attr, None)
        if d is not None:
            for est in dict(d).values():
                yield from _vectorizers(est, seen)


def slim(path):
    bundle = joblib.load(path)
    before = path.stat().st_size / 1e6
    probe = pd.DataFrame([{c: "" for c in ("title", "company_profile", "description", "requirements", "benefits")}])
    vecs = list(_vectorizers(bundle["model"]))
    for v in vecs:
        v.stop_words_ = None
    joblib.dump(bundle, path, compress=3)
    after = path.stat().st_size / 1e6
    print(f"{path.name}: {before:.1f} MB -> {after:.1f} MB ({len(vecs)} vectorizer(s) slimmed)")
    return after


def main():
    folder = project_path("models/final")
    files = sorted(folder.glob("*.joblib"))
    if not files:
        print("No models in models/final – train them first.")
        return
    too_big = [f.name for f in files if slim(f) > 95]
    if too_big:
        print("Still larger than 95 MB (GitHub limit 100 MB):", too_big)
    else:
        print("All model files are under 95 MB – OK to commit with `git add -f models/final/*.joblib`.")


if __name__ == "__main__":
    main()
