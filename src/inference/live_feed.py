"""Live Feed: fetch the newest [Hiring] posts from Reddit r/forhire and score them with JobShield.

Uses Reddit's public JSON listing (no API key). Reddit may refuse requests from some servers; the app then
shows the last saved snapshot (results/experiments/live_feed_snapshot.csv).

    python -m src.inference.live_feed            # fetch, score, print and save a new snapshot
"""
import re
from datetime import datetime, timezone

import pandas as pd

from src.inference.predict import load_model, predict_posting
from src.utils.config import project_path

URL = "https://www.reddit.com/r/forhire/new.json?limit=100"
SNAPSHOT = "results/experiments/live_feed_snapshot.csv"
HEADERS = {"User-Agent": "JobShield/1.0 (AML-3403 student capstone; contact via GitHub Krushal16/JobShield)"}


def fetch_posts(limit=25, timeout=15):
    """Return a list of dicts (title, text, url, created) for [Hiring] posts, newest first."""
    import requests
    r = requests.get(URL, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    posts = []
    for child in r.json().get("data", {}).get("children", []):
        d = child.get("data", {})
        title = d.get("title", "")
        if not re.search(r"\[\s*hiring\s*\]", title, re.I):
            continue
        posts.append({"title": re.sub(r"\[\s*hiring\s*\]\s*", "", title, flags=re.I).strip(),
                      "text": d.get("selftext", "")[:4000], "url": "https://www.reddit.com" + d.get("permalink", ""),
                      "created": datetime.fromtimestamp(d.get("created_utc", 0), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")})
        if len(posts) >= limit:
            break
    return posts


def score_posts(posts, model="xgb"):
    bundle = load_model(model=model)
    rows = []
    for p in posts:
        res = predict_posting(title=p["title"], description=p["text"], company_profile="", has_company_logo=0,
                              telecommuting=int(bool(re.search(r"remote|work from home|anywhere", p["title"] + " " + p["text"], re.I))),
                              model_bundle=bundle)
        rows.append({"created": p["created"], "title": p["title"], "risk_level": res["risk_level"],
                     "probability_fake": res["probability_fake"], "red_flags": "; ".join(res["red_flags"]), "url": p["url"]})
    return pd.DataFrame(rows).sort_values("probability_fake", ascending=False).reset_index(drop=True)


def save_snapshot(df):
    path = project_path(SNAPSHOT); path.parent.mkdir(parents=True, exist_ok=True)
    df.assign(fetched=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")).to_csv(path, index=False)
    return path


def load_snapshot():
    path = project_path(SNAPSHOT)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def main():
    posts = fetch_posts()
    print(f"Fetched {len(posts)} [Hiring] posts from r/forhire")
    df = score_posts(posts)
    print(df[["created", "risk_level", "probability_fake", "title"]].to_string(index=False, max_colwidth=60))
    print("Saved", save_snapshot(df))


if __name__ == "__main__":
    main()
