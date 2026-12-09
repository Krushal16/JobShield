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

URLS = ["https://www.reddit.com/r/forhire/new.json?limit=100", "https://old.reddit.com/r/forhire/new.json?limit=100"]
RSS_URL = "https://www.reddit.com/r/forhire/new/.rss?limit=100"
SNAPSHOT = "results/experiments/live_feed_snapshot.csv"
HEADERS = {"User-Agent": "JobShield/1.0 (AML-3403 student capstone; contact via GitHub Krushal16/JobShield)"}
HIRING = re.compile(r"\[\s*hiring\s*\]", re.I)


def _post(title, text, url, created):
    title = re.sub(r"^\s*title\s+", "", HIRING.sub("", title), flags=re.I).strip(" -–:")
    return {"title": title, "text": text[:4000], "url": url, "created": created}


def _from_json(timeout):
    import requests
    last = None
    for url in URLS:
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            out = []
            for child in r.json().get("data", {}).get("children", []):
                d = child.get("data", {})
                if HIRING.search(d.get("title", "")):
                    out.append(_post(d.get("title", ""), d.get("selftext", ""), "https://www.reddit.com" + d.get("permalink", ""),
                                     datetime.fromtimestamp(d.get("created_utc", 0), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")))
            return out
        except Exception as e:          # try the next address
            last = e
    raise last


def _from_rss(timeout):
    """Reddit's Atom feed – often still answers when the JSON listing is refused."""
    import html
    import xml.etree.ElementTree as ET
    import requests
    r = requests.get(RSS_URL, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(r.content).findall("a:entry", ns):
        title = e.findtext("a:title", "", ns)
        if not HIRING.search(title):
            continue
        body = html.unescape(re.sub(r"<[^>]+>", " ", html.unescape(e.findtext("a:content", "", ns))))
        body = re.sub(r"submitted by .*$", "", re.sub(r"\s+", " ", body)).strip()
        link = e.find("a:link", ns)
        out.append(_post(title, body, link.get("href") if link is not None else "", e.findtext("a:updated", "", ns)[:16].replace("T", " ") + " UTC"))
    return out


def fetch_posts(limit=25, timeout=15):
    """Return a list of dicts (title, text, url, created) for [Hiring] posts, newest first (JSON, then RSS)."""
    try:
        posts = _from_json(timeout)
    except Exception:
        posts = _from_rss(timeout)
    return posts[:limit]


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


def load_posts_file(path):
    """Posts saved as JSON (title, text, url, created) – used when Reddit refuses direct requests."""
    import json
    with open(path, encoding="utf-8") as f:
        return [_post(p["title"], p.get("text", ""), p.get("url", ""), p.get("created", "")) for p in json.load(f)]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-file", help="score posts from a saved JSON file instead of fetching Reddit")
    args = ap.parse_args()
    if args.from_file:
        posts = load_posts_file(args.from_file)
        print(f"Loaded {len(posts)} [Hiring] posts from {args.from_file}")
    else:
        posts = fetch_posts()
        print(f"Fetched {len(posts)} [Hiring] posts from r/forhire")
    df = score_posts(posts)
    print(df[["created", "risk_level", "probability_fake", "title"]].to_string(index=False, max_colwidth=60))
    print("Saved", save_snapshot(df))


if __name__ == "__main__":
    main()
