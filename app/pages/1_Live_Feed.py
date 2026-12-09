"""JobShield – Live Feed: newest [Hiring] posts on Reddit r/forhire, scored automatically."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.inference.live_feed import fetch_posts, load_snapshot, save_snapshot, score_posts

st.set_page_config(page_title="JobShield – Live Feed", page_icon="🛡️", layout="wide")
st.title("📡 Live Feed – recent job posts, scored")
st.caption("Newest [Hiring] posts from Reddit r/forhire (public listing), scored by the red flags + XGBoost model. "
           "Scores are a research prototype – always verify an employer yourself.")

RISK = {"High": "🔴 High", "Medium": "🟠 Medium", "Low": "🟢 Low"}


@st.cache_data(ttl=900, show_spinner=False)
def live(limit):
    return score_posts(fetch_posts(limit=limit))


limit = st.slider("Number of posts", 5, 40, 20, step=5)
source = "live"
try:
    with st.spinner("Fetching the newest posts…"):
        df = live(limit)
    if df.empty:
        raise RuntimeError("no [Hiring] posts returned")
except Exception as e:
    df, source = load_snapshot(), "snapshot"
    st.info(f"Live fetch is not available right now ({type(e).__name__}); showing the last saved snapshot.")

if df.empty:
    st.warning("No posts to show yet. Run `python -m src.inference.live_feed` locally to create a snapshot.")
    st.stop()

if source == "snapshot" and "fetched" in df:
    st.caption(f"Snapshot fetched {df['fetched'].iloc[0]}")
c1, c2, c3 = st.columns(3)
c1.metric("Posts scored", len(df))
c2.metric("High risk", int((df["risk_level"] == "High").sum()))
c3.metric("Median fake probability", f"{df['probability_fake'].median():.0%}")

show = df.assign(risk=df["risk_level"].map(RISK).fillna(df["risk_level"]),
                 fake_probability=(df["probability_fake"] * 100).round(1))
st.dataframe(show[["risk", "fake_probability", "title", "red_flags", "created", "url"]], hide_index=True,
             column_config={"url": st.column_config.LinkColumn("post"), "fake_probability": st.column_config.NumberColumn("fake %")})
if source == "live" and st.button("Save this as the snapshot"):
    st.success(f"Saved {save_snapshot(df)}")
