"""JobShield – "Check a Posting" page (Week 9, first version).

Paste a job posting, get a fake-risk score, the warning signs found, and the words behind the decision.

Run from the project root (needs a saved model – `python -m src.training.train_xgb` or train_baseline):
    pip install streamlit
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.inference.predict import predict_posting

RISK_COLOR = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}
MODELS = {"Red flags + XGBoost (best recall)": "xgb", "Logistic Regression (fewest false alarms)": "baseline"}

st.set_page_config(page_title="JobShield – Check a Posting", page_icon="🛡️", layout="centered")
st.title("🛡️ JobShield – Check a Posting")
st.caption("AML-3403 Capstone · Group 5. A research prototype – always verify an employer yourself.")

with st.form("posting"):
    title = st.text_input("Job title *", placeholder="e.g. Remote Data Entry Assistant")
    description = st.text_area("Job description *", height=180, placeholder="Paste the full description here")
    company_profile = st.text_area("Company profile (leave empty if the posting has none)", height=80)
    c1, c2 = st.columns(2)
    requirements = c1.text_area("Requirements", height=80)
    benefits = c2.text_area("Benefits", height=80)
    salary_range = c1.text_input("Salary range", placeholder="e.g. 40000-50000")
    model_label = c2.selectbox("Model", list(MODELS))
    c3, c4, c5 = st.columns(3)
    has_logo = c3.checkbox("Company logo shown", value=True)
    remote = c4.checkbox("Remote / telecommuting")
    questions = c5.checkbox("Screening questions")
    submitted = st.form_submit_button("Check posting", type="primary")

if submitted:
    if not title.strip() or not description.strip():
        st.warning("Please enter at least the job title and the description.")
        st.stop()
    try:
        res = predict_posting(title=title, company_profile=company_profile, description=description,
                              requirements=requirements, benefits=benefits, salary_range=salary_range,
                              has_company_logo=int(has_logo), telecommuting=int(remote),
                              has_questions=int(questions), model=MODELS[model_label])
    except FileNotFoundError as e:
        st.error(f"No trained model found. {e}")
        st.stop()

    st.subheader(f"{RISK_COLOR[res['risk_level']]} {res['risk_level']} risk – {res['label'].upper()}")
    st.progress(min(max(res["probability_fake"], 0.0), 1.0),
                text=f"Fake probability {res['probability_fake']:.1%} (flagged at {res['threshold']:.1%} or above)")

    st.markdown("**Warning signs found**")
    if res["red_flags"]:
        for flag in res["red_flags"]:
            st.markdown(f"- ⚠️ {flag}")
    else:
        st.markdown("- No rule-based warning signs found.")

    if res["words_towards_fake"] or res["words_towards_real"]:
        c1, c2 = st.columns(2)
        c1.markdown("**Pushing towards FAKE**")
        c1.write(", ".join(w for w, _ in res["words_towards_fake"]) or "–")
        c2.markdown("**Pushing towards REAL**")
        c2.write(", ".join(w for w, _ in res["words_towards_real"]) or "–")
    st.caption("Reasons: word weights (Logistic Regression) or SHAP values (XGBoost). "
               "Scores come from models trained on 2012–2014 postings; new scam styles such as WhatsApp or crypto offers may be missed.")
