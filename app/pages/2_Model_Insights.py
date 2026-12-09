"""JobShield – Model Insights: how the models compare, what drives them, and how they hold up on 2026 postings."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

EXP, FIG = ROOT / "results" / "experiments", ROOT / "results" / "figures"
st.set_page_config(page_title="JobShield – Model Insights", page_icon="🛡️", layout="wide")
st.title("📊 Model Insights")
st.caption("All numbers come from the files in results/ – trained on EMSCAD (2012–2014 postings), "
           "thresholds chosen on validation, test set scored once.")


def table(name):
    p = EXP / name
    return pd.read_csv(p) if p.exists() else None


def figure(name, caption):
    p = FIG / name
    if p.exists():
        st.image(str(p), caption=caption)


st.header("1. Final comparison on the test set")
final = table("final_test_results.csv")
bert = table("distilbert_results.csv")
if final is not None:
    rows = final[final["split"] == "test"].drop(columns=[c for c in ("file", "rule") if c in final], errors="ignore")
    if bert is not None:
        rows = pd.concat([rows, bert[bert["split"] == "test"][rows.columns.intersection(bert.columns)]], ignore_index=True)
    st.dataframe(rows, hide_index=True)
c1, c2 = st.columns(2)
with c1: figure("18_final_test_pr_curves.png", "Precision-recall curves on the test set")
with c2: figure("17_final_test_confusion.png", "Confusion matrix of the final model (test set)")
figure("19_distilbert_test_pr_curve.png", "DistilBERT vs the classical models (test set)")

st.header("2. Dataset drift – 2026 postings")
st.write("The team checked 28 recent postings (10 reported 2025–2026 scams, 18 open December 2026 Job Bank postings).")
p26 = table("2026_predictions.csv")
if p26 is not None:
    y = p26["label"]
    summary = []
    for col, name in (("pred_baseline", "TF-IDF + Logistic Regression"), ("pred_xgb", "TF-IDF + red flags + XGBoost")):
        if col in p26:
            tp, fp = int(((p26[col] == 1) & (y == 1)).sum()), int(((p26[col] == 1) & (y == 0)).sum())
            summary.append({"model": name, "scams caught (of 10)": tp, "false alarms (of 18)": fp})
    if bert is not None and (bert["split"] == "2026").any():
        b = bert[bert["split"] == "2026"].iloc[0]
        summary.append({"model": "DistilBERT (fine-tuned)", "scams caught (of 10)": int(b["caught"]), "false alarms (of 18)": int(b["false_alarms"])})
    st.dataframe(pd.DataFrame(summary), hide_index=True)
    st.dataframe(p26, hide_index=True)

st.header("3. What drives the decisions")
c1, c2 = st.columns(2)
with c1: figure("16_shap_top_features.png", "SHAP – top features of red flags + XGBoost")
with c2: figure("03_flags_fraud_rate.png", "Fraud rate with vs without each warning sign")
figure("20_lime_examples.png", "LIME – words behind three DistilBERT decisions")
rf = table("red_flag_fraud_rates.csv")
if rf is not None:
    st.dataframe(rf, hide_index=True)

st.header("4. Tuning and imbalance handling (validation)")
c1, c2 = st.columns(2)
tun, imb = table("xgb_tuning.csv"), table("imbalance_comparison.csv")
with c1:
    st.subheader("XGBoost tuning (cross-validation)")
    if tun is not None: st.dataframe(tun, hide_index=True)
with c2:
    st.subheader("Class weights vs SMOTE")
    if imb is not None: st.dataframe(imb, hide_index=True)
