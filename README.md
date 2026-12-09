# JobShield – Explainable Detection of Fraudulent Job Postings

**AML-3403 AI and ML Capstone · Group 5 · Fall 2026 · Lambton College**
Faculty Supervisor: William Pourmajidi
Repository: https://github.com/Krushal16/JobShield

| Member | Student ID | Core responsibility |
|---|---|---|
| Krushal Sardhara | c0966419 | Coordination, repository, live-data pipeline, Streamlit app and deployment |
| Arti Makwana | c0959575 | Data acquisition, EDA, preprocessing, red-flag features, 2026 test set quality control |
| Diksha Sharma | c0965344 | Baseline and XGBoost models, imbalance handling, evaluation, SHAP |
| Narinder Kaur | c0965335 | DistilBERT fine-tuning, LIME, drift analysis, final report integration |

Team lead rotates weekly (Week 1 Krushal → Arti → Diksha → Narinder → …).

---

## 1. Problem and objective

Fake job postings steal personal information and money from job seekers – students, newcomers and remote-work
seekers are frequent targets. **JobShield** reads a job posting and predicts whether it is **real or fraudulent**,
gives a risk score, and highlights the words and warning signs behind the decision.

## 2. Research questions

1. How well do classical models (TF-IDF + Logistic Regression, XGBoost) and a transformer (DistilBERT) detect fraudulent postings in the EMSCAD dataset?
2. Do engineered red-flag features (missing company profile or logo, contact tokens, scam phrases) improve detection over text alone?
3. How much does performance drop on recent (2025–2026) postings, and which new scam patterns are missed? (*dataset drift*)
4. Can SHAP and LIME explanations make predictions understandable to non-technical users?

## 3. Dataset

| Item | Details |
|---|---|
| Name | Employment Scam Aegean Dataset (EMSCAD), Kaggle version "Real / Fake Job Posting Prediction" |
| Source | https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction · original paper: Vidros et al. (2017), *Future Internet*, 9(1), 6 |
| Licence / usage | CC0: Public Domain (as listed for the Kaggle dataset). Used for academic research only. |
| Date retrieved | 2026-10-15 |
| Size | 17,880 postings, 18 columns, 866 fraudulent (4.8%); single CSV, about 50 MB |
| Collected | 2012–2014 job ads; real e-mails, phone numbers and links already replaced by codes (e.g. `#URL_…#`) |
| Storage | **Not committed to GitHub.** Download it and save as `data/raw/fake_job_postings.csv` (never edit this file) |

**2026 test set:** 28 recent postings (10 reported 2025–2026 scams, 18 open December 2026 Canadian postings) collected and
labelled by the team using [`docs/labelling_guideline.md`](docs/labelling_guideline.md), each checked by a second reviewer.
Used **only for testing** dataset drift, never for training.

### Preprocessing (`src/features/text_cleaning.py`)
- Missing text → empty string **plus** a `missing_*` flag; missing categories → `"Missing"` (missing information is a warning sign, so it is kept)
- HTML tags and entities removed; EMSCAD link / e-mail / phone codes → `urltoken`, `emailtoken`, `phonetoken`
- Joined words split (`skillsExperience` → `skills Experience`) while brand names such as WhatsApp are protected
- Two text versions: `text_clean` (lower-case, stop words removed, lemmatised) for TF-IDF models; `text_bert` (case and punctuation kept) for DistilBERT
- Exact duplicate postings removed **before** splitting

### Split strategy (`src/data/split.py`)
Stratified **70 / 15 / 15** train / validation / test split, random seed **42** (both in `configs/config.yaml`).
Every split keeps the same fake share. The test set is used only for final model comparison.
Anything that is *learned* from data (TF-IDF vocabulary, scalers, SMOTE) is fitted **on the training set only** to avoid leakage.

## 4. Methods

| Stage | Method | Week |
|---|---|---|
| Baseline | TF-IDF (1–2-grams) + Logistic Regression (balanced class weights) | 3 |
| Classical | TF-IDF + red-flag features + XGBoost; class weights / SMOTE; 5-fold CV tuning | 4–5 |
| Transformer | Fine-tuned DistilBERT (Hugging Face) on `text_bert` | 6 |
| Explainability | SHAP (XGBoost), LIME (DistilBERT) | 8 |
| Application | Streamlit app with three pages – **Check a Posting**, **Live Feed** (r/forhire), **Model Insights** – deployed on Streamlit Community Cloud | 9–11 |

**Evaluation metrics** (`src/evaluation/metrics.py`): precision, recall, F1 and PR-AUC for the fraudulent class
(main), ROC-AUC and accuracy for reference. Accuracy alone is misleading: predicting "real" for everything is about 95% accurate.

## 5. Repository structure

```
JobShield/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example                # template for API keys (real keys go in .env, never committed)
├── .github/pull_request_template.md
├── configs/config.yaml         # paths, seed, split ratios, model parameters
├── docs/                       # labelling guideline, 2026 template, GitHub workflow, red-flag feature design
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline_model.ipynb
│   └── 04_red_flags_xgboost.ipynb
├── src/
│   ├── data/                   # loader.py (load + validate), split.py (stratified split)
│   ├── features/               # text_cleaning.py (Week 2), red_flags.py (Week 4)
│   ├── models/                 # baseline.py (TF-IDF + LR / Naive Bayes), xgb.py (TF-IDF + red flags + XGBoost)
│   ├── training/               # train_baseline.py, tune_tfidf.py, train_xgb.py
│   ├── evaluation/             # metrics.py (metrics, plots, results log), error_analysis.py
│   ├── inference/              # predict.py – predict_posting(): risk score, red flags, key words
│   └── utils/                  # config.py (config loading, paths, seeds)
├── data/
│   ├── raw/                    # original Kaggle CSV (not in Git)
│   ├── interim/                # cleaned data before splitting
│   ├── processed/              # train.csv, val.csv, test.csv
│   └── external/               # 2026 test set export
├── models/checkpoints/ , models/final/     # model files (not in Git – see section 8)
├── results/
│   ├── metrics/results.csv     # one row per model run
│   ├── figures/                # charts used in reports
│   ├── predictions/            # saved model predictions
│   └── experiments/            # comparison and ablation summaries
├── tests/                      # pytest tests for loading, cleaning, splitting, metrics
├── logs/                       # run logs (not in Git; findings go in the research log)
└── research_log/research_log.md
```

## 6. Installation

```bash
git clone https://github.com/Krushal16/JobShield.git
cd JobShield
pip install -r requirements.txt
```
Google Colab: `!git clone https://github.com/Krushal16/JobShield.git`, `%cd JobShield`, `!pip install -r requirements.txt`, then upload the CSV to `data/raw/`.

## 7. How to run

1. Put `fake_job_postings.csv` in `data/raw/`.
2. Run `notebooks/01_data_exploration.ipynb` → charts in `results/figures/`.
3. Run `notebooks/02_preprocessing.ipynb` → `data/interim/emscad_clean.csv` and `data/processed/{train,val,test}.csv`.
4. Run `notebooks/03_baseline_model.ipynb` (or `python -m src.training.train_baseline`) → Week 3 baselines.
5. Run `notebooks/04_red_flags_xgboost.ipynb` (or `python -m src.training.train_xgb`) → red-flag analysis and XGBoost comparison.
6. Tuning and imbalance: `python -m src.training.tune_xgb --folds 3 --save` (saves `models/final/xgb_tuned.joblib`) and `python -m src.training.compare_imbalance`.
7. Analysis: `python -m src.evaluation.threshold_analysis` (threshold trade-off, missed scams) and `python -m src.evaluation.explain_xgb` (SHAP explanations).
8. Final evaluation (test set, scored once): `python -m src.evaluation.final_evaluation` → `results/experiments/final_results.md`.
9. 2026 drift check: save the team sheet as `data/external/2026_test_set.csv`, then `python -m src.evaluation.evaluate_2026`.
10. DistilBERT + LIME (GPU): open `notebooks/05_distilbert_lime.ipynb` in Google Colab (T4 GPU) – it rebuilds the splits with
    `python -m src.data.make_dataset` and runs `python -m src.training.train_distilbert`.
11. App: `pip install -r app/requirements.txt` then `streamlit run app/streamlit_app.py` → http://localhost:8501.
    Refresh the Live Feed snapshot with `python -m src.inference.live_feed`.
12. Run the tests: `pytest tests/` (XGBoost tests are skipped if `xgboost` is not installed).

Always run from the project root with `python -m ...` (the VS Code ▶ button gives `No module named 'src'`).
XGBoost training prints nothing while it works (10–30 minutes on a laptop) – do not interrupt it.

## 8. Models and large files
The two deployed models (`models/final/baseline_tfidf_logreg.joblib`, `models/final/xgb_tfidf_redflags.joblib`, about 1 MB each)
are committed with `git add -f` so the online app can load them; `python -m src.utils.slim_models` keeps them small. Other model
files (checkpoints, DistilBERT weights) are not committed – DistilBERT can be re-created with the Colab notebook.

**Live app:** https://jobshield-le49gzqwc393qo6yl6l6sn.streamlit.app/

## 9. Main results
Scores in the first table are on the **validation set** (2,379 postings, 107 fake).

| Model | Threshold | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| Always predict "real" (dummy) | – | 0.000 | 0.000 | 0.000 | – |
| TF-IDF + Naive Bayes | 0.50 | 0.579 | 0.822 | 0.680 | 0.806 |
| TF-IDF + Naive Bayes | 0.962 (F1-best) | 0.876 | 0.729 | 0.796 | 0.806 |
| TF-IDF + Logistic Regression | 0.50 | 0.696 | 0.813 | 0.750 | 0.841 |
| **TF-IDF + Logistic Regression** | **0.738 (F1-best)** | **0.906** | **0.720** | **0.802** | **0.841** |
| TF-IDF + XGBoost (text only) | 0.613 (F1-best) | 0.881 | 0.692 | 0.775 | 0.823 |
| TF-IDF + red flags + XGBoost | 0.274 (F1-best) | 0.756 | 0.841 | 0.796 | 0.854 |

Red flags + XGBoost catches 90 of 107 fake validation postings (baseline: 77) with 29 false alarms (baseline: 8).
On a second machine the same XGBoost run gave PR-AUC 0.843 (threshold 0.579) while Logistic Regression was identical –
see research log entry 09.

### Final test-set results
Model and threshold chosen on validation only (recall ≥ 0.80 with the fewest false alarms), then scored once on the test set
(2,379 postings, 107 fake).

| Model | Threshold | Precision | Recall | F1 | PR-AUC | Caught | Missed | False alarms |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.527 | 0.781 | 0.832 | 0.805 | 0.889 | 89 | 18 | 25 |
| **TF-IDF + red flags + XGBoost (deployed)** | 0.231 | 0.784 | 0.850 | 0.816 | 0.890 | 91 | 16 | 25 |
| DistilBERT (fine-tuned) | 0.046 | 0.827 | 0.850 | 0.839 | 0.906 | 91 | 16 | 19 |

Red flags + XGBoost catches **91 of 107 scams (85%)** with 25 false alarms out of 2,272 real postings, meeting the F1 ≥ 0.80 target.
DistilBERT is best on EMSCAD (same 91 scams, 19 false alarms), but see the 2026 results below. Test scores are not lower than
validation scores, so there is no sign of overfitting to the validation set.

### Dataset drift – 2026 postings (same saved models and thresholds)

| Model | EMSCAD test recall | 2026 scams caught (of 10) | 2026 false alarms (of 18) |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.832 | 1 | 1 |
| **TF-IDF + red flags + XGBoost (deployed)** | 0.850 | **7** | **3** |
| DistilBERT (fine-tuned) | 0.850 | 5 | 7 |

Red flags + XGBoost is the deployed model: it holds up best on recent scams, runs on a CPU and explains itself with warning signs.

### Tuning and imbalance handling (validation)
- **XGBoost tuning** (3-fold CV on PR-AUC): depth 6 / 400 trees is best (CV PR-AUC 0.832 ± 0.023), ahead of
  depth 4 / 400 (0.819), depth 6 / 200 (0.812) and depth 4 / 200 (0.778) – the Week 4 settings were already the best.
- **Imbalance:** without weighting, Logistic Regression at threshold 0.5 catches only 29 of 107 scams; class weights or
  SMOTE fix this (87 and 84). Once the threshold is tuned, all methods are close: SMOTE gives the best Logistic Regression
  (PR-AUC 0.845, F1 0.811, 6 false alarms); for XGBoost, no weighting (PR-AUC 0.857) is as good as scale_pos_weight (0.854).
- **Explainability (SHAP):** 6 of the 20 most important features are red flags; the top ones are company-profile length,
  no company logo, share of capital letters and missing company profile.

### Key findings
- **Warning signs:** scam-style titles (8.1×), no company profile (7.9×) and no logo (7.1×) mark fake postings most strongly;
  urgent wording and exclamation marks carry no signal (research log entry 10).
- **Dataset drift:** messaging-app contact appears in 208 training postings and none are fake; modern WhatsApp/crypto scams
  cannot be learned from 2012–2014 data. On 2026 postings recall falls to 0.70 (XGBoost), 0.50 (DistilBERT) and 0.10 (Logistic Regression).
- **Missed scams** imitate ordinary jobs: data entry/administration, real-sounding engineering titles and multi-level marketing.

Data after cleaning: 17,880 postings → 2,020 exact duplicates removed → 15,860 (713 fake, 4.5%); split 11,102 / 2,379 / 2,379.
TF-IDF search (5-fold CV on train): 1–2-grams PR-AUC 0.870 vs 0.840 for single words.

## 10. Known limitations
- EMSCAD postings are from 2012–2014; scam styles have changed (measured with the 2026 test set).
- Only 866 fraudulent examples, so results on the minority class have high variance.
- Real e-mail addresses are hidden in EMSCAD, so e-mail domain red flags cannot be learned from it.
- The 2026 test set is small (28 postings) and labelled by the team, so drift estimates have wide confidence intervals.
- Reddit refuses requests from Streamlit Cloud servers, so the online Live Feed shows the last locally saved snapshot.

## 11. Team workflow
See [`docs/github_workflow.md`](docs/github_workflow.md): one branch per task, `type: description` commit messages,
pull request reviewed by another member before merging to `main`, research log updated for every significant experiment.

## References
Vidros, S., Kolias, C., Kambourakis, G., & Akoglu, L. (2017). Automatic detection of online recruitment frauds:
Characteristics, methods, and a public dataset. *Future Internet, 9*(1), 6. https://doi.org/10.3390/fi9010006
