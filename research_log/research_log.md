# JobShield – Research Log

One entry per significant experiment or decision, including ones that did not work.
Newest entries at the bottom. Fill in "Related Git commit or Pull Request" with the PR number after merging.

---

## Entry 01 – Week 1 – Dataset validation and first exploration

**Date:** 2026-10-02
**Objective / research question:** Understand the EMSCAD dataset before modelling: size, class balance, missing data and early warning signs.
**Hypothesis:** Fraudulent postings leave company information empty more often and use different vocabulary from real postings.
**Dataset and version:** EMSCAD, Kaggle "Real / Fake Job Posting Prediction", `fake_job_postings.csv` (retrieved: *add date*).
**Model / method:** Exploratory data analysis – counts, missing-value rates by class, fraud rate by flag, text length, word frequency.
**Parameters:** Categories with fewer than 50 postings excluded from fraud-rate tables.
**Changes made:** Created `src/data/loader.py` (schema validation) and `notebooks/01_data_exploration.ipynb`.
**Results:** 17,880 postings, 18 columns, 866 fraudulent (4.8%). *Add from notebook 01: top missing fields, fraud rate with vs without company logo.* Week 3 error analysis later confirmed the hypothesis: 87% of the scams the baseline missed had no company profile.
**Interpretation:** The data is highly imbalanced, so accuracy is not a useful metric; precision, recall, F1 and PR-AUC for the fraudulent class will be the main metrics.
**Problems encountered:** Dataset too large to commit; kept out of Git and shared through one agreed Google Drive copy.
**Next step:** Finish EDA on categorical fields; decide the missing-value strategy; build the preprocessing pipeline.
**Related Git commit or Pull Request:** *#…*

---

## Entry 02 – Week 2 – Missing-value strategy and text preprocessing

**Date:** 2026-10-09
**Objective / research question:** Prepare clean, leakage-free inputs for both TF-IDF models and DistilBERT.
**Hypothesis:** Missing fields carry information about fraud, so dropping them would remove useful signal.
**Dataset and version:** EMSCAD raw CSV → `data/interim/emscad_clean.csv`.
**Model / method:** Rule-based cleaning in `src/features/text_cleaning.py`.
**Parameters:** `lemmatize: true`, `drop_duplicates: true` (configs/config.yaml); sklearn English stop words minus {no, not, free, call, online, home, per}.
**Changes made:**
- Missing text → empty string + `missing_*` flag; missing categories → "Missing"; no rows dropped for missing values.
- EMSCAD codes (`#URL_…#`, `#EMAIL_…#`, `#PHONE_…#`) → `urltoken` / `emailtoken` / `phonetoken`.
- Joined words split (`skillsExperience` → `skills Experience`).
- Two outputs: `text_clean` (TF-IDF) and `text_bert` (DistilBERT).
- Exact duplicates (same text and label) removed before splitting.
**Results:** 2,020 exact duplicate postings removed (11% of the data – they could have appeared in both train and test); 15,860 postings kept, 713 fake (4.5%).
**Interpretation:** Keeping missing-value flags lets later models use "missing company profile" as a warning sign.
**Problems encountered:** The joined-word rule split brand names – "WhatsApp" became "Whats App", which would hide a key scam signal. Fixed with a protected brand-name list and a unit test (`tests/test_text_cleaning.py`). NLTK WordNet must be downloaded in each Colab session – added an automatic download.
**Next step:** Stratified split and evaluation functions.
**Related Git commit or Pull Request:** *#…*

---

## Entry 03 – Week 2 – Data split and dummy baselines

**Date:** 2026-10-10
**Objective / research question:** Create one fixed split for all models and show why accuracy is misleading.
**Hypothesis:** A model that always predicts "real" will score about 95% accuracy but catch no scams.
**Dataset and version:** `data/interim/emscad_clean.csv` → `data/processed/{train,val,test}.csv`.
**Model / method:** Stratified 70/15/15 split (`src/data/split.py`); dummy baselines scored with `src/evaluation/metrics.py`.
**Parameters:** seed 42; split 0.70 / 0.15 / 0.15.
**Changes made:** Split checks (no posting in two splits, equal fake share); shared results log `results/metrics/results.csv`.
**Results:** Split 11,102 train / 2,379 validation / 2,379 test, same fake share in each. "Always predict real" on validation (107 fake of 2,379): accuracy 95.5%, recall 0, F1 0.
**Interpretation:** Confirms F1 and PR-AUC for the fraudulent class as main metrics. With about 130 fake postings in validation, scores will vary, so 5-fold cross-validation on the training set will be used for tuning.
**Problems encountered:** None.
**Next step:** Week 3 – TF-IDF + Logistic Regression baseline (TF-IDF fitted on the training set only).
**Related Git commit or Pull Request:** *#…*

---

## Entry 04 – Week 3 – TF-IDF baselines (Logistic Regression vs Naive Bayes)

**Date:** 2026-10-16
**Objective / research question:** RQ1 – how well does a simple text model detect fraudulent postings? Sets the score later models must beat.
**Hypothesis:** TF-IDF + Logistic Regression with balanced class weights will clearly beat the dummy baseline (F1 = 0) and outperform Naive Bayes on PR-AUC.
**Dataset and version:** `data/processed/train.csv` (fit, 11,102 rows) and `val.csv` (score, 2,379 rows, 107 fake). Test set not used.
**Model / method:** `src/models/baseline.py` – Pipeline(TF-IDF, Logistic Regression) and Pipeline(TF-IDF, Multinomial NB); `src/training/train_baseline.py`.
**Parameters:** TF-IDF 1–2-grams, min_df 2, max_df 0.95, max_features 50,000, sublinear tf; LR C = 1.0, class_weight balanced, liblinear; NB alpha 0.1 with balanced sample weights.
**Changes made:** Baseline models, training script, model saving with threshold, `predict_posting()`, error-analysis helpers, unit tests.
**Results:** LR @0.5 – P 0.696, R 0.813, F1 0.750, PR-AUC 0.841. LR @0.738 (F1-best) – **P 0.906, R 0.720, F1 0.802**. NB @0.5 – P 0.579, R 0.822, F1 0.680, PR-AUC 0.806; NB @0.962 – F1 0.796. Best model missed 30 of 107 scams and raised 8 false alarms. Demo: suspicious posting P(fake) 0.943, realistic posting 0.132.
**Interpretation:** Hypothesis confirmed – Logistic Regression is the stronger baseline on PR-AUC (0.841 vs 0.806). Raising the threshold trades recall for much higher precision. Of the missed scams, 87% had no company profile and only 10% had a logo: information that word features cannot see.
**Problems encountered:** The F1-best threshold is chosen on validation, so its F1 is slightly optimistic; final comparison uses the test set in Week 7.
**Next step:** Build red-flag features and test them with XGBoost (Week 4).
**Related Git commit or Pull Request:** *#…*

---

## Entry 05 – Week 3 – TF-IDF settings search

**Date:** 2026-10-16
**Objective / research question:** Do TF-IDF settings change baseline performance?
**Hypothesis:** Adding two-word phrases helps ("work home", "no experience"); vocabulary size matters little.
**Dataset and version:** Training set only, stratified 5-fold cross-validation (seed 42).
**Model / method:** `src/training/tune_tfidf.py` with Logistic Regression; quick run of 4 settings: ngram_range {(1,1),(1,2)} × min_df {2,5}, max_features 50,000.
**Parameters:** scoring = average precision (PR-AUC).
**Changes made:** Results saved to `results/experiments/tfidf_tuning.csv`.
**Results:** 1–2-grams: CV PR-AUC **0.870**; single words only: 0.840.
**Interpretation:** Hypothesis confirmed – bigrams kept as the default in `configs/config.yaml`.
**Problems encountered:** The full 12-setting grid is slow on Colab; it will run during Week 5 tuning.
**Next step:** Full grid in Week 5.
**Related Git commit or Pull Request:** *#…*

---

## Entry 06 – Week 4 – Red-flag features and XGBoost (ablation)

**Date:** 2026-10-23
**Objective / research question:** RQ2 – do engineered red-flag features improve detection over text alone?
**Hypothesis:** Adding red flags (missing company profile/logo, payment and messaging-app words, urgency, personal-information requests) will reduce missed scams compared with text-only models.
**Dataset and version:** Same Week 2 split; red-flag fraud rates computed on the training set only.
**Model / method:** `src/features/red_flags.py` (20 features), `src/models/xgb.py` – ColumnTransformer(TF-IDF [+ red flags]) → XGBoost; `src/training/train_xgb.py` compares (1) Week 3 baseline, (2) XGBoost on text only, (3) XGBoost on text + red flags.
**Parameters:** XGBoost 400 trees, max_depth 6, learning rate 0.1, subsample 0.8, colsample_bytree 0.5, scale_pos_weight = #real / #fake in train, eval_metric aucpr, tree_method hist; keyword lists in `configs/config.yaml`.
**Changes made:** Red-flag features with readable labels for the app; XGBoost pipeline; ablation script; `predict_posting()` now lists the red flags found; 11 new unit tests.
**Results:** *Copy from notebook 04 section 6: P / R / F1 / PR-AUC for the three models; red flags among the top 20 features; scams fixed by red flags.*
**Interpretation:** *Did red flags help (compare models 2 and 3)? Which flags matter most (figures 12 and 15)?*
**Problems encountered:** Messaging-app and crypto words are rare in 2012–2014 postings, so the model has little chance to learn them; they matter for the 2026 test set.
**Next step:** Week 5 – imbalance handling (class weights vs SMOTE) and hyperparameter tuning with 5-fold CV.
**Related Git commit or Pull Request:** *#…*

---

<!-- Template for new entries
## Entry NN – Week N – Title
**Date:**
**Objective / research question:**
**Hypothesis:**
**Dataset and version:**
**Model / method:**
**Parameters:**
**Changes made:**
**Results:**
**Interpretation:**
**Problems encountered:**
**Next step:**
**Related Git commit or Pull Request:**
-->
