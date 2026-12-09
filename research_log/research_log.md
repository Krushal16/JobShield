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
**Results:** Run on 2026-11-13 (`python -m src.training.train_xgb`), validation set 2,379 postings / 107 fake, F1-best thresholds: Week 3 baseline P 0.906 / R 0.720 / F1 0.802 / PR-AUC 0.841 (77 caught, 8 false alarms); XGBoost text only P 0.881 / R 0.692 / F1 0.775 / PR-AUC 0.823 (74 caught, 10 false alarms); XGBoost text + red flags P 0.756 / R 0.841 / F1 0.796 / PR-AUC **0.854** (90 caught, 17 missed, 29 false alarms).
**Interpretation:** Hypothesis confirmed – red flags improve XGBoost on every main score (F1 +0.021, PR-AUC +0.031, 16 more scams caught). XGBoost on text alone is slightly worse than Logistic Regression, so the gain comes from the red flags. The cost is more false alarms (29 vs 8 for the baseline).
**Problems encountered:** Messaging-app and crypto words are rare in 2012–2014 postings, so the model has little chance to learn them; they matter for the 2026 test set.
**Next step:** Imbalance handling (class weights vs SMOTE) and hyperparameter tuning with 5-fold CV.
**Related Git commit or Pull Request:** 453a5c2, f017b8f, 3ed01e5 (Diksha, committed from Arti's laptop)

---

## Entry 07 – Week 7 – Reproducing the pipeline on a clean machine

**Date:** 2026-11-13
**Objective / research question:** Can another team member reproduce the Week 3 baseline exactly from the repository?
**Hypothesis:** With the fixed seed (42) and the stratified split, a clean clone gives identical numbers.
**Dataset and version:** EMSCAD CSV in `data/raw/`; split re-created with `make_splits(preprocess(load_emscad()))`.
**Model / method:** `python -m src.training.train_baseline` on Arti's clean clone (outside cloud-synced folders).
**Parameters:** As in `configs/config.yaml` (TF-IDF 1–2-grams, LR balanced class weights).
**Changes made:** All Week 3–4 code merged through reviewed pull requests; results files committed.
**Results:** 17,880 rows → 2,020 duplicates removed → 15,860 (713 fake, 4.50%); LR at threshold 0.738: P 0.906 / R 0.720 / F1 0.802 / PR-AUC 0.841 – identical to Week 3. Test suite: 15 tests passed before the remaining pull requests.
**Interpretation:** The pipeline is reproducible across machines.
**Problems encountered:** A project folder inside OneDrive broke Git; running files with the VS Code ▶ button fails (`No module named 'src'`) – always use `python -m ...` from the project root.
**Next step:** Merge the remaining pull requests and run the full test suite on main.
**Related Git commit or Pull Request:** 0c03ecd, 86fa794, 356d743, b6a7566, 94db3da

---

## Entry 08 – Week 8 – Threshold trade-off and missed-scam analysis

**Date:** 2026-11-20
**Objective / research question:** Can the 29 false alarms of red flags + XGBoost be reduced by choosing a different threshold, and which scams are still missed?
**Hypothesis:** A higher threshold will cut false alarms but lose scams; the remaining misses look like legitimate postings.
**Dataset and version:** Week 7 validation predictions (`results/predictions/val_xgb_predictions.csv`).
**Model / method:** `python -m src.evaluation.threshold_analysis` – threshold table, operating point (recall ≥ 0.80 with fewest false alarms), overlap of missed scams between baseline and red flags + XGBoost, profile of missed vs caught scams.
**Parameters:** Thresholds 0.1–0.7; minimum recall 0.80.
**Changes made:** `src/evaluation/threshold_analysis.py` with unit tests.
**Results:** Threshold 0.274 → 90 caught, 17 missed, 29 false alarms (F1 0.796); threshold 0.5 → 78 caught, 29 missed, 21 false alarms (F1 0.757). Raising the threshold removes 8 false alarms but loses 12 scams. *Add the full table, operating point and missed-scam overlap from the script output.*
**Interpretation:** A higher threshold alone is not a good fix; false alarms must be reduced by tuning the model or improving features.
**Problems encountered:** Narinder could not push until she was added as a repository collaborator.
**Next step:** XGBoost tuning with 5-fold CV (Diksha) and imbalance comparison (Arti); report both in Week 9.
**Related Git commit or Pull Request:** *#…*

---

## Entry 09 – Week 9 – Check a Posting app and reproducibility across machines

**Date:** 2026-11-27
**Objective / research question:** Can a non-technical user check a posting? Does the pipeline give the same results on a second machine?
**Hypothesis:** The app can reuse predict_posting(); with a fixed seed, results are identical on every machine.
**Dataset and version:** EMSCAD validation split (2,379 postings, 107 fake).
**Model / method:** Streamlit page `app/streamlit_app.py`; `python -m src.training.train_xgb` re-run on Krushal's laptop (XGBoost 3.4.1, same as Arti's).
**Parameters:** As in `configs/config.yaml`.
**Changes made:** Check a Posting page; fix in predict_posting() (model kind is read from the saved metadata, so XGBoost bundles predict correctly).
**Results:** Logistic Regression identical on both machines (F1 0.802, 77 caught, 8 false alarms). Red flags + XGBoost: PR-AUC 0.854 / F1-best threshold 0.274 on Arti's laptop vs PR-AUC 0.843 / threshold 0.579 on Krushal's. A realistic legitimate posting scored Low risk (0.1%).
**Interpretation:** Linear models are exactly reproducible; multi-threaded XGBoost training is close but not identical across machines, and the best threshold is unstable. Final comparisons use one reference machine and cross-validation mean ± std.
**Problems encountered:** XGBoost training prints nothing for 10–30 minutes; an interrupted run looked like a crash.
**Next step:** Tuning with cross-validation; SHAP explanations.
**Related Git commit or Pull Request:** c5cc2ab, 5eb0a2d, 02ed726, 38300ea

---

## Entry 10 – Week 10 – Which warning signs mark fake postings (red-flag lift) and dataset drift

**Date:** 2026-12-04
**Objective / research question:** Which red flags separate fake from real postings, and are modern scam signs present in the training data? (RQ2, RQ3)
**Hypothesis:** Missing company information is the strongest sign; messaging-app and crypto signs are rare in 2012–2014 data.
**Dataset and version:** Training split (11,102 postings).
**Model / method:** `red_flag_fraud_rates()` – fraud rate with vs without each flag, and lift (ratio).
**Parameters:** Minimum 30 postings per flag group (`red_flags.min_group_size`).
**Changes made:** None (analysis of `results/experiments/red_flag_fraud_rates.csv`).
**Results:** Scam-style title 32.3% fake vs 4.0% (8.1×); no company profile 15.3% vs 1.9% (7.9×); no logo 14.4% vs 2.0% (7.1×); easy-money wording 3.4×; phone numbers 3.0×; fees/deposits/cheques 2.4×. Urgent wording, exclamation marks and personal-detail requests ≈ 0.9× (no signal). Messaging-app contact: 208 postings, 0 fake; cryptocurrency: 9 postings.
**Interpretation:** Missing company information and scam-style titles carry most of the signal. Modern scam signs (WhatsApp/Telegram, crypto) cannot be learned from this data – a direct cause of dataset drift.
**Problems encountered:** None.
**Next step:** Measure drift on the 2026 test set.
**Related Git commit or Pull Request:** 3ed01e5

---

## Entry 11 – Week 11 – Tuning, imbalance handling, SHAP and the final test-set evaluation

**Date:** 2026-12-08
**Objective / research question:** Final model choice and its performance on unseen data; why the model decides as it does (RQ1, RQ4); drift on 2026 postings (RQ3).
**Hypothesis:** Tuned red flags + XGBoost keeps the best PR-AUC on the test set; red flags rank among the top SHAP features; performance drops on 2026 postings.
**Dataset and version:** Training (CV), validation (choice), test (scored once, 2,379 postings), 2026 set.
**Model / method:** `tune_xgb --folds 3 --save`; `compare_imbalance`; `explain_xgb`; `final_evaluation` (threshold = recall ≥ 0.80 with fewest false alarms, chosen on validation); `evaluate_2026`.
**Parameters:** XGBoost grid: depth 4/6 × trees 200/400, learning rate 0.1; seed 42.
**Changes made:** Tuned model `models/final/xgb_tuned.joblib`; SHAP reasons shown in the app for XGBoost.
**Results:**
- Tuning (Diksha, 3-fold CV): depth 6 / 400 trees best, CV PR-AUC 0.832 ± 0.023 (depth 4/400: 0.819; 6/200: 0.812; 4/200: 0.778). Validation: PR-AUC 0.854, F1 0.796, 90 of 107 caught, 29 false alarms – identical to Arti's Week 4 run.
- Imbalance (Arti, validation): LR no weighting at 0.5 catches 29/107 (recall 0.271); class weights 87/107; SMOTE 84/107. At F1-best thresholds: LR none F1 0.790, class weights 0.802, SMOTE 0.811 (PR-AUC 0.845, 6 false alarms). XGBoost no weighting PR-AUC 0.857 / F1 0.820 vs scale_pos_weight 0.854 / 0.796.
- SHAP (Narinder): 6 of the top 20 features are red flags – company-profile length (#1), no company logo (#2), capital-letter share, missing company profile. Caught scam "Operating Room RN" driven by link tokens and "money"; missed scam "Front-End/JavaScript Engineer" pushed to real by tech words (web, SQL, user); false alarm "Consultora de R&S" is a Spanish posting with a very short description and no logo.
- Final test set (Krushal, scored once, 2,379 postings, 107 fake; thresholds chosen on validation for recall ≥ 0.80): LR threshold 0.527 – P 0.781 / R 0.832 / F1 0.805 / PR-AUC 0.889, 89 caught, 25 false alarms. **Red flags + XGBoost (final)** threshold 0.231 – P 0.784 / R 0.850 / F1 0.816 / PR-AUC 0.890, 91 caught, 16 missed, 25 false alarms.
**Interpretation:** Red flags + XGBoost is the final model: on unseen data it catches 2 more scams than Logistic Regression with the same false alarms, and its decisions can be explained with red flags. Imbalance handling matters mainly at the default 0.5 threshold; once the threshold is tuned, weighting and SMOTE give similar results. Test scores are slightly higher than validation, so there is no sign of overfitting.
**Problems encountered:** The final evaluation ran on Krushal's laptop with the Week 4 model file, which has the same settings as the best tuned model (depth 6, 400 trees) but was trained on a different machine (validation PR-AUC 0.843 instead of 0.854, see entry 09). Non-English postings can be wrongly flagged.
**Next step:** Final report and presentation.
**Related Git commit or Pull Request:** 04ecccc, 2e956f7 (Diksha); b477bad, c39687b (Narinder); c89043e, 2eb0512, 55a1c76 (Arti); 762d068, d490c00, 34eca9f, b6b558e (Krushal)

---

## Entry 12 – Week 11 – Dataset drift: 2026 test set

**Date:** 2026-12-08
**Objective / research question:** Do models trained on 2012–2014 postings detect scams reported in 2025–2026 (RQ3)?
**Hypothesis:** Recall drops on 2026 postings, more for the word-only model than for red flags + XGBoost.
**Dataset and version:** `data/external/2026_test_set.csv` – 28 postings that two team members agreed on: 10 verbatim 2025–2026 scams (BBB Scam Tracker, University of Vermont, UCLA, Washington and Lee University) and 18 open December 2026 Canadian Job Bank / employer postings for the job types scammers imitate.
**Model / method:** `python -m src.evaluation.evaluate_2026` – saved models and validation thresholds applied unchanged; postings converted with the app's `posting_frame`.
**Parameters:** LR threshold 0.527, XGBoost threshold 0.231.
**Changes made:** `results/experiments/2026_predictions.csv`.
**Results:**
- TF-IDF + Logistic Regression: 1 of 10 scams caught (recall 0.10, EMSCAD test 0.832), 1 false alarm of 18.
- Red flags + XGBoost: 7 of 10 caught (recall 0.70, EMSCAD test 0.850), 3 false alarms (office administrative assistant, warehouse associate, call-centre customer service representative).
**Interpretation:** Clear drift. Missed scams use e-mail "paid internships", equipment cheques and friendly remote-support wording; messaging-app, task-pay and crypto signs are almost absent from EMSCAD. Red flags that still work (no company profile, no logo, remote) keep XGBoost far ahead of the word-only model.
**Problems encountered:** Only 28 verifiable postings instead of the planned ~200, so 95% intervals are wide (XGBoost recall 0.40–0.89).
**Next step:** Compare DistilBERT on the same postings (entry 13).
**Related Git commit or Pull Request:** 2480c3e

---

## Entry 13 – Week 11 – DistilBERT fine-tuning and LIME

**Date:** 2026-12-09
**Objective / research question:** Does a transformer beat the classical models (RQ1), and can its decisions be explained (RQ4)?
**Hypothesis:** DistilBERT matches or beats XGBoost on EMSCAD; LIME shows which words drive its predictions.
**Dataset and version:** Same split as all models (seed 42, rebuilt in Colab with `python -m src.data.make_dataset`), `text_bert` column; 2026 set.
**Model / method:** `python -m src.training.train_distilbert` in `notebooks/05_distilbert_lime.ipynb` (Google Colab, T4 GPU). distilbert-base-uncased, weighted cross-entropy, best epoch by validation PR-AUC; threshold chosen on validation (recall ≥ 0.80, fewest false alarms); test scored once; LIME (400 samples) on a caught scam, a missed scam and a false alarm.
**Parameters:** max 256 tokens, 3 epochs, batch 16, AdamW lr 2e-5, weight decay 0.01, 10% warm-up, fp16.
**Changes made:** `results/experiments/distilbert_results.csv`, `distilbert_training_history.csv`, `distilbert_2026_predictions.csv`, `lime_examples.csv`; figures 19 and 20.
**Results:**
- Training: epoch 1/2/3 validation PR-AUC 0.791 / 0.845 / 0.851 (training-sample PR-AUC 0.910 / 0.978 / 0.988); epoch 3 kept; 1.8 minutes per epoch.
- Validation (threshold 0.046): P 0.713 / R 0.813 / F1 0.760 / PR-AUC 0.851, 87 caught, 35 false alarms.
- **Test (scored once):** P 0.827 / R 0.850 / F1 **0.839** / PR-AUC **0.906**, 91 caught, 16 missed, 19 false alarms.
- 2026 postings: 5 of 10 scams caught, 7 false alarms of 18 (all three data-entry clerk postings, an office administrative assistant, a receptionist, a bookkeeper).
- LIME: caught scam "Electrical Technician III" – "000", "first", "only", "high"; missed scam "Software Design Engineer" – "job", "not", "platform" push to real; false alarm "Sales professionals / Money motivated" – "apply", "Money".
**Interpretation:** DistilBERT is the best model on EMSCAD (same 91 scams, 6 fewer false alarms than XGBoost), but it generalises worse to 2026 postings and its large training–validation gap suggests it memorises EMSCAD wording and job titles. Red flags + XGBoost stays the deployed model (better on 2026, CPU-only, readable reasons). LIME explanations are spread over common words and are less useful to a job seeker than red flags.
**Problems encountered:** The classical models retrained in Colab for figure 19 gave XGBoost PR-AUC 0.901 instead of 0.890 (multi-threaded XGBoost is not bit-identical across machines, entry 09); the reference results use the saved model.
**Next step:** Final report, presentation and deployment.
**Related Git commit or Pull Request:** experiment/distilbert merge

---

## Entry 14 – Week 11 – Live Feed, Model Insights and deployment

**Date:** 2026-12-09
**Objective / research question:** Complete the proposed three-page application and deploy it.
**Model / method:** Streamlit multipage app; Live Feed reads the newest r/forhire [Hiring] posts (Reddit JSON listing, RSS fallback, saved snapshot when Reddit refuses cloud servers) and scores them with red flags + XGBoost; Model Insights reads the result files.
**Changes made:** `app/pages/1_Live_Feed.py`, `app/pages/2_Model_Insights.py`, `src/inference/live_feed.py`, `app/requirements.txt` (pinned to the training versions, Python 3.13), saved models committed with `git add -f`.
**Results:** Deployed on Streamlit Community Cloud: https://jobshield-le49gzqwc393qo6yl6l6sn.streamlit.app/
**Problems encountered:** Reddit returns HTTP errors to Streamlit Cloud servers, so the Live Feed on the deployed app shows the snapshot created locally.
**Related Git commit or Pull Request:** feature/app-pages merge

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
