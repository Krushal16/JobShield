# Red-flag Features (Week 4)

Design: Narinder Kaur · Implementation: Arti Makwana (`src/features/red_flags.py`) · Repository: https://github.com/Krushal16/JobShield

## Why
The Week 3 baseline (TF-IDF + Logistic Regression) missed 30 of 107 fake validation postings. **87% of those missed scams had
no company profile and only 10% had a logo** – information a bag-of-words model cannot see. Red flags add these signals.

## Features (20, all computed from a single posting – no leakage)

| Group | Features |
|---|---|
| Missing information | `missing_company_profile`, `missing_salary_range`, `missing_requirements`, `missing_benefits` |
| Posting metadata | `no_company_logo`, `telecommuting`, `no_screening_questions` |
| Contact details | `n_email_tokens`, `n_phone_tokens`, `n_url_tokens` (EMSCAD hides real addresses, so we count them) |
| Length | `company_profile_words`, `description_words` |
| Keyword groups (counts) | `payment_words`, `messaging_app`, `easy_money_words`, `urgency_words`, `personal_info_request`, `crypto_words` |
| Style | `scam_title`, `caps_ratio`, `exclamation_count` |

Keyword lists live in `configs/config.yaml` (`red_flags` section) and use whole-word, case-insensitive matching
("learn" does not match "earn"; "WhatsApp" stays one word thanks to the Week 2 cleaning).

## How they are used
- **EDA:** `red_flag_fraud_rates()` – fraud rate with vs without each flag (training set), figure 12.
- **Model:** `RedFlagTransformer` is joined with TF-IDF in one pipeline (`src/models/xgb.py`) and fed to XGBoost.
- **Ablation:** XGBoost with and without red flags (`src/training/train_xgb.py`) answers research question 2.
- **App:** `found_red_flags()` turns a posting into readable warnings, e.g. "No company profile",
  "Asks to contact by messaging app: whatsapp", shown next to the risk score.

## Drift note
`messaging_app` and `crypto_words` are rare in 2012–2014 postings, so the model has little training signal for them.
They are kept because they matter for the 2026 test set and the live feed (research question 3).
