| Model | Split | Threshold | Precision | Recall | F1 | Pr Auc | Caught | Missed | False Alarms |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | validation | 0.527 | 0.729 | 0.804 | 0.764 | 0.841 | 86 | 21 | 32 |
| TF-IDF + red flags + XGBoost | validation | 0.231 | 0.699 | 0.804 | 0.748 | 0.843 | 86 | 21 | 37 |
| TF-IDF + Logistic Regression | test | 0.527 | 0.781 | 0.832 | 0.805 | 0.889 | 89 | 18 | 25 |
| TF-IDF + red flags + XGBoost (final) | test | 0.231 | 0.784 | 0.85 | 0.816 | 0.89 | 91 | 16 | 25 |
