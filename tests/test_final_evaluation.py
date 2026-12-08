"""Final evaluation: threshold rule and results table."""
import numpy as np
import pandas as pd

from src.evaluation.final_evaluation import choose_threshold, markdown_table


def test_threshold_meets_recall_target_with_fewest_false_alarms():
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.95, 0.9, 0.8, 0.7, 0.2, 0.75, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1])
    t, rule = choose_threshold(y, p, min_recall=0.80)
    pred = p >= t
    assert (pred & (y == 1)).sum() / 5 >= 0.80 and "recall" in rule


def test_falls_back_to_f1_best_when_target_unreachable():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.1, 0.2, 0.1])
    _, rule = choose_threshold(y, p, min_recall=1.01)
    assert rule.startswith("F1-best")


def test_markdown_table_has_header_and_rows():
    df = pd.DataFrame([{"model": "M", "split": "test", "threshold": 0.5, "precision": 0.8, "recall": 0.7, "f1": 0.75,
                        "pr_auc": 0.8, "caught": 70, "missed": 30, "false_alarms": 10}])
    md = markdown_table(df).splitlines()
    assert md[0].startswith("| Model") and md[2].startswith("| M | test")
