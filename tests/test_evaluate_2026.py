"""Loading the 2026 test set keeps only reviewed, agreed, labelled postings."""
import pandas as pd

import src.evaluation.evaluate_2026 as ev


def test_load_2026_filters_rows(tmp_path, monkeypatch):
    cols = pd.read_csv("docs/2026_test_set_template.csv", nrows=0).columns
    base = dict.fromkeys(cols, "")
    rows = [base | {"id": "A", "collector": "Example – delete this row", "label": "1", "agreed": "yes"},
            base | {"id": "B", "collector": "Arti", "label": "1", "agreed": "yes", "title": "Data entry"},
            base | {"id": "C", "collector": "Diksha", "label": "0", "agreed": "Yes", "title": "Analyst"},
            base | {"id": "D", "collector": "Krushal", "label": "exclude", "agreed": "yes"},
            base | {"id": "E", "collector": "Narinder", "label": "1", "agreed": "no"}]
    f = tmp_path / "set.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    monkeypatch.setattr(ev, "project_path", lambda p: f)
    df = ev.load_2026()
    assert list(df["id"]) == ["B", "C"] and list(df["label"]) == [1, 0]


def test_flag_parsing():
    assert ev._flag("1") == 1 and ev._flag("yes") == 1 and ev._flag("0") == 0 and ev._flag("", default=1) == 1
