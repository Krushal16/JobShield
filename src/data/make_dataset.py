"""Rebuild the cleaned data and the train / validation / test splits in one command
(the same steps as notebooks/02_preprocessing.ipynb; used in Google Colab for DistilBERT).

    python -m src.data.make_dataset
"""
from src.data.loader import load_emscad
from src.data.split import make_splits, save_splits, split_summary
from src.features.text_cleaning import preprocess
from src.utils.config import load_config, project_path, set_seed


def main():
    cfg = load_config(); set_seed(cfg["seed"])
    raw = load_emscad(project_path(cfg["paths"]["raw_data"]))
    clean = preprocess(raw, lemmatize=cfg["preprocessing"]["lemmatize"],
                       drop_duplicates=cfg["preprocessing"]["drop_duplicates"])
    interim = project_path(cfg["paths"]["interim_data"]); interim.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(interim, index=False)
    parts = make_splits(clean)
    print(split_summary(dict(zip(("train", "val", "test"), parts))).to_string(index=False))
    save_splits(*parts)
    print("Saved data/processed/train.csv, val.csv, test.csv")


if __name__ == "__main__":
    main()
