"""Week 8: XGBoost tuning grid."""
from src.training.tune_xgb import settings

def test_tuning_grid_has_every_combination():
    combos = settings({"max_depth": [4, 6], "n_estimators": [200, 400], "learning_rate": [0.1]})
    assert len(combos) == 4 and {"max_depth": 6, "n_estimators": 400, "learning_rate": 0.1} in combos
