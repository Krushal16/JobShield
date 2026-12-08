"""Week 8: imbalance-handling models build correctly."""


def test_lr_imbalance_models_build():
    from src.training.compare_imbalance import lr_model
    from src.utils.config import load_config
    cfg = load_config()
    assert lr_model(cfg, "none").named_steps["clf"].class_weight is None
    assert lr_model(cfg, "class_weight").named_steps["clf"].class_weight == "balanced"
