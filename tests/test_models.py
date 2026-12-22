import numpy as np
import pytest

from src.utils import load_config, resolve_device

xgboost = pytest.importorskip("xgboost")

from src.models.stacking import build_stacking  # noqa: E402
from src.models.xgb import build_xgb  # noqa: E402

CONFIG = load_config("config.yaml")


def test_resolve_device_passthrough():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device(None) is None
    assert resolve_device("cuda") in {"cuda", "cpu"}


def test_build_xgb_respects_explicit_cpu():
    model = build_xgb({**CONFIG["models"]["xgb"], "device": "cpu"})
    assert model.get_params()["device"] == "cpu"


def test_stacking_uses_model_config():
    models = {**CONFIG["models"], "xgb": {**CONFIG["models"]["xgb"], "device": "cpu", "n_estimators": 5}}
    models["lr"] = {**models["lr"], "max_iter": 321}
    stack = build_stacking({"cv": 2, "n_jobs": 1}, models)
    est = dict(stack.estimators)
    assert est["lr"].max_iter == 321
    assert est["xgb"].get_params()["n_estimators"] == 5
    assert stack.final_estimator.get_params()["device"] == "cpu"

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 6))
    y = np.arange(80) % 4
    stack.fit(X, y)
    assert set(stack.predict(X)) <= {0, 1, 2, 3}
