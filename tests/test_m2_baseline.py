from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).parents[1] / "scripts" / "run_m2_baseline.py"
SPEC = importlib.util.spec_from_file_location("run_m2_baseline", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
run_m2_baseline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_m2_baseline)


def make_contract_frame() -> pd.DataFrame:
    dates = pd.date_range("2025-11-06", "2026-07-06", freq="D")
    retained_dates = dates[~dates.isin(pd.to_datetime(["2025-12-21", "2026-03-21", "2026-05-30"]))]
    timestamps = pd.DatetimeIndex(
        np.concatenate(
            [pd.date_range(date, periods=96, freq="15min").values for date in retained_dates]
        )
    )
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "date": timestamps.strftime("%Y-%m-%d"),
            "price_direction": np.arange(len(timestamps)) % 2,
            "hour": timestamps.hour,
            "weekday": timestamps.weekday,
            "month": timestamps.month,
            "NetLoad": 100.0,
            "AvailableThermal": 120.0,
            "ReserveMargin": 20.0,
        }
    )


def test_fixed_date_split() -> None:
    splits = run_m2_baseline.split_data(make_contract_frame())

    assert (len(splits["train"]), splits["train"]["date"].nunique()) == (16_128, 168)
    assert (len(splits["validation"]), splits["validation"]["date"].nunique()) == (3_456, 36)
    assert (len(splits["test"]), splits["test"]["date"].nunique()) == (3_456, 36)
    assert splits["train"]["date"].iloc[[0, -1]].tolist() == ["2025-11-06", "2026-04-24"]
    assert splits["validation"]["date"].iloc[[0, -1]].tolist() == ["2026-04-25", "2026-05-31"]
    assert splits["test"]["date"].iloc[[0, -1]].tolist() == ["2026-06-01", "2026-07-06"]


def test_m2_feature_whitelist_excludes_m3_and_extra_columns() -> None:
    frame = make_contract_frame().head(2).copy()
    frame["LoadError_lag1"] = 999.0
    frame["unexpected"] = 999.0

    features = run_m2_baseline.extract_features(frame)

    assert features.columns.tolist() == run_m2_baseline.M2_COLUMNS


def test_rf_test_path_is_prediction_only() -> None:
    class FrozenModel:
        def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
            return np.tile([0.25, 0.75], (len(features), 1))

        def fit(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("fit must not be called during frozen RF prediction")

    features = run_m2_baseline.extract_features(make_contract_frame().head(4))
    predictions, probabilities = run_m2_baseline.predict_rf_frozen(
        FrozenModel(), features
    )

    assert predictions.tolist() == [1, 1, 1, 1]
    assert probabilities.tolist() == [0.75, 0.75, 0.75, 0.75]


def test_arf_predicts_all_96_rows_before_daily_update() -> None:
    class EventModel:
        def __init__(self) -> None:
            self.events: list[str] = []

        def predict_proba_one(self, _features: dict[str, float]) -> dict[int, float]:
            self.events.append("predict")
            return {0: 0.4, 1: 0.6}

        def learn_one(self, _features: dict[str, float], _label: int) -> None:
            self.events.append("learn")

    day = make_contract_frame().head(96)
    model = EventModel()
    run_m2_baseline.arf_predict_then_train(model, day)

    assert model.events == ["predict"] * 96 + ["learn"] * 96
