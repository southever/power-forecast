from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "run_m3_experiment.py"
SPEC = importlib.util.spec_from_file_location("run_m3_experiment", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
run_m3_experiment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_m3_experiment)


def make_contract_frame() -> pd.DataFrame:
    dates = pd.date_range("2025-11-06", "2026-07-06", freq="D")
    retained_dates = dates[
        ~dates.isin(pd.to_datetime(["2025-12-21", "2026-03-21", "2026-05-30"]))
    ]
    timestamps = pd.DatetimeIndex(
        np.concatenate(
            [
                pd.date_range(date, periods=96, freq="15min").values
                for date in retained_dates
            ]
        )
    )
    frame = pd.DataFrame(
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
    for number, column in enumerate(
        run_m3_experiment.HISTORICAL_ERROR_COLUMNS, start=1
    ):
        frame[column] = float(number)
    return frame


def test_m3_whitelist_is_exact_and_excludes_extra_columns() -> None:
    frame = make_contract_frame().head(2).copy()
    frame["unexpected"] = 999.0

    run_m3_experiment.validate_feature_whitelist(
        frame,
        run_m3_experiment.M3_COLUMNS,
        [
            *run_m3_experiment.M2_COLUMNS,
            "LoadError_lag1",
            "LoadError_mean_7d",
            "WindError_lag1",
            "WindError_mean_7d",
            "SolarError_lag1",
            "SolarError_mean_7d",
        ],
    )
    features = run_m3_experiment.baseline.extract_features(
        frame, run_m3_experiment.M3_COLUMNS
    )

    assert features.columns.tolist() == run_m3_experiment.M3_COLUMNS
    assert "price_direction" not in features
    assert "unexpected" not in features


def test_m2_and_m3_splits_have_identical_samples_and_labels() -> None:
    frame = make_contract_frame()
    m2_splits = run_m3_experiment.baseline.split_data(frame)
    m3_splits = run_m3_experiment.baseline.split_data(frame.copy())

    run_m3_experiment.assert_common_splits(m2_splits, m3_splits)

    assert len(m2_splits["test"]) == 3_456
    assert m2_splits["test"]["timestamp"].nunique() == 3_456


def test_common_split_check_rejects_label_mismatch() -> None:
    frame = make_contract_frame()
    left = run_m3_experiment.baseline.split_data(frame)
    right = run_m3_experiment.baseline.split_data(frame.copy())
    right["test"].loc[0, "price_direction"] ^= 1

    with pytest.raises(ValueError, match="samples or labels differ"):
        run_m3_experiment.assert_common_splits(left, right)


def test_arf_uses_m3_features_and_predicts_full_day_before_update() -> None:
    class EventModel:
        def __init__(self) -> None:
            self.events: list[tuple[str, list[str]]] = []

        def predict_proba_one(
            self, features: dict[str, float]
        ) -> dict[int, float]:
            self.events.append(("predict", list(features)))
            return {0: 0.4, 1: 0.6}

        def learn_one(self, features: dict[str, float], _label: int) -> None:
            self.events.append(("learn", list(features)))

    day = make_contract_frame().head(96)
    model = EventModel()
    run_m3_experiment.baseline.arf_predict_then_train(
        model, day, run_m3_experiment.M3_COLUMNS
    )

    assert [event for event, _ in model.events] == ["predict"] * 96 + [
        "learn"
    ] * 96
    assert all(columns == run_m3_experiment.M3_COLUMNS for _, columns in model.events)


def test_candidate_tie_break_uses_auc_f1_then_id() -> None:
    candidates = [
        {"candidate_id": "RF-03", "roc_auc": 0.6, "f1": 0.4},
        {"candidate_id": "RF-02", "roc_auc": 0.6, "f1": 0.5},
        {"candidate_id": "RF-01", "roc_auc": 0.6, "f1": 0.5},
        {"candidate_id": "RF-04", "roc_auc": 0.5, "f1": 0.9},
    ]

    selected = run_m3_experiment.baseline.choose_candidate(candidates)

    assert selected["candidate_id"] == "RF-01"


def write_baseline_fixture(directory: Path) -> tuple[dict[str, object], pd.DataFrame]:
    metrics: dict[str, object] = {
        "rf": {"accuracy": 0.5, "f1": 0.4, "roc_auc": 0.6},
        "arf": {"accuracy": 0.6, "f1": 0.5, "roc_auc": 0.7},
        "selected": {
            "rf": {"candidate_id": "RF-01", "params": {"max_depth": None}},
            "arf": {"candidate_id": "ARF-01", "params": {"n_models": 10}},
        },
    }
    predictions = pd.DataFrame(
        {
            "timestamp": ["2026-06-01 00:00:00", "2026-06-01 00:15:00"],
            "price_direction": [0, 1],
            "majority_prediction": [0, 0],
            "majority_probability": [0.4, 0.4],
            "rf_prediction": [0, 1],
            "rf_probability": [0.2, 0.8],
            "arf_prediction": [0, 1],
            "arf_probability": [0.3, 0.7],
        }
    )
    directory.mkdir()
    (directory / "metrics.json").write_text(
        json.dumps(metrics), encoding="utf-8"
    )
    predictions.to_csv(directory / "test_predictions.csv", index=False)
    return metrics, predictions.drop(
        columns=["majority_prediction", "majority_probability"]
    )


def test_m2_rerun_difference_is_recorded_without_stopping_m3(
    tmp_path: Path,
) -> None:
    baseline_dir = tmp_path / "baseline"
    metrics, predictions = write_baseline_fixture(baseline_dir)
    changed_metrics = json.loads(json.dumps(metrics))
    changed_metrics["rf"]["roc_auc"] = 0.61
    changed_predictions = predictions.copy()
    changed_predictions.loc[1, "arf_probability"] = 0.65

    difference = run_m3_experiment.compare_m2_rerun(
        baseline_dir, changed_metrics, changed_predictions
    )

    assert difference["status"] == "different"
    assert difference["continue_m3"] is True
    assert difference["metrics"]["rf"]["roc_auc"]["difference"] == pytest.approx(
        0.01
    )
    assert difference["predictions"]["arf_probability"]["difference_count"] == 1


def test_comparison_records_metrics_deltas_params_and_common_rows() -> None:
    m2 = {
        "rf": {"accuracy": 0.5, "f1": 0.4, "roc_auc": 0.6},
        "arf": {"accuracy": 0.6, "f1": 0.5, "roc_auc": 0.7},
        "selected": {
            "rf": {"candidate_id": "RF-01", "params": {"max_depth": None}},
            "arf": {"candidate_id": "ARF-01", "params": {"n_models": 10}},
        },
    }
    m3 = {
        "rf": {"accuracy": 0.55, "f1": 0.45, "roc_auc": 0.65},
        "arf": {"accuracy": 0.58, "f1": 0.52, "roc_auc": 0.72},
        "selected": {
            "rf": {"candidate_id": "RF-08", "params": {"max_depth": 12}},
            "arf": {"candidate_id": "ARF-02", "params": {"n_models": 10}},
        },
    }

    comparison = run_m3_experiment.build_m2_m3_comparison(m2, m3, 3_456)

    assert comparison["model"].tolist() == ["rf", "arf"]
    assert comparison["common_test_rows"].eq(3_456).all()
    assert comparison.loc[0, "delta_roc_auc"] == pytest.approx(0.05)
    assert comparison.loc[0, "m2_candidate_id"] == "RF-01"
    assert comparison.loc[0, "m3_candidate_id"] == "RF-08"
