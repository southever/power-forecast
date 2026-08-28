from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


SCRIPT = Path(__file__).parents[1] / "scripts" / "preprocess_data.py"
SPEC = importlib.util.spec_from_file_location("preprocess_data", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
preprocess_data = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preprocess_data)


def make_frame(days: int = 10) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01", periods=days * 96, freq="15min")
    day_number = pd.Series((timestamps.normalize() - timestamps[0]).days, dtype=float)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "日前电价-统一结算点": 100.0,
            "实时电价-统一结算点": 101.0,
            "总负荷预测": 1000.0,
            "风力出力预测": 100.0,
            "光伏出力预测": 50.0,
            "煤电可用容量": 900.0,
            "燃机可用容量": 200.0,
            "系统实际负荷": 1000.0 + day_number,
            "风电实时出力": 100.0 + day_number * 2,
            "光伏实时出力": 50.0 + day_number * 3,
        }
    )


def test_generates_label_m2_and_m3_without_missing_values() -> None:
    output, summary = preprocess_data.prepare_frame(make_frame(), 15)

    assert len(output) == 3 * 96
    assert not output.isna().any().any()
    assert output["price_direction"].eq(1).all()
    assert output["NetLoad"].eq(850.0).all()
    assert output["AvailableThermal"].eq(1100.0).all()
    assert output["ReserveMargin"].eq(250.0).all()
    assert output.iloc[0]["LoadError_lag1"] == 6.0
    assert output.iloc[0]["LoadError_mean_7d"] == 3.0
    assert summary["dates"] == 3


def test_target_day_actual_values_do_not_affect_same_day_m3() -> None:
    original = make_frame()
    changed = original.copy()
    target_day = changed["timestamp"].dt.normalize().max()
    changed.loc[
        changed["timestamp"].dt.normalize().eq(target_day),
        ["系统实际负荷", "风电实时出力", "光伏实时出力"],
    ] += 10000.0

    original_output, _ = preprocess_data.prepare_frame(original, 15)
    changed_output, _ = preprocess_data.prepare_frame(changed, 15)
    original_last = original_output.loc[original_output["date"] == "2026-01-10"]
    changed_last = changed_output.loc[changed_output["date"] == "2026-01-10"]

    pd.testing.assert_frame_equal(
        original_last[list(preprocess_data.M3_COLUMNS)].reset_index(drop=True),
        changed_last[list(preprocess_data.M3_COLUMNS)].reset_index(drop=True),
    )


def test_missing_m2_day_is_removed_without_imputation() -> None:
    frame = make_frame()
    missing_day = frame["timestamp"].dt.normalize().eq(pd.Timestamp("2026-01-09"))
    frame.loc[missing_day, "煤电可用容量"] = None

    output, summary = preprocess_data.prepare_frame(frame, 15)

    assert "2026-01-09" not in set(output["date"])
    assert "2026-01-10" in set(output["date"])
    assert summary["cleaning"]["target_dates_missing_label_or_m2"] == ["2026-01-09"]
