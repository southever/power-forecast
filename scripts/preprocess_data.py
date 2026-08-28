from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


SHEET_NAME = "Sheet1"
TIMESTAMP = "timestamp"
DA_PRICE = "日前电价-统一结算点"
RT_PRICE = "实时电价-统一结算点"
LOAD_FORECAST = "总负荷预测"
WIND_FORECAST = "风力出力预测"
SOLAR_FORECAST = "光伏出力预测"
COAL_AVAILABLE = "煤电可用容量"
GAS_AVAILABLE = "燃机可用容量"
LOAD_ACTUAL = "系统实际负荷"
WIND_ACTUAL = "风电实时出力"
SOLAR_ACTUAL = "光伏实时出力"

TARGET_COLUMNS = (
    DA_PRICE,
    RT_PRICE,
    LOAD_FORECAST,
    WIND_FORECAST,
    SOLAR_FORECAST,
    COAL_AVAILABLE,
    GAS_AVAILABLE,
)
HISTORY_COLUMNS = (
    LOAD_FORECAST,
    WIND_FORECAST,
    SOLAR_FORECAST,
    LOAD_ACTUAL,
    WIND_ACTUAL,
    SOLAR_ACTUAL,
)
REQUIRED_COLUMNS = (TIMESTAMP, *dict.fromkeys((*TARGET_COLUMNS, *HISTORY_COLUMNS)))
NUMERIC_COLUMNS = REQUIRED_COLUMNS[1:]

M2_COLUMNS = (
    "hour",
    "weekday",
    "month",
    "NetLoad",
    "AvailableThermal",
    "ReserveMargin",
)
M3_COLUMNS = (
    "LoadError_lag1",
    "LoadError_mean_7d",
    "WindError_lag1",
    "WindError_mean_7d",
    "SolarError_lag1",
    "SolarError_mean_7d",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="清洗数据并生成 DA-RT 方向标签、M2 指标和无泄漏 M3 指标。"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/market_data_0728.xlsx"),
        help="只读输入 Excel 路径。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/market_m2_m3.csv"),
        help="处理后 CSV 路径。",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/processed/preprocessing_summary.json"),
        help="预处理摘要 JSON 路径。",
    )
    parser.add_argument(
        "--interval-minutes",
        type=int,
        default=15,
        help="预期时间间隔，默认 15 分钟。",
    )
    return parser.parse_args()


def parse_timestamps(values: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_datetime(
            values, unit="D", origin="1899-12-30", errors="coerce"
        )
    return pd.to_datetime(values, errors="coerce")


def expected_offsets(interval_minutes: int) -> pd.TimedeltaIndex:
    if interval_minutes <= 0 or 1440 % interval_minutes != 0:
        raise ValueError("interval-minutes 必须是 1440 的正整数因子。")
    return pd.timedelta_range(
        start="0min",
        periods=1440 // interval_minutes,
        freq=f"{interval_minutes}min",
    )


def complete_dates(
    frame: pd.DataFrame, interval_minutes: int
) -> tuple[pd.DatetimeIndex, list[str]]:
    offsets = expected_offsets(interval_minutes)
    valid_dates: list[pd.Timestamp] = []
    incomplete_dates: list[str] = []

    for date, group in frame.groupby("_date", sort=True):
        actual_offsets = pd.TimedeltaIndex(
            group[TIMESTAMP].sort_values().to_numpy() - date.to_datetime64()
        )
        if len(actual_offsets) == len(offsets) and actual_offsets.equals(offsets):
            valid_dates.append(date)
        else:
            incomplete_dates.append(date.strftime("%Y-%m-%d"))

    return pd.DatetimeIndex(valid_dates), incomplete_dates


def dates_without_missing_values(
    frame: pd.DataFrame,
    candidate_dates: pd.DatetimeIndex,
    columns: tuple[str, ...],
) -> pd.DatetimeIndex:
    candidates = frame.loc[frame["_date"].isin(candidate_dates)]
    valid = candidates.groupby("_date", sort=True)[list(columns)].apply(
        lambda group: bool(group.notna().all().all())
    )
    return pd.DatetimeIndex(valid.index[valid])


def build_daily_m3_features(
    frame: pd.DataFrame, history_dates: pd.DatetimeIndex
) -> pd.DataFrame:
    history = frame.loc[frame["_date"].isin(history_dates)].copy()
    history["LoadError"] = history[LOAD_ACTUAL] - history[LOAD_FORECAST]
    history["WindError"] = history[WIND_ACTUAL] - history[WIND_FORECAST]
    history["SolarError"] = history[SOLAR_ACTUAL] - history[SOLAR_FORECAST]

    daily_errors = history.groupby("_date", sort=True)[
        ["LoadError", "WindError", "SolarError"]
    ].mean()
    if frame.empty:
        return pd.DataFrame(columns=M3_COLUMNS)

    calendar = pd.date_range(frame["_date"].min(), frame["_date"].max(), freq="D")
    daily_errors = daily_errors.reindex(calendar)

    features = pd.DataFrame(index=calendar)
    for source in ("LoadError", "WindError", "SolarError"):
        prefix = source.removesuffix("Error")
        prior_errors = daily_errors[source].shift(1)
        features[f"{prefix}Error_lag1"] = prior_errors
        features[f"{prefix}Error_mean_7d"] = prior_errors.rolling(
            window=7, min_periods=7
        ).mean()
    features.index.name = "_date"
    return features


def prepare_frame(
    source: pd.DataFrame, interval_minutes: int
) -> tuple[pd.DataFrame, dict]:
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in source]
    if missing_columns:
        raise ValueError(f"Sheet1 缺少必需列：{missing_columns}")

    raw_rows = len(source)
    raw = source.loc[:, list(REQUIRED_COLUMNS)].copy()
    raw[TIMESTAMP] = parse_timestamps(raw[TIMESTAMP])
    invalid_timestamp_rows = int(raw[TIMESTAMP].isna().sum())
    raw = raw.loc[raw[TIMESTAMP].notna()].copy()

    duplicate_mask = raw[TIMESTAMP].duplicated(keep=False)
    duplicate_timestamp_rows = int(duplicate_mask.sum())
    raw = raw.loc[~duplicate_mask].copy()

    raw_missing_values: dict[str, int] = {}
    non_numeric_values: dict[str, int] = {}
    for column in NUMERIC_COLUMNS:
        original = raw[column]
        converted = pd.to_numeric(original, errors="coerce")
        raw_missing_values[column] = int(original.isna().sum())
        non_numeric_values[column] = int((original.notna() & converted.isna()).sum())
        raw[column] = converted

    raw = raw.sort_values(TIMESTAMP, kind="stable").reset_index(drop=True)
    raw["_date"] = raw[TIMESTAMP].dt.normalize()
    structural_dates, incomplete_source_dates = complete_dates(raw, interval_minutes)
    target_dates = dates_without_missing_values(raw, structural_dates, TARGET_COLUMNS)
    history_dates = dates_without_missing_values(raw, structural_dates, HISTORY_COLUMNS)

    daily_m3 = build_daily_m3_features(raw, history_dates)
    m3_dates = pd.DatetimeIndex(daily_m3.dropna().index)
    retained_dates = target_dates.intersection(m3_dates).sort_values()
    if retained_dates.empty:
        raise ValueError("清洗后没有同时满足标签、M2 和 M3 历史窗口的数据。")

    cleaned = raw.loc[raw["_date"].isin(retained_dates)].copy()
    cleaned = cleaned.merge(
        daily_m3.reset_index(), on="_date", how="left", validate="many_to_one"
    )
    output = pd.DataFrame(
        {
            "timestamp": cleaned[TIMESTAMP],
            "date": cleaned["_date"].dt.strftime("%Y-%m-%d"),
            "price_direction": (cleaned[RT_PRICE] > cleaned[DA_PRICE]).astype("int8"),
            "hour": cleaned[TIMESTAMP].dt.hour.astype("int8"),
            "weekday": cleaned[TIMESTAMP].dt.weekday.astype("int8"),
            "month": cleaned[TIMESTAMP].dt.month.astype("int8"),
            "NetLoad": cleaned[LOAD_FORECAST]
            - cleaned[WIND_FORECAST]
            - cleaned[SOLAR_FORECAST],
            "AvailableThermal": cleaned[COAL_AVAILABLE] + cleaned[GAS_AVAILABLE],
        }
    )
    output["ReserveMargin"] = output["AvailableThermal"] - output["NetLoad"]
    for column in M3_COLUMNS:
        output[column] = cleaned[column]
    output["timestamp"] = output["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    if output.isna().any().any():
        raise AssertionError("内部错误：输出仍存在缺失值。")
    if output["timestamp"].duplicated().any():
        raise AssertionError("内部错误：输出仍存在重复 timestamp。")

    counts = output["price_direction"].value_counts().sort_index()
    target_missing_dates = structural_dates.difference(target_dates)
    history_missing_dates = structural_dates.difference(history_dates)
    no_m3_history_dates = target_dates.difference(m3_dates)
    summary = {
        "raw_rows": int(raw_rows),
        "rows": int(len(output)),
        "dates": int(output["date"].nunique()),
        "start": output["timestamp"].iloc[0],
        "end": output["timestamp"].iloc[-1],
        "interval_minutes": interval_minutes,
        "expected_rows_per_date": 1440 // interval_minutes,
        "cleaning": {
            "policy": "不插值；删除无效 timestamp、全部重复 timestamp 和不满足完整性要求的日期",
            "invalid_timestamp_rows": invalid_timestamp_rows,
            "duplicate_timestamp_rows": duplicate_timestamp_rows,
            "raw_missing_values": {
                key: value for key, value in raw_missing_values.items() if value
            },
            "non_numeric_values": {
                key: value for key, value in non_numeric_values.items() if value
            },
            "incomplete_source_dates": incomplete_source_dates,
            "target_dates_missing_label_or_m2": [
                date.strftime("%Y-%m-%d") for date in target_missing_dates
            ],
            "history_dates_missing_error_inputs": [
                date.strftime("%Y-%m-%d") for date in history_missing_dates
            ],
            "target_dates_without_7_day_m3_history": [
                date.strftime("%Y-%m-%d") for date in no_m3_history_dates
            ],
        },
        "label_definition": "price_direction = 1 if RT > DA else 0",
        "label_counts": {str(key): int(value) for key, value in counts.items()},
        "weekday_definition": "Monday=0, Sunday=6",
        "m2_columns": list(M2_COLUMNS),
        "m3_columns": list(M3_COLUMNS),
        "m3_definition": (
            "先按完整历史日计算 Actual-Forecast 日均误差；lag1 和 7 日均值"
            "均在整体滞后一天后生成，只使用 d < D 的数据"
        ),
    }
    return output, summary


def prepare(input_path: Path, interval_minutes: int) -> tuple[pd.DataFrame, dict]:
    if not input_path.is_file():
        raise FileNotFoundError(f"找不到输入文件：{input_path}")

    raw = pd.read_excel(input_path, sheet_name=SHEET_NAME, engine="openpyxl")
    output, summary = prepare_frame(raw, interval_minutes)
    summary = {"input": str(input_path), "sheet": SHEET_NAME, **summary}
    return output, summary


def write_outputs(
    output: pd.DataFrame, summary: dict, output_path: Path, summary_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, encoding="utf-8-sig")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    output, summary = prepare(args.input, args.interval_minutes)
    write_outputs(output, summary, args.output, args.summary)
    print(f"已写入 {args.output}（{len(output)} 行）")
    print(f"已写入 {args.summary}")


if __name__ == "__main__":
    main()
