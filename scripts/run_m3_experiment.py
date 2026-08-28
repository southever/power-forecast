from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from river import forest
from sklearn.ensemble import RandomForestClassifier


BASELINE_SCRIPT = Path(__file__).with_name("run_m2_baseline.py")
BASELINE_SPEC = importlib.util.spec_from_file_location(
    "run_m2_baseline_for_m3", BASELINE_SCRIPT
)
if BASELINE_SPEC is None or BASELINE_SPEC.loader is None:
    raise ImportError(f"Cannot load phase 2 module from {BASELINE_SCRIPT}")
baseline = importlib.util.module_from_spec(BASELINE_SPEC)
BASELINE_SPEC.loader.exec_module(baseline)


M2_COLUMNS = list(baseline.M2_COLUMNS)
HISTORICAL_ERROR_COLUMNS = [
    "LoadError_lag1",
    "LoadError_mean_7d",
    "WindError_lag1",
    "WindError_mean_7d",
    "SolarError_lag1",
    "SolarError_mean_7d",
]
M3_COLUMNS = [*M2_COLUMNS, *HISTORICAL_ERROR_COLUMNS]
IDENTIFIER_COLUMNS = ["timestamp", "date", "price_direction"]
ARTIFACT_NAMES = [
    "split.json",
    "selection_results.csv",
    "test_predictions.csv",
    "metrics.json",
    "run_manifest.json",
]
COMPARISON_TOLERANCE = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the phase 3 paired M2/M3 historical-error experiment."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/market_m2_m3.csv"),
    )
    parser.add_argument(
        "--m2-output",
        type=Path,
        default=Path("artifacts/m2_baseline_rerun"),
    )
    parser.add_argument(
        "--m3-output",
        type=Path,
        default=Path("artifacts/m3_historical_error"),
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("artifacts/m2_baseline"),
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/2026-08-28-m3-historical-error"),
    )
    return parser.parse_args()


def load_phase3_data(path: Path) -> pd.DataFrame:
    frame = baseline.load_data(path)
    missing = [column for column in M3_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required M3 columns: {missing}")
    if frame[M3_COLUMNS].isna().any().any():
        raise ValueError("Required M3 input contains missing values")
    return frame


def validate_feature_whitelist(
    frame: pd.DataFrame, feature_columns: list[str], expected: list[str]
) -> None:
    if feature_columns != expected:
        raise ValueError(
            f"Feature whitelist does not match contract: {feature_columns}"
        )
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Feature whitelist columns are missing: {missing}")
    extracted = baseline.extract_features(frame, feature_columns)
    if extracted.columns.tolist() != expected:
        raise ValueError("Extracted feature order does not match whitelist")
    if extracted.isna().any().any():
        raise ValueError("Feature whitelist contains missing values")


def assert_common_splits(
    left: dict[str, pd.DataFrame], right: dict[str, pd.DataFrame]
) -> None:
    if left.keys() != right.keys():
        raise ValueError("M2 and M3 split names differ")
    for name in left:
        left_keys = left[name][["timestamp", "date", "price_direction"]].reset_index(
            drop=True
        )
        right_keys = right[name][
            ["timestamp", "date", "price_direction"]
        ].reset_index(drop=True)
        if not left_keys.equals(right_keys):
            raise ValueError(f"M2 and M3 {name} samples or labels differ")


def artifact_hashes(directory: Path) -> dict[str, str]:
    missing = [name for name in ARTIFACT_NAMES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing artifacts in {directory}: {missing}")
    return {
        name: baseline.sha256_file(directory / name) for name in ARTIFACT_NAMES
    }


def write_selection_results(
    path: Path,
    rf_results: list[dict[str, Any]],
    arf_results: list[dict[str, Any]],
    selected_rf: dict[str, Any],
    selected_arf: dict[str, Any],
) -> None:
    selected_ids = {selected_rf["candidate_id"], selected_arf["candidate_id"]}
    rows = []
    for row in [*rf_results, *arf_results]:
        rows.append(
            {
                "model": row["model"],
                "candidate_id": row["candidate_id"],
                "params": json.dumps(
                    row["params"], ensure_ascii=False, sort_keys=True
                ),
                "accuracy": row["accuracy"],
                "f1": row["f1"],
                "roc_auc": row["roc_auc"],
                "selected": row["candidate_id"] in selected_ids,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def run_feature_set(
    name: str,
    input_path: Path,
    frame: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    feature_columns: list[str],
    output_dir: Path,
) -> dict[str, Any]:
    print(f"Running {name} candidate selection", flush=True)
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]
    train_validation = pd.concat([train, validation], ignore_index=True)

    selected_rf, rf_results = baseline.select_rf(
        train, validation, feature_columns
    )
    selected_arf, arf_results = baseline.select_arf(
        train, validation, feature_columns
    )

    print(f"Training final {name} models", flush=True)
    final_rf = RandomForestClassifier(**selected_rf["params"], n_jobs=-1)
    final_rf.fit(
        baseline.extract_features(train_validation, feature_columns),
        train_validation["price_direction"].astype(int),
    )
    rf_predictions, rf_probabilities = baseline.predict_rf_frozen(
        final_rf, baseline.extract_features(test, feature_columns)
    )

    final_arf = forest.ARFClassifier(**selected_arf["params"])
    baseline.arf_pretrain(final_arf, train_validation, feature_columns)
    arf_predictions, arf_probabilities = baseline.arf_predict_then_train(
        final_arf, test, feature_columns
    )

    y_test = test["price_direction"].astype(int).to_numpy()
    metrics = {
        "rf": baseline.classification_metrics(y_test, rf_probabilities),
        "arf": baseline.classification_metrics(y_test, arf_probabilities),
        "selected": {
            "rf": {
                "candidate_id": selected_rf["candidate_id"],
                "params": selected_rf["params"],
            },
            "arf": {
                "candidate_id": selected_arf["candidate_id"],
                "params": selected_arf["params"],
            },
        },
    }

    predictions = pd.DataFrame(
        {
            "timestamp": test["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "price_direction": y_test,
            "rf_prediction": rf_predictions,
            "rf_probability": rf_probabilities,
            "arf_prediction": arf_predictions,
            "arf_probability": arf_probabilities,
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    baseline.write_json(
        output_dir / "split.json",
        {
            "input": str(input_path),
            "input_sha256": baseline.sha256_file(input_path),
            "feature_set": name,
            "features": feature_columns,
            "total_rows": len(frame),
            "total_dates": int(frame["date"].nunique()),
            "rows_per_date": 96,
            "common_test_rows": len(test),
            "splits": {
                split_name: {
                    "start": split["date"].iloc[0],
                    "end": split["date"].iloc[-1],
                    "dates": int(split["date"].nunique()),
                    "rows": len(split),
                }
                for split_name, split in splits.items()
            },
        },
    )
    write_selection_results(
        output_dir / "selection_results.csv",
        rf_results,
        arf_results,
        selected_rf,
        selected_arf,
    )
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    baseline.write_json(output_dir / "metrics.json", metrics)
    baseline.write_json(
        output_dir / "run_manifest.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "feature_set": name,
            "python": platform.python_version(),
            "dependencies": {
                package: version(package)
                for package in ["numpy", "pandas", "scikit-learn", "river"]
            },
            "seed": baseline.SEED,
            "threshold": baseline.THRESHOLD,
            "features": feature_columns,
            "input": str(input_path),
            "output": str(output_dir),
            "protocol": {
                "split": "chronological complete dates 70/15/15",
                "selection": "validation roc_auc, f1, candidate_id",
                "rf_test": "frozen",
                "arf_validation_test": "daily 96 predictions then daily update",
            },
        },
    )
    return {"metrics": metrics, "predictions": predictions}


def _difference_examples(
    timestamps: pd.Series,
    baseline_values: pd.Series,
    rerun_values: pd.Series,
    difference_mask: np.ndarray,
    limit: int = 10,
) -> list[dict[str, Any]]:
    examples = []
    indices = np.flatnonzero(difference_mask)[:limit]
    for index in indices:
        examples.append(
            {
                "timestamp": str(timestamps.iloc[index]),
                "baseline": baseline_values.iloc[index].item()
                if hasattr(baseline_values.iloc[index], "item")
                else baseline_values.iloc[index],
                "rerun": rerun_values.iloc[index].item()
                if hasattr(rerun_values.iloc[index], "item")
                else rerun_values.iloc[index],
            }
        )
    return examples


def compare_m2_rerun(
    baseline_dir: Path,
    rerun_metrics: dict[str, Any],
    rerun_predictions: pd.DataFrame,
    tolerance: float = COMPARISON_TOLERANCE,
) -> dict[str, Any]:
    baseline_metrics = json.loads(
        (baseline_dir / "metrics.json").read_text(encoding="utf-8")
    )
    baseline_predictions = pd.read_csv(baseline_dir / "test_predictions.csv")
    baseline_subset = baseline_predictions[
        [
            "timestamp",
            "price_direction",
            "rf_prediction",
            "rf_probability",
            "arf_prediction",
            "arf_probability",
        ]
    ].reset_index(drop=True)
    rerun_subset = rerun_predictions.reset_index(drop=True)

    same_rows = len(baseline_subset) == len(rerun_subset)
    comparable_rows = min(len(baseline_subset), len(rerun_subset))
    baseline_common = baseline_subset.iloc[:comparable_rows]
    rerun_common = rerun_subset.iloc[:comparable_rows]
    timestamps_equal = same_rows and baseline_subset["timestamp"].equals(
        rerun_subset["timestamp"]
    )
    labels_equal = same_rows and baseline_subset["price_direction"].equals(
        rerun_subset["price_direction"]
    )

    selected: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    prediction_differences: dict[str, Any] = {}
    has_differences = not (same_rows and timestamps_equal and labels_equal)

    for model in ["rf", "arf"]:
        baseline_selected = baseline_metrics["selected"][model]
        rerun_selected = rerun_metrics["selected"][model]
        selected_equal = baseline_selected == rerun_selected
        selected[model] = {
            "equal": selected_equal,
            "baseline": baseline_selected,
            "rerun": rerun_selected,
        }
        has_differences = has_differences or not selected_equal

        metrics[model] = {}
        for metric in ["accuracy", "f1", "roc_auc"]:
            baseline_value = float(baseline_metrics[model][metric])
            rerun_value = float(rerun_metrics[model][metric])
            difference = rerun_value - baseline_value
            equal = abs(difference) <= tolerance
            metrics[model][metric] = {
                "baseline": baseline_value,
                "rerun": rerun_value,
                "difference": difference,
                "equal_within_tolerance": equal,
            }
            has_differences = has_differences or not equal

        for suffix in ["prediction", "probability"]:
            column = f"{model}_{suffix}"
            left = baseline_common[column]
            right = rerun_common[column]
            if suffix == "probability":
                absolute = np.abs(
                    left.to_numpy(dtype=float) - right.to_numpy(dtype=float)
                )
                mask = absolute > tolerance
                max_absolute = float(absolute.max()) if len(absolute) else 0.0
            else:
                mask = left.to_numpy() != right.to_numpy()
                max_absolute = None
            difference_count = int(np.count_nonzero(mask))
            prediction_differences[column] = {
                "difference_count": difference_count,
                "max_absolute_difference": max_absolute,
                "examples": _difference_examples(
                    baseline_common["timestamp"], left, right, mask
                ),
            }
            has_differences = has_differences or difference_count > 0

    return {
        "status": "different" if has_differences else "identical",
        "tolerance": tolerance,
        "baseline_directory": str(baseline_dir),
        "rows": {
            "baseline": len(baseline_subset),
            "rerun": len(rerun_subset),
            "common_compared": comparable_rows,
            "same_row_count": same_rows,
        },
        "timestamp_sequence_equal": timestamps_equal,
        "labels_equal": labels_equal,
        "selected": selected,
        "metrics": metrics,
        "predictions": prediction_differences,
        "continue_m3": True,
    }


def build_m2_m3_comparison(
    m2_metrics: dict[str, Any],
    m3_metrics: dict[str, Any],
    common_test_rows: int,
) -> pd.DataFrame:
    rows = []
    for model in ["rf", "arf"]:
        row: dict[str, Any] = {
            "model": model,
            "common_test_rows": common_test_rows,
            "m2_candidate_id": m2_metrics["selected"][model]["candidate_id"],
            "m2_params": json.dumps(
                m2_metrics["selected"][model]["params"],
                ensure_ascii=False,
                sort_keys=True,
            ),
            "m3_candidate_id": m3_metrics["selected"][model]["candidate_id"],
            "m3_params": json.dumps(
                m3_metrics["selected"][model]["params"],
                ensure_ascii=False,
                sort_keys=True,
            ),
        }
        for metric in ["accuracy", "f1", "roc_auc"]:
            m2_value = float(m2_metrics[model][metric])
            m3_value = float(m3_metrics[model][metric])
            row[f"m2_{metric}"] = m2_value
            row[f"m3_{metric}"] = m3_value
            row[f"delta_{metric}"] = m3_value - m2_value
        rows.append(row)
    return pd.DataFrame(rows)


def write_results_readme(
    path: Path,
    input_path: Path,
    m2_output: Path,
    m3_output: Path,
    comparison: pd.DataFrame,
    rerun_difference: dict[str, Any],
) -> None:
    lines = [
        "# 阶段 3：M3 历史误差实验结果记录",
        "",
        "## 1. 范围与方法",
        "",
        "本次实验同期重跑 M2，并在完全相同的 Train/Validation/Test 时间戳、标签、候选网格、0.5 阈值和评价口径下运行 M3。M3 只在 M2 六列基础上加入六列严格滞后的负荷、风电和光伏历史预测误差。",
        "",
        f"- 输入：`{input_path}`",
        f"- 输入 SHA-256：`{baseline.sha256_file(input_path)}`",
        "- Train：2025-11-06 至 2026-04-24，16,128 行",
        "- Validation：2026-04-25 至 2026-05-31，3,456 行",
        "- Test：2026-06-01 至 2026-07-06，3,456 行",
        "- RF：Test 期间冻结",
        "- ARF：每日先预测全部 96 行，再使用当日标签更新",
        "- 选型：Validation ROC-AUC、F1、候选编号",
        "",
        "## 2. M2 重跑核对",
        "",
        f"M2 重跑与阶段 2 保存结果的核对状态为 `{rerun_difference['status']}`。详细的参数、逐样本预测、概率和指标差异保存在 `m2_rerun_difference.json`。该核对不覆盖阶段 2 原始产物，检测到差异也不会自动中止 M3。",
        "",
        "## 3. M2/M3 Test 描述性比较",
        "",
        "| 模型 | M2 Accuracy | M3 Accuracy | 差值 | M2 F1 | M3 F1 | 差值 | M2 ROC-AUC | M3 ROC-AUC | 差值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in comparison.to_dict(orient="records"):
        lines.append(
            "| {model} | {m2_accuracy:.6f} | {m3_accuracy:.6f} | {delta_accuracy:+.6f} | "
            "{m2_f1:.6f} | {m3_f1:.6f} | {delta_f1:+.6f} | "
            "{m2_roc_auc:.6f} | {m3_roc_auc:.6f} | {delta_roc_auc:+.6f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "主要比较量是同模型的 ROC-AUC 差值，F1 和 Accuracy 差值用于补充描述。这些数值只反映本次固定 Test 时间段，不设改进门槛，不进行显著性检验，也不用于声明稳定优势或因果关系。",
            "",
            "## 4. 产物位置",
            "",
            f"- M2 同期重跑：`{m2_output}`",
            f"- M3 历史误差：`{m3_output}`",
            "- 机器可读比较：`m2_m3_comparison.csv`",
            "- M2 重跑差异：`m2_rerun_difference.json`",
            "- 文件哈希与运行环境：`evidence_manifest.json`",
            "",
            "## 5. 解释边界",
            "",
            "本阶段没有特征消融、阈值搜索、重采样、置信区间、显著性检验或第二环境复现。总体研究结论留到阶段 4。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evidence_entry(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": baseline.sha256_file(path),
    }


def write_evidence_manifest(
    path: Path,
    input_path: Path,
    baseline_dir: Path,
    m2_output: Path,
    m3_output: Path,
    result_files: list[Path],
) -> None:
    files = [input_path]
    files.extend(baseline_dir / name for name in ARTIFACT_NAMES)
    files.extend(m2_output / name for name in ARTIFACT_NAMES)
    files.extend(m3_output / name for name in ARTIFACT_NAMES)
    files.extend(result_files)
    source_candidates = [
        Path("scripts/run_m2_baseline.py").resolve(),
        Path("scripts/run_m3_experiment.py").resolve(),
        Path("tests/test_preprocess_data.py").resolve(),
        Path("tests/test_m2_baseline.py").resolve(),
        Path("tests/test_m3_experiment.py").resolve(),
    ]
    files.extend(candidate for candidate in source_candidates if candidate.is_file())
    baseline.write_json(
        path,
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "environment": {
                "os": platform.system(),
                "python_executable": sys.executable,
                "python": platform.python_version(),
                "dependencies": {
                    package: version(package)
                    for package in [
                        "numpy",
                        "pandas",
                        "scikit-learn",
                        "river",
                        "pytest",
                    ]
                },
            },
            "files": [evidence_entry(file) for file in files],
        },
    )


def run_experiment(
    input_path: Path,
    m2_output: Path,
    m3_output: Path,
    baseline_dir: Path,
    results_dir: Path,
) -> None:
    input_path = input_path.resolve()
    m2_output = m2_output.resolve()
    m3_output = m3_output.resolve()
    baseline_dir = baseline_dir.resolve()
    results_dir = results_dir.resolve()

    original_baseline_hashes = artifact_hashes(baseline_dir)
    frame = load_phase3_data(input_path)
    validate_feature_whitelist(frame, M2_COLUMNS, M2_COLUMNS)
    validate_feature_whitelist(frame, M3_COLUMNS, M3_COLUMNS)
    m2_splits = baseline.split_data(frame)
    m3_splits = baseline.split_data(frame)
    assert_common_splits(m2_splits, m3_splits)

    m2_result = run_feature_set(
        "m2", input_path, frame, m2_splits, M2_COLUMNS, m2_output
    )
    m3_result = run_feature_set(
        "m3", input_path, frame, m3_splits, M3_COLUMNS, m3_output
    )
    if artifact_hashes(baseline_dir) != original_baseline_hashes:
        raise RuntimeError("Phase 2 baseline artifacts were modified")

    results_dir.mkdir(parents=True, exist_ok=True)
    rerun_difference = compare_m2_rerun(
        baseline_dir, m2_result["metrics"], m2_result["predictions"]
    )
    difference_path = results_dir / "m2_rerun_difference.json"
    baseline.write_json(difference_path, rerun_difference)

    comparison = build_m2_m3_comparison(
        m2_result["metrics"],
        m3_result["metrics"],
        len(m2_result["predictions"]),
    )
    comparison_path = results_dir / "m2_m3_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    readme_path = results_dir / "README.md"
    write_results_readme(
        readme_path,
        input_path,
        m2_output,
        m3_output,
        comparison,
        rerun_difference,
    )
    write_evidence_manifest(
        results_dir / "evidence_manifest.json",
        input_path,
        baseline_dir,
        m2_output,
        m3_output,
        [readme_path, comparison_path, difference_path],
    )
    print(f"Results written to {results_dir}", flush=True)


def main() -> None:
    args = parse_args()
    run_experiment(
        args.input,
        args.m2_output,
        args.m3_output,
        args.baseline,
        args.results,
    )


if __name__ == "__main__":
    main()
