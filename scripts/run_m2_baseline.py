from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from river import forest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


M2_COLUMNS = [
    "hour",
    "weekday",
    "month",
    "NetLoad",
    "AvailableThermal",
    "ReserveMargin",
]
REQUIRED_COLUMNS = ["timestamp", "date", "price_direction", *M2_COLUMNS]
SPLIT_SPECS = {
    "train": {
        "start": "2025-11-06",
        "end": "2026-04-24",
        "dates": 168,
        "rows": 16_128,
    },
    "validation": {
        "start": "2026-04-25",
        "end": "2026-05-31",
        "dates": 36,
        "rows": 3_456,
    },
    "test": {
        "start": "2026-06-01",
        "end": "2026-07-06",
        "dates": 36,
        "rows": 3_456,
    },
}
THRESHOLD = 0.5
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the phase 2 M2 RF/ARF baseline.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/market_m2_m3.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/m2_baseline"),
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.strftime(
        "%Y-%m-%d"
    )
    frame = frame.sort_values("timestamp").reset_index(drop=True)

    if frame[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Required M2 input contains missing values")
    if frame["timestamp"].duplicated().any():
        raise ValueError("Input contains duplicate timestamps")
    if not frame["price_direction"].isin([0, 1]).all():
        raise ValueError("price_direction must contain only 0 and 1")
    timestamp_dates = frame["timestamp"].dt.strftime("%Y-%m-%d")
    if not timestamp_dates.equals(frame["date"]):
        raise ValueError("date does not match timestamp")

    return frame


def split_data(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    daily_counts = frame.groupby("date", sort=True).size()
    if len(daily_counts) != 240 or not daily_counts.eq(96).all():
        raise ValueError("Expected 240 complete dates with 96 rows per date")

    dates = daily_counts.index.tolist()
    date_groups = {
        "train": dates[:168],
        "validation": dates[168:204],
        "test": dates[204:],
    }
    splits: dict[str, pd.DataFrame] = {}
    for name, split_dates in date_groups.items():
        spec = SPLIT_SPECS[name]
        if (
            len(split_dates) != spec["dates"]
            or split_dates[0] != spec["start"]
            or split_dates[-1] != spec["end"]
        ):
            raise ValueError(f"{name} date boundary does not match the phase 2 contract")
        split = frame.loc[frame["date"].isin(split_dates)].copy()
        if len(split) != spec["rows"]:
            raise ValueError(f"{name} row count does not match the phase 2 contract")
        splits[name] = split.reset_index(drop=True)
    return splits


def extract_features(
    frame: pd.DataFrame, feature_columns: list[str] | None = None
) -> pd.DataFrame:
    columns = M2_COLUMNS if feature_columns is None else feature_columns
    return frame.loc[:, columns].copy()


def classification_metrics(y_true: Any, probabilities: Any) -> dict[str, float]:
    probabilities_array = np.asarray(probabilities, dtype=float)
    predictions = (probabilities_array >= THRESHOLD).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities_array)),
    }


def predict_rf_frozen(
    model: RandomForestClassifier, features: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)
    return predictions, probabilities


def arf_pretrain(
    model: forest.ARFClassifier,
    frame: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> None:
    records = extract_features(frame, feature_columns).to_dict(orient="records")
    labels = frame["price_direction"].astype(int).tolist()
    for features, label in zip(records, labels, strict=True):
        model.learn_one(features, label)


def arf_predict_then_train(
    model: forest.ARFClassifier,
    frame: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities: list[float] = []
    for _, day in frame.groupby("date", sort=True):
        records = extract_features(day, feature_columns).to_dict(orient="records")
        labels = day["price_direction"].astype(int).tolist()

        day_probabilities = [
            float(model.predict_proba_one(features).get(1, 0.0))
            for features in records
        ]
        probabilities.extend(day_probabilities)

        for features, label in zip(records, labels, strict=True):
            model.learn_one(features, label)

    probabilities_array = np.asarray(probabilities, dtype=float)
    predictions = (probabilities_array >= THRESHOLD).astype(int)
    return predictions, probabilities_array


def rf_candidates() -> list[tuple[str, dict[str, Any]]]:
    candidates = []
    for number, values in enumerate(
        product([None, 12], [1, 5], ["sqrt", 0.5]), start=1
    ):
        max_depth, min_samples_leaf, max_features = values
        candidates.append(
            (
                f"RF-{number:02d}",
                {
                    "n_estimators": 300,
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "max_features": max_features,
                    "random_state": SEED,
                },
            )
        )
    return candidates


def arf_candidates() -> list[tuple[str, dict[str, int]]]:
    return [
        (
            f"ARF-{number:02d}",
            {"n_models": n_models, "grace_period": grace_period, "seed": SEED},
        )
        for number, (n_models, grace_period) in enumerate(
            product([10, 20], [50, 100]), start=1
        )
    ]


def choose_candidate(results: list[dict[str, Any]]) -> dict[str, Any]:
    return min(
        results,
        key=lambda row: (-row["roc_auc"], -row["f1"], row["candidate_id"]),
    )


def select_rf(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    x_train = extract_features(train, feature_columns)
    y_train = train["price_direction"].astype(int)
    x_validation = extract_features(validation, feature_columns)
    y_validation = validation["price_direction"].astype(int)
    results = []

    for candidate_id, params in rf_candidates():
        print(f"Evaluating {candidate_id}", flush=True)
        model = RandomForestClassifier(**params, n_jobs=-1)
        model.fit(x_train, y_train)
        _, probabilities = predict_rf_frozen(model, x_validation)
        metrics = classification_metrics(y_validation, probabilities)
        results.append(
            {
                "model": "rf",
                "candidate_id": candidate_id,
                "params": params,
                **metrics,
            }
        )

    selected = choose_candidate(results)
    return selected, results


def select_arf(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    y_validation = validation["price_direction"].astype(int)
    results = []

    for candidate_id, params in arf_candidates():
        print(f"Evaluating {candidate_id}", flush=True)
        model = forest.ARFClassifier(**params)
        arf_pretrain(model, train, feature_columns)
        _, probabilities = arf_predict_then_train(
            model, validation, feature_columns
        )
        metrics = classification_metrics(y_validation, probabilities)
        results.append(
            {
                "model": "arf",
                "candidate_id": candidate_id,
                "params": params,
                **metrics,
            }
        )

    selected = choose_candidate(results)
    return selected, results


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run_experiment(input_path: Path, output_dir: Path) -> None:
    input_path = input_path.resolve()
    output_dir = output_dir.resolve()
    frame = load_data(input_path)
    splits = split_data(frame)
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]
    train_validation = pd.concat([train, validation], ignore_index=True)

    selected_rf, rf_results = select_rf(train, validation)
    selected_arf, arf_results = select_arf(train, validation)

    print("Training final models", flush=True)
    positive_probability = float(train_validation["price_direction"].mean())
    majority_probabilities = np.full(len(test), positive_probability)
    majority_predictions = (majority_probabilities >= THRESHOLD).astype(int)

    final_rf = RandomForestClassifier(**selected_rf["params"], n_jobs=-1)
    final_rf.fit(
        extract_features(train_validation),
        train_validation["price_direction"].astype(int),
    )
    rf_predictions, rf_probabilities = predict_rf_frozen(
        final_rf, extract_features(test)
    )

    final_arf = forest.ARFClassifier(**selected_arf["params"])
    arf_pretrain(final_arf, train_validation)
    arf_predictions, arf_probabilities = arf_predict_then_train(final_arf, test)

    y_test = test["price_direction"].astype(int).to_numpy()
    metrics = {
        "majority": classification_metrics(y_test, majority_probabilities),
        "rf": classification_metrics(y_test, rf_probabilities),
        "arf": classification_metrics(y_test, arf_probabilities),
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

    output_dir.mkdir(parents=True, exist_ok=True)
    split_payload = {
        "input": str(input_path),
        "input_sha256": sha256_file(input_path),
        "total_rows": len(frame),
        "total_dates": int(frame["date"].nunique()),
        "rows_per_date": 96,
        "splits": {
            name: {
                "start": split["date"].iloc[0],
                "end": split["date"].iloc[-1],
                "dates": int(split["date"].nunique()),
                "rows": len(split),
            }
            for name, split in splits.items()
        },
    }
    write_json(output_dir / "split.json", split_payload)

    selection_rows = []
    selected_ids = {selected_rf["candidate_id"], selected_arf["candidate_id"]}
    for row in [*rf_results, *arf_results]:
        selection_rows.append(
            {
                "model": row["model"],
                "candidate_id": row["candidate_id"],
                "params": json.dumps(row["params"], ensure_ascii=False, sort_keys=True),
                "accuracy": row["accuracy"],
                "f1": row["f1"],
                "roc_auc": row["roc_auc"],
                "selected": row["candidate_id"] in selected_ids,
            }
        )
    pd.DataFrame(selection_rows).to_csv(
        output_dir / "selection_results.csv", index=False
    )

    predictions = pd.DataFrame(
        {
            "timestamp": test["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "price_direction": y_test,
            "majority_prediction": majority_predictions,
            "majority_probability": majority_probabilities,
            "rf_prediction": rf_predictions,
            "rf_probability": rf_probabilities,
            "arf_prediction": arf_predictions,
            "arf_probability": arf_probabilities,
        }
    )
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    write_json(output_dir / "metrics.json", metrics)
    write_json(
        output_dir / "run_manifest.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "dependencies": {
                package: version(package)
                for package in ["numpy", "pandas", "scikit-learn", "river"]
            },
            "seed": SEED,
            "threshold": THRESHOLD,
            "features": M2_COLUMNS,
            "input": str(input_path),
            "output": str(output_dir),
            "protocol": {
                "split": "chronological complete dates 70/15/15",
                "rf_test": "frozen",
                "arf_validation_test": "daily test-then-train",
            },
        },
    )
    print(f"Artifacts written to {output_dir}", flush=True)


def main() -> None:
    args = parse_args()
    run_experiment(args.input, args.output)


if __name__ == "__main__":
    main()
