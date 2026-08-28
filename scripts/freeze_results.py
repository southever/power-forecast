"""Read-only aggregation of the locked Phase 2/3 test predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


EXPECTED_ROWS = 3456
THRESHOLD = 0.5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_predictions(root: Path) -> tuple[pd.DataFrame, dict[str, Path]]:
    files = {
        "m2": root / "artifacts/m2_baseline/test_predictions.csv",
        "m2_rerun": root / "artifacts/m2_baseline_rerun/test_predictions.csv",
        "m3": root / "artifacts/m3_historical_error/test_predictions.csv",
    }
    frames = {name: pd.read_csv(path) for name, path in files.items()}
    required = {"timestamp", "price_direction"}
    for name, frame in frames.items():
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} missing columns: {sorted(missing)}")
        if len(frame) != EXPECTED_ROWS:
            raise ValueError(f"{name} has {len(frame)} rows, expected {EXPECTED_ROWS}")
    base = frames["m2"]["timestamp"].astype(str)
    labels = frames["m2"]["price_direction"]
    for name, frame in frames.items():
        if not frame["timestamp"].astype(str).equals(base):
            raise ValueError(f"{name} timestamps differ from m2")
        if not frame["price_direction"].equals(labels):
            raise ValueError(f"{name} labels differ from m2")
    if not (
        frames["m2_rerun"][["rf_probability", "arf_probability"]]
        .sub(frames["m2"][["rf_probability", "arf_probability"]])
        .abs()
        .max()
        .max()
        <= 1e-12
    ):
        raise ValueError("m2 rerun predictions differ from the locked m2 predictions")

    result = pd.DataFrame(
        {
            "timestamp": base,
            "price_direction": labels.astype(int),
            "majority_prediction": frames["m2"]["majority_prediction"].astype(int),
            "majority_probability": frames["m2"]["majority_probability"].astype(float),
            "m2_rf_prediction": frames["m2"]["rf_prediction"].astype(int),
            "m2_rf_probability": frames["m2"]["rf_probability"].astype(float),
            "m2_arf_prediction": frames["m2"]["arf_prediction"].astype(int),
            "m2_arf_probability": frames["m2"]["arf_probability"].astype(float),
            "m3_rf_prediction": frames["m3"]["rf_prediction"].astype(int),
            "m3_rf_probability": frames["m3"]["rf_probability"].astype(float),
            "m3_arf_prediction": frames["m3"]["arf_prediction"].astype(int),
            "m3_arf_probability": frames["m3"]["arf_probability"].astype(float),
        }
    )
    return result, files


def metrics(labels: pd.Series, predictions: pd.Series, probabilities: pd.Series) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }


def build_outputs(root: Path, output: Path) -> None:
    data, input_files = load_predictions(root)
    output.mkdir(parents=True, exist_ok=True)
    labels = data["price_direction"]
    specs = [
        ("majority", "M2", "baseline", "majority_prediction", "majority_probability"),
        ("M2-RF", "M2", "RF", "m2_rf_prediction", "m2_rf_probability"),
        ("M2-ARF", "M2", "ARF", "m2_arf_prediction", "m2_arf_probability"),
        ("M3-RF", "M3", "RF", "m3_rf_prediction", "m3_rf_probability"),
        ("M3-ARF", "M3", "ARF", "m3_arf_prediction", "m3_arf_probability"),
    ]
    rows = []
    values: dict[str, dict[str, float]] = {}
    for name, feature_set, model_type, pred, prob in specs:
        values[name] = metrics(labels, data[pred], data[prob])
        rows.append({"model": name, "feature_set": feature_set, "model_type": model_type,
                     "n_test": len(data), **values[name], "source": str(input_files["m2" if feature_set == "M2" else "m3"])})
    pd.DataFrame(rows).to_csv(output / "final_metrics.csv", index=False, float_format="%.15g")

    differences = []
    for minuend, subtrahend in [("M3-RF", "M2-RF"), ("M3-ARF", "M2-ARF"),
                                ("M2-ARF", "M2-RF"), ("M3-ARF", "M3-RF")]:
        for metric in ("accuracy", "f1", "roc_auc"):
            differences.append({"comparison": f"{minuend} - {subtrahend}", "minuend": minuend,
                                "subtrahend": subtrahend, "metric": metric,
                                "difference": values[minuend][metric] - values[subtrahend][metric]})
    for name in ("M2-RF", "M2-ARF", "M3-RF", "M3-ARF"):
        for metric in ("accuracy", "f1", "roc_auc"):
            differences.append({"comparison": f"{name} - majority", "minuend": name,
                                "subtrahend": "majority", "metric": metric,
                                "difference": values[name][metric] - values["majority"][metric]})
    pd.DataFrame(differences).to_csv(output / "descriptive_differences.csv", index=False, float_format="%.15g")

    roc = data[["timestamp", "price_direction", "m2_rf_probability", "m2_arf_probability",
                "m3_rf_probability", "m3_arf_probability"]].rename(columns={
                    "m2_rf_probability": "M2-RF_probability", "m2_arf_probability": "M2-ARF_probability",
                    "m3_rf_probability": "M3-RF_probability", "m3_arf_probability": "M3-ARF_probability"})
    roc.to_csv(output / "roc_predictions.csv", index=False, float_format="%.15g")

    claims = []
    for row in rows:
        for metric in ("accuracy", "f1", "roc_auc"):
            claims.append({"claim_id": f"{row['model']}_{metric}", "claim_type": "metric",
                           "model": row["model"], "metric": metric, "value": row[metric],
                           "evidence_file": "final_metrics.csv", "evidence_column": metric,
                           "allowed_wording": "fixed Test sample descriptive result"})
    pd.DataFrame(claims).to_csv(output / "claim_evidence.csv", index=False, float_format="%.15g")

    all_files = list(input_files.values()) + [output / name for name in
        ("final_metrics.csv", "descriptive_differences.csv", "roc_predictions.csv", "claim_evidence.csv")]
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "threshold": THRESHOLD,
                "common_test_rows": EXPECTED_ROWS, "inputs_and_outputs": [
                    {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in all_files]}
    (output / "evidence_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# 阶段 4 冻结结果\n\n本目录由 `scripts/freeze_results.py` 只读汇总阶段 2、3 的逐样本 Test 产物生成。"
        "共同 Test 固定为 3,456 行，阈值为 0.5。脚本不训练、选型、调阈值或修改既有 artifacts。\n\n"
        "复核：`python scripts/freeze_results.py --root . --output results/2026-08-28-results-paper/frozen`\n",
        encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.root / "results/2026-08-28-results-paper/frozen"
    build_outputs(args.root, output)


if __name__ == "__main__":
    main()
