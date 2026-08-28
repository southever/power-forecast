import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).parents[1] / "scripts" / "freeze_results.py"
SPEC = importlib.util.spec_from_file_location("freeze_results", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
freeze_results = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(freeze_results)


def test_freeze_outputs_are_reproducible_and_aligned(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "frozen"
    freeze_results.build_outputs(root, output)

    metrics = pd.read_csv(output / "final_metrics.csv")
    differences = pd.read_csv(output / "descriptive_differences.csv")
    roc = pd.read_csv(output / "roc_predictions.csv")
    claims = pd.read_csv(output / "claim_evidence.csv")
    assert metrics["model"].tolist() == ["majority", "M2-RF", "M2-ARF", "M3-RF", "M3-ARF"]
    assert len(metrics) == 5
    assert len(differences) == 24
    assert len(roc) == 3456
    assert len(roc["timestamp"].unique()) == 3456
    assert len(claims) == 15
    assert (roc[[c for c in roc if c.endswith("_probability")]].max() <= 1).all()
    assert (roc[[c for c in roc if c.endswith("_probability")]].min() >= 0).all()
    assert (output / "evidence_manifest.json").exists()
    assert (output / "README.md").exists()
