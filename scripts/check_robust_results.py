"""Recompute held-out scores using only the archived predictions and NumPy."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mosi_mvp.robust_metrics import baseline, summarize
from mosi_mvp.evaluation import make_conditions


def main():
    folder = ROOT / "results/robust/selected"
    old = ROOT / "results/mvp"
    y, ids, gated = baseline(root=old)
    cfg = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    if cfg["seeds"] != [11, 22, 33] or cfg["pilot"]:
        raise ValueError("Expected the final three runs")
    for file, expected in cfg["checkpoints"].items():
        if hashlib.sha256((folder / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checkpoint mismatch: {file}")
    rows = list(csv.DictReader((folder / "metrics.csv").read_text(encoding="utf-8").splitlines()))
    if len(rows) != 105 or len({(r["model"], r["condition"], r["seed"]) for r in rows}) != 105:
        raise ValueError("Incomplete or duplicate rows")
    with np.load(folder / "predictions.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(y, data["y"])
        np.testing.assert_array_equal(ids, data["id"])
        for name, mask in make_conditions(len(y), seed=2026).items():
            predictions = data["fusion__" + name]
            np.testing.assert_allclose(predictions[:, ~mask.any(axis=1)], cfg["prior"], atol=1e-6)
        for row in rows:
            model = row["model"]
            condition = row["condition"]
            series = gated[condition] if model == "gated" else data[f"{model}__{condition}"]
            seed = cfg["seeds"].index(int(row["seed"]))
            for metric, value in summarize(y, series[seed]).items():
                if value is None:
                    if row[metric]:
                        raise ValueError(f"Unexpected {metric} in {model}/{condition}")
                else:
                    np.testing.assert_allclose(float(row[metric]), value, rtol=1e-9, atol=1e-10)
        print(f"Verified {len(rows)} metric rows, {len(y)} clips, {(y != 0).sum()} non-neutral")
        for name in make_conditions(len(y), seed=2026):
            p = data["fusion__" + name]
            scores = [summarize(y, v) for v in p]
            print(f"{name:15s} Acc2 {np.mean([v['acc2'] for v in scores]):.2%} "
                  f"MAE {np.mean([v['mae'] for v in scores]):.4f}")


if __name__ == "__main__":
    main()
