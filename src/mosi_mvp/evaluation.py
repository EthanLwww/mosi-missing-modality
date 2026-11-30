"""Deterministic missing-modality conditions and regression evaluation.

An availability mask uses columns ``text, audio, vision`` and ``True`` means
available. Random conditions share one uniform draw, giving nested masks as the
missing probability increases. All-missing samples are retained in evaluation.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping

import numpy as np


MODALITIES = ("text", "audio", "vision")


def make_conditions(
    n_samples: int,
    seed: int = 2026,
    rates: Iterable[float] = (0.1, 0.3, 0.5, 0.7),
) -> dict[str, np.ndarray]:
    """Return identical, reproducible evaluation masks for every model.

    Each random condition drops each modality independently with probability
    ``rate``. A common draw across rates reduces comparison noise; samples with
    no modalities are deliberately not redrawn or removed.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, (int, np.integer)):
        raise TypeError("n_samples must be an integer")
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    conditions = {"complete": np.ones((n_samples, 3), dtype=bool)}
    for column, modality in enumerate(MODALITIES):
        mask = np.ones((n_samples, 3), dtype=bool)
        mask[:, column] = False
        conditions[f"missing_{modality}"] = mask

    draws = np.random.default_rng(seed).random((n_samples, 3))
    for rate in rates:
        rate = float(rate)
        if not np.isfinite(rate) or not 0.0 <= rate <= 1.0:
            raise ValueError("missing rates must be finite values in [0, 1]")
        name = f"random_{rate:.1f}"
        if name in conditions:
            raise ValueError(f"rates produce a duplicate condition name: {name}")
        conditions[name] = draws >= rate
    return conditions


def _vector(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a nonempty vector or an (N, 1) array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite values")
    return array


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int | None]:
    """Compute MAE, Pearson r, RMSE and sample count without dropping samples.

    Undefined Pearson correlation (constant target/prediction or N < 2) is
    represented by ``None`` so JSON output remains standards-compliant.
    """
    target = _vector(y_true, "y_true")
    prediction = _vector(y_pred, "y_pred")
    if target.shape != prediction.shape:
        raise ValueError("y_true and y_pred must have identical sample counts")
    error = prediction - target
    centered_target = target - target.mean()
    centered_prediction = prediction - prediction.mean()
    denominator = np.linalg.norm(centered_target) * np.linalg.norm(centered_prediction)
    pearson = None
    if target.size >= 2 and np.ptp(target) > 0 and np.ptp(prediction) > 0 and denominator > 0:
        pearson = float(np.clip(np.dot(centered_target, centered_prediction) / denominator, -1.0, 1.0))
    return {
        "mae": float(np.mean(np.abs(error))),
        "pearson": pearson,
        "rmse": float(np.sqrt(np.mean(error**2))),
        "n": int(target.size),
    }


def condition_summary(conditions: Mapping[str, np.ndarray]) -> dict[str, dict]:
    """Count realised missingness, including all-missing samples, per condition."""
    result = {}
    n_samples = None
    for name, raw_mask in conditions.items():
        mask = np.asarray(raw_mask)
        if mask.dtype != np.bool_ or mask.ndim != 2 or mask.shape[1] != 3 or not mask.shape[0]:
            raise ValueError(f"{name}: expected a nonempty boolean (N, 3) availability mask")
        if n_samples is None:
            n_samples = mask.shape[0]
        if mask.shape[0] != n_samples:
            raise ValueError("all conditions must retain the same samples")
        result[name] = {
            "n": int(mask.shape[0]),
            "missing_rate": float(1.0 - mask.mean()),
            "all_missing_count": int((~mask.any(axis=1)).sum()),
            **{f"available_{modality}": int(mask[:, column].sum()) for column, modality in enumerate(MODALITIES)},
        }
    return result


def evaluate_predictions(
    y_true: np.ndarray,
    predictions: Mapping[str, Mapping[str, np.ndarray]],
    conditions: Mapping[str, np.ndarray],
) -> list[dict]:
    """Evaluate ``predictions[model][condition]`` on exactly the same N samples.

    Callers must retain dataset order. Missing/extra conditions or differing
    lengths raise an exception instead of producing incomparable table rows.
    """
    target = _vector(y_true, "y_true")
    summaries = condition_summary(conditions)
    if not summaries:
        raise ValueError("at least one condition is required")
    if any(summary["n"] != target.size for summary in summaries.values()):
        raise ValueError("condition masks and targets must have identical sample counts")
    rows = []
    for model_name, per_condition in predictions.items():
        if set(per_condition) != set(conditions):
            raise ValueError(f"{model_name}: predictions must cover exactly the supplied conditions")
        for condition_name in conditions:
            rows.append({
                "model": model_name,
                "condition": condition_name,
                **summaries[condition_name],
                **metrics(target, per_condition[condition_name]),
            })
    return rows


def summarize_runs(records: Iterable[Mapping]) -> list[dict]:
    """Summarise metric means and sample standard deviations across seeds.

    Group by model and condition. Undefined correlations are excluded only from
    the Pearson aggregate and their number is reported as ``pearson_runs``.
    """
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["model"], row["condition"])].append(row)
    result = []
    for (model, condition), group in sorted(grouped.items()):
        row = {"model": model, "condition": condition, "runs": len(group)}
        for metric in ("mae", "pearson", "rmse"):
            values = np.asarray([r[metric] for r in group if r.get(metric) is not None], dtype=float)
            if values.size and not np.isfinite(values).all():
                raise ValueError(f"{model}/{condition}: nonfinite {metric}")
            row[f"{metric}_mean"] = float(values.mean()) if values.size else None
            row[f"{metric}_std"] = float(values.std(ddof=1)) if values.size > 1 else (0.0 if values.size else None)
            row[f"{metric}_runs"] = int(values.size)
        result.append(row)
    return result
