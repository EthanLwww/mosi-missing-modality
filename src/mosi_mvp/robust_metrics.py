"""Evaluate signed MOSI scores and paired changes under the original split."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .evaluation import _vector, make_conditions, metrics


def summarize(y, pred) -> dict[str, float | int | None]:
    """Return regression metrics on all clips and binary metrics on y != 0.

    A prediction of exactly zero counts as negative. Scores are fractions,
    F1 is weighted by each true class's support, and undefined values use None.
    """
    y = _vector(y, "y")
    pred = _vector(pred, "pred")
    result = metrics(y, pred)
    result["corr"] = result.pop("pearson")
    keep = y != 0
    n = int(keep.sum())
    result.update(n_nonzero=n, acc2=None, balanced_acc2=None, f1=None)
    if n:
        true_pos = y[keep] > 0
        pred_pos = pred[keep] > 0
        # Rows are the true labels, columns the decisions, negative first.
        matrix = np.bincount(2 * true_pos + pred_pos, minlength=4).reshape(2, 2)
        support = matrix.sum(axis=1)
        correct = matrix.diagonal()
        result["acc2"] = float(correct.sum() / n)
        if support.min() > 0:
            result["balanced_acc2"] = float((correct / support).mean())
        denom = support + matrix.sum(axis=0)
        result["f1"] = float(np.dot(support, 2 * correct / np.maximum(denom, 1)) / n)
    return result


def baseline(split="test", root="results/mvp", seeds=(11, 22, 33)):
    """Load the frozen gated predictions in the requested seed order.

    Returns y, clip IDs, and an array of shape (seeds, clips) per condition.
    Check exact ID and label alignment against the new run before comparing.
    """
    if split != "test":
        raise ValueError("Only the original test predictions were archived")
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct baseline seeds")
    with np.load(Path(root) / "test_predictions.npz", allow_pickle=False) as data:
        y, ids = data["y"], data["id"]
        predictions = {
            condition: np.stack([data[f"gated__{seed}__{condition}"] for seed in seeds])
            for condition in make_conditions(len(y))
        }
    return y, ids, predictions


def paired(y, base, candidate, ids, *, n_boot=5000, seed=2026) -> dict:
    """Video-cluster bootstrap for mean per-seed candidate minus base scores.

    Both arrays have the same seed order and clip order (seeds, clips).
    IDs may be MOSI video$_$clip IDs or the video ID for each clip. Each draw
    samples whole videos uniformly with replacement, retaining paired clips
    and all seeds. Scores remain clip-weighted. Intervals reflect variation
    across videos conditional on these fitted models and missingness masks.
    """
    y = _vector(y, "y")
    base = np.asarray(base, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if (base.ndim != 2 or not base.shape[0] or base.shape[1] != y.size
            or candidate.shape != base.shape):
        raise ValueError("Expected arrays of identical shape (seeds, clips)")
    if not (np.isfinite(base).all() and np.isfinite(candidate).all()):
        raise ValueError("Predictions must be finite")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 2:
        raise ValueError("n_boot must be an integer >= 2")
    ids = np.asarray(ids, dtype=str)
    if ids.shape != y.shape:
        raise ValueError("Expected one video or clip ID per target")
    videos = [item.split("$_$", 1)[0] for item in ids]
    if any(not item.strip() for item in videos):
        raise ValueError("Missing video ID")
    groups, index = np.unique(videos, return_inverse=True)
    n_groups = len(groups)
    draws = np.random.default_rng(seed).integers(n_groups, size=(n_boot, n_groups))
    result = dict(n_videos=n_groups, n_seeds=int(base.shape[0]), n_boot=int(n_boot), seed=int(seed))

    def add_interval(name, differences, mask):
        # Acc2 and MAE are linear in per-clip contributions. Averaging the
        # differences over seeds first keeps the fitted models paired.
        totals = np.bincount(index, weights=differences.mean(axis=0) * mask)
        counts = np.bincount(index, weights=mask)
        result[name + "_delta"] = float(totals.sum() / counts.sum()) if counts.sum() else None
        denominators = counts[draws].sum(axis=1)
        valid = denominators > 0
        result[name + "_valid_draws"] = int(valid.sum())
        result[name + "_ci95"] = None
        if np.count_nonzero(counts) >= 2 and valid.sum() >= 2:
            ratios = totals[draws].sum(axis=1)[valid] / denominators[valid]
            result[name + "_ci95"] = np.quantile(ratios, [0.025, 0.975]).tolist()

    changes = ((candidate > 0) == (y > 0)).astype(float) - ((base > 0) == (y > 0))
    add_interval("acc2", changes, y != 0)
    add_interval("mae", np.abs(candidate - y) - np.abs(base - y), np.ones_like(y))
    return result
