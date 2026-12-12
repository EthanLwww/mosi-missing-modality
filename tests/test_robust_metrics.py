"""Protocol and cluster-resampling checks with synthetic clips."""

import json

import numpy as np
import pytest

from mosi_mvp.evaluation import make_conditions
from mosi_mvp.robust_metrics import baseline, paired, summarize


def test_metrics_keep_neutrals_for_regression_and_assign_zero_to_negative():
    result = summarize([-1, 1, 1, 0], [0, 0, 1, 2])
    assert result["n_nonzero"] == 3
    assert result["acc2"] == pytest.approx(2 / 3)
    assert result["balanced_acc2"] == pytest.approx(0.75)
    assert result["mae"] == 1.0
    assert result["rmse"] == pytest.approx(np.sqrt(1.5))
    assert result["corr"] == pytest.approx(np.corrcoef([-1, 1, 1, 0], [0, 0, 1, 2])[0, 1])
    assert summarize([-1, -1, -1, 1], [-1, -1, -1, -1])["f1"] == pytest.approx(0.75 * 6 / 7)
    json.dumps(result, allow_nan=False)


def test_undefined_metrics_are_explicit():
    neutral = summarize([0, 0], [1, 2])
    assert neutral["n_nonzero"] == 0
    assert neutral["mae"] == 1.5
    assert all(neutral[key] is None for key in ("corr", "acc2", "balanced_acc2", "f1"))
    single = summarize([1, 1], [1, 1])
    assert single["balanced_acc2"] is None
    assert single["f1"] == 1
    with pytest.raises(ValueError):
        summarize([1, 0], [1, np.nan])


def test_paired_matches_explicit_resampling_across_videos_not_clips():
    y = np.array([1, 1, -1, 0, -1])
    ids = ["a$_$0", "b$_$1", "a$_$2", "c$_$0", "c$_$1"]
    base = np.array([[-1, 1, 0, 3, -1], [2, 1, -2, -3, -1]])
    pred = np.array([[1, 1, 1, 2, 1], [1, 0, -1, 2, 0]])
    result = paired(y, base, pred, ids, n_boot=100, seed=4)
    assert result["n_videos"] == 3
    assert result["n_seeds"] == 2
    group = [np.array([0, 2]), np.array([1]), np.array([3, 4])]
    draws = np.random.default_rng(4).integers(3, size=(100, 3))
    for metric in ("acc2", "mae"):
        def difference(idx):
            return np.mean([
                summarize(y[idx], p[idx])[metric] - summarize(y[idx], b[idx])[metric]
                for p, b in zip(pred, base)
            ])
        actual = [difference(np.concatenate([group[i] for i in row])) for row in draws]
        assert result[metric + "_delta"] == pytest.approx(difference(np.arange(len(y))))
        np.testing.assert_allclose(result[metric + "_ci95"], np.quantile(actual, [0.025, 0.975]))
    json.dumps(result, allow_nan=False)


def test_paired_handles_neutral_clusters_and_rejects_invalid_data():
    result = paired([0, 1], [[0, 1]], [[0, 1]], ["a", "b"], n_boot=100)
    assert result["acc2_delta"] == 0 and result["acc2_ci95"] is None
    assert result["acc2_valid_draws"] < 100
    assert result["mae_ci95"] == [0.0, 0.0]
    for candidate in ([1], [[1], [1]], [[np.inf]]):
        with pytest.raises(ValueError):
            paired([1], [[1]], candidate, ["a"])
    with pytest.raises(ValueError):
        paired([1], [[1]], [[1]], [])


def test_baseline_reads_frozen_predictions_in_requested_seed_order(tmp_path):
    table = {
        f"gated__{seed}__{name}": [seed, -seed]
        for name in make_conditions(2) for seed in (11, 22)
    }
    np.savez(tmp_path / "test_predictions.npz", y=[1, -1], id=["a", "b"], **table)
    y, ids, preds = baseline(root=tmp_path, seeds=(22, 11))
    assert y.tolist() == [1, -1] and ids.tolist() == ["a", "b"]
    assert preds["missing_text"].tolist() == [[22, -22], [11, -11]]
    with pytest.raises(ValueError):
        baseline("valid", root=tmp_path)
