"""The final scoring stage is exercised on synthetic scores only."""
import json

import numpy as np
import pytest
import torch

from mosi_mvp.av_ridge import RidgeAV
from mosi_mvp.evaluation import make_conditions
from mosi_mvp.robust import SEEDS, infer, inputs
from mosi_mvp.robust_run import (all_conditions, evaluate, fingerprint,
                                  restore, save_state, select)
from mosi_mvp import robust_run


def synthetic(n, tag):
    rng = np.random.default_rng(n)
    y = rng.choice([-2., -1., 0., 1., 2.], size=n).astype("f")
    data = dict(y=y, id=np.array([f"{tag}{i//10}$_${i}" for i in range(n)]))
    for name, d in (("a", 5), ("v", 20)):
        data[name] = rng.normal(size=(n, 17, d)).astype("f")
    for name in robust_run.ENCODERS:
        data[name + "_logit"] = (y[:, None] + rng.normal(size=(n, 1))).astype("f")
        data[name] = rng.normal(size=(n, 3)).astype("f")
    data["bert"] = rng.normal(size=(n, 3)).astype("f")
    return data


def test_ridge_video_offsets_and_roundtrip(tmp_path):
    d = synthetic(40, "a")
    a, v = inputs(d, d, "ridge", "cpu")
    y = torch.tensor(d["y"])
    g = torch.arange(len(y)) // 10
    model = RidgeAV(5, 20).fit(a, v, y, g)
    shifted = RidgeAV(5, 20).fit(a, v, y + 3. * g, g)
    torch.testing.assert_close(shifted.vw, model.vw)
    pred = infer(model, (a, v), "ridge")
    masked = torch.tensor([[0, 1]]).repeat(len(a), 1)
    torch.testing.assert_close(model(a * float("nan"), v, masked), torch.from_numpy(pred[2]))
    path = tmp_path / "params.npz"
    save_state(model, path)
    recovered = restore(path, (a, v), "ridge", "cpu")
    np.testing.assert_array_equal(infer(recovered, (a, v), "ridge"), pred)


def test_all_missing_has_train_prior_and_ablations_match():
    r = np.random.default_rng(11)
    n = 128
    av = r.normal(size=(3, 3, n))
    lang = r.normal(size=(3, n))
    preds = all_conditions(lang, av, .3, .2, 2025)
    for k, m in make_conditions(n, 2025).items():
        for model, allow in (("fusion", [1, 1, 1]), ("text_only", [1, 0, 0]), ("av_only", [0, 1, 1])):
            invisible = ~np.logical_and(m, allow).any(1)
            np.testing.assert_allclose(preds[model][k][:, invisible], .2)
    np.testing.assert_array_equal(preds["fusion"]["text_only"], preds["text_only"]["complete"])
    np.testing.assert_array_equal(preds["fusion"]["missing_text"], preds["av_only"]["complete"])


def test_pilot_cannot_touch_test(tmp_path):
    (tmp_path / "selection.json").write_text(json.dumps({"pilot": True}))
    with pytest.raises(ValueError, match="three-seed"):
        evaluate("unavailable", tmp_path, "cpu", "unavailable")


def test_named_splits_and_frozen_evaluation(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    synthetic_sets = {k: synthetic(n, k) for k, n in [("train", 1284), ("valid", 229), ("test", 686)]}
    calls = []

    def read(folder, name, encoders):
        calls.append(name)
        return synthetic_sets[name]

    monkeypatch.setattr(robust_run, "load_split", read)
    monkeypatch.setattr(robust_run, "AV_VARIANTS", ("ridge",))
    monkeypatch.setattr(robust_run, "TEXT_VARIANTS", ("margins",))
    job = tmp_path / "fit"
    selected = select(None, job, "cpu")
    assert calls == ["train", "valid"]
    assert selected["train_hash"] == fingerprint(synthetic_sets["train"])
    assert selected["prior"] == np.median(synthetic_sets["train"]["y"])
    checkpoint = job / "ridge_11.npz"
    original = checkpoint.read_bytes()
    checkpoint.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        evaluate(None, job, "cpu", tmp_path)
    assert "test" not in calls
    checkpoint.write_bytes(original)
    mock = synthetic_sets["test"]
    fake = {f"gated__{s}__{k}": mock["y"] for s in SEEDS for k in make_conditions(686)}
    np.savez(tmp_path / "test_predictions.npz", **fake, id=mock["id"], y=mock["y"])
    summary = evaluate(None, job, "cpu", tmp_path)
    assert calls.count("test") == 1
    assert summary["n"] == 686 and (job / "ROBUST_REPORT.md").is_file()
    with pytest.raises(FileExistsError):
        evaluate(None, job, "cpu", tmp_path)


@pytest.mark.parametrize("mode", ["residual", "uncertain"])
def test_residual_confidence_and_masking(mode):
    from mosi_mvp.robust import fuse

    lang = np.array([1.5, .25, np.nan, np.nan])
    av = np.array([[.75, -.5, -.3, np.nan], [np.nan]*4, [np.nan]*4])
    m = [[1, 1, 1], [1, 1, 1], [0, 1, 1], [0, 0, 0]]
    pred = fuse(lang, av, m, 1, .2, mode)
    expected = [2.25, -.25] if mode == "residual" else [1.5, -.125]
    np.testing.assert_allclose(pred, expected + [-.3, .2])
