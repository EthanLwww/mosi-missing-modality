"""Synthetic protocol checks. No corpus, downloaded weights or GPU required."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mosi_mvp import robust, robust_data


@pytest.mark.parametrize("alpha", [0.0, 0.4, 1.0])
def test_route_all_eight_masks_with_unavailable_predictions_nan(alpha):
    mask = np.array([
        [1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 0, 0],
        [0, 1, 1], [0, 1, 0], [0, 0, 1], [0, 0, 0],
    ])
    language = np.where(mask[:, 0], 2., np.nan)
    av = np.full((3, 8), np.nan)
    av[0, [0, 4]], av[1, [1, 5]], av[2, [2, 6]] = -1., 1., -2.
    prior = np.mean([-2., -1., 0., 2.])
    expected = [2 - 3 * alpha, 2 - alpha / 2, 2 - 2 * alpha, 2, -1, 1, -2, -0.25]
    result = robust.fuse(language, av, mask, alpha, prior)
    np.testing.assert_allclose(result, expected, atol=1e-6)
    assert result.dtype == np.float32


def test_fusion_shape_range_and_clipping():
    language, av, mask = [9, -9], np.zeros((3, 2)), np.ones((2, 3))
    np.testing.assert_array_equal(robust.fuse(language, av, mask, 0, 0), [3., -3.])
    for alpha in (np.nan, -0.1, 1.1):
        with pytest.raises(ValueError):
            robust.fuse(language, av, mask, alpha, 0)
    for wrong_av, wrong_mask in ((av.T, mask), (av, mask.T)):
        with pytest.raises(ValueError):
            robust.fuse(language, wrong_av, wrong_mask, 0.1, 0)


def test_standardization_uses_train_only_and_keeps_logit_zero():
    # Means 4, 7 and population standard deviations 2, 0.
    train = np.array([[2., 7.], [6., 7.]])
    other = np.array([[4., 8.], [0., 0.], [999., -999.]])
    x = robust.standardize({"bert": train}, {"bert": other}, "bert")
    np.testing.assert_array_equal(x, [[0., 1.], [-2., -5.], [5., -5.]])
    assert x.dtype == np.float32
    z = robust.standardize({"sst_logit": train}, {"sst_logit": other}, "sst_logit")
    np.testing.assert_array_equal(z, [[2., 5.], [0., 0.], [5., -5.]])
    with pytest.raises(ValueError, match="Nonfinite"):
        robust.standardize({"a": train}, {"a": np.full_like(train, np.nan)}, "a")


def test_video_split_isolation_and_training_pairs():
    # Interleaved videos. The 1.0 threshold includes the boundary but not 0.5.
    train = dict(id=["a$_$0", "b$_$0", "a$_$1", "b$_$1", "a$_$2"],
                 y=np.array([-1., 2., 0., -2., 0.5]))
    assert robust_data.video_codes(train["id"]).tolist() == ["a", "b", "a", "b", "a"]
    robust_data.validate_splits([train, {"id": ["c$_$0"]}])
    for ids in ([], ["c$_$0", "c$_$0"], ["a$_$99"]):
        with pytest.raises(ValueError):
            robust_data.validate_splits([train, {"id": ids}])
    i, j = robust.within_video_pairs(train, "cpu")
    assert sorted(zip(i.tolist(), j.tolist())) == [(1, 3), (2, 0), (4, 0)]
    with pytest.raises(ValueError, match="No within-video"):
        robust.within_video_pairs(dict(id=["a$_$0", "b$_$1"], y=np.array([-3., 3.])), "cpu")


def test_objective_neutral_labels_only_contribute_to_regression():
    pred = torch.tensor([[1., -1., 2.], [-1., 1., 2.]])
    loss = robust.objective(pred, torch.tensor([1., -1., 0.]))
    np.testing.assert_allclose(loss.numpy(), [
        2/3 + 0.6*np.logaddexp(0, -1.5), 2 + 0.6*np.logaddexp(0, 1.5)
    ], rtol=1e-6)
    torch.testing.assert_close(robust.objective(pred, torch.zeros(3)), pred.abs().mean(1))


def test_rank_loss_uses_training_video_order_and_correct_direction(monkeypatch):
    rng = np.random.default_rng(42)
    train = dict(id=["a$_$0", "a$_$1", "b$_$0", "b$_$1"],
                 a=rng.normal(size=(4, 17, 5)), v=rng.normal(size=(4, 17, 20)),
                 y=np.array([1., -1., -2., 1.], dtype="f"))
    # No text, label-derived features or validation IDs are needed by the AV branch.
    valid = dict(a=rng.normal(size=(2, 17, 5)), v=rng.normal(size=(2, 17, 20)),
                 y=np.array([-1., 1.], dtype="f"))
    scores = robust.av_scores
    recorded = []

    def record(model, features):
        pred = scores(model, features)
        if model.training:
            recorded.append(pred.detach().clone())
        return pred

    monkeypatch.setattr(robust, "av_scores", record)
    model, best, history = robust.fit(train, valid, "temporal_rank", 11, "cpu", epochs=1)
    assert len(recorded) == len(history) == 1
    p = recorded[0]
    base = robust.objective(p, torch.from_numpy(train["y"])) @ torch.tensor([.5, .25, .25])
    # The loss rises when a less-positive clip outranks its same-video counterpart.
    deviations = (p[:, [1, 2]] - p[:, [0, 3]]).numpy()
    expected = base.item() + .8 * np.logaddexp(0., deviations).mean()
    assert best["train_loss"] == pytest.approx(expected, rel=1e-6)
    x = robust.inputs(train, valid, "temporal_rank", "cpu")
    preds = robust.infer(model, x, "temporal_rank")
    assert not model.training and preds.shape == (3, 2)
    for row, mask in enumerate(([1, 1], [1, 0], [0, 1])):
        with torch.no_grad():
            expected_scores = model(*x, torch.tensor([mask, mask])).numpy()
        np.testing.assert_allclose(preds[row], expected_scores, atol=1e-6)


def test_text_normalization_and_frozen_encoder_restore_clip_order():
    assert robust_data.normalize_text("  I  CANT\n say it Isnt   fun  ") == "i can't say it isn't fun"
    assert robust_data.normalize_text("WONT wait for a plant") == "won't wait for a plant"
    assert robust_data.normalize_text(" i don't ") == "i don't"

    class Batch(dict):
        def to(self, device):
            return self

    def tokenize(texts, **kwargs):
        return Batch(values=torch.tensor([float(t[0]) for t in texts]))

    def frozen(values, **kwargs):
        assert not torch.is_grad_enabled()
        first_token = values[:, None, None]
        # The neutral logit and final hidden layer must not enter these features.
        return SimpleNamespace(
            logits=torch.stack((-values, values * 100, values), dim=1),
            hidden_states=(first_token, first_token * 99),
        )

    margin, hidden = robust_data.encode(["3long", "2", "1mid", "4"], frozen, tokenize, "cpu", 2)
    np.testing.assert_array_equal(margin, [6, 4, 2, 8])
    np.testing.assert_array_equal(hidden, [[3], [2], [1], [4]])


def test_validation_labels_cannot_change_one_epoch_text_update():
    # Fix the epoch count to one so there is no checkpoint selection effect.
    train = {"y": np.array([-2., -1., 1., 2.], dtype="f")}
    valid = {"y": np.array([-2., 2.], dtype="f")}
    for name in robust.ENCODERS:
        train[name + "_logit"] = np.array([[-3.], [-1.], [1.], [3.]])
        valid[name + "_logit"] = np.array([[-1.], [1.]])
    first, a, _ = robust.fit(train, valid, "margins", 11, "cpu", epochs=1)
    second, b, _ = robust.fit(train, dict(valid, y=-valid["y"]), "margins", 11, "cpu", epochs=1)
    assert a["validation"]["acc2"] != b["validation"]["acc2"]
    assert a["train_loss"] == b["train_loss"]
    for name, param in first.state_dict().items():
        torch.testing.assert_close(param, second.state_dict()[name], atol=0, rtol=0)


def test_reject_unverified_data_and_misordered_encoder_cache(tmp_path):
    path = tmp_path / "synthetic.pkl"
    path.write_bytes(b"not a pickle")
    with pytest.raises(ValueError, match="Unverified"):
        robust_data.prepare(path, tmp_path, ["train"], [], tmp_path, "cpu", 2)
    ids = ["a$_$1", "b$_$1"]
    np.savez(tmp_path / "train.npz", id=ids, y=[1, -1])
    np.savez(tmp_path / "train_sst.npz", id=ids[::-1], margin=[1, -1], hidden=[[1], [-1]])
    with pytest.raises(ValueError, match="clip order"):
        robust_data.load_split(tmp_path, "train", ["sst"])
