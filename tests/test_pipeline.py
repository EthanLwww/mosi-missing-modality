"""Small real training runs guard the train/save/evaluate/inference contract."""

import json

import numpy as np
import pytest
import torch

from mosi_mvp.evaluation import make_conditions
from mosi_mvp.models import MODALITIES
from mosi_mvp.predict import predict_clip
from mosi_mvp.train import ExperimentConfig, load_checkpoint, run_experiment


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    prepared = root / "prepared"
    prepared.mkdir()
    rng = np.random.default_rng(912)
    dimensions = {"text": 8, "audio": 3, "vision": 5}
    arrays = {}
    for split, count in (("train", 24), ("valid", 8), ("test", 9)):
        raw = {name: rng.normal(1.5, 2.0, (count, dimension)).astype(np.float32) for name, dimension in dimensions.items()}
        arrays[f"{split}_y"] = np.clip(0.7 * raw["text"][:, 0] - 0.3 * raw["audio"][:, 0], -3, 3).astype(np.float32)
        arrays[f"{split}_id"] = np.array([f"{split}_{index}" for index in range(count)])
        arrays[f"{split}_raw_text"] = np.array([f"Synthetic {split} clip {index}" for index in range(count)])
        arrays.update({f"{split}_{name}": values for name, values in raw.items()})
    for name in MODALITIES:
        mean = arrays[f"train_{name}"].mean(axis=0)
        std = arrays[f"train_{name}"].std(axis=0)
        arrays[f"norm_{name}_mean"] = mean
        arrays[f"norm_{name}_std"] = std
        for split in ("train", "valid", "test"):
            arrays[f"{split}_{name}"] = ((arrays[f"{split}_{name}"] - mean) / std).astype(np.float32)
    np.savez_compressed(prepared / "pooled_features.npz", **arrays)
    (prepared / "metadata.json").write_text(json.dumps({"synthetic_test_fixture": True}), encoding="utf-8")
    config = ExperimentConfig(models=["text", "concat", "gated"], seeds=[7], hidden_dim=12, dropout=0.1, max_epochs=2, patience=2, batch_size=8, threads=1)
    output = root / "run1"
    run_experiment(prepared, output, config)
    return root, prepared, output, config, arrays


def test_pipeline_retains_sample_identity_and_identical_masks(experiment):
    _, _, output, config, arrays = experiment
    expected = make_conditions(len(arrays["test_y"]), config.test_mask_seed, config.missing_rates)
    with np.load(output / "test_masks.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["id"], arrays["test_id"])
        assert set(archive.files) == {"id", *expected}
        for condition, mask in expected.items():
            np.testing.assert_array_equal(archive[condition], mask)
    records = json.loads((output / "records.json").read_text(encoding="utf-8"))
    assert len(records) == (len(config.models) + 1) * len(expected)
    assert {record["n"] for record in records} == {len(arrays["test_y"])}
    assert {record["model"] for record in records} == {*config.models, "train_median"}
    assert {record["condition"] for record in records} == set(expected)
    assert all(np.isfinite(record["mae"]) for record in records)


def test_checkpoint_reload_reproduces_persisted_predictions(experiment):
    _, prepared, output, _, arrays = experiment
    with np.load(output / "test_predictions.npz", allow_pickle=False) as archive:
        for name in ("text", "concat", "gated"):
            checkpoint = output / "checkpoints" / f"{name}_7.pt"
            model, metadata = load_checkpoint(checkpoint)
            assert metadata["best_epoch"] in (1, 2)
            clip = predict_clip(prepared, checkpoint, split="test", index=3, mask=(1, 1, 1))
            assert clip["id"] == arrays["test_id"][3]
            assert clip["sentiment_score"] == pytest.approx(float(archive[f"{name}__7__complete"][3]), abs=1e-6)
            assert not model.training


def test_external_inference_accepts_absent_keys_only_when_masked(experiment):
    root, prepared, output, _, arrays = experiment
    checkpoint = output / "checkpoints" / "gated_7.pt"
    index = 2
    # External inputs use original pooled scale; the inference path must apply
    # the same training-only normalization as the stored feature experiment.
    original_text = arrays["test_text"][index] * arrays["norm_text_std"] + arrays["norm_text_mean"]
    partial = root / "external_text_only.npz"
    np.savez(partial, text=original_text)
    result = predict_clip(prepared, checkpoint, mask=(1, 0, 0), features_path=partial)
    model, _ = load_checkpoint(checkpoint)
    batch = {name: torch.from_numpy(arrays[f"test_{name}"][index:index + 1]) for name in MODALITIES}
    with torch.no_grad():
        expected = float(model(batch, torch.tensor([[1, 0, 0]], dtype=torch.bool))[0])
    assert result["sentiment_score"] == pytest.approx(expected, abs=1e-6)
    assert result["fusion_weights"] == {"text": 1.0, "audio": 0.0, "vision": 0.0}
    assert result["mask"] == [1, 0, 0]
    assert not result["fallback"]
    contaminated = root / "external_masked_nan.npz"
    np.savez(contaminated, text=original_text, audio=np.full(3, np.nan), vision=np.full(5, np.inf))
    ignored = predict_clip(prepared, checkpoint, mask=(1, 0, 0), features_path=contaminated)
    assert ignored["sentiment_score"] == result["sentiment_score"]
    with pytest.raises(ValueError, match="audio is marked available but absent"):
        predict_clip(prepared, checkpoint, mask=(1, 1, 0), features_path=partial)


def test_external_all_missing_uses_saved_prior(experiment):
    root, prepared, output, _, _ = experiment
    external = root / "external_empty.npz"
    np.savez(external)
    for name in ("text", "concat", "gated"):
        checkpoint = output / "checkpoints" / f"{name}_7.pt"
        result = predict_clip(prepared, checkpoint, mask=(0, 0, 0), features_path=external)
        model, _ = load_checkpoint(checkpoint)
        expected = float(3 * torch.tanh(model.prior.detach() / 3))
        assert result["sentiment_score"] == pytest.approx(expected, abs=1e-6)
        assert result["fallback"]
        if name == "gated":
            assert result["fusion_weights"] == {"text": 0.0, "audio": 0.0, "vision": 0.0}


def test_complete_training_does_not_decay_unobserved_fallback_prior(experiment):
    _, _, output, _, arrays = experiment
    expected = float(np.median(arrays["train_y"]))
    for name in ("text", "concat"):
        model, _ = load_checkpoint(output / "checkpoints" / f"{name}_7.pt")
        actual = float(3 * torch.tanh(model.prior.detach() / 3))
        assert actual == pytest.approx(expected, rel=0, abs=5e-7)


def test_fixed_seed_repeats_training_and_evaluation_exactly(experiment):
    root, prepared, output, config, _ = experiment
    repeated = root / "run2"
    run_experiment(prepared, repeated, config)
    with np.load(output / "test_predictions.npz", allow_pickle=False) as first, np.load(repeated / "test_predictions.npz", allow_pickle=False) as second:
        assert first.files == second.files
        for name in first.files:
            np.testing.assert_array_equal(first[name], second[name])
    assert json.loads((output / "records.json").read_text(encoding="utf-8")) == json.loads((repeated / "records.json").read_text(encoding="utf-8"))


def test_existing_experiment_is_preserved(experiment):
    _, prepared, output, config, _ = experiment
    with pytest.raises(FileExistsError, match="preserving existing experiment"):
        run_experiment(prepared, output, config)
