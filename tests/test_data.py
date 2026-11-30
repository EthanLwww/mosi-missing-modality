import pickle

import numpy as np
import pytest

from mosi_mvp.data import _pool_modality, load_prepared, prepare_dataset


def test_pooling_respects_bert_mask_and_sanitizes_nonfinite():
    raw = np.array([[[1.0, 2.0], [3.0, np.inf], [100.0, 100.0]]])
    pooled, info = _pool_modality(raw, attention_mask=np.array([[1, 1, 0]]))
    np.testing.assert_allclose(pooled, [[2.0, 1.0]])
    assert info["raw_nonfinite_values_replaced"] == 1


def test_left_padding_and_invalid_lengths_fall_back_to_activity():
    raw = np.array([[[0.0], [2.0], [4.0]]])
    pooled, info = _pool_modality(raw, lengths=np.array([2]))
    np.testing.assert_allclose(pooled, [[3.0]])
    assert info["pooling_mask"] == "nonzero_frames"
    empty, _ = _pool_modality(np.zeros((1, 3, 1)))
    np.testing.assert_array_equal(empty, [[0.0]])


def _fixture_dataset():
    result = {}
    for split, values in [("train", [1.0, 3.0]), ("valid", [9.0]), ("test", [13.0])]:
        features = np.asarray(values, dtype=np.float32)[:, None, None]
        result[split] = {
            "text": features,
            "audio": features,
            "vision": features,
            "id": [f"{split}_{index}" for index in range(len(values))],
            "raw_text": ["example"] * len(values),
            "regression_labels": np.zeros(len(values), dtype=np.float32),
        }
    return result


def test_standardization_fits_training_only_and_roundtrips(tmp_path):
    source = tmp_path / "source.pkl"
    with source.open("wb") as stream:
        pickle.dump(_fixture_dataset(), stream)
    metadata = prepare_dataset(source, tmp_path / "prepared")
    arrays = load_prepared(tmp_path / "prepared")
    np.testing.assert_allclose(arrays["train_text"].ravel(), [-1.0, 1.0])
    np.testing.assert_allclose(arrays["valid_text"].ravel(), [7.0])
    np.testing.assert_allclose(arrays["test_text"].ravel(), [11.0])
    assert metadata["splits"]["train"]["n_samples"] == 2
    assert arrays["test_id"].tolist() == ["test_0"]
    assert arrays["test_raw_text"].tolist() == ["example"]


def test_duplicate_split_ids_are_rejected(tmp_path):
    data = _fixture_dataset()
    data["test"]["id"] = ["train_0"]
    source = tmp_path / "source.pkl"
    with source.open("wb") as stream:
        pickle.dump(data, stream)
    with pytest.raises(ValueError, match="overlap"):
        prepare_dataset(source, tmp_path / "prepared")
