"""Prepare fixed-split MMSA features without fitting anything on held-out data.

Only unpickle feature files from a trusted source. The project's downloader checks
the author's published SHA-256 before this module is called.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

MODALITIES = ("text", "audio", "vision")
SPLITS = ("train", "valid", "test")
MMSA_ALIGNED_SHA256 = "d3994fd25681f9c7ad6e9c6596a6fe9b4beb85ff7d478ba978b124139002e5f9"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pool_modality(
    features: np.ndarray,
    *,
    attention_mask: np.ndarray | None = None,
    lengths: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Temporal mean, excluding padding and replacing nonfinite values by zero.

    Attention masks take precedence. Declared lengths are used only if they are
    valid and all activity is inside the implied prefix. This avoids silently
    using unaligned lengths or a prefix mask on features with left padding.
    Otherwise all-zero frames identify padding; an empty sequence maps to zero.
    """
    original = np.asarray(features)
    if original.ndim != 3:
        raise ValueError(f"Expected (samples, time, features), got {original.shape}")
    nonfinite = int(np.count_nonzero(~np.isfinite(original)))
    clean = np.nan_to_num(original, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    n, steps, dimensions = clean.shape
    active = np.any(clean != 0, axis=-1)
    mask = active
    mask_source = "nonzero_frames"
    if attention_mask is not None:
        attention = np.asarray(attention_mask)
        if attention.shape != (n, steps) or not np.isfinite(attention).all():
            raise ValueError("Attention mask must be finite with shape (samples, time)")
        mask = attention > 0
        mask_source = "bert_attention_mask_including_special_tokens"
    elif lengths is not None:
        declared = np.asarray(lengths).reshape(-1)
        valid = (
            declared.shape == (n,)
            and np.isfinite(declared).all()
            and np.equal(declared, np.floor(declared)).all()
            and np.all((declared >= 0) & (declared <= steps))
        )
        if valid:
            prefix = np.arange(steps)[None, :] < declared[:, None]
            if not np.any(active & ~prefix):
                mask = prefix
                mask_source = "declared_prefix_lengths"
    counts = mask.sum(axis=1)
    pooled = (clean * mask[..., None]).sum(axis=1) / np.maximum(counts[:, None], 1)
    pooled = pooled.astype(np.float32)
    if not np.isfinite(pooled).all():
        raise ValueError("Pooling produced nonfinite features")
    return pooled, {
        "raw_shape": list(original.shape),
        "pooled_dimension": int(dimensions),
        "raw_nonfinite_values_replaced": nonfinite,
        "pooling_mask": mask_source,
        "empty_sequences": int(np.count_nonzero(counts == 0)),
    }


def _canonical_id(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, (list, tuple, np.ndarray)):
        return "$_$".join(_canonical_id(item) for item in np.asarray(value).reshape(-1))
    return str(value)


def prepare_dataset(input_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Write pooled_features.npz and metadata.json for the existing three splits.

    The pickle must contain MMSA's train/valid/test dictionaries. Split membership
    is retained, labels are regression scores, and normalization uses training
    examples exclusively. No test or validation statistics affect preprocessing.
    """
    input_path, output_dir = Path(input_path), Path(output_dir)
    feature_sha256 = sha256_file(input_path)
    with input_path.open("rb") as stream:
        raw = pickle.load(stream)
    arrays: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {
        "source_file": input_path.name,
        "feature_sha256": feature_sha256,
        "matches_mmsa_published_aligned_50_sha256": feature_sha256 == MMSA_ALIGNED_SHA256,
        "source": "https://github.com/thuiar/MMSA#2-datasets",
        "text_feature_provenance": "MMSA pre-extracted BERT features (frozen; no BERT fine-tuning)",
        "modality_order": list(MODALITIES),
        "normalization": "Per-feature training-only mean and population standard deviation; std < 1e-6 replaced with 1",
        "pooling": "Temporal masked mean; BERT attention includes special tokens; nonfinite feature values become zero",
        "splits": {},
    }
    for split in SPLITS:
        if split not in raw:
            raise ValueError(f"Missing required official split: {split}")
        data = raw[split]
        y = np.asarray(data["regression_labels"], dtype=np.float32).reshape(-1)
        if y.size == 0 or not np.isfinite(y).all() or np.any(np.abs(y) > 3.00001):
            raise ValueError(f"Invalid sentiment scores in {split}: expected finite [-3, 3]")
        ids = np.asarray([_canonical_id(value) for value in data["id"]], dtype=str)
        if ids.shape != y.shape or len(set(ids.tolist())) != len(y):
            raise ValueError(f"Duplicate IDs or ID/label count mismatch in {split}")
        text = data.get("raw_text", [""] * len(y))
        raw_text = np.asarray([str(value) for value in text], dtype=str).reshape(-1)
        if raw_text.shape != y.shape:
            raise ValueError(f"Text/label count mismatch in {split}")
        arrays[f"{split}_y"] = y
        arrays[f"{split}_id"] = ids
        arrays[f"{split}_raw_text"] = raw_text
        split_metadata: dict[str, Any] = {"n_samples": len(y), "modalities": {}}
        for modality in MODALITIES:
            features = np.asarray(data[modality])
            if features.shape[0] != len(y):
                raise ValueError(f"{split}/{modality} sample count does not match labels")
            attention = None
            if modality == "text" and "text_bert" in data:
                bert = np.asarray(data["text_bert"])
                if bert.ndim == 3 and bert.shape[:2] == (len(y), 3) and bert.shape[2] == features.shape[1]:
                    attention = bert[:, 1, :]
            pooled, pool_info = _pool_modality(
                features,
                attention_mask=attention,
                lengths=data.get(f"{modality}_lengths") if modality != "text" else None,
            )
            arrays[f"{split}_{modality}"] = pooled
            split_metadata["modalities"][modality] = pool_info
        metadata["splits"][split] = split_metadata
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            overlap = set(arrays[f"{left}_id"].tolist()) & set(arrays[f"{right}_id"].tolist())
            if overlap:
                raise ValueError(f"Sample IDs overlap between {left} and {right}")
    dimensions: dict[str, int] = {}
    for modality in MODALITIES:
        train = arrays[f"train_{modality}"]
        mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = train.std(axis=0, dtype=np.float64).astype(np.float32)
        std[std < 1e-6] = 1.0
        arrays[f"norm_{modality}_mean"] = mean
        arrays[f"norm_{modality}_std"] = std
        dimensions[modality] = int(train.shape[1])
        for split in SPLITS:
            pooled = arrays[f"{split}_{modality}"]
            if pooled.shape[1] != dimensions[modality]:
                raise ValueError(f"Feature dimensions differ across splits for {modality}")
            arrays[f"{split}_{modality}"] = ((pooled - mean) / std).astype(np.float32)
    metadata["input_dims"] = dimensions
    metadata["id_overlap_check"] = "passed: no sample ID shared between train/valid/test"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "pooled_features.npz", **arrays)
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def load_prepared(path: str | Path) -> dict[str, np.ndarray]:
    """Read the non-pickle prepared NPZ into a regular dictionary."""
    path = Path(path)
    if path.is_dir():
        path /= "pooled_features.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}
