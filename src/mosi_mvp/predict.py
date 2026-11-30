"""Inference from prepared clips or externally supplied MMSA-compatible features."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import _pool_modality, load_prepared
from .models import MODALITIES
from .train import load_checkpoint


def predict_clip(data_path, checkpoint_path, split="test", index=0, mask=(1, 1, 1), features_path=None):
    available = np.asarray(mask)
    if available.shape != (3,) or not np.isin(available, [0, 1]).all():
        raise ValueError("mask must contain three 0/1 flags in text/audio/vision order")
    data = load_prepared(data_path)
    model, checkpoint = load_checkpoint(checkpoint_path)
    result = {"model": checkpoint["method"], "seed": checkpoint["seed"], "mask": available.astype(int).tolist()}
    if features_path:
        batch = {}
        with np.load(features_path, allow_pickle=False) as external:
            for column, modality in enumerate(MODALITIES):
                dimension = checkpoint["input_dims"][modality]
                if not available[column]:
                    feature = np.zeros(dimension, dtype=np.float32)
                else:
                    if modality not in external:
                        raise ValueError(f"{modality} is marked available but absent from feature file")
                    feature = np.asarray(external[modality], dtype=np.float32)
                    if feature.ndim == 2:
                        attention_key = f"{modality}_attention_mask"
                        attention = external[attention_key][None] if attention_key in external else None
                        feature, _ = _pool_modality(feature[None], attention_mask=attention)
                        feature = feature[0]
                    if feature.shape != (dimension,) or not np.isfinite(feature).all():
                        raise ValueError(f"{modality} must be finite with shape ({dimension},) or (time,{dimension})")
                    feature = (feature - data[f"norm_{modality}_mean"]) / data[f"norm_{modality}_std"]
                batch[modality] = torch.from_numpy(feature[None].astype(np.float32))
        result["input"] = str(Path(features_path))
    else:
        if split not in {"train", "valid", "test"} or not 0 <= index < len(data[f"{split}_y"]):
            raise ValueError("Invalid split/index")
        batch = {modality: torch.from_numpy(data[f"{split}_{modality}"][index:index + 1]) for modality in MODALITIES}
        result.update({"split": split, "index": index, "id": str(data[f"{split}_id"][index]), "raw_text_reference": str(data[f"{split}_raw_text"][index]), "target_reference": float(data[f"{split}_y"][index])})
    with torch.no_grad():
        mask_tensor = torch.from_numpy(available[None].astype(bool))
        result["sentiment_score"] = float(model(batch, mask_tensor)[0])
        if hasattr(model, "attention_weights"):
            result["fusion_weights"] = {m: float(v) for m, v in zip(MODALITIES, model.attention_weights(batch, mask_tensor)[0])}
    result["fallback"] = not bool(available.any()) or (checkpoint["base_model"] in MODALITIES and not available[MODALITIES.index(checkpoint["base_model"])])
    return result
