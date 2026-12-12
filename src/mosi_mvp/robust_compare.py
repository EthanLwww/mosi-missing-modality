"""Compare the pilot to the same seed of the original model on validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .evaluation import make_conditions
from .robust import ENCODERS, infer, inputs
from .robust_data import load_split, validate_splits
from .robust_metrics import paired, summarize
from .robust_run import all_conditions, fingerprint, restore, save_json
from .train import load_checkpoint, predict_conditions


def compare(data, pilot, base):
    pilot = Path(pilot)
    cfg = json.loads((pilot / "selection.json").read_text(encoding="utf8"))
    if not cfg["pilot"] or cfg["seeds"] != [11]:
        raise ValueError("Expected a development pilot, seed 11")
    train, val = [load_split(data, s, ENCODERS) for s in ("train", "valid")]
    validate_splits([train, val])
    if cfg["train_hash"] != fingerprint(train) or cfg["valid_hash"] != fingerprint(val):
        raise ValueError("Feature caches differ from the pilot")
    masks = make_conditions(len(val["y"]), seed=2025)
    # Reconstruct the mean-pooled baseline features (floating-point roundoff may differ). No test cache needed.
    features = {}
    for key, column in (("text", "bert"), ("audio", "a"), ("vision", "v")):
        tr, va = train[column], val[column]
        if column != "bert":
            tr, va = tr[:, 0], va[:, 0]
        mu = tr.mean(0, dtype=np.float64).astype("f")
        sd = tr.std(0, dtype=np.float64).astype("f")
        features[key] = torch.from_numpy((va - mu) / np.where(sd < 1e-6, 1.0, sd))
    gated = load_checkpoint(Path(base) / "checkpoints" / "gated_11.pt")[0]
    previous = predict_conditions(gated, features, masks)
    raw = {}
    for name in ("av", "text"):
        variant = cfg[name]
        x = inputs(train, val, variant, "cpu")
        model = restore(pilot / f"{variant}_11.npz", x, variant, "cpu")
        raw[name] = infer(model, x, variant)[None]
    preds = all_conditions(raw["text"], raw["av"], cfg["alpha"], cfg["prior"], 2025, cfg["mode"])
    y, ids = val["y"], val["id"]
    result = dict(split="valid", seed=11, conditions={})
    for k, p in previous.items():
        scores = preds["fusion"][k]
        result["conditions"][k] = dict(gated=summarize(y, p), fusion=summarize(y, scores[0]),
                                        paired=paired(y, p[None], scores, ids))
    full, text = preds["fusion"]["complete"], preds["text_only"]["complete"]
    result["fusion_vs_text"] = paired(y, text, full, ids)
    changed = (full[0] > 0) != (text[0] > 0)
    result["changed_nonzero"] = int(np.sum(changed & (y != 0)))
    save_json(pilot / "comparison.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/advanced")
    p.add_argument("--pilot", required=True)
    p.add_argument("--baseline", default="results/mvp")
    args = p.parse_args()
    torch.set_num_threads(3)
    stats = compare(args.data, args.pilot, args.baseline)
    print("Validation Acc2 (seed 11)")
    for condition, values in stats["conditions"].items():
        print(condition, values["gated"]["acc2"], values["fusion"]["acc2"])
