"""Train and lock a model before opening the held-out evaluation split."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from .data import sha256_file
from .evaluation import make_conditions
from .robust import (AV_VARIANTS, ENCODERS, FUSION_WEIGHTS, SEEDS, TEXT_VARIANTS,
                     build, fit, fuse, infer, inputs, utility)
from .robust_data import load_split, validate_splits
from .robust_metrics import summarize
from .robust_report import write_report


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def fingerprint(split):
    h = hashlib.sha256()
    for key in sorted(split):
        a = np.ascontiguousarray(split[key])
        h.update(f"{key}:{a.dtype}:{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_state(model, path):
    np.savez_compressed(path, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def restore(path, features, variant, device):
    model = build(variant, features).to(device)
    with np.load(path, allow_pickle=False) as fp:
        model.load_state_dict({key: torch.from_numpy(fp[key]) for key in fp.files})
    return model.eval()


def all_conditions(language, av, alpha, prior, mask_seed, mode="blend"):
    masks = make_conditions(language.shape[1], seed=mask_seed)
    predictions = {}
    for label, allow in (("fusion", [1, 1, 1]), ("text_only", [1, 0, 0]), ("av_only", [0, 1, 1])):
        active = {k: m & np.array(allow, bool) for k, m in masks.items()}
        if label == "fusion":
            for k, bits in [("text_only", [1, 0, 0]), ("audio_only", [0, 1, 0]), ("vision_only", [0, 0, 1])]:
                active[k] = masks["complete"] & np.array(bits, bool)
        predictions[label] = {
            k: np.stack([fuse(t, a, m, alpha, prior, mode) for t, a in zip(language, av)])
            for k, m in active.items()
        }
    return predictions


def aggregate(y, preds):
    rows = [summarize(y, p) for p in preds]
    return {key: float(np.mean([m[key] for m in rows])) if all(m[key] is not None for m in rows) else None
            for key in ("acc2", "balanced_acc2", "corr", "mae", "rmse", "f1")}


def choose(language, av, y, prior):
    comparisons = []
    grid = [("blend", a) for a in FUSION_WEIGHTS]
    grid.extend((m, a) for m in ("residual", "uncertain") for a in (.1, .25, .5, 1.))
    for mode, alpha in grid:
        pred = all_conditions(language, av, alpha, prior, 2025, mode)["fusion"]
        scores = {k: aggregate(y, v) for k, v in pred.items()}
        # Complete-input accuracy takes priority, with a secondary check across
        # identical masks. Audio/visual experts have already been selected.
        across = np.mean([utility(scores[c]) for c in make_conditions(len(y), seed=2025)])
        comparisons.append(dict(mode=mode, alpha=alpha, scores=scores,
                                utility=float(.75 * utility(scores["complete"]) + .25 * across)))
    winner = max(comparisons, key=lambda x: x["utility"])
    return winner["mode"], winner["alpha"], comparisons


def select(folder, out, device, *, pilot=False):
    out = Path(out)
    if (out / "selection.json").exists():
        raise FileExistsError("Selection already exists. Use a new directory.")
    out.mkdir(parents=True, exist_ok=True)
    train, valid = (load_split(folder, name, ENCODERS) for name in ("train", "valid"))
    validate_splits([train, valid])
    if len(train["y"]) != 1284 or len(valid["y"]) != 229:
        raise ValueError("Expected the official training and validation splits")
    seeds = SEEDS[:1] if pilot else SEEDS
    rounds = 30 if pilot else 90
    prior = float(np.median(train["y"]))
    scores, predictions, histories, parameters = {}, {}, {}, {}
    for variant in (*AV_VARIANTS, *TEXT_VARIANTS):
        results, val_scores = [], []
        for seed in seeds:
            model, best, history = fit(train, valid, variant, seed, device, rounds)
            stem = f"{variant}_{seed}"
            histories[stem] = dict(best=best, history=history)
            x = inputs(train, valid, variant, device)
            prediction = infer(model, x, variant)
            results.append(prediction)
            val_scores.append(best["utility"])
            parameters[stem] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        predictions[variant] = np.stack(results)
        preds = predictions[variant][:, 0] if variant in AV_VARIANTS else predictions[variant]
        scores[variant] = dict(utility=float(np.mean(val_scores)), **aggregate(valid["y"], preds))
        print(f"{variant:20s} valid Acc2={scores[variant]['acc2']:.4f} "
              f"balanced={scores[variant]['balanced_acc2']:.4f} MAE={scores[variant]['mae']:.4f}", flush=True)
    av = max(AV_VARIANTS, key=lambda k: scores[k]["utility"])
    text = max(TEXT_VARIANTS, key=lambda k: scores[k]["utility"])
    mode, alpha, trials = choose(predictions[text], predictions[av], valid["y"], prior)
    hashes = {}
    for variant in (av, text):
        x = inputs(train, valid, variant, device)
        for index, seed in enumerate(seeds):
            stem = f"{variant}_{seed}"
            model = build(variant, x)
            model.load_state_dict(parameters[stem])
            path = out / (stem + ".npz")
            save_state(model, path)
            reload_pred = infer(restore(path, x, variant, device), x, variant)
            np.testing.assert_allclose(reload_pred, predictions[variant][index], atol=1e-5)
            hashes[path.name] = sha256_file(path)
    selected = all_conditions(predictions[text], predictions[av], alpha, prior, 2025, mode)["fusion"]
    validation = {k: aggregate(valid["y"], v) for k, v in selected.items()}
    info = dict(av=av, text=text, mode=mode, alpha=alpha, prior=prior, device=device, seeds=list(seeds),
                pilot=pilot, epochs=rounds, torch=str(torch.__version__), numpy=np.__version__,
                train_hash=fingerprint(train), valid_hash=fingerprint(valid), checkpoints=hashes,
                validation=validation)
    save_json(out / "validation.json", dict(variants=scores, fusion_trials=trials, selected=validation))
    save_json(out / "histories.json", histories)
    save_json(out / "selection.json", info)
    print("Selection", av, text, mode, alpha, "complete", validation["complete"], flush=True)
    return info


def evaluate(folder, out, device, baseline):
    out = Path(out)
    config = json.loads((out / "selection.json").read_text(encoding="utf8"))
    if config["pilot"] or tuple(config["seeds"]) != SEEDS:
        raise ValueError("Only locked three-seed models may be evaluated")
    if (out / "summary.json").exists():
        raise FileExistsError("Held-out results already exist. Re-score saved predictions instead.")
    train, valid = (load_split(folder, name, ENCODERS) for name in ("train", "valid"))
    if config["train_hash"] != fingerprint(train) or config["valid_hash"] != fingerprint(valid):
        raise ValueError("Training or validation data changed since selection")
    for name, digest in config["checkpoints"].items():
        if sha256_file(out / name) != digest:
            raise ValueError("Selected checkpoint changed")
    test = load_split(folder, "test", ENCODERS)
    validate_splits([train, valid, test])
    if len(test["y"]) != 686:
        raise ValueError("Expected the official test split")
    outputs = {}
    for role in ("av", "text"):
        variant = config[role]
        x = inputs(train, test, variant, device)
        outputs[role] = np.stack([infer(restore(out / f"{variant}_{s}.npz", x, variant, device),
                                          x, variant) for s in SEEDS])
    preds = all_conditions(outputs["text"], outputs["av"], config["alpha"], config["prior"], 2026, config["mode"])
    np.testing.assert_array_equal(preds["fusion"]["missing_text"], preds["av_only"]["complete"])
    np.testing.assert_array_equal(preds["fusion"]["text_only"], preds["text_only"]["complete"])
    results = write_report(out, test["y"], test["id"], preds, config, root=baseline)
    arrays = {f"{name}__{key}": x for name, group in preds.items() for key, x in group.items()}
    np.savez_compressed(out / "predictions.npz", **arrays, id=test["id"], y=test["y"])
    print("Held-out metrics", results["models"]["fusion"]["complete"], flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["pilot", "select", "evaluate"])
    p.add_argument("--data", default="data/advanced")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--baseline", default="results/mvp")
    args = p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. No automatic fallback.")
    if args.stage == "evaluate":
        evaluate(args.data, args.out, args.device, args.baseline)
    else:
        select(args.data, args.out, args.device, pilot=args.stage == "pilot")


if __name__ == "__main__":
    main()
