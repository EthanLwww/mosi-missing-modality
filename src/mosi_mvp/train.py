"""Train on the official training split, select on validation, then test once."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import load_prepared
from .evaluation import condition_summary, evaluate_predictions, make_conditions, summarize_runs
from .models import MODALITIES, build_model


@dataclass
class ExperimentConfig:
    models: list[str] = field(default_factory=lambda: ["text", "audio", "vision", "concat", "concat_dropout", "gated_no_dropout", "gated"])
    seeds: list[int] = field(default_factory=lambda: [11, 22, 33])
    hidden_dim: int = 64
    dropout: float = 0.2
    learning_rate: float = 0.001
    weight_decay: float = 0.001
    batch_size: int = 64
    max_epochs: int = 120
    patience: int = 18
    min_delta: float = 0.0001
    validation_mask_seed: int = 2025
    test_mask_seed: int = 2026
    missing_rates: list[float] = field(default_factory=lambda: [0.1, 0.3, 0.5, 0.7])
    modality_dropout_max: float = 0.7
    complete_training_fraction: float = 0.2
    device: str = "cpu"
    threads: int = 2


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _base_name(name: str) -> str:
    return {"concat_dropout": "concat", "gated_no_dropout": "gated"}.get(name, name)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def _features(data, split, device):
    return {name: torch.tensor(data[f"{split}_{name}"], device=device) for name in MODALITIES}


@torch.no_grad()
def predict_conditions(model, features, masks):
    model.eval()
    device = next(model.parameters()).device
    return {name: model(features, torch.as_tensor(mask, device=device)).cpu().numpy() for name, mask in masks.items()}


def _train_one(name, seed, data, dims, val_conditions, config, out_dir):
    _set_seed(seed)
    model = build_model(_base_name(name), dims, config.hidden_dim, config.dropout).to(config.device)
    model.set_prior(float(np.median(data["train_y"])))
    # Complete-only baselines have a zero prior gradient through torch.where.
    # Exclude the scalar prior from decoupled weight decay so their fallback
    # remains the training median; missingness-trained models can still fit it.
    optimizer = torch.optim.AdamW([
        {"params": [p for key, p in model.named_parameters() if key != "prior"], "weight_decay": config.weight_decay},
        {"params": [model.prior], "weight_decay": 0.0},
    ], lr=config.learning_rate)
    loss_fn = nn.L1Loss()
    features = _features(data, "train", config.device)
    valid_features = _features(data, "valid", config.device)
    y = torch.tensor(data["train_y"], device=config.device)
    valid_y = data["valid_y"]
    generator = torch.Generator(device=config.device).manual_seed(seed + 1000)
    n = len(y)
    use_modality_dropout = name in {"gated", "concat_dropout"}
    history, best_score, stale, best_epoch = [], float("inf"), 0, 0
    checkpoint = out_dir / "checkpoints" / f"{name}_{seed}.pt"
    started = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        order = torch.randperm(n, generator=generator, device=config.device)
        total_loss = 0.0
        for indices in order.split(config.batch_size):
            batch = {key: value[indices] for key, value in features.items()}
            mask = torch.ones((len(indices), 3), device=config.device, dtype=torch.bool)
            if use_modality_dropout:
                # Sample-level p covers light through heavy missingness. Keep
                # 20% complete rows and retain all-missing rows during training.
                probability = torch.rand((len(indices), 1), generator=generator, device=config.device) * config.modality_dropout_max
                mask = torch.rand((len(indices), 3), generator=generator, device=config.device) >= probability
                complete = torch.rand((len(indices),), generator=generator, device=config.device) < config.complete_training_fraction
                mask[complete] = True
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch, mask), y[indices])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss in {name}/{seed}/{epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        val_predictions = predict_conditions(model, valid_features, val_conditions)
        per_condition = {condition: float(np.mean(np.abs(pred - valid_y))) for condition, pred in val_predictions.items()}
        score = float(np.mean(list(per_condition.values())))
        history.append({"epoch": epoch, "train_mae": total_loss / n, "validation_macro_mae": score, "validation_mae": per_condition})
        if score < best_score - config.min_delta:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save({"state_dict": model.state_dict(), "base_model": _base_name(name), "method": name, "input_dims": dims, "hidden_dim": config.hidden_dim, "dropout": config.dropout, "seed": seed, "best_epoch": epoch, "best_val_mae": score}, checkpoint)
        else:
            stale += 1
        if stale >= config.patience:
            break
    seconds = time.perf_counter() - started
    write_json(out_dir / "histories" / f"{name}_{seed}.json", history)
    result = {"model": name, "seed": seed, "best_epoch": best_epoch, "best_val_mae": best_score, "epochs": epoch, "seconds": seconds, "param_count": sum(p.numel() for p in model.parameters())}
    print(f"{name:18} seed={seed} epoch={best_epoch:3}/{epoch:3} val_macro_MAE={best_score:.4f} time={seconds:.1f}s", flush=True)
    return result


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint["base_model"], checkpoint["input_dims"], checkpoint["hidden_dim"], checkpoint["dropout"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def run_experiment(prepared_path, output_dir, config: ExperimentConfig):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists():
        raise FileExistsError(f"Use a new output directory; preserving existing experiment: {out}")
    for subdir in ("checkpoints", "histories"):
        (out / subdir).mkdir()
    torch.set_num_threads(config.threads)
    data = load_prepared(prepared_path)
    dims = {name: int(data[f"train_{name}"].shape[1]) for name in MODALITIES}
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
    write_json(out / "config.json", {**asdict(config), "input_dims": dims, "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(), "source_sha256": source_hashes, "selection": "minimum validation macro-MAE across the same 8 predefined conditions; test excluded"})
    prepared_file = Path(prepared_path)
    metadata_path = (prepared_file if prepared_file.is_dir() else prepared_file.parent) / "metadata.json"
    if metadata_path.exists():
        (out / "data_metadata.json").write_bytes(metadata_path.read_bytes())
    val_conditions = make_conditions(len(data["valid_y"]), config.validation_mask_seed, config.missing_rates)
    training = []
    # Finish every training/selection decision before evaluating any test label.
    for name in config.models:
        for seed in config.seeds:
            training.append(_train_one(name, seed, data, dims, val_conditions, config, out))
    write_json(out / "training.json", training)
    conditions = make_conditions(len(data["test_y"]), config.test_mask_seed, config.missing_rates)
    write_json(out / "conditions.json", condition_summary(conditions))
    np.savez_compressed(out / "test_masks.npz", id=data["test_id"], **conditions)
    np.savez_compressed(out / "validation_masks.npz", id=data["valid_id"], **val_conditions)
    test_features = _features(data, "test", config.device)
    prediction_archive = {"y": data["test_y"], "id": data["test_id"], "raw_text": data["test_raw_text"]}
    records = []
    for name in config.models:
        for seed in config.seeds:
            model, _ = load_checkpoint(out / "checkpoints" / f"{name}_{seed}.pt", config.device)
            predictions = predict_conditions(model, test_features, conditions)
            records.extend({**row, "seed": seed} for row in evaluate_predictions(data["test_y"], {name: predictions}, conditions))
            prediction_archive.update({f"{name}__{seed}__{condition}": values for condition, values in predictions.items()})
    # An input-free baseline helps interpret severe missingness.
    median_prediction = np.full(len(data["test_y"]), np.median(data["train_y"]), dtype=np.float32)
    for seed in config.seeds:
        records.extend({**row, "seed": seed} for row in evaluate_predictions(data["test_y"], {"train_median": {c: median_prediction for c in conditions}}, conditions))
    np.savez_compressed(out / "test_predictions.npz", **prediction_archive)
    summary = summarize_runs(records)
    write_json(out / "records.json", records)
    write_json(out / "summary.json", summary)
    for filename, rows in (("metrics.csv", records), ("summary.csv", summary)):
        with (out / filename).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Saved {len(records)} evaluation rows to {out}", flush=True)
    return summary
