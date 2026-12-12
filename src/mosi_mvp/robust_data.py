"""Prepare split-specific caches. Feature extraction never fits on a held-out split."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

from .av_expert import make_av_inputs
from .data import MMSA_ALIGNED_SHA256, _canonical_id, _pool_modality, sha256_file
from .encoders import WEIGHTS, fetch

_NEG = {w + "nt": w + "n't" for w in (
    "is", "are", "was", "were", "do", "does", "did", "ca", "could", "would",
    "should", "have", "has", "had", "must", "need", "wo", "ai",
)}


def normalize_text(text):
    return " ".join(_NEG.get(word, word) for word in str(text).lower().split())


def video_codes(ids):
    return np.asarray([s.split("$_$", 1)[0] for s in ids])


def validate_splits(splits):
    seen = set()
    for split in splits:
        ids = split["id"]
        if not len(ids) or len(set(ids)) != len(ids):
            raise ValueError("Empty or duplicate IDs within split")
        videos = set(video_codes(ids))
        if seen.intersection(videos):
            raise ValueError("Source videos overlap")
        seen.update(videos)


@torch.inference_mode()
def encode(texts, model, tokenizer, device, batch_size=24):
    # Sort to reduce padding, then restore the official sample order.
    order = np.argsort([len(t) for t in texts], kind="stable")
    margins, hidden = [], []
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        inputs = tokenizer([texts[i] for i in idx], return_tensors="pt",
                           padding=True, max_length=160, truncation=True).to(device)
        output = model(**inputs, output_hidden_states=True, return_dict=True)
        # Positive minus negative. The tri-class encoder has neutral in the middle.
        margins.append((output.logits[:, -1] - output.logits[:, 0]).float().cpu().numpy())
        hidden.append(output.hidden_states[-2][:, 0].float().cpu().numpy())
    inverse = order.argsort()
    return np.concatenate(margins)[inverse], np.concatenate(hidden)[inverse]


def prepare(source, out, splits, names, cache, device, batch_size):
    if sha256_file(source) != MMSA_ALIGNED_SHA256:
        raise ValueError("Unverified MOSI data")
    with open(source, "rb") as fp:
        raw = pickle.load(fp)
    texts, ids = {}, {}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for split in splits:
        d = raw[split]
        ids[split] = np.array([_canonical_id(v) for v in d["id"]])
        a, v = make_av_inputs(d["audio"], d["vision"])
        bert, _ = _pool_modality(d["text"], attention_mask=d["text_bert"][:, 1])
        y = np.asarray(d["regression_labels"], dtype=np.float32).reshape(-1)
        texts[split] = [normalize_text(t) for t in d["raw_text"]]
        if not (len(ids[split]) == len(y) == len(a) == len(v) == len(bert) == len(texts[split])):
            raise ValueError("Mismatched clip counts")
        np.savez_compressed(out / (split + ".npz"), id=ids[split], y=y, a=a, v=v, bert=bert)
        print(split, len(y), "base features ready", flush=True)
    del raw, d
    validate_splits([{"id": ids[s]} for s in splits])
    if not names:
        return
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    for key in names:
        folder = fetch(key, cache)
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, weights_only=True
        ).to(device).eval()
        print(key, model.config.id2label, flush=True)
        for split in splits:
            z, h = encode(texts[split], model, tokenizer, device, batch_size)
            if not np.isfinite(z).all() or not np.isfinite(h).all():
                raise ValueError("Nonfinite encoder features")
            np.savez_compressed(out / f"{split}_{key}.npz", id=ids[split], margin=z, hidden=h)
            print(split, key, h.shape, flush=True)
        del model, tokenizer


def load_split(folder, split, names=()):
    folder = Path(folder)
    with np.load(folder / f"{split}.npz", allow_pickle=False) as fp:
        data = {k: fp[k] for k in fp.files}
    for key in names:
        with np.load(folder / f"{split}_{key}.npz", allow_pickle=False) as fp:
            if not np.array_equal(fp["id"], data["id"]):
                raise ValueError("Mismatched encoder clip order")
            data[key] = fp["hidden"]
            data[key + "_logit"] = fp["margin"][:, None]
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/raw/aligned_50.pkl")
    parser.add_argument("--out", default="data/advanced")
    parser.add_argument("--cache", default="data/raw/encoders")
    parser.add_argument("--splits", nargs="+", choices=["train", "valid", "test"], default=["train", "valid"])
    parser.add_argument("--names", nargs="*", choices=list(WEIGHTS), default=list(WEIGHTS))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    prepare(args.source, args.out, args.splits, args.names, args.cache, args.device, args.batch_size)
