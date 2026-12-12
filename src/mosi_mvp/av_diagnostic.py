"""Development-only audit. Hold out each training video in turn."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .robust import fit, infer, inputs
from .robust_data import load_split, video_codes, validate_splits
from .robust_metrics import summarize


def leave_video_out(data, device="cpu"):
    videos = video_codes(data["id"])
    y = data["y"]
    preds = {}
    for video in np.unique(videos):
        train, held = ({k: x[take] for k, x in data.items()} for take in (videos != video, videos == video))
        validate_splits([train, held])
        for kind in ("ridge", "ridge_equal"):
            # The closed form has no validation-dependent updates. Use no held
            # labels at all when fitting, not even for a diagnostic metric.
            model, _, _ = fit(train, train, kind, 11, device)
            av, audio, vision = infer(model, inputs(train, held, kind, device), kind)
            for label, p in ((kind, av), ("audio", audio), ("vision", vision)):
                preds.setdefault(label, np.zeros_like(y))[videos == video] = p
    return {"n_videos": len(np.unique(videos)), "split": "train",
            "pooled": {name: summarize(y, p) for name, p in preds.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/advanced")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("av_diagnostic.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    stats = leave_video_out(load_split(args.data, "train"), args.device)
    rendered = json.dumps(stats, indent=2, allow_nan=False)
    print(rendered)
    args.out.write_text(rendered + "\n", encoding="utf-8")
