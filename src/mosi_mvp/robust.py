"""Independent nonverbal supervision and validation-selected late fusion."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .av_expert import AVExpert
from .av_ridge import RidgeAV
from .robust_data import video_codes
from .robust_metrics import summarize

SEEDS = (11, 22, 33)
ENCODERS = ("sst", "social", "siebert")
AV_VARIANTS = ("stats", "temporal", "temporal_rank", "ridge", "ridge_equal")
TEXT_VARIANTS = {
    "margins": (),
    "margins_bert": ("bert",),
    "margins_context": ENCODERS,
}
# Always compare the exact same text expert with alpha=0 as an ablation.
FUSION_WEIGHTS = (0.10, 0.20, 0.30, 0.40)


def standardize(train, other, key):
    x = train[key]
    # Keep the zero of pretrained binary evidence. Each logit has its own scale.
    mu = 0.0 if key.endswith("_logit") else x.mean(0, dtype=np.float64).astype("f")
    sd = x.std(0, dtype=np.float64).astype("f")
    sd = np.where(sd < 1e-6, 1.0, sd)
    value = np.clip((other[key] - mu) / sd, -5, 5).astype("f")
    if not np.isfinite(value).all():
        raise ValueError(f"Nonfinite data in {key}")
    return value


def inputs(train, other, variant, device):
    def t(key):
        return torch.as_tensor(standardize(train, other, key), device=device)
    if variant in AV_VARIANTS:
        return t("a"), t("v")
    cols = [t(key + "_logit") for key in ENCODERS]
    cols += [t(key) for key in TEXT_VARIANTS[variant]]
    return (torch.cat(cols, dim=1),)


class LanguageHead(nn.Module):
    """A polarity prior plus a learned intensity correction, trained on MOSI."""
    def __init__(self, dim):
        super().__init__()
        k = len(ENCODERS)
        self.margin = nn.Linear(k, 1)
        with torch.no_grad():
            self.margin.weight.fill_(1.5 / k)
            self.margin.bias.zero_()
        self.residual = None
        if dim > k:
            self.residual = nn.Sequential(
                nn.Dropout(.45), nn.Linear(dim - k, 32), nn.LayerNorm(32),
                nn.GELU(), nn.Dropout(.35), nn.Linear(32, 1)
            )

    def forward(self, x):
        k = len(ENCODERS)
        raw = self.margin(x[:, :k])
        if self.residual is not None:
            raw = raw + 0.5 * self.residual(x[:, k:])
        return 3.0 * torch.tanh(raw.squeeze(1) / 3.0)


def build(variant, features):
    if variant in ("ridge", "ridge_equal"):
        return RidgeAV(features[0].shape[-1], features[1].shape[-1],
                       0.25 if variant == "ridge" else 0.5)
    if variant in AV_VARIANTS:
        name = "stats" if variant == "stats" else "temporal"
        return AVExpert(features[0].shape[1:], features[1].shape[1:], name)
    return LanguageHead(features[0].shape[1])


def av_scores(model, features):
    """Rows of the result correspond to AV, A, V. No language input exists."""
    a, v = features
    n = len(a)
    mask = a.new_tensor([[1, 1], [1, 0], [0, 1]]).repeat_interleave(n, dim=0)
    return model(a.repeat(3, 1, 1), v.repeat(3, 1, 1), mask).reshape(3, n)


def fuse(language, av, mask, alpha, prior, mode="blend"):
    """Route using availability only. Missing components may even contain NaNs."""
    mask = np.asarray(mask, dtype=bool)
    language, av = np.asarray(language), np.asarray(av)
    if (language.ndim != 1 or mask.shape != (language.size, 3)
            or av.shape != (3, language.size) or not 0 <= alpha <= 1):
        raise ValueError("Invalid mask, expert outputs or fusion coefficient")
    t, a, v = mask.T
    nonverbal = np.where(a & v, av[0], np.where(a, av[1], np.where(v, av[2], prior)))
    # Use less nonverbal evidence when only one of the streams survives.
    weight = np.where(a & v, alpha, np.where(a | v, alpha * 0.5, 0.0))
    score = np.where(t, language, 0.)
    if mode == "blend":
        joint = (1 - weight) * score + weight * nonverbal
    elif mode == "residual":
        joint = score + weight * nonverbal
    elif mode == "uncertain":
        joint = score + weight * np.maximum(0., 1. - np.abs(score)) * nonverbal
    else:
        raise ValueError("Unknown fusion mode")
    result = np.where(t, joint, nonverbal)
    return np.clip(result, -3., 3.).astype("f")


def objective(pred, y):
    target = y.expand_as(pred)
    sign = F.binary_cross_entropy_with_logits(1.5 * pred, (target > 0).float(), reduction="none")
    binary = (sign * (target != 0)).sum(-1) / (target != 0).sum(-1).clamp_min(1)
    return (pred - target).abs().mean(-1) + 0.6 * binary


def within_video_pairs(train, device):
    # Pair only clips of the same training video, never across data splits.
    videos = video_codes(train["id"])
    labels = train["y"]
    i, j = np.where((videos[:, None] == videos[None, :])
                    & ((labels[:, None] - labels[None, :]) >= 1.0))
    if not len(i):
        raise ValueError("No within-video training pairs")
    return torch.tensor(i, device=device), torch.tensor(j, device=device)


def utility(m, av=False):
    # Penalise errors in intensity, not just errors in direction.
    if av:
        return m["balanced_acc2"] + 0.20 * (m["corr"] or 0.) - 0.25 * m["mae"]
    return (0.6 * m["acc2"] + 0.4 * m["balanced_acc2"]
            + 0.1 * (m["corr"] or 0.) - 0.25 * m["mae"])


def fit(train, valid, variant, seed, device, epochs=90):
    torch.manual_seed(seed)
    nonverbal = variant in AV_VARIANTS
    x = inputs(train, train, variant, device)
    xv = inputs(train, valid, variant, device)
    y = torch.tensor(train["y"], device=device)
    model = build(variant, x).to(device)
    if isinstance(model, RidgeAV):
        _, groups = np.unique(video_codes(train["id"]), return_inverse=True)
        model.fit(*x, y, torch.as_tensor(groups, device=device))
        p = infer(model, xv, variant)[0]
        val = summarize(valid["y"], p)
        best = dict(epoch=0, train_loss=None, validation=val, utility=utility(val, True))
        return model.eval(), best, [best]
    lr = 0.006 if nonverbal else (0.018 if variant == "margins" else 0.001)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    pairs = within_video_pairs(train, device) if variant == "temporal_rank" else None
    best, state, history = None, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if nonverbal:
            p = av_scores(model, x)
            loss = (objective(p, y) * p.new_tensor([0.5, 0.25, 0.25])).sum()
            if pairs is not None:
                i, j = pairs
                loss = loss + 0.8 * F.softplus(p[:, j] - p[:, i]).mean()
        else:
            loss = objective(model(*x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        if epoch > 1 and epoch % 2 and epoch != epochs:
            continue
        model.eval()
        with torch.no_grad():
            val_pred = av_scores(model, xv)[0] if nonverbal else model(*xv)
        val = summarize(valid["y"], val_pred.cpu().numpy())
        score = utility(val, nonverbal)
        row = dict(epoch=epoch, train_loss=float(loss.detach()), validation=val, utility=score)
        history.append(row)
        if best is None or best["utility"] < score:
            best = row
            state = copy.deepcopy(model.state_dict())
        if epoch - best["epoch"] >= 24:
            break
    model.load_state_dict(state)
    return model.eval(), best, history


@torch.inference_mode()
def infer(model, x, variant):
    p = av_scores(model, x) if variant in AV_VARIANTS else model(*x)
    return p.cpu().numpy()
