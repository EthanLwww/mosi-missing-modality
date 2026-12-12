"""Small audio and visual regressors for the word-aligned MOSI features.

The two encoders share neither inputs nor parameters. Training with both
single-stream and paired masks gives each branch direct supervision even
when a separate language model would already give a good answer.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

_N_STATS = 5
_N_BINS = 12


def _summarize(x: np.ndarray, interior: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    active = interior & np.any(clean != 0, axis=-1)
    out = np.zeros((len(x), _N_STATS + _N_BINS, x.shape[-1]), dtype=np.float32)
    for i, row in enumerate(clean):
        s = row[active[i]]
        n = len(s)
        if not n:
            continue
        out[i, :4] = s.mean(0), s.std(0), s.min(0), s.max(0)
        if n > 1:
            out[i, 4] = np.abs(np.diff(s, axis=0)).mean(0)

        # Area resampling of a piecewise constant signal. A short sequence
        # needs no zero padding, and the bin mean always equals the clip mean.
        bounds = np.linspace(0, n, _N_BINS + 1)[:, None]
        starts = np.arange(n)[None, :]
        overlap = np.diff(np.clip(bounds - starts, 0, 1), axis=0)
        out[i, _N_STATS:] = (overlap * (_N_BINS / n)) @ s
    return out


def make_av_inputs(
    audio: np.ndarray, vision: np.ndarray, lengths: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 [N,17,C] arrays for each stream, before normalization.

    In aligned_50, index 0 and length-1 are empty special-token slots.
    Lengths (if provided) include both slots and only bound the valid region.
    If no alignment lengths are available, the zero slots are removed by
    the same per-stream activity check as internal gaps. No token IDs or
    language embeddings enter the model. Normalize each [17,C] position
    using training examples only (axis=0) before calling AVExpert.
    """
    a, v = np.asarray(audio), np.asarray(vision)
    if a.ndim != 3 or v.ndim != 3 or a.shape[:2] != v.shape[:2]:
        raise ValueError("Expected aligned audio and vision arrays [N,T,C]")
    n, t = a.shape[:2]
    if lengths is None:
        interior = np.ones((n, t), dtype=bool)
    else:
        size = np.asarray(lengths).reshape(-1)
        if (size.shape != (n,) or not np.isfinite(size).all()
                or (size != np.floor(size)).any() or (size < 0).any() or (size > t).any()):
            raise ValueError("Expected one integer length in [0,T] per example")
        positions = np.arange(t)[None, :]
        interior = (positions > 0) & (positions + 1 < size[:, None])
    return _summarize(a, interior), _summarize(v, interior)


class _Branch(nn.Module):
    def __init__(self, shape: tuple[int, int], temporal: bool):
        super().__init__()
        if len(shape) != 2 or shape[0] != _N_STATS + _N_BINS or shape[1] <= 0:
            raise ValueError("Each sample must have shape [17,C] from make_av_inputs")
        channels = shape[-1]
        width = 16
        # One shared projection for all adjacent frame pairs. This is a
        # width-two temporal filter on frame level and signed change.
        self.pairs = nn.Sequential(nn.Linear(2 * channels, width), nn.GELU()) if temporal else None
        dim = _N_STATS * channels + (2 * width if temporal else 0)
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(dim, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(width, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        features = x[:, :_N_STATS].flatten(1)
        if self.pairs is not None:
            frames = x[:, _N_STATS:]
            pairs = torch.cat((frames[:, :-1], frames[:, 1:] - frames[:, :-1]), dim=-1)
            hidden = self.pairs(pairs)
            features = torch.cat((features, hidden.mean(1), hidden.amax(1)), dim=1)
        return self.head(features).squeeze(-1)


class AVExpert(nn.Module):
    """Predict sentiment from either or both nonverbal streams.

    The mask has shape [B,2] in audio/vision order (1 = available).
    With neither available the output is zero. An outer multimodal
    predictor can then use its own training prior or language score.
    """

    def __init__(
        self, audio_shape: tuple[int, int], vision_shape: tuple[int, int], variant: str = "temporal"
    ):
        super().__init__()
        if variant not in {"temporal", "stats"}:
            raise ValueError("variant must be 'temporal' or 'stats'")
        self.audio = _Branch(audio_shape, variant == "temporal")
        self.vision = _Branch(vision_shape, variant == "temporal")
        # Favor vision initially, then tune relative reliability from paired examples.
        self.logits = nn.Parameter(torch.tensor([0.0, 0.7]))

    def forward(self, a: Tensor, v: Tensor, mask: Tensor) -> Tensor:
        if mask.shape != (len(a), 2) or len(a) != len(v):
            raise ValueError("Expected one [audio, vision] mask per sample")
        keep = mask.to(device=a.device) > 0.5
        audio = self.audio(torch.where(keep[:, 0, None, None], a, 0.0))
        vision = self.vision(torch.where(keep[:, 1, None, None], v, 0.0))
        scores = torch.stack((audio, vision), dim=1)
        weights = self.logits.softmax(dim=0) * keep
        raw = (weights * scores).sum(1) / weights.sum(1).clamp_min(1e-6)
        return 3.0 * torch.tanh(raw / 3.0)
