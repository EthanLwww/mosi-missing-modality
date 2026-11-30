"""Small sentiment regressors for pooled MMSA features.

All models consume a dictionary of ``(batch, feature)`` tensors and a
``(batch, 3)`` availability mask in text/audio/vision order. Missing features
are removed before any learned projection. Outputs are bounded to MOSI's
[-3, 3] annotation scale. No raw text or pretrained backbone is trained here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn


MODALITIES = ("text", "audio", "vision")


def _check_dims(input_dims: Mapping[str, int]) -> dict[str, int]:
    dims = {name: int(input_dims[name]) for name in MODALITIES}
    if any(value <= 0 for value in dims.values()):
        raise ValueError("All modality feature dimensions must be positive.")
    return dims


def _availability(batch: Mapping[str, Tensor], mask: Tensor) -> Tensor:
    if mask.ndim != 2 or mask.shape[1] != len(MODALITIES):
        raise ValueError("mask must have shape (batch_size, 3), in text/audio/vision order")
    reference = batch["text"]
    if mask.shape[0] != reference.shape[0]:
        raise ValueError("mask and feature batch sizes differ")
    return (mask > 0.5).to(device=reference.device)


def _clean_feature(feature: Tensor, available: Tensor) -> Tensor:
    # Multiplication alone would leave NaN * 0 as NaN. where also removes
    # invalid values in unavailable modalities before entering a projection.
    return torch.where(available[:, None], feature, torch.zeros_like(feature))


def _bounded(raw: Tensor) -> Tensor:
    return 3.0 * torch.tanh(raw.reshape(-1) / 3.0)


def _encoder(input_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
    )


class SentimentRegressor(nn.Module):
    """Common label-scale prior, initialized using training labels only."""

    def __init__(self):
        super().__init__()
        self.prior = nn.Parameter(torch.zeros(()))

    def set_prior(self, value: float) -> None:
        """Set the fallback *prediction* (for example, the training median).

        The inverse output link keeps this on the original sentiment scale.
        Endpoints are moved inward by 1e-6 because tanh has no finite inverse
        at exactly -1 or +1. The prior remains trainable after initialization.
        """
        value = float(value)
        if not math.isfinite(value) or not -3.0 <= value <= 3.0:
            raise ValueError("prior must be a finite sentiment score in [-3, 3]")
        value = max(-3.0 + 1e-6, min(3.0 - 1e-6, value))
        with torch.no_grad():
            self.prior.copy_(self.prior.new_tensor(3.0 * math.atanh(value / 3.0)))


class UnimodalRegressor(SentimentRegressor):
    """Use one modality; if it is absent, emit a learned scalar prior."""

    def __init__(self, modality: str, input_dims: Mapping[str, int], hidden_dim: int, dropout: float):
        super().__init__()
        self.modality = modality
        self.modality_index = MODALITIES.index(modality)
        self.encoder = _encoder(input_dims[modality], hidden_dim, dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, batch: Mapping[str, Tensor], mask: Tensor) -> Tensor:
        available = _availability(batch, mask)[:, self.modality_index]
        feature = _clean_feature(batch[self.modality], available)
        hidden = self.encoder(feature)
        hidden = torch.where(available[:, None], hidden, torch.zeros_like(hidden))
        raw = self.head(hidden).squeeze(-1)
        return _bounded(torch.where(available, raw, self.prior.expand_as(raw)))


class ConcatenationRegressor(SentimentRegressor):
    """Zero-filled feature concatenation with an explicit availability mask."""

    def __init__(self, input_dims: Mapping[str, int], hidden_dim: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(sum(input_dims.values()) + len(MODALITIES), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: Mapping[str, Tensor], mask: Tensor) -> Tensor:
        available = _availability(batch, mask)
        features = [_clean_feature(batch[name], available[:, index]) for index, name in enumerate(MODALITIES)]
        features.append(available.to(dtype=features[0].dtype))
        raw = self.network(torch.cat(features, dim=-1)).squeeze(-1)
        raw = torch.where(available.any(dim=1), raw, self.prior.expand_as(raw))
        return _bounded(raw)


class MissingAwareGatedRegressor(SentimentRegressor):
    """Project modalities, then learn mask-conditioned weights over those present.

    Train this model with modality dropout in the experiment runner. The
    availability mask conditions both the gates and the regression head.
    ``attention_weights`` exposes the actual three fusion weights for analysis.
    All-missing inputs bypass the fusion head and use a learned scalar prior.
    """

    def __init__(self, input_dims: Mapping[str, int], hidden_dim: int, dropout: float):
        super().__init__()
        self.encoders = nn.ModuleDict({name: _encoder(input_dims[name], hidden_dim, dropout) for name in MODALITIES})
        gate_dim = max(4, hidden_dim // 2)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim + len(MODALITIES), gate_dim),
            nn.Tanh(),
            nn.Linear(gate_dim, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + len(MODALITIES), hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _encode_and_weight(self, batch: Mapping[str, Tensor], mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        available = _availability(batch, mask)
        states = []
        for index, name in enumerate(MODALITIES):
            clean = _clean_feature(batch[name], available[:, index])
            hidden = self.encoders[name](clean)
            # Remove encoder bias contributions from unavailable modalities.
            states.append(torch.where(available[:, index, None], hidden, torch.zeros_like(hidden)))
        encoded = torch.stack(states, dim=1)
        mask_float = available.to(dtype=encoded.dtype)
        gate_input = torch.cat((encoded, mask_float[:, None, :].expand(-1, len(MODALITIES), -1)), dim=-1)
        scores = self.gate(gate_input).squeeze(-1)
        # Finite fill handles all-missing rows without an undefined softmax.
        weights = torch.softmax(scores.masked_fill(~available, torch.finfo(scores.dtype).min), dim=1)
        weights = weights * mask_float
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        return encoded, weights, available

    def attention_weights(self, batch: Mapping[str, Tensor], mask: Tensor) -> Tensor:
        """Return B x 3 weights; unavailable entries and all-missing rows are zero."""
        return self._encode_and_weight(batch, mask)[1]

    def forward(self, batch: Mapping[str, Tensor], mask: Tensor) -> Tensor:
        encoded, weights, available = self._encode_and_weight(batch, mask)
        fused = (encoded * weights[:, :, None]).sum(dim=1)
        mask_float = available.to(dtype=fused.dtype)
        raw = self.head(torch.cat((fused, mask_float), dim=-1)).squeeze(-1)
        raw = torch.where(available.any(dim=1), raw, self.prior.expand_as(raw))
        return _bounded(raw)


def build_model(name: str, input_dims: dict[str, int], hidden_dim: int = 64, dropout: float = 0.2) -> nn.Module:
    """Build ``text``, ``audio``, ``vision``, ``concat`` or ``gated`` regressor."""
    dims = _check_dims(input_dims)
    if hidden_dim <= 0:
        raise ValueError("hidden_dim must be positive")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must lie in [0, 1)")
    if name in MODALITIES:
        return UnimodalRegressor(name, dims, hidden_dim, dropout)
    if name == "concat":
        return ConcatenationRegressor(dims, hidden_dim, dropout)
    if name == "gated":
        return MissingAwareGatedRegressor(dims, hidden_dim, dropout)
    raise ValueError(f"Unknown model {name!r}; choose from text, audio, vision, concat, gated")
