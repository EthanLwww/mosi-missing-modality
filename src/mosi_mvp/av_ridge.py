"""Closed-form low-variance audio and visual experts on the training split."""
from __future__ import annotations

import torch
from torch import nn


class RidgeAV(nn.Module):
    """Separate ridge regressors with a speaker-offset correction for vision.

    Training centering applies to *visual targets only*. At inference each clip
    is processed independently. No speaker ID, text or other clip is required.
    """
    def __init__(self, audio_dim, visual_dim, audio_share=0.25):
        super().__init__()
        self.register_buffer("aw", torch.zeros(audio_dim))
        self.register_buffer("vw", torch.zeros(visual_dim))
        self.register_buffer("share", torch.tensor(float(audio_share)))

    @staticmethod
    def _solve(x, y, strength):
        gram = x.T @ x
        penalty = len(x) * strength * torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
        w = torch.linalg.solve(gram + penalty, x.T @ y)
        # Match the score scale of each stream using training clips only.
        return w * (0.4 / (x @ w).std(unbiased=False).clamp_min(1e-6))

    @torch.no_grad()
    def fit(self, a, v, y, video):
        if len(a) != len(v) or len(v) != len(y) or len(video) != len(y):
            raise ValueError("Unaligned training arrays")
        same = (video[:, None] == video[None, :]).to(y.dtype)
        local_y = y - (same @ y) / same.sum(1)
        self.aw.copy_(self._solve(a[:, 0], y, 0.1))
        self.vw.copy_(self._solve(v[:, 0], local_y, 10.0))
        return self

    def forward(self, a, v, mask):
        a_ok, v_ok = (mask > .5).unbind(1)
        audio = torch.where(a_ok[:, None], a[:, 0], 0.) @ self.aw
        video = torch.where(v_ok[:, None], v[:, 0], 0.) @ self.vw
        score = torch.where(a_ok & v_ok, self.share * audio + (1 - self.share) * video, audio + video)
        return score.clamp(-3., 3.)
