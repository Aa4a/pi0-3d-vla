"""Optional zero-initialized per-frame residual mask refiner.

The 3D VAE has a 4x-compressed time axis: several pixel frames share one
latent slot.  ``FrameMaskRefiner`` adds a small per-frame correction on top of
the slot mask logits using information the VAE does not preserve at frame
rate: the original RGB frame, the backward frame difference, and the slot
prior.  Its last convolution is zero-initialized, so at initialization the
refined logits are exactly the slot prior.
"""

from __future__ import annotations

import torch
from torch import nn


class FrameMaskRefiner(nn.Module):
    """RGB + frame difference + slot prior -> residual frame-mask logits."""

    def __init__(self, hidden_channels: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3 + 3 + 1, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1),
        )
        # Start from the slot prior: no per-frame change until training moves
        # these weights away from zero.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, video: torch.Tensor, prior_logits: torch.Tensor) -> torch.Tensor:
        """Return residual logits [B,T,1,H,W].

        Args:
            video: original RGB clip [B,3,T,H,W] in [-1,1].
            prior_logits: temporally upsampled slot mask logits
                [B,T,1,H,W] (the same spatial size as ``video``).
        """
        b, channels, frames, height, width = video.shape
        if channels != 3:
            raise ValueError(f"video must have 3 channels, got {channels}")
        if prior_logits.shape != (b, frames, 1, height, width):
            raise ValueError(
                "prior_logits must be [B,T,1,H,W], got "
                f"{tuple(prior_logits.shape)} for video {tuple(video.shape)}"
            )
        motion = torch.zeros_like(video)
        if frames > 1:
            motion[:, :, 1:] = video[:, :, 1:] - video[:, :, :-1]
        features = torch.cat((video, motion, prior_logits), dim=1)
        # [B,7,T,H,W] -> [B*T,7,H,W] so every frame is refined independently.
        features = features.permute(0, 2, 1, 3, 4).flatten(0, 1)
        residual = self.net(features).reshape(b, frames, 1, height, width)
        return residual
