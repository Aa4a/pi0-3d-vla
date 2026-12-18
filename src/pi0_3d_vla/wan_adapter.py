"""Optional adapter around a pretrained Wan2.1 VAE (diffusers AutoencoderKLWan).

The adapter is intentionally thin: it only exposes the interface the VLA needs
(``encode``, ``decode``, ``latent_channels``, ``latent_shape``) and applies the
latent normalization from the Wan VAE config.

This file is NOT imported by the teaching tests (diffusers is an optional
dependency).  Read ``docs/02_3d_video_vae.md`` before using it on real data:
Wan consumes T = 4n+1 frames (9, 17, 33, ...), H/W divisible by 8, and RGB in
[-1,1].  For example, set ``ModelConfig(max_frames=9, image_size=480, ...)``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class WanVAEAdapter(nn.Module):
    def __init__(
        self,
        vae: nn.Module,
        *,
        sample_posterior: bool = False,
        normalize_latents: bool = True,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.sample_posterior = bool(sample_posterior)
        self.normalize_latents = bool(normalize_latents)
        cfg = getattr(vae, "config", None)

        self.latent_channels = int(getattr(cfg, "z_dim", 16) or 16)
        self.spatial_stride = int(
            getattr(cfg, "scale_factor_spatial", None)
            or getattr(vae, "spatial_compression_ratio", 8)
            or 8
        )
        self.temporal_stride = int(getattr(cfg, "scale_factor_temporal", 4) or 4)

        mean = getattr(cfg, "latents_mean", None)
        std = getattr(cfg, "latents_std", None)
        if normalize_latents and mean is not None and std is not None:
            mean_t = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1, 1)
            std_t = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1, 1)
            if mean_t.numel() != self.latent_channels or std_t.numel() != self.latent_channels:
                raise ValueError("latents_mean/latents_std length must match z_dim")
            self.register_buffer("latents_mean", mean_t)
            self.register_buffer("latents_std", std_t)
        else:
            self.register_buffer("latents_mean", torch.zeros(1, self.latent_channels, 1, 1, 1))
            self.register_buffer("latents_std", torch.ones(1, self.latent_channels, 1, 1, 1))

        # A pretrained VAE is a fixed tokenizer by default.
        for param in self.vae.parameters():
            param.requires_grad_(False)

    def latent_shape(self, frames: int, height: int, width: int) -> tuple[int, int, int]:
        if frames < 1:
            raise ValueError("frames must be positive")
        if height % self.spatial_stride or width % self.spatial_stride:
            raise ValueError(
                f"height/width must be divisible by {self.spatial_stride}; got {height}x{width}"
            )
        # Wan's causal chunking yields one latent frame for the first frame and
        # one per following group of `temporal_stride` frames.
        return 1 + (frames - 1) // self.temporal_stride, height // self.spatial_stride, width // self.spatial_stride

    def encode(self, video: torch.Tensor, sample: bool = False) -> torch.Tensor:
        """Return normalized latents [B, 16, T', H', W'] (posterior mode by default)."""
        output: Any = self.vae.encode(video)
        posterior = output.latent_dist
        if sample or self.sample_posterior:
            z = posterior.sample()
        else:
            z = posterior.mode()
        mean = self.latents_mean.to(device=z.device, dtype=z.dtype)
        std = self.latents_std.to(device=z.device, dtype=z.dtype)
        return (z - mean) / std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        mean = self.latents_mean.to(device=z.device, dtype=z.dtype)
        std = self.latents_std.to(device=z.device, dtype=z.dtype)
        output: Any = self.vae.decode(z * std + mean)
        return output.sample


def load_wan21_vae(
    model_id: str = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    *,
    subfolder: str = "vae",
    torch_dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> WanVAEAdapter:
    """Load the Wan2.1 VAE from the Hugging Face Hub (downloads weights).

    This is optional and is never called automatically.  It needs
    ``pip install -e ".[wan]"``.  To avoid surprise downloads in offline
    teaching sessions, pass a locally cached ``model_id`` or build
    ``WanVAEAdapter(AutoencoderKLWan.from_pretrained(...))`` yourself.
    """
    try:
        from diffusers import AutoencoderKLWan
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            'Wan backend needs diffusers. Install with: pip install -e ".[wan]"'
        ) from exc
    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder=subfolder, torch_dtype=torch_dtype)
    vae.eval().to(device)
    return WanVAEAdapter(vae)
