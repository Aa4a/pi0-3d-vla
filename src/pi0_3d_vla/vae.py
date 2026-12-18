"""A compact causal 3D video VAE for the teaching project.

This is *not* a replacement for a production video VAE.  It is a transparent
implementation of the properties that matter when a video VAE feeds a VLA:

* 5D tensors: [B, C, T, H, W]
* causal temporal convolutions (a latent frame never reads future frames)
* 4x temporal and 8x spatial compression, like Wan2.1
* a diagonal Gaussian bottleneck with a KL term for VAE pretraining

For real experiments use :class:`pi0_3d_vla.wan_adapter.WanVAEAdapter` around a
pretrained Wan2.1 VAE, or write the same tiny interface for another 3D VAE.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import VAEConfig


class CausalConv3d(nn.Conv3d):
    """Conv3d with causal padding on time and symmetric padding in space.

    For a temporal kernel of size k and temporal stride s, the left temporal
    padding is k - s.  With k=3, s=1 this is the usual causal padding (2) and
    output t only reads inputs <= t.  With k=3, s=2 the padding is 1 and output
    t reads inputs 2t-1, 2t, 2t+1: output t is a representation of the block
    ending at input frame (t+1)*2 - 1, so it is still block-causal.
    The usual "pad k-1" rule for strided causal convs would silently drop the
    last input frame, so we use k - s here.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
        stride: int | tuple[int, int, int] = 1,
    ) -> None:
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride, stride)
        kt, kh, kw = kernel_size
        st, sh, sw = stride
        if kt < st:
            raise ValueError("CausalConv3d requires temporal kernel_size >= stride")
        super().__init__(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
        )
        self._temporal_pad = kt - st
        self._height_pad = kh // 2
        self._width_pad = kw // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # F.pad order for a 5D tensor: (W_left, W_right, H_top, H_bottom, T_left, T_right)
        if self._temporal_pad or self._height_pad or self._width_pad:
            x = F.pad(
                x,
                (
                    self._width_pad,
                    self._width_pad,
                    self._height_pad,
                    self._height_pad,
                    self._temporal_pad,
                    0,
                ),
            )
        return super().forward(x)


class RMSNorm5d(nn.Module):
    """Per-position RMSNorm over channels; no mixing over time or space."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return x * rms * self.weight


class CausalResBlock(nn.Module):
    """Residual block made of causal 3D convolutions (pre-normalized)."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm5d(in_channels)
        self.conv1 = CausalConv3d(in_channels, out_channels, 3)
        self.norm2 = RMSNorm5d(out_channels)
        self.conv2 = CausalConv3d(out_channels, out_channels, 3)
        self.dropout = nn.Dropout(dropout)
        self.skip = (
            CausalConv3d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.dropout(h)
        h = self.conv2(F.silu(self.norm2(h)))
        h = self.dropout(h)
        return h + self.skip(x)


class CausalDownsample(nn.Module):
    def __init__(self, channels: int, temporal: bool, spatial: bool) -> None:
        super().__init__()
        if not temporal and not spatial:
            self.conv: nn.Module = nn.Identity()
        else:
            stride = (2 if temporal else 1, 2 if spatial else 1, 2 if spatial else 1)
            self.conv = CausalConv3d(channels, channels, 3, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class CausalUpsample(nn.Module):
    """Nearest-neighbor 2x upsampling followed by a causal 3D convolution."""

    def __init__(self, in_channels: int, out_channels: int, temporal: bool, spatial: bool) -> None:
        super().__init__()
        self.temporal = temporal
        self.spatial = spatial
        self.conv = CausalConv3d(in_channels, out_channels, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.temporal:
            x = x.repeat_interleave(2, dim=2)
        if self.spatial:
            x = x.repeat_interleave(2, dim=3).repeat_interleave(2, dim=4)
        return self.conv(x)


class EncoderStage(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, temporal_down: bool, spatial_down: bool
    ) -> None:
        super().__init__()
        self.res = CausalResBlock(in_channels, out_channels)
        self.norm = RMSNorm5d(out_channels)
        self.down = CausalDownsample(out_channels, temporal_down, spatial_down)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.res(x)
        x = self.down(F.silu(self.norm(x)))
        return x


class DecoderStage(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, temporal_up: bool, spatial_up: bool
    ) -> None:
        super().__init__()
        self.up = CausalUpsample(in_channels, out_channels, temporal_up, spatial_up)
        self.res = CausalResBlock(out_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.up(x))


class TinyCausalVAE(nn.Module):
    """A small causal 3D convolutional VAE with Wan-like compression ratios.

    Args:
        cfg: :class:`VAEConfig`.  With the defaults and an input
            [B, 3, 8, 64, 64] the latent is [B, 4, 2, 8, 8].
    """

    def __init__(self, cfg: VAEConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or VAEConfig()
        c = self.cfg.base_channels
        n_stages = len(self.cfg.temporal_downsample)

        self.stem = CausalConv3d(3, c, 3)
        self.encoder_stages = nn.ModuleList()
        in_ch = c
        for i, (td, sd) in enumerate(
            zip(self.cfg.temporal_downsample, self.cfg.spatial_downsample)
        ):
            # Stage 0 stays at width c; later stages widen to 2c.
            out_ch = c if i == 0 else 2 * c
            self.encoder_stages.append(EncoderStage(in_ch, out_ch, td, sd))
            in_ch = out_ch
        self.encoder_norm = RMSNorm5d(in_ch)
        self.to_latent = CausalConv3d(in_ch, 2 * self.cfg.latent_channels, 3)

        self.from_latent = CausalConv3d(self.cfg.latent_channels, in_ch, 3)
        self.decoder_stages = nn.ModuleList()
        current_ch = in_ch
        for i in reversed(range(n_stages)):
            # Mirror the encoder channel widths: ..., 2c, c.
            out_ch = c if i == 0 else 2 * c
            td = self.cfg.temporal_downsample[i]
            sd = self.cfg.spatial_downsample[i]
            self.decoder_stages.append(DecoderStage(current_ch, out_ch, td, sd))
            current_ch = out_ch
        self.decoder_norm = RMSNorm5d(current_ch)
        self.to_rgb = CausalConv3d(current_ch, 3, 3)

    # ------------------------------------------------------------------ shape
    @property
    def latent_channels(self) -> int:
        return self.cfg.latent_channels

    def latent_shape(self, frames: int, height: int, width: int) -> tuple[int, int, int]:
        tf, sf = self.cfg.temporal_factor, self.cfg.spatial_factor
        if frames % tf or height % sf or width % sf:
            raise ValueError(
                f"frames must be divisible by {tf}, height/width by {sf}; "
                f"got frames={frames}, height={height}, width={width}"
            )
        return frames // tf, height // sf, width // sf

    def _validate_video(self, video: torch.Tensor) -> None:
        if video.ndim != 5:
            raise ValueError(f"expected video [B,3,T,H,W], got shape {tuple(video.shape)}")
        if video.shape[1] != 3:
            raise ValueError("video must have 3 RGB channels")
        self.latent_shape(video.shape[2], video.shape[3], video.shape[4])

    # ----------------------------------------------------------------- encode
    def encode_distribution(self, video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return posterior mean and log-variance, each [B,Cz,T',H',W']."""
        self._validate_video(video)
        h = self.stem(video)
        for stage in self.encoder_stages:
            h = stage(h)
        h = self.to_latent(F.silu(self.encoder_norm(h)))
        mean, logvar = h.chunk(2, dim=1)
        # Clamp only for numerical stability of the KL and sampling.
        return mean, logvar.clamp(-10.0, 10.0)

    def encode(self, video: torch.Tensor, sample: bool = False) -> torch.Tensor:
        """Encode a clip to latents. Default is the deterministic posterior mean."""
        mean, logvar = self.encode_distribution(video)
        if sample:
            return mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)
        return mean

    # ----------------------------------------------------------------- decode
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim != 5:
            raise ValueError(f"expected latents [B,Cz,T',H',W'], got {tuple(z.shape)}")
        if z.shape[1] != self.cfg.latent_channels:
            raise ValueError(
                f"latent channels {z.shape[1]} != configured {self.cfg.latent_channels}"
            )
        h = self.from_latent(z)
        for stage in self.decoder_stages:
            h = stage(h)
        return self.to_rgb(F.silu(self.decoder_norm(h)))

    # ---------------------------------------------------------------- forward
    def forward(self, video: torch.Tensor, sample: bool = True) -> dict[str, torch.Tensor]:
        mean, logvar = self.encode_distribution(video)
        z = mean
        if sample:
            z = mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)
        recon = self.decode(z)
        kl = 0.5 * (mean.pow(2) + logvar.exp() - 1.0 - logvar).sum(dim=(1, 2, 3, 4)).mean()
        return {"recon": recon, "latents": z, "mean": mean, "logvar": logvar, "kl": kl}
