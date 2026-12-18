"""Configuration objects for the teaching model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class VAEConfig:
    """Configuration of the compact causal 3D VAE.

    The default downsample pattern is (no temporal, temporal, temporal) for time
    and (spatial, spatial, spatial) for space.  This gives a total 4x temporal
    and 8x spatial compression, the same compression ratios as the Wan2.1 VAE.
    """

    base_channels: int = 24
    latent_channels: int = 4
    temporal_downsample: tuple[bool, ...] = (False, True, True)
    spatial_downsample: tuple[bool, ...] = (True, True, True)

    def __post_init__(self) -> None:
        self.temporal_downsample = tuple(bool(x) for x in self.temporal_downsample)
        self.spatial_downsample = tuple(bool(x) for x in self.spatial_downsample)
        if len(self.temporal_downsample) != len(self.spatial_downsample):
            raise ValueError("temporal_downsample and spatial_downsample must have equal length")
        if len(self.temporal_downsample) < 1:
            raise ValueError("need at least one VAE stage")
        if self.base_channels < 1 or self.latent_channels < 1:
            raise ValueError("channel counts must be positive")

    @property
    def temporal_factor(self) -> int:
        return 2 ** sum(self.temporal_downsample)

    @property
    def spatial_factor(self) -> int:
        return 2 ** sum(self.spatial_downsample)


@dataclass
class ModelConfig:
    """Configuration of the unified pi0-style transformer."""

    vocab_size: int = 0
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    mlp_ratio: float = 3.0
    dropout: float = 0.0
    max_frames: int = 8
    image_size: int = 64
    max_instruction_tokens: int = 24
    vae: VAEConfig = field(default_factory=VAEConfig)
    # v0.1 default: one target-space mask [B,1,H,W] aligned with the last frame.
    # temporal_mask=True: one mask per latent time slot, T'=latent frames.
    temporal_mask: bool = False
    # Optional zero-initialized per-frame residual refiner on top of the slot
    # mask (takes per-frame RGB + frame difference + slot prior).
    temporal_refiner: bool = False
    # Prompt-conditioned plan mode: an extra natural-language prompt prefix
    # (e.g. "pick up the red block") conditions both mask and timed plan.
    prompt_conditioned: bool = False
    max_prompt_tokens: int = 16

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.max_instruction_tokens < 2:
            raise ValueError("max_instruction_tokens must be at least 2 (BOS + one token)")
        if self.temporal_refiner and not self.temporal_mask:
            raise ValueError("temporal_refiner requires temporal_mask=True")
        if self.max_prompt_tokens < 2:
            raise ValueError("max_prompt_tokens must be at least 2")
        # Divisibility is checked by the selected VAE backend.  TinyCausalVAE
        # needs T divisible by 4 and H/W divisible by 8; Wan needs T = 4n+1
        # (e.g. 9, 17, 33) and H/W divisible by 8.

    def latent_grid(self) -> tuple[int, int, int]:
        """TinyVAE latent (T, H, W) grid for the configured maximum input shape."""
        return (
            self.max_frames // self.vae.temporal_factor,
            self.image_size // self.vae.spatial_factor,
            self.image_size // self.vae.spatial_factor,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        data = dict(data)
        vae_data = dict(data.pop("vae", {}))
        return cls(vae=VAEConfig(**vae_data), **data)


def tiny_debug_config(
    vocab_size: int,
    *,
    temporal_mask: bool = False,
    temporal_refiner: bool = False,
    prompt_conditioned: bool = False,
) -> ModelConfig:
    """A very small configuration used by the unit tests and CPU smoke checks."""

    return ModelConfig(
        vocab_size=vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        mlp_ratio=2.0,
        max_frames=8,
        image_size=32,
        max_instruction_tokens=16,
        vae=VAEConfig(base_channels=8, latent_channels=2),
        temporal_mask=temporal_mask,
        temporal_refiner=temporal_refiner,
        prompt_conditioned=prompt_conditioned,
    )
