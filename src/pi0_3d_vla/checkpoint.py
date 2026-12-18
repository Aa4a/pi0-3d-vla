"""Checkpoint save/load for the teaching model and tiny VAE."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig, VAEConfig
from .model import Pi0VideoVLA
from .vae import TinyCausalVAE
from .vocab import SPECIAL_TOKENS, Vocab

FORMAT_VERSION = 1


def save_checkpoint(
    path: str | Path,
    model: Pi0VideoVLA,
    *,
    step: int = 0,
    metrics: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": FORMAT_VERSION,
        "model_config": model.config.to_dict(),
        "vocab": list(model.vocab.itos),
        "vocab_special_tokens": sorted(model.vocab.special_tokens),
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "step": int(step),
        "metrics": metrics or {},
    }
    torch.save(payload, path)
    return path


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[Pi0VideoVLA, dict[str, Any]]:
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # older PyTorch without the weights_only kwarg
        payload = torch.load(path, map_location=map_location)
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format: {payload.get('format_version')!r}")
    config = ModelConfig.from_dict(payload["model_config"])
    special_tokens = payload.get("vocab_special_tokens", SPECIAL_TOKENS)
    vocab = Vocab(payload["vocab"], special_tokens=special_tokens)
    model = Pi0VideoVLA(config, vocab)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(map_location)
    return model, payload


def save_vae_checkpoint(
    path: str | Path,
    vae: TinyCausalVAE,
    *,
    step: int = 0,
    metrics: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": FORMAT_VERSION,
            "vae_config": vae.cfg.__dict__.copy(),
            "state_dict": {key: value.detach().cpu() for key, value in vae.state_dict().items()},
            "step": int(step),
            "metrics": metrics or {},
        },
        path,
    )
    return path


def load_vae_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[TinyCausalVAE, dict[str, Any]]:
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=map_location)
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported VAE checkpoint format: {payload.get('format_version')!r}")
    vae = TinyCausalVAE(VAEConfig(**payload["vae_config"]))
    vae.load_state_dict(payload["state_dict"], strict=True)
    vae.to(map_location)
    return vae, payload
