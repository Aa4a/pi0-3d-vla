from __future__ import annotations

import pytest
import torch

from pi0_3d_vla.config import VAEConfig
from pi0_3d_vla.vae import TinyCausalVAE


def make_vae() -> TinyCausalVAE:
    torch.manual_seed(0)
    return TinyCausalVAE(VAEConfig(base_channels=8, latent_channels=2)).eval()


def test_shape_contract():
    vae = make_vae()
    x = torch.randn(2, 3, 8, 32, 32)
    assert vae.cfg.temporal_factor == 4
    assert vae.cfg.spatial_factor == 8
    assert vae.latent_shape(8, 32, 32) == (2, 4, 4)
    with torch.no_grad():
        out = vae(x, sample=False)
        assert out["latents"].shape == (2, 2, 2, 4, 4)
        assert out["recon"].shape == x.shape
        assert torch.equal(vae.encode(x), out["mean"])
        assert vae.decode(out["latents"]).shape == x.shape
        assert torch.isfinite(out["kl"]).item()


def test_reconstruction_and_kl_backprop():
    torch.manual_seed(1)
    vae = TinyCausalVAE(VAEConfig(base_channels=8, latent_channels=2)).train()
    x = torch.randn(1, 3, 8, 32, 32)
    out = vae(x, sample=True)
    loss = out["recon"].pow(2).mean() + 1e-4 * out["kl"]
    loss.backward()
    for parameter in (
        vae.stem.weight,
        vae.to_latent.weight,
        vae.from_latent.weight,
        vae.to_rgb.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_temporal_causality_of_encoder():
    vae = make_vae()
    torch.manual_seed(2)
    x = torch.randn(1, 3, 8, 32, 32)
    changed = x.clone()
    # Latent frame 0 is built from input frames 0..3 only.
    changed[:, :, 4:] = torch.randn_like(changed[:, :, 4:])
    with torch.no_grad():
        z1 = vae.encode(x)
        z2 = vae.encode(changed)
    assert torch.allclose(z1[:, :, :1], z2[:, :, :1], atol=1e-5)
    assert not torch.allclose(z1[:, :, 1:], z2[:, :, 1:])


def test_last_input_frames_are_not_silently_dropped():
    vae = make_vae()
    torch.manual_seed(3)
    x = torch.randn(1, 3, 8, 32, 32)
    changed = x.clone()
    changed[:, :, -1] = torch.randn_like(changed[:, :, -1])
    with torch.no_grad():
        z1 = vae.encode(x)
        z2 = vae.encode(changed)
    assert torch.allclose(z1[:, :, :1], z2[:, :, :1], atol=1e-5)
    # Latent frame 1 represents the causal block ending at input frame 7, so
    # it must see the last frame.
    assert not torch.allclose(z1[:, :, 1:], z2[:, :, 1:])


@pytest.mark.parametrize(
    "shape",
    [
        (1, 3, 10, 32, 32),  # T not divisible by 4
        (1, 3, 8, 30, 32),   # H not divisible by 8
        (1, 2, 8, 32, 32),   # not RGB
    ],
)
def test_bad_video_shapes_raise(shape):
    vae = make_vae()
    with pytest.raises(ValueError):
        vae.encode(torch.randn(*shape))
