from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from pi0_3d_vla.wan_adapter import WanVAEAdapter


class _FakePosterior:
    def __init__(self, raw):
        self.raw = raw
        self.sampled = False

    def mode(self):
        return self.raw

    def sample(self):
        self.sampled = True
        return self.raw + 0.5


class _FakeVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.tensor(1.0))
        self.config = SimpleNamespace(
            z_dim=2,
            latents_mean=[0.5, -1.0],
            latents_std=[2.0, 0.25],
            scale_factor_spatial=8,
            scale_factor_temporal=4,
        )
        self.raw = torch.arange(2 * 2 * 4 * 4, dtype=torch.float32).reshape(1, 2, 2, 4, 4) + 1.0
        self.last_decode_input = None

    def encode(self, video):
        return SimpleNamespace(latent_dist=_FakePosterior(self.raw))

    def decode(self, z):
        self.last_decode_input = z
        return SimpleNamespace(sample=z)


def test_adapter_normalizes_latents_and_freezes_backbone():
    backbone = _FakeVAE()
    adapter = WanVAEAdapter(backbone)
    assert adapter.latent_channels == 2
    assert adapter.latent_shape(9, 32, 32) == (3, 4, 4)
    assert adapter.latent_shape(17, 64, 64) == (5, 8, 8)
    assert all(not p.requires_grad for p in adapter.parameters())
    z = adapter.encode(torch.zeros(1, 3, 9, 32, 32))
    mean = torch.tensor([0.5, -1.0]).view(1, 2, 1, 1, 1)
    std = torch.tensor([2.0, 0.25]).view(1, 2, 1, 1, 1)
    assert torch.allclose(z, (backbone.raw - mean) / std)
    decoded = adapter.decode(z)
    assert torch.allclose(backbone.last_decode_input, backbone.raw)
    assert torch.allclose(decoded, backbone.raw)


def test_adapter_sampling_switch_and_spatial_validation():
    backbone = _FakeVAE()
    adapter = WanVAEAdapter(backbone, sample_posterior=True)
    z = adapter.encode(torch.zeros(1, 3, 9, 32, 32))
    assert not torch.allclose(z, (backbone.raw - adapter.latents_mean) / adapter.latents_std)
    try:
        adapter.latent_shape(9, 30, 32)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for non-multiple-of-8 spatial size")
