from __future__ import annotations

import torch
import torch.nn.functional as F

from pi0_3d_vla.losses import language_loss, mask_loss_terms, vae_loss_terms


def test_mask_loss_prefers_the_correct_mask():
    target = torch.zeros(2, 1, 8, 8)
    target[:, :, 1:3, 1:3] = 1.0
    logits_good = torch.where(target > 0.5, torch.tensor(8.0), torch.tensor(-8.0))
    logits_bad = torch.where(target > 0.5, torch.tensor(-8.0), torch.tensor(8.0))
    good = mask_loss_terms(logits_good, target)
    bad = mask_loss_terms(logits_bad, target)
    assert good["mask_bce"] < 0.01
    assert good["mask_loss"] < bad["mask_loss"]


def test_mask_loss_accepts_coarse_to_fine_resizing():
    logits = torch.zeros(1, 1, 8, 8, requires_grad=True)
    target = torch.zeros(1, 1, 32, 32)
    target[:, :, 8:16, 8:16] = 1.0
    loss = mask_loss_terms(logits, target)["mask_loss"]
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None


def test_language_loss_ignores_padding():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 7)
    labels = torch.tensor([[1, 2, 3, -100], [4, 5, -100, -100]])
    loss = language_loss(logits, labels)
    manual = F.cross_entropy(logits.reshape(-1, 7), labels.reshape(-1), ignore_index=-100)
    assert torch.allclose(loss, manual)


def test_vae_loss_terms():
    video = torch.zeros(1, 3, 4, 8, 8)
    terms = vae_loss_terms(torch.zeros_like(video), video, torch.tensor(2.0), kl_weight=0.1)
    assert torch.isclose(terms["vae_loss"], torch.tensor(0.2))
    assert torch.isclose(terms["recon_l1"], torch.tensor(0.0))
