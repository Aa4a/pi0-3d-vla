from __future__ import annotations

import torch
import torch.nn.functional as F

from pi0_3d_vla.config import tiny_debug_config
from pi0_3d_vla.losses import language_loss, mask_loss_terms
from pi0_3d_vla.model import Pi0VideoVLA
from pi0_3d_vla.synthetic import SyntheticVideoDataset, collate_samples
from pi0_3d_vla.vocab import toy_vocab


def make_temporal_model(*, temporal_refiner: bool = False):
    torch.manual_seed(0)
    vocab = toy_vocab()
    cfg = tiny_debug_config(
        len(vocab), temporal_mask=True, temporal_refiner=temporal_refiner
    )
    return Pi0VideoVLA(cfg, vocab), vocab, cfg


def instruction_ids(vocab, batch: int):
    text = "put the red block on the blue pad"
    row = [vocab.bos_id, *vocab.encode(text)]
    return torch.tensor([row] * batch, dtype=torch.long)


def test_temporal_mask_shapes_loss_and_gradients():
    model, vocab, cfg = make_temporal_model()
    model.train()
    b = 2
    video = torch.randn(b, 3, cfg.max_frames, cfg.image_size, cfg.image_size)
    ids = instruction_ids(vocab, b)
    out = model(video, ids, return_aux=True)

    # tiny_debug_config: 8 frames -> 2 temporal slots, 32x32 -> 4x4 latent grid
    assert model.n_mask_slots == 2
    assert model.n_mask_tokens == 2 * 4 * 4
    assert out["mask_logits"].shape == (b, cfg.max_frames, 1, cfg.image_size, cfg.image_size)
    assert out["slot_mask_logits"].shape == (b, 2, 1, cfg.image_size, cfg.image_size)
    assert out["latents"].shape == (b, cfg.vae.latent_channels, 2, 4, 4)

    target = torch.zeros(b, cfg.max_frames, 1, cfg.image_size, cfg.image_size)
    target[..., 10:20, 10:20] = 1.0
    loss = mask_loss_terms(out["mask_logits"], target)["mask_loss"] + language_loss(
        out["instruction_logits"], ids
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert model.mask_queries.grad is not None
    assert torch.isfinite(model.mask_queries.grad).all()


def test_temporal_refiner_starts_as_identity():
    model, vocab, cfg = make_temporal_model(temporal_refiner=True)
    model.eval()
    b = 1
    video = torch.randn(b, 3, cfg.max_frames, cfg.image_size, cfg.image_size)
    ids = instruction_ids(vocab, b)
    with torch.no_grad():
        out = model(video, ids)
    expected = F.interpolate(
        out["slot_mask_logits"],
        size=(cfg.max_frames, cfg.image_size, cfg.image_size),
        mode="trilinear",
        align_corners=False,
    )
    assert model.frame_refiner is not None
    assert torch.allclose(out["mask_logits"], expected, atol=1e-5)


def test_temporal_mask_loss_accepts_shared_2d_target():
    logits = torch.randn(2, 4, 1, 8, 8, requires_grad=True)
    target = torch.zeros(2, 1, 8, 8)
    target[:, :, 2:4, 2:4] = 1.0
    shared = mask_loss_terms(logits, target)["mask_loss"]
    expanded = mask_loss_terms(
        logits, target[:, None].expand(2, 4, 1, 8, 8)
    )["mask_loss"]
    assert torch.allclose(shared, expanded)


def test_synthetic_temporal_mask_dataset_shapes():
    dataset = SyntheticVideoDataset(
        2, seed=0, frames=8, image_size=64, temporal_mask=True
    )
    item = dataset[0]
    assert tuple(item["mask"].shape) == (8, 1, 64, 64)
    # The toy goal pad is time-invariant; temporal mode expands it to all frames.
    assert torch.equal(item["mask"][0], item["mask"][-1])
    batch = collate_samples([dataset[0], dataset[1]])
    assert tuple(batch["mask"].shape) == (2, 8, 1, 64, 64)
