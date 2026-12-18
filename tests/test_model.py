from __future__ import annotations

import torch

from pi0_3d_vla.config import tiny_debug_config
from pi0_3d_vla.losses import language_loss, mask_loss_terms
from pi0_3d_vla.model import Pi0VideoVLA
from pi0_3d_vla.vocab import toy_vocab


def make_model():
    torch.manual_seed(0)
    vocab = toy_vocab()
    cfg = tiny_debug_config(len(vocab))
    return Pi0VideoVLA(cfg, vocab), vocab, cfg


def test_forward_shapes_and_all_heads_get_gradients():
    model, vocab, cfg = make_model()
    model.train()
    b = 2
    video = torch.randn(b, 3, cfg.max_frames, cfg.image_size, cfg.image_size)
    ids = torch.tensor(
        [[vocab.bos_id, *vocab.encode("put the red block on the blue pad")]] * b
    )
    out = model(video, ids, return_aux=True)
    assert out["mask_logits"].shape == (b, 1, cfg.image_size, cfg.image_size)
    assert out["instruction_logits"].shape == (b, ids.shape[1], len(vocab))
    assert out["latents"].shape == (b, cfg.vae.latent_channels, 2, 4, 4)

    mask = torch.zeros(b, 1, cfg.image_size, cfg.image_size)
    mask[:, :, 8:18, 8:18] = 1.0
    labels = ids.clone()
    loss = mask_loss_terms(out["mask_logits"], mask)["mask_loss"] + language_loss(
        out["instruction_logits"], labels
    )
    loss.backward()
    for name in (
        "video_proj.weight",
        "video_pos_embed",
        "mask_queries",
        "token_embedding.weight",
        "mask_head.weight",
        "lm_head.weight",
        "vae.stem.weight",
        "vae.to_latent.weight",
    ):
        parameter = dict(model.named_parameters())[name]
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_frozen_vae_uses_no_grad_and_keeps_trunk_trainable():
    model, vocab, cfg = make_model()
    model.set_vae_trainable(False)
    video = torch.randn(1, 3, cfg.max_frames, cfg.image_size, cfg.image_size)
    ids = torch.tensor([[vocab.bos_id, *vocab.encode("put the red block on the blue pad")]])
    out = model(video, ids)
    loss = out["mask_logits"].pow(2).mean() + out["instruction_logits"].pow(2).mean()
    loss.backward()
    assert model.vae.stem.weight.grad is None
    assert model.video_proj.weight.grad is not None
    assert model.mask_head.weight.grad is not None
    assert model.lm_head.weight.grad is not None


def test_generate_shapes_and_token_range():
    model, vocab, cfg = make_model()
    model.eval()
    b = 2
    video = torch.randn(b, 3, cfg.max_frames, cfg.image_size, cfg.image_size)
    generated = model.generate(video, max_new_tokens=6)
    ids = generated["instruction_ids"]
    assert 1 <= ids.shape[1] <= 6 and ids.shape[0] == b
    assert ids.min().item() >= 0 and ids.max().item() < len(vocab)
    # <pad> is never emitted by generate().
    assert not (ids == vocab.pad_id).any()
    assert generated["mask_logits"].shape == (b, 1, cfg.image_size, cfg.image_size)
    assert generated["finished"].shape == (b,)
    for row in ids:
        assert isinstance(vocab.decode(row.tolist()), str)
    assert not model.training  # generate() restores the previous mode (eval here)


def test_generate_restores_training_mode():
    model, vocab, cfg = make_model()
    model.train()
    video = torch.randn(1, 3, cfg.max_frames, cfg.image_size, cfg.image_size)
    model.generate(video, max_new_tokens=2)
    assert model.training


def test_forward_rejects_wrong_shapes():
    model, vocab, cfg = make_model()
    ids = torch.tensor([[vocab.bos_id]])
    try:
        model(torch.randn(1, 3, cfg.max_frames, cfg.image_size - 1, cfg.image_size), ids)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for wrong spatial size")
    try:
        model(torch.randn(1, 3, cfg.max_frames, cfg.image_size, cfg.image_size), torch.zeros(1, 0, dtype=torch.long))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for empty instruction prefix")
