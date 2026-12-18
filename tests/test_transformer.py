from __future__ import annotations

import torch

from pi0_3d_vla.config import tiny_debug_config
from pi0_3d_vla.model import Pi0VideoVLA
from pi0_3d_vla.transformer import build_structured_attention_mask
from pi0_3d_vla.vocab import toy_vocab


def make_model():
    torch.manual_seed(0)
    vocab = toy_vocab()
    cfg = tiny_debug_config(len(vocab))
    return Pi0VideoVLA(cfg, vocab).eval(), vocab, cfg


def test_structured_attention_block_pattern():
    mask = build_structured_attention_mask(3, 2, 4, device=torch.device("cpu"))[0, 0]
    assert mask.shape == (9, 9)
    assert mask.dtype == torch.bool
    # video -> video only (bidirectional)
    assert mask[:3, :3].all()
    assert not mask[:3, 3:].any()
    # mask queries -> video + mask, never instruction
    assert mask[3:5, :3].all()
    assert mask[3:5, 3:5].all()
    assert not mask[3:5, 5:].any()
    # instruction -> video + mask + causal instruction prefix
    assert mask[5:, :5].all()
    for row in range(4):
        expected = torch.arange(4) <= row
        assert torch.equal(mask[5 + row, 5:], expected)


def test_mask_head_does_not_read_instruction_tokens():
    model, vocab, cfg = make_model()
    torch.manual_seed(4)
    video = torch.randn(1, 3, cfg.max_frames, cfg.image_size, cfg.image_size)
    ids_a = torch.tensor([[vocab.bos_id, *vocab.encode("put the red block on the blue pad")]])
    ids_b = torch.tensor([[vocab.bos_id, *vocab.encode("move the red block to the green pad")]])
    assert ids_a.shape == ids_b.shape
    with torch.no_grad():
        out_a = model(video, ids_a)
        out_b = model(video, ids_b)
    assert torch.allclose(out_a["mask_logits"], out_b["mask_logits"], atol=1e-6)
    assert not torch.allclose(out_a["instruction_logits"], out_b["instruction_logits"])


def test_instruction_attention_is_causal():
    model, vocab, cfg = make_model()
    torch.manual_seed(5)
    video = torch.randn(1, 3, cfg.max_frames, cfg.image_size, cfg.image_size)
    tokens = ["put", "the", "red", "block", "on", "the", "blue", "pad"]
    ids_a = torch.tensor([[vocab.bos_id, *[vocab.stoi[t] for t in tokens]]])
    ids_b = ids_a.clone()
    ids_b[0, -2] = vocab.stoi["green"]
    ids_b[0, -1] = vocab.stoi["red"]
    with torch.no_grad():
        out_a = model(video, ids_a)
        out_b = model(video, ids_b)
    # Changing the suffix cannot change logits at earlier positions.
    assert torch.allclose(
        out_a["instruction_logits"][:, :-2], out_b["instruction_logits"][:, :-2], atol=1e-6
    )
    assert not torch.allclose(
        out_a["instruction_logits"][:, -2:], out_b["instruction_logits"][:, -2:]
    )
    assert torch.allclose(out_a["mask_logits"], out_b["mask_logits"], atol=1e-6)


def test_video_tokens_are_the_source_of_both_outputs():
    model, vocab, cfg = make_model()
    torch.manual_seed(6)
    video = torch.randn(1, 3, cfg.max_frames, cfg.image_size, cfg.image_size)
    changed = video + 0.1 * torch.randn_like(video)
    ids = torch.tensor([[vocab.bos_id, *vocab.encode("put the red block on the blue pad")]])
    with torch.no_grad():
        out_a = model(video, ids)
        out_b = model(changed, ids)
    assert not torch.allclose(out_a["mask_logits"], out_b["mask_logits"])
    assert not torch.allclose(out_a["instruction_logits"], out_b["instruction_logits"])
