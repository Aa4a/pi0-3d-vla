from __future__ import annotations

import torch

from pi0_3d_vla.checkpoint import load_checkpoint, save_checkpoint
from pi0_3d_vla.config import tiny_debug_config
from pi0_3d_vla.model import Pi0VideoVLA
from pi0_3d_vla.vocab import toy_vocab


def test_checkpoint_roundtrip_preserves_outputs(tmp_path):
    torch.manual_seed(0)
    vocab = toy_vocab()
    cfg = tiny_debug_config(len(vocab))
    model = Pi0VideoVLA(cfg, vocab).eval()
    video = torch.randn(1, 3, cfg.max_frames, cfg.image_size, cfg.image_size)
    ids = torch.tensor([[vocab.bos_id, *vocab.encode("put the red block on the blue pad")]])
    with torch.no_grad():
        before = model(video, ids)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, step=7, metrics={"note": "roundtrip"})
    loaded, payload = load_checkpoint(path)
    loaded.eval()
    with torch.no_grad():
        after = loaded(video, ids)
    assert payload["step"] == 7
    assert payload["metrics"]["note"] == "roundtrip"
    assert torch.allclose(before["mask_logits"], after["mask_logits"], atol=1e-6)
    assert torch.allclose(before["instruction_logits"], after["instruction_logits"], atol=1e-6)
    assert loaded.config.vocab_size == len(vocab)
