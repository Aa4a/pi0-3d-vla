from __future__ import annotations

import torch

from pi0_3d_vla.checkpoint import load_checkpoint, save_checkpoint
from pi0_3d_vla.config import tiny_debug_config
from pi0_3d_vla.losses import vla_loss
from pi0_3d_vla.model import Pi0VideoVLA
from pi0_3d_vla.synthetic import SyntheticVideoDataset, collate_samples
from pi0_3d_vla.vocab import toy_vocab


def test_two_training_steps_and_checkpoint(tmp_path):
    """End-to-end integration with a deliberately tiny model (seconds on CPU)."""
    torch.manual_seed(0)
    vocab = toy_vocab()
    cfg = tiny_debug_config(len(vocab))
    model = Pi0VideoVLA(cfg, vocab)
    dataset = SyntheticVideoDataset(
        4,
        seed=0,
        frames=cfg.max_frames,
        image_size=cfg.image_size,
        vocab=vocab,
        max_instruction_tokens=cfg.max_instruction_tokens,
    )
    batch = collate_samples([dataset[0], dataset[1]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    initial = model.mask_head.weight.detach().clone()
    model.train()
    for _ in range(2):
        outputs = model(batch["video"], batch["input_ids"])
        loss, parts = vla_loss(outputs, batch["mask"], batch["labels"])
        assert torch.isfinite(loss)
        assert set(parts) >= {"loss", "mask_loss", "language_loss"}
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert not torch.equal(initial, model.mask_head.weight.detach())

    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, step=2)
    loaded, payload = load_checkpoint(path)
    loaded.eval()
    with torch.no_grad():
        generated = loaded.generate(batch["video"][:1], max_new_tokens=4)
    assert generated["instruction_ids"].shape[0] == 1
    assert generated["mask_logits"].shape == (1, 1, cfg.image_size, cfg.image_size)
    assert payload["step"] == 2
