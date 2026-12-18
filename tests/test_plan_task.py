from __future__ import annotations

import torch

from pi0_3d_vla.config import tiny_debug_config
from pi0_3d_vla.model import Pi0VideoVLA
from pi0_3d_vla.synthetic import PlanSyntheticDataset, collate_samples
from pi0_3d_vla.transformer import build_structured_attention_mask
from pi0_3d_vla.vocab import toy_plan_vocab


def test_structured_attention_with_prompt_prefix():
    mask = build_structured_attention_mask(3, 2, 4, n_prompt=2)[0, 0]
    assert mask.shape == (11, 11)
    # prompt -> prompt + video only
    assert mask[:2, :5].all()
    assert not mask[:2, 5:].any()
    # video -> video only
    assert mask[2:5, 2:5].all()
    assert not mask[2:5, :2].any()
    assert not mask[2:5, 5:].any()
    # mask -> prompt + video + mask, never instruction
    assert mask[5:7, :7].all()
    assert not mask[5:7, 7:].any()
    # instruction -> prompt + video + mask + causal instruction
    assert mask[7:, :7].all()
    for row in range(4):
        assert torch.equal(mask[7 + row, 7:], torch.arange(4) <= row)


def make_prompt_model():
    torch.manual_seed(0)
    vocab = toy_plan_vocab(8)
    cfg = tiny_debug_config(
        len(vocab), temporal_mask=True, prompt_conditioned=True
    )
    return Pi0VideoVLA(cfg, vocab), vocab, cfg


def plan_prefix(vocab, color: str, batch: int):
    row = [
        vocab.bos_id,
        vocab.stoi["<step>"],
        vocab.stoi["<t0>"],
        *vocab.encode(f"reach the {color} block"),
    ]
    return torch.tensor([row] * batch, dtype=torch.long)


def prompt_ids(vocab, color: str, batch: int):
    row = [vocab.bos_id, *vocab.encode(f"pick up the {color} block")]
    return torch.tensor([row] * batch, dtype=torch.long)


def test_prompt_conditioned_mask_and_plan():
    model, vocab, cfg = make_prompt_model()
    model.eval()
    b = 2
    video = torch.randn(b, 3, cfg.max_frames, cfg.image_size, cfg.image_size)
    plan = plan_prefix(vocab, "red", b)
    prompt_red = prompt_ids(vocab, "red", b)
    prompt_blue = prompt_ids(vocab, "blue", b)
    with torch.no_grad():
        out_red = model(video, plan, prompt_ids=prompt_red)
        out_blue = model(video, plan, prompt_ids=prompt_blue)
        changed_plan = plan.clone()
        changed_plan[:, -2] = vocab.stoi["blue"]
        out_plan_changed = model(video, changed_plan, prompt_ids=prompt_red)

    assert out_red["mask_logits"].shape == (
        b, cfg.max_frames, 1, cfg.image_size, cfg.image_size
    )
    assert out_red["instruction_logits"].shape == (b, plan.shape[1], len(vocab))
    # The prompt conditions both the per-frame mask and the timed plan.
    assert not torch.allclose(out_red["mask_logits"], out_blue["mask_logits"])
    assert not torch.allclose(
        out_red["instruction_logits"], out_blue["instruction_logits"]
    )
    # The plan prefix is an output; the mask branch cannot read it.
    assert torch.allclose(
        out_red["mask_logits"], out_plan_changed["mask_logits"], atol=1e-6
    )
    assert not torch.allclose(
        out_red["instruction_logits"], out_plan_changed["instruction_logits"]
    )


def test_prompt_conditioned_generate_shapes():
    model, vocab, cfg = make_prompt_model()
    model.eval()
    video = torch.randn(1, 3, cfg.max_frames, cfg.image_size, cfg.image_size)
    prompt = prompt_ids(vocab, "red", 1)
    generated = model.generate(video, max_new_tokens=3, prompt_ids=prompt)
    assert generated["instruction_ids"].shape[1] == 3
    assert generated["mask_logits"].shape == (
        1, cfg.max_frames, 1, cfg.image_size, cfg.image_size
    )


def test_plan_synthetic_dataset_and_collate():
    vocab = toy_plan_vocab(8)
    dataset = PlanSyntheticDataset(
        2, seed=0, frames=8, image_size=64, vocab=vocab,
        max_instruction_tokens=64,
    )
    item = dataset[0]
    assert tuple(item["video"].shape) == (3, 8, 64, 64)
    assert tuple(item["mask"].shape) == (8, 1, 64, 64)
    assert item["input_ids"][0].item() == vocab.bos_id
    assert item["labels"][-1].item() == vocab.eos_id
    assert vocab.decode(item["input_ids"]) == item["instruction"]
    assert item["prompt"].startswith("pick up the ")
    assert vocab.decode(item["prompt_ids"]) == item["prompt"]

    tokens = item["input_ids"].tolist()
    assert tokens.count(vocab.stoi["<step>"]) == 4
    assert vocab.stoi["<t0>"] in tokens and vocab.stoi["<t8>"] in tokens

    batch = collate_samples([dataset[0], dataset[1]])
    assert tuple(batch["mask"].shape) == (2, 8, 1, 64, 64)
    assert tuple(batch["video"].shape) == (2, 3, 8, 64, 64)
    assert batch["prompt_ids"].shape[0] == 2
    assert int((batch["prompt_ids"] == vocab.pad_id).sum()) >= 0
