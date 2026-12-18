from __future__ import annotations

import torch

from pi0_3d_vla.synthetic import PAD_SIZE, SyntheticVideoDataset, collate_samples, render_sample
from pi0_3d_vla.vocab import toy_vocab


def test_render_sample_contract_and_mask_area():
    raw = render_sample(0, seed=123, frames=8, image_size=64)
    assert raw["video"].shape == (8, 64, 64, 3)
    assert raw["video"].dtype.name == "uint8"
    assert raw["mask"].shape == (64, 64)
    assert raw["mask"].sum() == PAD_SIZE * PAD_SIZE
    assert set(raw["mask"].ravel().tolist()) <= {0.0, 1.0}
    assert raw["object_color"] != raw["goal_color"]
    assert raw["instruction"].startswith(("put", "place", "move", "carry"))
    again = render_sample(0, seed=123, frames=8, image_size=64)
    assert (raw["video"] == again["video"]).all()
    assert raw["instruction"] == again["instruction"]


def test_dataset_item_and_token_alignment():
    vocab = toy_vocab()
    ds = SyntheticVideoDataset(4, seed=7, frames=8, image_size=64, vocab=vocab)
    item = ds[0]
    assert tuple(item["video"].shape) == (3, 8, 64, 64)
    assert item["video"].dtype == torch.float32
    assert item["video"].min() >= -1.0 and item["video"].max() <= 1.0
    assert tuple(item["mask"].shape) == (1, 64, 64)
    assert item["input_ids"][0].item() == vocab.bos_id
    assert item["labels"][-1].item() == vocab.eos_id
    assert vocab.decode(item["input_ids"].tolist()) == item["instruction"]
    assert vocab.decode(item["labels"].tolist()) == item["instruction"]
    assert len(item["input_ids"]) == len(item["labels"])


def test_dataset_is_deterministic_and_varies():
    a = SyntheticVideoDataset(8, seed=11, frames=8, image_size=64)
    b = SyntheticVideoDataset(8, seed=11, frames=8, image_size=64)
    assert torch.equal(a[3]["video"], b[3]["video"])
    assert a[3]["instruction"] == b[3]["instruction"]
    texts = {a[i]["instruction"] for i in range(8)}
    assert len(texts) > 1
    assert not torch.equal(a[0]["video"], a[1]["video"])


def test_collate_pads_labels_and_stacks_tensors():
    ds = SyntheticVideoDataset(4, seed=3, frames=8, image_size=64)
    first, second = ds[0], ds[1]
    # Make instruction lengths differ to exercise padding.
    first = dict(first, input_ids=first["input_ids"][:5], labels=first["labels"][:5])
    batch = collate_samples([first, second])
    assert batch["video"].shape == (2, 3, 8, 64, 64)
    assert batch["mask"].shape == (2, 1, 64, 64)
    assert batch["input_ids"].shape == (2, max(5, len(second["input_ids"])))
    assert batch["labels"][0, 5:].eq(-100).all()
    assert batch["input_ids"][0, 5:].eq(0).all()
    assert batch["instruction"] == [first["instruction"], second["instruction"]]


def test_small_image_size_works_for_tiny_configs():
    raw = render_sample(1, seed=0, frames=8, image_size=32)
    assert raw["video"].shape == (8, 32, 32, 3)
    assert raw["mask"].sum() == PAD_SIZE * PAD_SIZE
