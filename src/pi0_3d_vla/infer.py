"""Run a trained toy checkpoint on one synthetic clip and optionally save a figure.

    python -m pi0_3d_vla.infer \
        --checkpoint runs/tiny/checkpoint.pt \
        --data-seed 9000 --index 0 \
        --out artifacts/demo_prediction.png

This helper is CPU-friendly, but training a useful toy checkpoint is much
faster on a GPU.  On a laptop without PyTorch installed you can simply read
the code and docs; CI can run the unit tests elsewhere.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .metrics import hard_mask_scores
from .synthetic import PlanSyntheticDataset, SyntheticVideoDataset
from .visualize import make_prediction_panel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--index", type=int, default=0, help="which synthetic clip to render/test")
    parser.add_argument("--data-seed", type=int, default=9000, help="seed identifying the synthetic sample pool")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=0, help="0 means use the model maximum")
    parser.add_argument("--out", type=str, default="", help="optional path for a prediction figure PNG")
    return parser


@torch.no_grad()
def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.index < 0:
        raise ValueError("--index must be non-negative")
    device = torch.device(args.device)
    model, payload = load_checkpoint(args.checkpoint, map_location=device)
    model.eval()
    cfg = model.config
    if cfg.prompt_conditioned:
        dataset = PlanSyntheticDataset(
            args.index + 1,
            seed=args.data_seed,
            frames=cfg.max_frames,
            image_size=cfg.image_size,
            vocab=model.vocab,
            max_instruction_tokens=cfg.max_instruction_tokens,
        )
    else:
        dataset = SyntheticVideoDataset(
            args.index + 1,
            seed=args.data_seed,
            frames=cfg.max_frames,
            image_size=cfg.image_size,
            vocab=model.vocab,
            max_instruction_tokens=cfg.max_instruction_tokens,
            temporal_mask=cfg.temporal_mask,
        )
    sample = dataset[args.index]
    video = sample["video"].unsqueeze(0).to(device)
    prompt_ids = sample.get("prompt_ids")
    if prompt_ids is not None:
        prompt_ids = prompt_ids.unsqueeze(0).to(device)
    allowed = cfg.max_instruction_tokens - 1
    default_new = min(48, allowed) if cfg.prompt_conditioned else min(20, allowed)
    max_new = args.max_new_tokens if args.max_new_tokens > 0 else default_new
    max_new = min(max_new, allowed)
    generated = model.generate(video, max_new_tokens=max_new, prompt_ids=prompt_ids)
    ids = generated["instruction_ids"][0].detach().cpu().tolist()
    prediction = model.vocab.decode(ids)
    mask_logits = generated["mask_logits"].detach().cpu()
    iou, dice = hard_mask_scores(mask_logits, sample["mask"].unsqueeze(0).float())
    print("checkpoint step:", payload.get("step"))
    if "prompt" in sample:
        print("prompt       :", sample["prompt"])
    print("ground truth :", sample["instruction"])
    print("prediction   :", prediction)
    print(f"mask IoU={iou.mean().item():.3f}  Dice={dice.mean().item():.3f}  exact={prediction.strip() == sample['instruction'].strip()}")
    if args.out:
        path = make_prediction_panel(sample, prediction, mask_logits[0], args.out)
        print("saved figure:", Path(path))


if __name__ == "__main__":
    main()
