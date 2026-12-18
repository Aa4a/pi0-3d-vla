"""Train the toy pi0-style VLA on synthetic pick-and-place clips.

Example (run on a machine with PyTorch installed, not necessarily a GPU):

    python -m pi0_3d_vla.train --steps 300 --batch-size 16 --out runs/tiny

This is a teaching/verification script.  Its synthetic numbers say nothing
about real robot performance.  For real data, replace SyntheticVideoDataset
with a LeRobot/HDF5 dataset that yields the same batch keys.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoint import load_vae_checkpoint, save_checkpoint
from .config import ModelConfig
from .losses import vla_loss
from .metrics import evaluate_generation, evaluate_vla
from .model import Pi0VideoVLA
from .synthetic import PlanSyntheticDataset, SyntheticVideoDataset, collate_samples
from .vocab import toy_plan_vocab, toy_vocab


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay to ``min_ratio * peak_lr``."""
    if warmup_steps > 0 and step <= warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _infinite_batches(loader: DataLoader) -> Iterator[dict[str, Any]]:
    # ``itertools.cycle`` would cache every yielded batch in memory; restart the
    # iterator instead so this is safe for large datasets.
    while True:
        for batch in loader:
            yield batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-samples", type=int, default=2048)
    parser.add_argument("--val-samples", type=int, default=64)
    parser.add_argument("--data-seed", type=int, default=1000)
    parser.add_argument("--val-seed", type=int, default=9000)
    parser.add_argument("--out", type=str, default="runs/tiny")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--task", choices=("caption", "plan"), default="caption",
        help="caption: video -> instruction + mask (v0.1); "
             "plan: video + natural-language prompt -> timed step plan + per-frame mask",
    )
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=0, help="save checkpoint.pt every N steps; 0 disables")
    parser.add_argument("--gen-samples", type=int, default=8, help="free-running greedy generation samples at the end; 0 disables")
    parser.add_argument("--gen-max-new-tokens", type=int, default=20)
    parser.add_argument("--num-threads", type=int, default=0)
    parser.add_argument("--freeze-vae", action="store_true", help="keep the VAE encoder frozen (use with a pretrained VAE)")
    parser.add_argument("--vae-checkpoint", type=str, default="", help="optional TinyCausalVAE checkpoint from pi0_3d_vla.train_vae")
    parser.add_argument(
        "--temporal-mask", action="store_true",
        help="predict one mask per latent time slot (T'=latent frames) then upsample to [B,T,1,H,W]",
    )
    parser.add_argument(
        "--temporal-refiner", action="store_true",
        help="add a zero-initialized per-frame residual refiner on top of the slot mask (requires --temporal-mask)",
    )
    return parser


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Run training and return the summary dictionary (also written to disk)."""
    if args.steps < 1:
        raise ValueError("--steps must be >= 1")
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
    device = resolve_device(args.device)
    seed_everything(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "plan":
        vocab = toy_plan_vocab(8)
        config = ModelConfig(
            vocab_size=len(vocab),
            temporal_mask=True,
            temporal_refiner=args.temporal_refiner,
            prompt_conditioned=True,
            max_instruction_tokens=64,
        )
    else:
        vocab = toy_vocab()
        config = ModelConfig(
            vocab_size=len(vocab),
            temporal_mask=args.temporal_mask,
            temporal_refiner=args.temporal_refiner,
        )
    model = Pi0VideoVLA(config, vocab)
    if args.vae_checkpoint:
        vae, _ = load_vae_checkpoint(args.vae_checkpoint, map_location="cpu")
        if vae.cfg.latent_channels != config.vae.latent_channels:
            raise ValueError("VAE checkpoint latent_channels differs from the model configuration")
        if tuple(vae.cfg.temporal_downsample) != tuple(config.vae.temporal_downsample) or tuple(vae.cfg.spatial_downsample) != tuple(config.vae.spatial_downsample):
            raise ValueError("VAE checkpoint downsample pattern differs from the model configuration")
        model.vae.load_state_dict(vae.state_dict(), strict=True)
    model.set_vae_trainable(not args.freeze_vae)
    model.to(device)

    if args.task == "plan":
        train_ds = PlanSyntheticDataset(
            args.train_samples,
            seed=args.data_seed,
            frames=config.max_frames,
            image_size=config.image_size,
            vocab=vocab,
            max_instruction_tokens=config.max_instruction_tokens,
        )
        val_ds = PlanSyntheticDataset(
            args.val_samples,
            seed=args.val_seed,
            frames=config.max_frames,
            image_size=config.image_size,
            vocab=vocab,
            max_instruction_tokens=config.max_instruction_tokens,
        )
    else:
        train_ds = SyntheticVideoDataset(
            args.train_samples,
            seed=args.data_seed,
            frames=config.max_frames,
            image_size=config.image_size,
            vocab=vocab,
            max_instruction_tokens=config.max_instruction_tokens,
            temporal_mask=config.temporal_mask,
        )
        val_ds = SyntheticVideoDataset(
            args.val_samples,
            seed=args.val_seed,
            frames=config.max_frames,
            image_size=config.image_size,
            vocab=vocab,
            max_instruction_tokens=config.max_instruction_tokens,
            temporal_mask=config.temporal_mask,
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        collate_fn=collate_samples,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, min(args.batch_size, 16)),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=collate_samples,
    )
    if len(train_loader) == 0:
        raise ValueError("train_loader is empty: reduce --batch-size or increase --train-samples")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    parameter_counts = {
        "total": model.num_parameters(),
        "trainable": model.num_parameters(trainable_only=True),
    }
    run_config = {
        "args": vars(args),
        "model_config": config.to_dict(),
        "parameter_counts": parameter_counts,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    (out_dir / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print(
        f"device={device} total_params={parameter_counts['total']:,} "
        f"trainable_params={parameter_counts['trainable']:,} steps={args.steps}",
        flush=True,
    )

    warmup = min(args.warmup, max(1, args.steps // 5))
    started = time.perf_counter()
    model.train()
    log_path = out_dir / "train_log.jsonl"
    last_record: dict[str, Any] | None = None
    with log_path.open("w", encoding="utf-8") as log_file:
        batch_iterator = _infinite_batches(train_loader)
        for step in range(1, args.steps + 1):
            batch = next(batch_iterator)
            video = batch["video"].to(device)
            mask = batch["mask"].to(device)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            prompt_ids = batch.get("prompt_ids")
            if prompt_ids is not None:
                prompt_ids = prompt_ids.to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(video, input_ids, prompt_ids=prompt_ids)
            loss, parts = vla_loss(outputs, mask, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"non-finite gradient norm at step {step}")
            lr = args.lr * lr_scale(step, args.steps, warmup)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()

            record: dict[str, Any] = {
                "step": step,
                "lr": lr,
                "grad_norm": float(grad_norm),
                **parts,
                "seconds": time.perf_counter() - started,
            }
            if args.eval_every > 0 and step % args.eval_every == 0:
                val_metrics = evaluate_vla(model, val_loader, device, max_batches=args.eval_batches)
                record["val"] = val_metrics
                print(
                    f"  val step={step} loss={val_metrics['loss']:.4f} "
                    f"mask_iou={val_metrics['mask_iou']:.3f} token_acc={val_metrics['token_acc']:.3f}",
                    flush=True,
                )
            if args.save_every > 0 and step % args.save_every == 0:
                save_checkpoint(out_dir / "checkpoint.pt", model, step=step, metrics=record)
            if step == 1 or step == args.steps or (args.log_every > 0 and step % args.log_every == 0):
                print(
                    f"step {step:4d}/{args.steps} loss={record['loss']:.4f} "
                    f"mask={record['mask_loss']:.4f} lang={record['language_loss']:.4f} "
                    f"grad={record['grad_norm']:.3f} elapsed={record['seconds']:.1f}s",
                    flush=True,
                )
            log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            log_file.flush()
            last_record = record

    validation = evaluate_vla(model, val_loader, device)
    generation_summary: dict[str, Any] | None = None
    generation: dict[str, Any] | None = None
    if args.gen_samples > 0:
        indices = list(range(min(args.gen_samples, len(val_ds))))
        generation = evaluate_generation(
            model,
            val_ds,
            indices,
            device,
            max_new_tokens=min(args.gen_max_new_tokens, config.max_instruction_tokens - 1),
        )
        generation_summary = {key: value for key, value in generation.items() if key != "samples"}
        (out_dir / "generation.json").write_text(
            json.dumps(generation, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    summary = {
        "validation": validation,
        "generation_summary": generation_summary,
        "last_train_record": last_record,
        "parameter_counts": parameter_counts,
    }
    checkpoint_metrics = {
        "validation": validation,
        "generation_summary": generation_summary,
    }
    save_checkpoint(out_dir / "checkpoint.pt", model, step=args.steps, metrics=checkpoint_metrics)
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("validation:", json.dumps(validation, sort_keys=True), flush=True)
    if generation_summary is not None:
        print("generation:", json.dumps(generation_summary, sort_keys=True), flush=True)
    print(f"saved {out_dir / 'checkpoint.pt'}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    main()
