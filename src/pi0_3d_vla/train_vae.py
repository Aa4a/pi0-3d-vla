"""Pretrain the tiny causal 3D VAE on synthetic clips (optional teaching step).

    python -m pi0_3d_vla.train_vae --steps 200 --out runs/vae_tiny
    python -m pi0_3d_vla.train --vae-checkpoint runs/vae_tiny/checkpoint.pt --freeze-vae

On real robot data the equivalent step is to load a *pretrained* 3D video VAE
(e.g. Wan2.1) and freeze it; nobody trains a video VAE from scratch for a
downstream VLA reference project.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .checkpoint import save_vae_checkpoint
from .config import VAEConfig
from .losses import vae_loss_terms
from .synthetic import SyntheticVideoDataset
from .train import lr_scale, resolve_device, seed_everything
from .vae import TinyCausalVAE


def _video_only_collate(batch: list[dict[str, Any]]) -> torch.Tensor:
    return torch.stack([item["video"] for item in batch])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--kl-weight", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-samples", type=int, default=512)
    parser.add_argument("--val-samples", type=int, default=32)
    parser.add_argument("--out", type=str, default="runs/vae_tiny")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--num-threads", type=int, default=0)
    return parser


def run_vae_training(args: argparse.Namespace) -> dict[str, Any]:
    if args.steps < 1:
        raise ValueError("--steps must be >= 1")
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = VAEConfig()
    vae = TinyCausalVAE(cfg).to(device)
    train_ds = SyntheticVideoDataset(args.train_samples, seed=5000 + args.seed, frames=8, image_size=64)
    val_ds = SyntheticVideoDataset(args.val_samples, seed=8000 + args.seed, frames=8, image_size=64)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0, collate_fn=_video_only_collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0, collate_fn=_video_only_collate
    )
    if len(train_loader) == 0:
        raise ValueError("train_loader is empty")
    optimizer = torch.optim.AdamW(vae.parameters(), lr=args.lr, weight_decay=0.0)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "vae_config": cfg.__dict__,
                "parameter_counts": {"total": sum(p.numel() for p in vae.parameters())},
                "device": str(device),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"device={device} vae_params={sum(p.numel() for p in vae.parameters()):,}", flush=True)

    started = time.perf_counter()
    iterator = iter(train_loader)
    vae.train()
    warmup = min(20, max(1, args.steps // 5))
    with (out_dir / "train_log.jsonl").open("w", encoding="utf-8") as log_file:
        for step in range(1, args.steps + 1):
            try:
                video = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                video = next(iterator)
            video = video.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = vae(video, sample=True)
            terms = vae_loss_terms(out["recon"], video, out["kl"], kl_weight=args.kl_weight)
            loss = terms["vae_loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite VAE loss at step {step}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            lr = args.lr * lr_scale(step, args.steps, warmup, min_ratio=0.1)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            record = {
                "step": step,
                "lr": lr,
                "loss": float(loss.detach()),
                "recon_l1": float(terms["recon_l1"].detach()),
                "kl": float(terms["kl"].detach()),
                "grad_norm": float(grad_norm),
                "seconds": time.perf_counter() - started,
            }
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                print(
                    f"step {step:4d}/{args.steps} loss={record['loss']:.4f} "
                    f"recon_l1={record['recon_l1']:.4f} kl={record['kl']:.1f}",
                    flush=True,
                )

    vae.eval()
    val_recon = val_kl = 0.0
    val_count = 0
    with torch.no_grad():
        for video in val_loader:
            video = video.to(device)
            out = vae(video, sample=False)
            val_recon += float(torch.nn.functional.l1_loss(out["recon"], video).item()) * video.shape[0]
            val_kl += float(out["kl"].item()) * video.shape[0]
            val_count += video.shape[0]
    metrics = {"val_recon_l1": val_recon / val_count, "val_kl": val_kl / val_count}
    save_vae_checkpoint(out_dir / "checkpoint.pt", vae, step=args.steps, metrics=metrics)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("saved", out_dir / "checkpoint.pt", "metrics", metrics, flush=True)
    return metrics


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_vae_training(args)


if __name__ == "__main__":
    main()
