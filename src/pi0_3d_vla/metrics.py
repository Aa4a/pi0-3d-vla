"""Evaluation helpers: teacher-forced metrics and free-running generation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import torch

from .losses import vla_loss


@torch.no_grad()
def hard_mask_scores(logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample hard IoU and Dice at threshold 0.5.

    Empty ground truth and empty prediction count as a perfect match for that
    sample.  (All toy samples have a non-empty mask; this just keeps the helper
    safe for other datasets.)
    """
    if logits.ndim == 3:
        logits = logits.unsqueeze(1)
    if target.ndim == 3:
        target = target.unsqueeze(1)
    target = target.to(device=logits.device).float().gt(0.5)
    pred = torch.sigmoid(logits.float()).ge(0.5)
    dims = tuple(range(1, logits.ndim))
    inter = (pred & target).sum(dim=dims).float()
    union = (pred | target).sum(dim=dims).float()
    denom = pred.sum(dim=dims).float() + target.sum(dim=dims).float()
    iou = torch.where(union > 0, inter / union.clamp_min(1.0), torch.ones_like(inter))
    dice = torch.where(denom > 0, 2.0 * inter / denom.clamp_min(1.0), torch.ones_like(inter))
    return iou, dice


@torch.no_grad()
def evaluate_vla(
    model: torch.nn.Module,
    loader: Iterable[dict[str, Any]],
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Teacher-forced validation metrics: losses, mask IoU/Dice, token accuracy."""
    was_training = model.training
    model.eval()
    sums: dict[str, float] = defaultdict(float)
    count = 0
    token_correct = token_total = 0
    try:
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            video = batch["video"].to(device)
            mask = batch["mask"].to(device)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(video, input_ids)
            _, parts = vla_loss(outputs, mask, labels)
            batch_size = video.shape[0]
            count += batch_size
            for key, value in parts.items():
                sums[key] += value * batch_size

            iou, dice = hard_mask_scores(outputs["mask_logits"], mask)
            sums["mask_iou"] += float(iou.sum().item())
            sums["mask_dice"] += float(dice.sum().item())

            valid = labels.ne(-100)
            predicted = outputs["instruction_logits"].argmax(dim=-1)
            token_correct += int(((predicted == labels) & valid).sum().item())
            token_total += int(valid.sum().item())
            sequence_ok = ((predicted == labels) | ~valid).all(dim=1).float()
            sums["teacher_forced_exact"] += float(sequence_ok.sum().item())
    finally:
        model.train(was_training)

    if count == 0:
        raise ValueError("validation loader produced no batches")
    result = {key: value / count for key, value in sums.items()}
    result["token_acc"] = token_correct / max(1, token_total)
    return result


@torch.no_grad()
def evaluate_generation(
    model: torch.nn.Module,
    dataset: Any,
    indices: Iterable[int],
    device: torch.device,
    *,
    max_new_tokens: int = 20,
) -> dict[str, Any]:
    """Free-running greedy instruction generation + mask prediction per sample.

    This is the honest counterpart of teacher-forced exact match: at each
    position the model sees only tokens it generated itself.
    """
    was_training = model.training
    model.eval()
    rows: list[dict[str, Any]] = []
    try:
        for index in indices:
            sample = dataset[index]
            video = sample["video"].unsqueeze(0).to(device)
            mask = sample["mask"].unsqueeze(0).to(device)
            generated = model.generate(video, max_new_tokens=max_new_tokens)
            ids = generated["instruction_ids"][0].detach().cpu().tolist()
            prediction = model.vocab.decode(ids)
            iou, dice = hard_mask_scores(generated["mask_logits"], mask)
            ground_truth = sample["instruction"]
            rows.append(
                {
                    "index": int(index),
                    "ground_truth": ground_truth,
                    "prediction": prediction,
                    "exact": prediction.strip() == ground_truth.strip(),
                    "mask_iou": float(iou[0].item()),
                    "mask_dice": float(dice[0].item()),
                }
            )
    finally:
        model.train(was_training)

    if not rows:
        raise ValueError("evaluate_generation needs at least one index")
    return {
        "exact_match": sum(row["exact"] for row in rows) / len(rows),
        "mask_iou": sum(row["mask_iou"] for row in rows) / len(rows),
        "mask_dice": sum(row["mask_dice"] for row in rows) / len(rows),
        "samples": rows,
    }
