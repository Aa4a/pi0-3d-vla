"""Loss functions for the VLA and for the toy VAE pretraining stage."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _as_binary_mask_tensor(
    logits: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize mask shapes to [B,1,H,W]; resize targets with nearest neighbour.

    ``[B,T,1,H,W]`` temporal logits/targets are flattened to ``[B*T,1,H,W]``
    so BCE and per-frame soft Dice work unchanged.  A ``[B,1,H,W]`` target
    may also be shared across all T frames.
    """
    logits = logits.float()
    if logits.ndim == 3:
        logits = logits.unsqueeze(1)
    target = target.float()
    if target.ndim == 3:
        target = target.unsqueeze(1)
    if logits.ndim == 5:
        if logits.shape[2] != 1:
            raise ValueError(
                f"temporal mask logits must be [B,T,1,H,W], got {tuple(logits.shape)}"
            )
        b, t = logits.shape[:2]
        if target.ndim == 4 and target.shape[0] == b and target.shape[1] == 1:
            target = target.unsqueeze(1).expand(
                b, t, 1, target.shape[-2], target.shape[-1]
            )
        if target.ndim != 5 or tuple(target.shape[:3]) != (b, t, 1):
            raise ValueError(
                f"mask target must be [B,T,1,H,W] or [B,1,H,W], got {tuple(target.shape)}"
            )
        logits = logits.flatten(0, 1)
        target = target.flatten(0, 1)
    if logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError(f"mask logits must be [B,1,H,W], got {tuple(logits.shape)}")
    if target.ndim != 4 or target.shape[1] != 1:
        raise ValueError(f"mask target must be [B,1,H,W], got {tuple(target.shape)}")
    if target.shape[-2:] != logits.shape[-2:]:
        target = F.interpolate(target, size=logits.shape[-2:], mode="nearest")
    if target.shape[0] != logits.shape[0]:
        raise ValueError("mask logits and targets have different batch sizes")
    return logits, target


def mask_loss_terms(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    dice_weight: float = 0.5,
    smooth: float = 1.0,
) -> dict[str, torch.Tensor]:
    """BCE-with-logits + soft Dice loss for binary target masks.

    Dice is computed per sample and averaged.  The target mask is the goal
    region, so positive pixels are usually a small fraction of the image; the
    Dice term keeps the model from collapsing to "all background".  Temporal
    tensors [B,T,1,H,W] are scored per frame after flattening B and T.
    """
    logits, target = _as_binary_mask_tensor(logits, target)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    dims = tuple(range(1, probs.ndim))
    intersection = (probs * target).sum(dim=dims)
    denominator = probs.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    dice_loss = (1.0 - dice).mean()
    return {
        "mask_bce": bce,
        "mask_dice_loss": dice_loss,
        "mask_loss": bce + dice_weight * dice_loss,
    }


def language_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Next-token cross entropy; labels equal to -100 are ignored (padding)."""
    if logits.ndim != 3:
        raise ValueError(f"instruction logits must be [B,L,V], got {tuple(logits.shape)}")
    if labels.shape != logits.shape[:2]:
        raise ValueError("labels shape must equal logits.shape[:2]")
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100
    )


def vla_loss(
    outputs: dict[str, torch.Tensor],
    mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    mask_weight: float = 1.0,
    language_weight: float = 1.0,
    dice_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined training objective and detached scalars for logging."""
    terms = mask_loss_terms(outputs["mask_logits"], mask, dice_weight=dice_weight)
    lm = language_loss(outputs["instruction_logits"], labels)
    total = mask_weight * terms["mask_loss"] + language_weight * lm
    parts = {
        "loss": float(total.detach().item()),
        "mask_loss": float(terms["mask_loss"].detach().item()),
        "mask_bce": float(terms["mask_bce"].detach().item()),
        "mask_dice_loss": float(terms["mask_dice_loss"].detach().item()),
        "language_loss": float(lm.detach().item()),
    }
    return total, parts


def vae_loss_terms(
    recon: torch.Tensor,
    video: torch.Tensor,
    kl: torch.Tensor,
    *,
    l1_weight: float = 1.0,
    kl_weight: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Reconstruction + KL for VAE pretraining (small KL weight stabilizes early training)."""
    if recon.shape != video.shape:
        raise ValueError(f"recon {tuple(recon.shape)} != video {tuple(video.shape)}")
    recon_l1 = F.l1_loss(recon, video)
    total = l1_weight * recon_l1 + kl_weight * kl
    return {"vae_loss": total, "recon_l1": recon_l1, "kl": kl}
