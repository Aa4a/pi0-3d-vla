"""PIL-only visualization for a toy prediction (no matplotlib dependency)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HEADER = 24
GAP = 8


def _font(size: int = 13) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _frame_to_uint8(frame: torch.Tensor) -> np.ndarray:
    """[3,H,W] in [-1,1] -> uint8 [H,W,3]."""
    array = frame.detach().float().cpu().clamp(-1.0, 1.0).permute(1, 2, 0).numpy()
    return np.rint((array + 1.0) * 127.5).clip(0, 255).astype(np.uint8)


def _overlay(frame: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.55) -> np.ndarray:
    out = frame.astype(np.float32)
    color_arr = np.asarray(color, dtype=np.float32)
    out[mask] = out[mask] * (1.0 - alpha) + color_arr * alpha
    return np.rint(out).clip(0, 255).astype(np.uint8)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = word if not current else current + " " + word
        if draw.textlength(candidate, font=font) <= width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def _image_panel(array: np.ndarray, title: str, scale: int) -> Image.Image:
    h, w = array.shape[:2]
    panel = Image.new("RGB", (w * scale, h * scale + HEADER), (24, 28, 34))
    image = Image.fromarray(array).resize((w * scale, h * scale), Image.Resampling.NEAREST)
    panel.paste(image, (0, HEADER))
    draw = ImageDraw.Draw(panel)
    draw.text((6, 4), title, fill=(236, 239, 241), font=_font(12))
    return panel


def _text_panel(title: str, lines: list[str], width: int, height: int, *, bg: tuple[int, int, int] = (246, 247, 249)) -> Image.Image:
    panel = Image.new("RGB", (width, height + HEADER), (24, 28, 34))
    draw = ImageDraw.Draw(panel)
    draw.text((6, 4), title, fill=(236, 239, 241), font=_font(12))
    draw.rectangle((0, HEADER, width, HEADER + height), fill=bg)
    font = _font(13)
    wrapped: list[str] = []
    for line in lines:
        wrapped.extend(_wrap(draw, line, font, width - 14))
    y = HEADER + 8
    for line in wrapped:
        draw.text((7, y), line, fill=(28, 34, 42), font=font)
        y += 18
        if y > HEADER + height - 14:
            break
    return panel


def make_prediction_panel(
    sample: dict[str, Any],
    prediction: str,
    mask_logits: torch.Tensor,
    out_path: str | Path,
    *,
    scale: int | None = None,
) -> Path:
    """Create a 2-row figure: video/GT mask on top, prediction/mask/text below.

    For temporal masks [T,1,H,W] (or targets [T,1,H,W]) the last frame is
    shown; the per-frame sequence is still returned by the model.
    """
    video = sample["video"].detach().float().cpu()  # [3,T,H,W]
    _, t, h, w = video.shape
    if scale is None:
        scale = max(1, 192 // h)
    cell_w, cell_h = w * scale, h * scale

    last = _frame_to_uint8(video[:, -1])
    gt_mask = sample["mask"].detach().float().cpu().numpy()
    if gt_mask.ndim == 4:
        gt_mask = gt_mask[-1]
    if gt_mask.ndim == 3:
        gt_mask = gt_mask[0]
    gt_bool = gt_mask > 0.5

    logits = mask_logits.detach().float().cpu()
    if logits.ndim == 4:
        logits = logits[-1] if logits.shape[0] == t else logits[0]
    if logits.ndim == 3:
        logits = logits[0]
    if tuple(logits.shape) != (h, w):
        logits = torch.nn.functional.interpolate(
            logits.view(1, 1, *logits.shape), size=(h, w), mode="bilinear", align_corners=False
        ).view(h, w)
    probability = torch.sigmoid(logits).numpy()
    pred_bool = probability >= 0.5

    indices = [0, t // 2, t - 1]
    frame_titles = [f"video: frame {i}" for i in indices]
    top = [
        _image_panel(_frame_to_uint8(video[:, i]), title, scale)
        for i, title in zip(indices, frame_titles)
    ]
    top.append(_image_panel(_overlay(last, gt_bool, (255, 72, 72)), "ground-truth target mask", scale))

    bottom = [
        _image_panel(_overlay(last, pred_bool, (38, 222, 128)), "predicted mask (p >= 0.5)", scale),
        _image_panel(
            np.repeat((probability.clip(0, 1) * 255).astype(np.uint8)[:, :, None], 3, axis=2),
            "predicted mask probability (0..1)",
            scale,
        ),
        _text_panel("ground-truth instruction", [sample["instruction"]], cell_w, cell_h),
        _text_panel("predicted instruction (greedy)", [prediction], cell_w, cell_h),
    ]
    # Keep every row the same height even if text wraps differently.
    row_height = cell_h + HEADER
    canvas = Image.new("RGB", (4 * cell_w + 3 * GAP, 2 * row_height + GAP), (10, 12, 16))
    for col, panel in enumerate(top + bottom):
        row, column = divmod(col, 4)
        canvas.paste(panel, (column * (cell_w + GAP), row * (row_height + GAP)))
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path
