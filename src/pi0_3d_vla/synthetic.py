"""Toy robot pick-and-place videos: a CPU-only sanity-check dataset.

This is a *teaching fixture*, not a robotics benchmark.  Each clip draws a
parallel-jaw gripper that closes on a coloured block, carries it to a coloured
target pad, and releases/holds it there.  The supervision is exact:

* target-space mask: pixels of the goal pad (a target region for the motion);
* instruction: e.g. "put the red block on the blue pad".

The point is to make every tensor shape and every loss term checkable without
downloading any robot dataset or model weights.  Do not report metrics on this
fixture as evidence of real-world manipulation ability.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .vocab import (
    COLOR_NAMES,
    VERB_PREP,
    Vocab,
    instruction_for,
    toy_plan_vocab,
    toy_vocab,
)

COLOR_RGB: dict[str, tuple[int, int, int]] = {
    "red": (214, 64, 69),
    "blue": (64, 112, 214),
    "green": (62, 166, 100),
    "yellow": (232, 187, 48),
}
BACKGROUND = (233, 236, 239)
GRIPPER_DARK = (54, 58, 66)
GRIPPER_MID = (92, 98, 109)

OBJECT_SIZE = 10
PAD_SIZE = 16


def _fill_rect(
    image: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
) -> None:
    """Fill a half-open [x0,x1) x [y0,y1) rectangle, clipping to the canvas."""
    h, w = image.shape[:2]
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 > x0 and y1 > y0:
        image[y0:y1, x0:x1] = color


def _sample_centers(rng: np.random.Generator, image_size: int) -> tuple[tuple[int, int], tuple[int, int]]:
    margin = PAD_SIZE // 2 + 1
    low, high = margin, image_size - margin
    if high <= low:
        raise ValueError(f"image_size={image_size} is too small for PAD_SIZE={PAD_SIZE}")
    minimum_distance = max(1.0, 0.34 * image_size)
    for _ in range(2000):
        start = (int(rng.integers(low, high)), int(rng.integers(low, high)))
        goal = (int(rng.integers(low, high)), int(rng.integers(low, high)))
        if (start[0] - goal[0]) ** 2 + (start[1] - goal[1]) ** 2 >= minimum_distance**2:
            return start, goal
    raise RuntimeError("could not sample two sufficiently separated object positions")


def render_sample(
    index: int,
    *,
    seed: int = 0,
    frames: int = 8,
    image_size: int = 64,
) -> dict[str, Any]:
    """Render one deterministic clip and its labels as numpy arrays.

    Returns a dict with ``video`` uint8 [T,H,W,3], ``mask`` float32 [H,W],
    ``instruction`` str, ``object_color``, ``goal_color``, ``start``, ``goal``
    (x,y centers), ``verb`` and ``prep``.
    """
    if frames < 2:
        raise ValueError("frames must be at least 2")
    rng = np.random.default_rng(seed + index)
    start, goal = _sample_centers(rng, image_size)
    object_color = COLOR_NAMES[int(rng.integers(0, len(COLOR_NAMES)))]
    goal_choices = [name for name in COLOR_NAMES if name != object_color]
    goal_color = goal_choices[int(rng.integers(0, len(goal_choices)))]
    verb, prep = VERB_PREP[int(rng.integers(0, len(VERB_PREP)))]
    instruction = instruction_for(object_color, goal_color, verb, prep)

    half_obj = OBJECT_SIZE // 2
    half_pad = PAD_SIZE // 2
    gx, gy = goal
    frames_uint8: list[np.ndarray] = []
    object_masks: list[np.ndarray] = []
    for t in range(frames):
        u = t / (frames - 1)
        smooth = u * u * (3.0 - 2.0 * u)
        cx = int(round(start[0] + (goal[0] - start[0]) * smooth))
        cy = int(round(start[1] + (goal[1] - start[1]) * smooth))
        image = np.empty((image_size, image_size, 3), dtype=np.uint8)
        image[:] = BACKGROUND

        # Goal pad (the target-space region we supervise with the mask).
        _fill_rect(image, gx - half_pad, gy - half_pad, gx + half_pad, gy + half_pad, COLOR_RGB[goal_color])

        # Simple top-down parallel-jaw gripper.  Open on frame 0, closed after.
        gap = 4 if t == 0 else 1
        _fill_rect(image, cx - 18, cy - 22, cx + 19, cy - 15, GRIPPER_MID)  # palm
        finger_y0, finger_y1 = cy - 15, cy + half_obj + 3
        _fill_rect(image, cx - half_obj - gap - 3, finger_y0, cx - half_obj - gap, finger_y1, GRIPPER_DARK)
        _fill_rect(image, cx + half_obj + gap, finger_y0, cx + half_obj + gap + 3, finger_y1, GRIPPER_DARK)

        # Object in front of the pad and between the fingers.
        _fill_rect(image, cx - half_obj, cy - half_obj, cx + half_obj, cy + half_obj, COLOR_RGB[object_color])
        frames_uint8.append(image)
        object_mask = np.zeros((image_size, image_size), dtype=np.float32)
        object_mask[cy - half_obj : cy + half_obj, cx - half_obj : cx + half_obj] = 1.0
        object_masks.append(object_mask)

    mask = np.zeros((image_size, image_size), dtype=np.float32)
    mask[gy - half_pad : gy + half_pad, gx - half_pad : gx + half_pad] = 1.0
    return {
        "video": np.stack(frames_uint8, axis=0),
        "mask": mask,
        "object_masks": np.stack(object_masks, axis=0),
        "instruction": instruction,
        "object_color": object_color,
        "goal_color": goal_color,
        "start": start,
        "goal": goal,
        "verb": verb,
        "prep": prep,
    }


class SyntheticVideoDataset(Dataset):
    """On-the-fly toy dataset.

    Args:
        num_samples: dataset length (samples are generated on demand).
        seed: base random seed; sample i deterministically uses ``seed + i``.
        frames / image_size: clip shape; keep consistent with ``ModelConfig``.
        vocab: tokenizer; defaults to ``toy_vocab()``.
        max_instruction_tokens: maximum length of ``input_ids`` / ``labels``.
    """

    def __init__(
        self,
        num_samples: int = 256,
        *,
        seed: int = 0,
        frames: int = 8,
        image_size: int = 64,
        vocab: Vocab | None = None,
        max_instruction_tokens: int = 24,
        temporal_mask: bool = False,
    ) -> None:
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.frames = int(frames)
        self.image_size = int(image_size)
        self.vocab = vocab or toy_vocab()
        self.max_instruction_tokens = int(max_instruction_tokens)
        self.temporal_mask = bool(temporal_mask)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += self.num_samples
        if not 0 <= index < self.num_samples:
            raise IndexError(index)
        raw = render_sample(
            index, seed=self.seed, frames=self.frames, image_size=self.image_size
        )
        video = torch.from_numpy(raw["video"]).permute(0, 3, 1, 2).float()
        video = video.div(127.5).sub(1.0)  # [0,255] -> [-1,1]
        mask = torch.from_numpy(raw["mask"]).unsqueeze(0)  # [1,H,W]
        if self.temporal_mask:
            # The toy goal-pad region is time-invariant.  Expand it to a
            # per-frame mask [T,1,H,W] so the temporal head/loss can be
            # exercised; real datasets should provide per-frame labels.
            mask = mask.unsqueeze(0).expand(self.frames, -1, -1, -1).clone()

        tokens = [self.vocab.bos_id, *self.vocab.encode(raw["instruction"]), self.vocab.eos_id]
        if len(tokens) - 1 > self.max_instruction_tokens:
            raise ValueError(
                f"instruction needs {len(tokens) - 1} prefix tokens, "
                f"max_instruction_tokens={self.max_instruction_tokens}"
            )
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        labels = torch.tensor(tokens[1:], dtype=torch.long)
        return {
            "video": video,
            "mask": mask,
            "input_ids": input_ids,
            "labels": labels,
            "instruction": raw["instruction"],
        }


class PlanSyntheticDataset(Dataset):
    """Prompt-conditioned timed-plan toy dataset.

    Training item fields:
      video       [3,T,H,W]
      prompt_ids  [P]       BOS + "pick up the {color} block"
      input_ids   [L]       timed-plan prefix tokens
      labels      [L]       next-token targets (shifted input_ids)
      mask        [T,1,H,W] per-frame moving-object mask
      instruction str       readable plan text (without time tokens)
      prompt      str

    The timed plan token format is::

      [BOS] (<step> <t_start> <t_end> action words...)* [EOS]

    End times are exclusive frame indices (``<tT>`` is allowed).
    """

    def __init__(
        self,
        num_samples: int = 256,
        *,
        seed: int = 0,
        frames: int = 8,
        image_size: int = 64,
        vocab: Vocab | None = None,
        max_instruction_tokens: int = 64,
    ) -> None:
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.frames = int(frames)
        self.image_size = int(image_size)
        self.vocab = vocab or toy_plan_vocab(self.frames)
        self.max_instruction_tokens = int(max_instruction_tokens)
        if self.frames < 4:
            raise ValueError("PlanSyntheticDataset needs at least 4 frames")

    def __len__(self) -> int:
        return self.num_samples

    def _steps(self, raw: dict[str, Any]) -> list[tuple[int, int, str]]:
        cuts = [int(round(self.frames * k / 4)) for k in range(5)]
        if len(set(cuts)) != 5:
            raise ValueError("frames must allow four non-empty plan intervals")
        color = raw["object_color"]
        goal = raw["goal_color"]
        return [
            (cuts[0], cuts[1], f"reach the {color} block"),
            (cuts[1], cuts[2], "close the gripper"),
            (cuts[2], cuts[3], f"lift the {color} block"),
            (cuts[3], cuts[4], f"put the {color} block on the {goal} pad"),
        ]

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += self.num_samples
        if not 0 <= index < self.num_samples:
            raise IndexError(index)
        raw = render_sample(
            index, seed=self.seed, frames=self.frames, image_size=self.image_size
        )
        video = torch.from_numpy(raw["video"]).permute(0, 3, 1, 2).float()
        video = video.div(127.5).sub(1.0)
        mask = torch.from_numpy(raw["object_masks"]).unsqueeze(1)  # [T,1,H,W]

        prompt_text = f"pick up the {raw['object_color']} block"
        prompt_ids = torch.tensor(
            [self.vocab.bos_id, *self.vocab.encode(prompt_text)], dtype=torch.long
        )

        step_token = self.vocab.stoi["<step>"]
        tokens = [self.vocab.bos_id]
        plan_text: list[str] = []
        for start, end, text in self._steps(raw):
            tokens.extend(
                [
                    step_token,
                    self.vocab.stoi[f"<t{start}>"],
                    self.vocab.stoi[f"<t{end}>"],
                    *self.vocab.encode(text),
                ]
            )
            plan_text.append(text)
        tokens.append(self.vocab.eos_id)
        if len(tokens) - 1 > self.max_instruction_tokens:
            raise ValueError(
                f"plan needs {len(tokens) - 1} prefix tokens, "
                f"max_instruction_tokens={self.max_instruction_tokens}"
            )
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        labels = torch.tensor(tokens[1:], dtype=torch.long)
        return {
            "video": video,
            "mask": mask,
            "prompt_ids": prompt_ids,
            "input_ids": input_ids,
            "labels": labels,
            "instruction": " ".join(plan_text),
            "prompt": prompt_text,
        }


def collate_samples(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable-length instructions and stack the fixed-shape tensors."""
    if not batch:
        raise ValueError("empty batch")
    vocab_pad_id = 0  # <pad> is always id 0 in toy_vocab()
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = torch.full((len(batch), max_len), vocab_pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for row, item in enumerate(batch):
        length = len(item["input_ids"])
        input_ids[row, :length] = item["input_ids"]
        labels[row, :length] = item["labels"]
    result = {
        "video": torch.stack([item["video"] for item in batch]),
        "mask": torch.stack([item["mask"] for item in batch]),
        "input_ids": input_ids,
        "labels": labels,
        "instruction": [item["instruction"] for item in batch],
    }
    if "prompt_ids" in batch[0]:
        max_prompt = max(len(item["prompt_ids"]) for item in batch)
        prompt_ids = torch.full(
            (len(batch), max_prompt), vocab_pad_id, dtype=torch.long
        )
        for row, item in enumerate(batch):
            length = len(item["prompt_ids"])
            prompt_ids[row, :length] = item["prompt_ids"]
        result["prompt_ids"] = prompt_ids
    return result
