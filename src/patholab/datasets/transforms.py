"""Augmentations for H&E patches.

Why these and not others:
- 90-degree rotations and flips: a tissue section has no canonical orientation,
  so every rotated/mirrored patch is an equally realistic sample. Multiples of
  90 degrees keep the square patch intact (no interpolation, no black corners).
- Mild colour jitter: the same tissue looks bluer or pinker depending on the lab,
  stain batch and scanner. Small jitter teaches the model to rely on morphology
  (cell/nucleus shape) rather than the exact hue of one hospital.
- No crops/zooms: the label refers to the central 32x32 region and all patches
  share the same magnification, so scale changes would only create unrealistic data.
"""

from __future__ import annotations

from typing import Any

import torch
from torchvision.transforms import v2


class RandomRot90(torch.nn.Module):
    """Rotate a CHW tensor by a random multiple of 90 degrees."""

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        k = int(torch.randint(0, 4, ()).item())
        return torch.rot90(img, k, dims=(-2, -1))


def build_transforms(cfg: dict[str, Any], train: bool) -> v2.Compose:
    """Build the pipeline from the 'augment' and 'model' config sections.

    Input: HWC uint8 numpy array. Output: normalised CHW float tensor.
    """
    steps: list[torch.nn.Module] = [v2.ToImage()]
    aug = cfg.get("augment", {})
    if train:
        if aug.get("rot90"):
            steps.append(RandomRot90())
        if aug.get("hflip"):
            steps.append(v2.RandomHorizontalFlip())
        if aug.get("vflip"):
            steps.append(v2.RandomVerticalFlip())
        if jitter := aug.get("color_jitter"):
            steps.append(v2.ColorJitter(**jitter))
    steps += [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=cfg["model"]["normalize_mean"], std=cfg["model"]["normalize_std"]),
    ]
    return v2.Compose(steps)
