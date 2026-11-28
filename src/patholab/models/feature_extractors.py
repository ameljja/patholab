"""Frozen backbones that turn an image into a feature vector.

Every extractor maps a normalised (B, 3, H, W) batch to (B, D) features and is
used in eval mode without gradients: the backbone is never trained here.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torchvision import models


class ResNet50Features(nn.Module):
    """ResNet50 with the classification head removed: global-average-pooled 2048-d features."""

    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = models.resnet50(weights=weights)
        self.backbone.fc = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class PhikonFeatures(nn.Module):
    """Owkin Phikon (ViT-B/16, iBOT on TCGA): the CLS token of the last layer, 768-d."""

    def __init__(self, repo: str, revision: str) -> None:
        super().__init__()
        from transformers import ViTModel  # imported lazily: heavy and only needed here

        self.vit = ViTModel.from_pretrained(repo, revision=revision, add_pooling_layer=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vit(pixel_values=x).last_hidden_state[:, 0]


def build_extractor(fcfg: dict[str, Any]) -> nn.Module:
    """Build a frozen extractor from the 'features' config section."""
    name = fcfg["extractor"]
    if name == "resnet50":
        model: nn.Module = ResNet50Features(pretrained=fcfg.get("pretrained", True))
    elif name == "phikon":
        model = PhikonFeatures(fcfg["hf_repo"], fcfg["hf_revision"])
    else:
        raise ValueError(f"unknown extractor {name!r}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
