"""Model construction."""

from __future__ import annotations

from typing import Any

from torch import nn
from torchvision import models


def build_model(cfg: dict[str, Any]) -> nn.Module:
    """Backbone with a single-logit head for binary classification (tumour vs. no tumour)."""
    name = cfg["model"]["name"]
    pretrained = cfg["model"].get("pretrained", False)
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model
    raise ValueError(f"unknown model {name!r}")
