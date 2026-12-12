"""Frozen feature-backbone factory.

The backbone is NOT trained (Section 8). It maps a frame to a compact embedding;
every frame is embedded once and cached, and all later modules operate on the
cached vectors. Default is ResNet-18 (ImageNet, torchvision built-in). ViT-S is
available when `timm` is installed.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models, transforms

# ImageNet normalization (matches torchvision pretrained weights).
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(image_size: int = 128) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ]
    )


def build_backbone(name: str = "resnet18", frozen: bool = True) -> tuple[nn.Module, int]:
    """Return (backbone_module, feature_dim). The module outputs a pooled embedding."""
    name = name.lower()
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        feat_dim = m.fc.in_features  # 512
        m.fc = nn.Identity()
    elif name in ("vit_s", "vit_small", "vit_s_dino"):
        try:
            import timm
        except ImportError as e:
            raise ImportError(
                "ViT-S backbone needs `timm` (add to requirements and install in the "
                "sentinel env). Use backbone=resnet18 otherwise."
            ) from e
        # vit_s_dino = SELF-SUPERVISED DINO ViT-S/16 (a genuinely different backbone from
        # supervised ResNet-18 — different architecture AND pretraining paradigm); the plain
        # vit_s uses supervised ImageNet weights. Backbone-robustness test uses vit_s_dino.
        weights = "vit_small_patch16_224.dino" if name == "vit_s_dino" else "vit_small_patch16_224"
        m = timm.create_model(weights, pretrained=True, num_classes=0)
        feat_dim = m.num_features  # 384
    else:
        raise ValueError(f"Unknown backbone '{name}'. Use 'resnet18', 'vit_s', or 'vit_s_dino'.")

    if frozen:
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()
    return m, feat_dim


def default_image_size(name: str) -> int:
    return 224 if name.lower() in ("vit_s", "vit_small", "vit_s_dino") else 128
