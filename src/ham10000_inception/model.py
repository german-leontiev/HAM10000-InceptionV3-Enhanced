"""Checkpoint-compatible enhanced InceptionV3 model definition.

Install the optional ``model`` dependencies before importing this module.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import inception_v3


class CBAM(nn.Module):
    """Channel and spatial attention used by the archived model."""

    def __init__(self, channels: int, reduction: int = 16, *, spatial: bool = True) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.spatial = spatial
        if spatial:
            self.spatial_att = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _ = inputs.size()
        average = F.adaptive_avg_pool2d(inputs, 1).view(batch, channels)
        maximum = F.adaptive_max_pool2d(inputs, 1).view(batch, channels)
        channel_attention = self.sigmoid(self.mlp(average) + self.mlp(maximum)).view(
            batch, channels, 1, 1
        )
        output = inputs * channel_attention
        if self.spatial:
            pooled = torch.cat(
                (
                    torch.mean(output, dim=1, keepdim=True),
                    torch.max(output, dim=1, keepdim=True).values,
                ),
                dim=1,
            )
            output = output * self.sigmoid(self.spatial_att(pooled))
        return output


class FiLMBlock(nn.Module):
    """Self-conditioned feature-wise affine modulation."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gamma = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )
        self.beta = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _ = inputs.size()
        pooled = self.pool(inputs).view(batch, channels)
        gamma = self.gamma(pooled).view(batch, channels, 1, 1)
        beta = self.beta(pooled).view(batch, channels, 1, 1)
        return inputs * (1 + torch.tanh(gamma)) + beta


class DropBlock2D(nn.Module):
    """Drop contiguous spatial regions with expectation-preserving scaling."""

    def __init__(self, block_size: int = 5, drop_prob: float = 0.1) -> None:
        super().__init__()
        if block_size < 1 or not 0 <= drop_prob < 1:
            raise ValueError("block_size must be positive and drop_prob must be in [0, 1)")
        self.block_size = block_size
        self.drop_prob = drop_prob

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return inputs
        height, width = inputs.shape[-2:]
        effective = min(self.block_size, height, width)
        valid_height = height - effective + 1
        valid_width = width - effective + 1
        gamma = self.drop_prob * height * width / (effective**2 * valid_height * valid_width)
        seeds = torch.rand_like(inputs[:, :1]) < gamma
        block_mask = F.max_pool2d(
            seeds.float(), kernel_size=effective, stride=1, padding=effective // 2
        )
        block_mask = block_mask[..., :height, :width]
        keep = 1 - block_mask
        return inputs * keep * (keep.numel() / keep.sum().clamp_min(1.0))


def build_model(
    num_classes: int = 7,
    *,
    use_cbam: bool = True,
    use_film: bool = True,
    use_dropblock: bool = True,
    use_aux_logits: bool = False,
) -> nn.Module:
    """Build the archived architecture with a correctly sized auxiliary head."""

    model = inception_v3(weights=None, aux_logits=use_aux_logits, init_weights=False)
    if use_cbam:
        model.Mixed_6e = nn.Sequential(model.Mixed_6e, CBAM(768))
        model.Mixed_7c = nn.Sequential(model.Mixed_7c, CBAM(2048))
    if use_film:
        model.Mixed_6e = nn.Sequential(model.Mixed_6e, FiLMBlock(768))
        model.Mixed_7c = nn.Sequential(model.Mixed_7c, FiLMBlock(2048))
    if use_dropblock:
        model.Mixed_7c = nn.Sequential(model.Mixed_7c, DropBlock2D(block_size=5, drop_prob=0.10))
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if use_aux_logits and model.AuxLogits is not None:
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)
    return model


def filter_legacy_auxiliary_state_dict(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Remove the legacy 1000-class auxiliary head before strict inference loading."""

    valid_items = all(
        isinstance(name, str) and isinstance(value, torch.Tensor)
        for name, value in state_dict.items()
    )
    if not valid_items:
        raise TypeError("state_dict must map string names to tensors")
    return {name: value for name, value in state_dict.items() if not name.startswith("AuxLogits.")}
