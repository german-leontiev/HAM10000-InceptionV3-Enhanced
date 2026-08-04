#!/usr/bin/env python3
"""Shared model, color-normalization and data utilities for the Inception study."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, inception_v3

ImageFile.LOAD_TRUNCATED_IMAGES = True
CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
MALIGNANT = {"akiec", "bcc", "mel"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def pil_to_float(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def float_to_pil(array: np.ndarray) -> Image.Image:
    return Image.fromarray(np.rint(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float32)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    matrix = np.asarray(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = linear @ matrix.T
    xyz /= np.asarray([0.95047, 1.0, 1.08883], dtype=np.float32)
    delta = 6.0 / 29.0
    f = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3 * delta**2) + 4.0 / 29.0)
    return np.stack(
        (116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])),
        axis=-1,
    )


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    lab = np.asarray(lab, dtype=np.float32)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    delta = 6.0 / 29.0
    xyz = np.stack((fx, fy, fz), axis=-1)
    xyz = np.where(xyz > delta, xyz**3, 3 * delta**2 * (xyz - 4.0 / 29.0))
    xyz *= np.asarray([0.95047, 1.0, 1.08883], dtype=np.float32)
    inverse = np.asarray(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        dtype=np.float32,
    )
    linear = xyz @ inverse.T
    return np.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * np.maximum(linear, 0.0) ** (1 / 2.4) - 0.055
    )


def valid_color_pixels(rgb: np.ndarray) -> np.ndarray:
    flat = rgb.reshape(-1, 3)
    luminance = 0.2126 * flat[:, 0] + 0.7152 * flat[:, 1] + 0.0722 * flat[:, 2]
    mask = (luminance > 0.04) & (luminance < 0.99)
    return flat[mask] if int(mask.sum()) >= 64 else flat


def gray_world_array(rgb: np.ndarray) -> np.ndarray:
    pixels = valid_color_pixels(rgb)
    means = np.maximum(pixels.mean(axis=0), 1e-4)
    target = float(np.exp(np.log(means).mean()))
    gains = np.clip(target / means, 0.55, 1.8)
    return np.clip(rgb * gains.reshape(1, 1, 3), 0.0, 1.0)


def shades_of_gray_array(rgb: np.ndarray, power: float = 6.0) -> np.ndarray:
    pixels = valid_color_pixels(rgb)
    illuminant = np.maximum(
        np.mean(np.maximum(pixels, 1e-6) ** power, axis=0) ** (1.0 / power), 1e-4
    )
    target = float(np.exp(np.log(illuminant).mean()))
    gains = np.clip(target / illuminant, 0.55, 1.8)
    return np.clip(rgb * gains.reshape(1, 1, 3), 0.0, 1.0)


def reinhard_array(rgb: np.ndarray, target: dict[str, Sequence[float]]) -> np.ndarray:
    lab = srgb_to_lab(rgb)
    valid = valid_color_pixels(rgb)
    valid_lab = srgb_to_lab(valid)
    source_mean = valid_lab.mean(axis=0)
    source_std = np.maximum(valid_lab.std(axis=0), np.asarray([5.0, 2.0, 2.0], dtype=np.float32))
    target_mean = np.asarray(target["lab_mean"], dtype=np.float32)
    target_std = np.asarray(target["lab_std"], dtype=np.float32)
    transferred = (lab - source_mean.reshape(1, 1, 3)) * (target_std / source_std).reshape(
        1, 1, 3
    ) + target_mean.reshape(1, 1, 3)
    transferred[..., 0] = np.clip(transferred[..., 0], 0.0, 100.0)
    transferred[..., 1:] = np.clip(transferred[..., 1:], -110.0, 110.0)
    return np.clip(lab_to_srgb(transferred), 0.0, 1.0)


class FixedColorTransform:
    def __init__(self, mode: str, target: dict[str, Sequence[float]] | None = None):
        self.mode = mode
        self.target = target

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.mode == "raw":
            return image.convert("RGB")
        rgb = pil_to_float(image)
        if self.mode == "gray_world":
            rgb = gray_world_array(rgb)
        elif self.mode == "shades_of_gray":
            rgb = shades_of_gray_array(rgb)
        elif self.mode == "reinhard_lab":
            if self.target is None:
                raise RuntimeError("reinhard_lab requires train-derived target statistics")
            rgb = reinhard_array(rgb, self.target)
        elif self.mode == "warm_stress":
            rgb = np.clip(
                rgb * np.asarray([1.24, 1.04, 0.80], dtype=np.float32).reshape(1, 1, 3), 0.0, 1.0
            )
            rgb = np.clip(rgb, 0.0, 1.0) ** 0.92
        else:
            raise ValueError(f"Unknown color mode: {self.mode}")
        return float_to_pil(rgb)


class RandomColorRobustTransform:
    """Label-free training-time randomization of white balance, temperature and gamma."""

    def __init__(self, target: dict[str, Sequence[float]]):
        self.target = target

    def __call__(self, image: Image.Image) -> Image.Image:
        rgb = pil_to_float(image)
        standardizer = random.choices(
            ["raw", "gray_world", "shades_of_gray", "reinhard_lab"],
            weights=[0.50, 0.18, 0.17, 0.15],
            k=1,
        )[0]
        if standardizer == "gray_world":
            rgb = gray_world_array(rgb)
        elif standardizer == "shades_of_gray":
            rgb = shades_of_gray_array(rgb)
        elif standardizer == "reinhard_lab":
            rgb = reinhard_array(rgb, self.target)

        temperature = random.uniform(-0.34, 0.34)
        jitter = np.random.uniform(-0.08, 0.08, size=3)
        gains = np.exp(np.asarray([temperature, -0.12 * abs(temperature), -temperature]) + jitter)
        gains = np.clip(gains, 0.70, 1.42).astype(np.float32)
        rgb = np.clip(rgb * gains.reshape(1, 1, 3), 0.0, 1.0)
        gamma = random.uniform(0.78, 1.28)
        rgb = np.clip(rgb, 0.0, 1.0) ** gamma
        return float_to_pil(rgb)


def build_transform(
    *,
    train: bool,
    image_size: int,
    color_mode: str,
    target: dict[str, Sequence[float]] | None,
) -> transforms.Compose:
    prefix: list[Any] = []
    if train and color_mode == "color_robust":
        if target is None:
            raise RuntimeError("color_robust requires train-derived target statistics")
        prefix.append(RandomColorRobustTransform(target))
    else:
        prefix.append(FixedColorTransform(color_mode, target))
    operations: list[Any] = [
        *prefix,
        transforms.Resize((image_size, image_size), antialias=True),
    ]
    if train:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            ]
        )
    operations.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(operations)


class ManifestDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: Any):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.frame.iloc[index]
        with Image.open(str(row.file_path)) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, CLASS_TO_INDEX[str(row.dx)], index


class InferenceDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: Any):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(str(self.frame.iloc[index].file_path)) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, index


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.spatial_att = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _ = x.shape
        avg = F.adaptive_avg_pool2d(x, 1).view(batch, channels)
        maximum = F.adaptive_max_pool2d(x, 1).view(batch, channels)
        attention = torch.sigmoid(self.mlp(avg) + self.mlp(maximum)).view(batch, channels, 1, 1)
        output = x * attention
        spatial = torch.cat(
            (output.mean(dim=1, keepdim=True), output.max(dim=1, keepdim=True).values), dim=1
        )
        return output * torch.sigmoid(self.spatial_att(spatial))


class FiLMBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _ = x.shape
        pooled = self.pool(x).view(batch, channels)
        gamma = self.gamma(pooled).view(batch, channels, 1, 1)
        beta = self.beta(pooled).view(batch, channels, 1, 1)
        return x * (1 + torch.tanh(gamma)) + beta


class DropBlock2D(nn.Module):
    def __init__(self, block_size: int = 5, drop_prob: float = 0.1):
        super().__init__()
        self.block_size = block_size
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob <= 0:
            return x
        mask = (torch.rand_like(x[:, :1]) >= self.drop_prob).float()
        mask = 1.0 - F.max_pool2d(
            1.0 - mask, self.block_size, stride=1, padding=self.block_size // 2
        )
        return x * mask * (mask.numel() / (mask.sum() + 1e-6))


def build_model(variant: str, pretrained: bool = True) -> nn.Module:
    weights = Inception_V3_Weights.DEFAULT if pretrained else None
    # torchvision silently enables this only when weights are supplied.  It is
    # architecture/runtime state (not part of state_dict), so make it explicit
    # to guarantee parity between pretrained training and weights=None reloads.
    model = inception_v3(weights=weights, aux_logits=True, transform_input=True)
    improved = variant != "baseline_exact"
    if improved:
        model.Mixed_6e = nn.Sequential(model.Mixed_6e, CBAM(768), FiLMBlock(768))
        model.Mixed_7c = nn.Sequential(
            model.Mixed_7c, CBAM(2048), FiLMBlock(2048), DropBlock2D(5, 0.10)
        )
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    if improved and variant != "improved_bug_compatible":
        if model.AuxLogits is None:
            raise RuntimeError("InceptionV3 AuxLogits unexpectedly missing")
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, len(CLASSES))
    return model


def split_outputs(outputs: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
    if hasattr(outputs, "logits"):
        return outputs.logits, outputs.aux_logits
    if isinstance(outputs, tuple):
        return outputs[0], outputs[1] if len(outputs) > 1 else None
    return outputs, None


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 1.5, label_smoothing: float = 0.05):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        classes = logits.shape[1]
        log_probabilities = F.log_softmax(logits, dim=1)
        probabilities = log_probabilities.exp()
        with torch.no_grad():
            one_hot = torch.zeros_like(logits).scatter_(1, targets[:, None], 1.0)
            if self.label_smoothing:
                one_hot = one_hot * (1 - self.label_smoothing) + self.label_smoothing / classes
        return (
            (-(1 - probabilities).pow(self.gamma) * one_hot * log_probabilities).sum(dim=1).mean()
        )


def set_dropblock_probability(model: nn.Module, probability: float) -> None:
    for module in model.modules():
        if isinstance(module, DropBlock2D):
            module.drop_prob = float(probability)


def apply_mixup_cutmix(
    images: torch.Tensor,
    labels: torch.Tensor,
    probability: float,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    if random.random() > probability:
        return images, labels, labels, 1.0
    permutation = torch.randperm(images.shape[0], device=images.device)
    if random.random() < 0.5:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        return lam * images + (1 - lam) * images[permutation], labels, labels[permutation], lam
    lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
    cut_ratio = math.sqrt(1.0 - lam)
    height, width = images.shape[-2:]
    cut_height, cut_width = int(height * cut_ratio), int(width * cut_ratio)
    center_y, center_x = np.random.randint(height), np.random.randint(width)
    y1, y2 = np.clip([center_y - cut_height // 2, center_y + cut_height // 2], 0, height)
    x1, x2 = np.clip([center_x - cut_width // 2, center_x + cut_width // 2], 0, width)
    mixed = images.clone()
    mixed[:, :, y1:y2, x1:x2] = images[permutation, :, y1:y2, x1:x2]
    lam = 1.0 - float((y2 - y1) * (x2 - x1)) / float(height * width)
    return mixed, labels, labels[permutation], lam
