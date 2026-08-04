#!/usr/bin/env python3
"""Label-free inference for the frozen robust/PanDerm/DermLIP candidate."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from importlib.metadata import version as package_version
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

import train_dermlip_panderm_linear_multiclinic as panderm
import train_dermlip_vitb16_linear_multiclinic as vitb
from run_locked_candidate_blind import infer_checkpoint, prepare_frame, sha256
from select_dermlip_panderm_robust_ensemble import flat_to_hierarchy
from train_shared_hierarchical_convnext import (
    BENIGN_CLASSES,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    MALIGNANT_CLASSES,
    predictions_at,
    set_seed,
)


ROOT = Path(".")
DEFAULT_CANDIDATE = (
    ROOT
    / "recovery-2026-07-31"
    / "dermlip-dual-robust-ensemble-development-v1"
    / "frozen_candidate.json"
)
RAW_KEYS = (
    "binary_probabilities",
    "malignant_branch_probabilities",
    "benign_branch_probabilities",
)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
SEED = 20260731


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def image_set_sha256(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for row in frame.itertuples(index=False):
        digest.update(str(row.image_id).encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256(Path(row.file_path)).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def verify_candidate(candidate: dict[str, object]) -> None:
    if candidate.get("status") != "frozen_unscored":
        raise RuntimeError("Candidate must have status=frozen_unscored")
    if list(candidate.get("class_names", [])) != list(CLASS_NAMES):
        raise RuntimeError("Candidate class order differs from runtime class order")
    for section in ("artifacts_sha256", "code_sha256"):
        values = candidate.get(section)
        if not isinstance(values, dict):
            raise RuntimeError(f"Candidate is missing {section}")
        for file_name, expected in values.items():
            path = resolve_path(str(file_name))
            actual = sha256(path)
            if actual != expected:
                raise RuntimeError(f"SHA-256 mismatch for {path}: {actual}")
    total = float(candidate["robust"]["weight"]) + sum(
        float(probe["weight"]) for probe in candidate["probes"]
    )
    if not np.isclose(total, 1.0):
        raise RuntimeError(f"Top-level weights do not sum to one: {total}")
    robust_total = sum(float(model["weight"]) for model in candidate["robust"]["models"])
    if not np.isclose(robust_total, 1.0):
        raise RuntimeError(f"Robust model weights do not sum to one: {robust_total}")
    expected_runtime = candidate.get("runtime_versions")
    actual_runtime = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pillow": PIL.__version__,
        "safetensors": package_version("safetensors"),
    }
    if expected_runtime != actual_runtime:
        raise RuntimeError(
            f"Runtime version mismatch: expected {expected_runtime}, got {actual_runtime}"
        )


class BlindDermDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_size: int) -> None:
        self.frame = frame.reset_index(drop=True)
        self.image_size = image_size
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    image_size,
                    interpolation=InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(CLIP_MEAN, CLIP_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.frame.iloc[index].file_path) as image:
            image.draft("RGB", (self.image_size, self.image_size))
            rgb = image.convert("RGB")
            original = self.transform(rgb)
            flipped = self.transform(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        return torch.stack((original, flipped)), index


def infer_probe(
    probe: dict[str, object], frame: pd.DataFrame, device: torch.device
) -> dict[str, np.ndarray]:
    kind = str(probe["kind"])
    module = panderm if kind == "panderm" else vitb if kind == "vitb16" else None
    if module is None:
        raise RuntimeError(f"Unknown probe kind: {kind}")
    checkpoint = torch.load(
        resolve_path(str(probe["head_checkpoint"])),
        map_location=device,
        weights_only=False,
    )
    if str(checkpoint["feature_model_revision"]) != str(probe["model_revision"]):
        raise RuntimeError(f"Feature-model revision mismatch for {probe['name']}")
    feature_dimension = int(checkpoint["feature_dimension"])
    head = nn.Linear(feature_dimension, len(CLASS_NAMES)).to(device)
    head.load_state_dict(checkpoint["model_state_dict"], strict=True)
    head.eval()
    visual = module.build_visual_encoder(device)
    loader = DataLoader(
        BlindDermDataset(frame, int(probe["image_size"])),
        batch_size=int(probe["batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model_dtype = torch.float16 if device.type == "cuda" else torch.float32
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if device.type == "cuda"
        else nullcontext()
    )
    logits_parts: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    with torch.inference_mode(), autocast:
        for views, row_indices in loader:
            batch_size, view_count, channels, height, width = views.shape
            pixels = views.reshape(
                batch_size * view_count, channels, height, width
            ).to(device=device, dtype=model_dtype, non_blocking=True)
            view_features = module.forward_visual(visual, pixels)
            view_features = F.normalize(view_features.float(), dim=1)
            features = view_features.reshape(batch_size, view_count, -1).mean(dim=1)
            features = F.normalize(features, dim=1)
            logits_parts.append(head(features).float().cpu().numpy())
            indices.append(row_indices.numpy())
    del visual, head
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ordered = np.concatenate(indices)
    if not np.array_equal(ordered, np.arange(len(frame))):
        raise RuntimeError(f"Probe inference order mismatch for {probe['name']}")
    logits = np.concatenate(logits_parts)
    offset = float(checkpoint["development_result"]["malignant_logit_offset"])
    logits[:, [CLASS_TO_INDEX[name] for name in MALIGNANT_CLASSES]] += offset
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    raw = flat_to_hierarchy(probabilities)
    raw["references"] = np.zeros(len(frame), dtype=np.int64)
    raw["binary_references"] = np.zeros(len(frame), dtype=np.int64)
    return raw


def infer_robust(
    robust: dict[str, object], frame: pd.DataFrame, device: torch.device
) -> dict[str, np.ndarray]:
    weighted: dict[str, np.ndarray] = {}
    for model in robust["models"]:
        output = infer_checkpoint(
            resolve_path(str(model["checkpoint"])),
            str(model["architecture"]),
            frame,
            device,
            image_size=int(model["image_size"]),
            batch_size=int(model["batch_size"]),
            use_tta=bool(model["tta"]),
        )
        weight = float(model["weight"])
        for key in RAW_KEYS:
            weighted[key] = weighted.get(key, np.zeros_like(output[key])) + weight * output[key]
    weighted["references"] = np.zeros(len(frame), dtype=np.int64)
    weighted["binary_references"] = np.zeros(len(frame), dtype=np.int64)
    return weighted


def blend_candidate(
    candidate: dict[str, object], frame: pd.DataFrame, device: torch.device
) -> dict[str, np.ndarray]:
    robust = infer_robust(candidate["robust"], frame, device)
    weighted = {
        key: float(candidate["robust"]["weight"]) * robust[key] for key in RAW_KEYS
    }
    for probe in candidate["probes"]:
        output = infer_probe(probe, frame, device)
        for key in RAW_KEYS:
            weighted[key] += float(probe["weight"]) * output[key]
    weighted["references"] = np.zeros(len(frame), dtype=np.int64)
    weighted["binary_references"] = np.zeros(len(frame), dtype=np.int64)
    return weighted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-manifest", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--test-precommit", type=Path)
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--input-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    candidate = json.loads(args.candidate_manifest.read_text(encoding="utf-8"))
    verify_candidate(candidate)
    if args.verify_only:
        print(
            json.dumps(
                {
                    "candidate_id": candidate["candidate_id"],
                    "candidate_manifest_sha256": sha256(args.candidate_manifest),
                    "verified": True,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if not all((args.test_precommit, args.images_dir, args.input_manifest, args.output_dir)):
        parser.error(
            "blind inference requires --test-precommit, --images-dir, "
            "--input-manifest and --output-dir"
        )
    if args.output_dir.exists():
        raise RuntimeError(f"Refusing to reuse blind output directory: {args.output_dir}")
    test = json.loads(args.test_precommit.read_text(encoding="utf-8"))
    if test.get("status") != "prepared_unscored":
        raise RuntimeError("Test precommit must have status=prepared_unscored")
    candidate_hash = sha256(args.candidate_manifest)
    if test.get("candidate_manifest_sha256") != candidate_hash:
        raise RuntimeError("Test precommit pins a different candidate manifest")
    blind_hash = sha256(args.input_manifest)
    if test.get("blind_manifest_sha256") != blind_hash:
        raise RuntimeError("Blind manifest hash differs from test precommit")
    frame = prepare_frame(args.images_dir, args.input_manifest)
    if len(frame) != int(test["test_size"]):
        raise RuntimeError("Blind image count differs from test precommit")
    if image_set_sha256(frame) != test["ordered_image_set_sha256"]:
        raise RuntimeError("Ordered blind image set differs from test precommit")

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = blend_candidate(candidate, frame, device)
    inference = {
        "references": raw["references"],
        "binary_references": raw["binary_references"],
        "malignant_probabilities": raw["binary_probabilities"][:, 1],
        "malignant_predictions": raw["malignant_branch_probabilities"].argmax(axis=1),
        "benign_predictions": raw["benign_branch_probabilities"].argmax(axis=1),
    }
    predicted_indices = predictions_at(inference, float(candidate["binary_threshold"]))
    predictions = pd.DataFrame(
        {
            "image_id": frame.image_id.astype(str),
            "image_sha256": [sha256(Path(path)) for path in frame.file_path],
            "predicted_code": [CLASS_NAMES[index] for index in predicted_indices],
            "malignant_probability": raw["binary_probabilities"][:, 1],
        }
    )
    for index, name in enumerate(MALIGNANT_CLASSES):
        predictions[f"probability_{name}"] = (
            raw["binary_probabilities"][:, 1]
            * raw["malignant_branch_probabilities"][:, index]
        )
    for index, name in enumerate(BENIGN_CLASSES):
        predictions[f"probability_{name}"] = (
            raw["binary_probabilities"][:, 0]
            * raw["benign_branch_probabilities"][:, index]
        )

    args.output_dir.mkdir(parents=True)
    prediction_path = args.output_dir / "blind_predictions.csv"
    predictions.to_csv(prediction_path, index=False)
    run_report = {
        "schema_version": 1,
        "candidate_id": candidate["candidate_id"],
        "blind_phase": True,
        "reference_labels_read": False,
        "candidate_manifest_sha256": candidate_hash,
        "test_precommit_sha256": sha256(args.test_precommit),
        "blind_manifest_sha256": blind_hash,
        "ordered_image_set_sha256": test["ordered_image_set_sha256"],
        "image_count": len(predictions),
        "binary_threshold": float(candidate["binary_threshold"]),
        "device": str(device),
        "predictions": str(prediction_path),
        "predictions_sha256": sha256(prediction_path),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    report_path = args.output_dir / "blind_run.json"
    report_path.write_text(
        json.dumps(run_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(run_report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
