#!/usr/bin/env python3
"""Freeze the split and protocol for the full-clean Inception domain-shift study."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(".")
DEFAULT_MANIFEST = (
    ROOT / "recovery-2026-08-03/isic-seven-class-clean-training-pool-v2/manifest-clean.csv"
)
DEFAULT_AUDIT = (
    ROOT / "recovery-2026-08-03/isic-seven-class-clean-training-pool-audit-v2/audit.json"
)
BENCHMARK = ROOT / "recovery-2026-07-31/dual-test-clean-benchmark-v1"
CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def class_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame.dx.value_counts()
    return {name: int(counts.get(name, 0)) for name in CLASSES}


def split_score(frame: pd.DataFrame, val_index: np.ndarray) -> float:
    overall = frame.dx.value_counts(normalize=True).reindex(CLASSES, fill_value=0).to_numpy()
    validation = (
        frame.iloc[val_index]
        .dx.value_counts(normalize=True)
        .reindex(CLASSES, fill_value=0)
        .to_numpy()
    )
    return float(np.abs(overall - validation).sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--clean-audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--folds", type=int, default=10)
    args = parser.parse_args()

    frame = pd.read_csv(args.manifest)
    required = {"image_id", "lesion_id", "dx", "file_path", "attribution"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Manifest misses columns: {sorted(missing)}")
    if set(frame.dx) != set(CLASSES):
        raise RuntimeError(f"Unexpected classes: {sorted(set(frame.dx))}")
    if frame.image_id.duplicated().any():
        raise RuntimeError("Duplicate image_id in clean manifest")
    missing_files = [path for path in frame.file_path.astype(str) if not Path(path).is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"Missing {len(missing_files)} image files; first={missing_files[0]}"
        )

    clean_audit = json.loads(args.clean_audit.read_text(encoding="utf-8"))
    # Schema has changed a few times; recursively require every recorded count to be zero.
    candidate_counts: list[int] = []

    def collect(value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"candidate_pair_count", "candidate_pairs"} and isinstance(item, int):
                    candidate_counts.append(item)
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    collect(clean_audit)
    if not candidate_counts or any(candidate_counts):
        raise RuntimeError(f"Clean audit is not zero-candidate: {candidate_counts}")

    test1 = pd.read_csv(BENCHMARK / "test1/blind_manifest.csv")
    test2 = pd.read_csv(BENCHMARK / "test2/blind_manifest.csv")
    test_ids = set(test1.image_id.astype(str)) | set(test2.image_id.astype(str))
    direct_overlap = sorted(set(frame.image_id.astype(str)) & test_ids)
    if direct_overlap:
        raise RuntimeError(f"Direct test IDs remain in training pool: {direct_overlap[:10]}")

    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    candidates = []
    dummy = np.zeros(len(frame), dtype=np.uint8)
    for fold, (train_index, val_index) in enumerate(
        splitter.split(dummy, frame.dx.to_numpy(), frame.lesion_id.to_numpy())
    ):
        candidates.append((split_score(frame, val_index), fold, train_index, val_index))
    _, chosen_fold, train_index, val_index = min(candidates, key=lambda item: (item[0], item[1]))

    frame = frame.copy()
    frame["study_split"] = "train"
    frame.loc[val_index, "study_split"] = "validation"
    train = frame.iloc[train_index]
    validation = frame.iloc[val_index]
    overlap = set(train.lesion_id.astype(str)) & set(validation.lesion_id.astype(str))
    if overlap:
        raise RuntimeError(f"Lesion leakage between train and validation: {len(overlap)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.output_dir / "split.csv"
    if split_path.exists():
        existing = pd.read_csv(split_path)
        compare_columns = ["image_id", "study_split"]
        if not existing[compare_columns].equals(frame[compare_columns]):
            raise RuntimeError(f"Refusing to overwrite a different frozen split: {split_path}")
    else:
        frame.to_csv(split_path, index=False)

    protocol = {
        "schema_version": 1,
        "experiment": "full clean InceptionV3 cross-domain study",
        "status": "precommitted_before_training",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scientific_question": (
            "Does a seven-class model trained without either retrospective test retain quality "
            "under the warmer/pinker acquisition domain of departmental RDDIST images?"
        ),
        "class_names": list(CLASSES),
        "seed": args.seed,
        "split_method": (
            "StratifiedGroupKFold by lesion_id; one of ten folds chosen "
            "only for closest class proportions"
        ),
        "selected_validation_fold": chosen_fold,
        "train_images": len(train),
        "validation_images": len(validation),
        "train_lesions": int(train.lesion_id.nunique()),
        "validation_lesions": int(validation.lesion_id.nunique()),
        "train_class_counts": class_counts(train),
        "validation_class_counts": class_counts(validation),
        "zero_train_validation_lesion_overlap": True,
        "zero_direct_test_id_overlap": True,
        "inputs": {
            "clean_manifest": str(args.manifest),
            "clean_manifest_sha256": sha256(args.manifest),
            "clean_visual_audit": str(args.clean_audit),
            "clean_visual_audit_sha256": sha256(args.clean_audit),
            "test1_manifest_sha256": sha256(BENCHMARK / "test1/blind_manifest.csv"),
            "test2_manifest_sha256": sha256(BENCHMARK / "test2/blind_manifest.csv"),
        },
        "model_variants": [
            {
                "id": "baseline_exact",
                "description": (
                    "Original baseline InceptionV3, reproduced architecture/loss/augmentation"
                ),
            },
            {
                "id": "improved_bug_compatible",
                "description": (
                    "Original CBAM+FiLM+DropBlock+focal+MixUp/CutMix "
                    "including its 1000-class AuxLogits bug"
                ),
            },
            {
                "id": "improved_fixed",
                "description": "Same improved pipeline with AuxLogits corrected to seven classes",
            },
            {
                "id": "improved_color_robust",
                "description": (
                    "Corrected improved pipeline plus "
                    "temperature/gamma/white-balance robustness training"
                ),
            },
        ],
        "fixed_inference_views": [
            "raw",
            "gray_world",
            "shades_of_gray",
            "reinhard_lab",
            "four_view_mean",
        ],
        "selection_rules": {
            "checkpoint": (
                "maximum validation macro-F1; ties by validation "
                "balanced accuracy then earlier epoch"
            ),
            "test1_melanoma_threshold": (
                "maximum validation melanoma-vs-rest balanced accuracy; ties nearest 0.5"
            ),
            "test2_multiclass": "argmax of validation-temperature-scaled probabilities",
            "test_labels_for_training_selection_or_thresholding": False,
        },
        "primary_metrics": {
            "test1": ["balanced_accuracy", "sensitivity", "specificity", "f2", "roc_auc"],
            "test2": [
                "balanced_accuracy",
                "macro_f1",
                "malignant_sensitivity",
                "malignant_f2",
                "accuracy",
            ],
        },
        "validity": {
            "test1_role": "retrospective public exposed benchmark",
            "test2_role": "retrospective exposed development benchmark",
            "independent_superiority_claim_supported": False,
        },
    }
    protocol_path = args.output_dir / "precommit.json"
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text(encoding="utf-8"))
        stable_keys = [
            "seed",
            "selected_validation_fold",
            "train_images",
            "validation_images",
            "inputs",
            "model_variants",
        ]
        if any(existing.get(key) != protocol.get(key) for key in stable_keys):
            raise RuntimeError(f"Refusing to overwrite a different precommit: {protocol_path}")
    else:
        protocol_path.write_text(
            json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    report = {
        "experiment": protocol["experiment"],
        "split": str(split_path),
        "split_sha256": sha256(split_path),
        "precommit": str(protocol_path),
        "precommit_sha256": sha256(protocol_path),
        "train_images": len(train),
        "validation_images": len(validation),
        "selected_validation_fold": chosen_fold,
        "zero_test_images_after_content_hash_filter": True,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
