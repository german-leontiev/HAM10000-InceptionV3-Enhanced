#!/usr/bin/env python3
"""Evaluate one trained Inception variant on internal validation and both retrospective tests."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from inception_domain_common import (
    CLASS_TO_INDEX,
    CLASSES,
    MALIGNANT,
    InferenceDataset,
    build_model,
    build_transform,
    set_seed,
    sha256,
    split_outputs,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from train_full_clean_inception import ThreadPrefetchLoader

ROOT = Path(".")
BENCHMARK = ROOT / "recovery-2026-07-31/dual-test-clean-benchmark-v1"
VIEWS = ("raw", "gray_world", "shades_of_gray", "reinhard_lab")


def test_frame(name: str) -> pd.DataFrame:
    folder = BENCHMARK / name
    manifest = pd.read_csv(folder / "blind_manifest.csv")
    references = pd.read_csv(folder / "references.csv")
    frame = manifest.merge(references, on=["position", "image_id"], validate="one_to_one")
    frame["file_path"] = frame.file_name.map(lambda value: str(folder / "images" / str(value)))
    return frame


def infer_probabilities(
    model: torch.nn.Module,
    frame: pd.DataFrame,
    transform: object,
    device: torch.device,
    batch_size: int,
    workers: int,
    temperature: float,
) -> np.ndarray:
    loader = ThreadPrefetchLoader(
        InferenceDataset(frame, transform),
        batch_size,
        shuffle=False,
        threads=max(1, workers),
    )
    parts: list[np.ndarray] = []
    order: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for images, indices in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits, _ = split_outputs(model(images))
            probabilities = torch.softmax(logits.float() / temperature, dim=1)
            parts.append(probabilities.cpu().numpy())
            order.append(indices.numpy())
    if not np.array_equal(np.concatenate(order), np.arange(len(frame))):
        raise RuntimeError("Inference order mismatch")
    return np.concatenate(parts).astype(np.float32)


def binary_metrics(truth: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, object]:
    prediction = (score >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
    return {
        "support": len(truth),
        "positives": int(truth.sum()),
        "threshold": threshold,
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "sensitivity": float(recall_score(truth, prediction, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "precision": float(precision_score(truth, prediction, zero_division=0)),
        "f1": float(f1_score(truth, prediction, zero_division=0)),
        "f2": float(fbeta_score(truth, prediction, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, score)),
        "average_precision": float(average_precision_score(truth, score)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def multiclass_metrics(truth_names: np.ndarray, probabilities: np.ndarray) -> dict[str, object]:
    truth = np.asarray([CLASS_TO_INDEX[str(name)] for name in truth_names], dtype=np.int64)
    prediction = probabilities.argmax(axis=1)
    recalls = recall_score(
        truth, prediction, labels=np.arange(len(CLASSES)), average=None, zero_division=0
    )
    truth_malignant = np.isin(truth_names, list(MALIGNANT)).astype(np.int64)
    prediction_names = np.asarray([CLASSES[index] for index in prediction])
    prediction_malignant = np.isin(prediction_names, list(MALIGNANT)).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(truth_malignant, prediction_malignant, labels=[0, 1]).ravel()
    return {
        "support": len(truth),
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "macro_f1": float(
            f1_score(
                truth, prediction, labels=np.arange(len(CLASSES)), average="macro", zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                truth,
                prediction,
                labels=np.arange(len(CLASSES)),
                average="weighted",
                zero_division=0,
            )
        ),
        "macro_roc_auc_ovr": float(
            roc_auc_score(
                truth,
                probabilities,
                labels=np.arange(len(CLASSES)),
                average="macro",
                multi_class="ovr",
            )
        ),
        "malignant_sensitivity": float(tp / max(tp + fn, 1)),
        "benign_specificity": float(tn / max(tn + fp, 1)),
        "malignant_f2": float(
            fbeta_score(truth_malignant, prediction_malignant, beta=2, zero_division=0)
        ),
        "per_class_recall": {name: float(recalls[index]) for index, name in enumerate(CLASSES)},
        "confusion": confusion_matrix(truth, prediction, labels=np.arange(len(CLASSES)))
        .astype(int)
        .tolist(),
    }


def validation_metrics(frame: pd.DataFrame, probabilities: np.ndarray) -> dict[str, object]:
    return multiclass_metrics(frame.dx.astype(str).to_numpy(), probabilities)


def prediction_rows(
    model_name: str,
    dataset: str,
    view: str,
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    melanoma_threshold: float,
) -> list[dict[str, object]]:
    rows = []
    for index, row in frame.iterrows():
        predicted_index = int(probabilities[index].argmax())
        item: dict[str, object] = {
            "model": model_name,
            "dataset": dataset,
            "inference_view": view,
            "image_id": str(row.image_id),
            "predicted_code": CLASSES[predicted_index],
            "melanoma_binary_prediction": int(
                probabilities[index, CLASS_TO_INDEX["mel"]] >= melanoma_threshold
            ),
        }
        item.update(
            {
                f"probability_{name}": float(probabilities[index, class_index])
                for class_index, name in enumerate(CLASSES)
            }
        )
        rows.append(item)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--color-reference", type=Path, required=True)
    parser.add_argument("--resize-cache-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4, help="Threaded image-decode workers")
    parser.add_argument("--seed", type=int, default=20260803)
    args = parser.parse_args()

    set_seed(args.seed)
    checkpoint_path = args.training_dir / "best.pt"
    training_report_path = args.training_dir / "training_report.json"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    training_report = json.loads(training_report_path.read_text(encoding="utf-8"))
    variant = str(checkpoint["variant"])
    if list(checkpoint["class_names"]) != list(CLASSES):
        raise RuntimeError("Checkpoint class order mismatch")
    if checkpoint["split_sha256"] != sha256(args.split):
        raise RuntimeError("Checkpoint/split hash mismatch")
    color_reference = json.loads(args.color_reference.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(variant, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    temperature = float(checkpoint["temperature"])
    melanoma_threshold = float(checkpoint["melanoma_threshold"])

    split = pd.read_csv(args.split)
    if args.resize_cache_manifest is not None:
        cache = pd.read_csv(args.resize_cache_manifest)
        split = split.merge(
            cache[["image_id", "cache_file_path"]], on="image_id", validate="one_to_one"
        )
        if not split.cache_file_path.map(lambda value: Path(str(value)).is_file()).all():
            raise FileNotFoundError("Resize cache has missing files")
        split["file_path"] = split.cache_file_path
    validation = split.loc[split.study_split == "validation"].reset_index(drop=True)
    test1 = test_frame("test1")
    test2 = test_frame("test2")
    datasets = {"validation": validation, "test1": test1, "test2": test2}
    probabilities: dict[str, dict[str, np.ndarray]] = {}
    for dataset_name, frame in datasets.items():
        probabilities[dataset_name] = {}
        for view in VIEWS:
            transform = build_transform(
                train=False, image_size=299, color_mode=view, target=color_reference
            )
            probabilities[dataset_name][view] = infer_probabilities(
                model, frame, transform, device, args.batch_size, args.workers, temperature
            )
            print(
                f"model={variant} dataset={dataset_name} view={view} support={len(frame)} complete",
                flush=True,
            )
        probabilities[dataset_name]["four_view_mean"] = np.mean(
            [probabilities[dataset_name][view] for view in VIEWS], axis=0
        ).astype(np.float32)

    view_validation = {
        view: validation_metrics(validation, probabilities["validation"][view])
        for view in (*VIEWS, "four_view_mean")
    }
    recommended_view = max(
        view_validation,
        key=lambda view: (
            view_validation[view]["macro_f1"],
            view_validation[view]["balanced_accuracy"],
            view == "four_view_mean",
        ),
    )
    test1_truth = test1.reference_binary.to_numpy(dtype=np.int64)
    test2_truth = test2.reference_code.astype(str).to_numpy()
    results = {}
    rows: list[dict[str, object]] = []
    for view in (*VIEWS, "four_view_mean"):
        test1_probabilities = probabilities["test1"][view]
        test2_probabilities = probabilities["test2"][view]
        results[view] = {
            "validation": view_validation[view],
            "test1": binary_metrics(
                test1_truth, test1_probabilities[:, CLASS_TO_INDEX["mel"]], melanoma_threshold
            ),
            "test2": multiclass_metrics(test2_truth, test2_probabilities),
        }
        rows.extend(
            prediction_rows(variant, "test1", view, test1, test1_probabilities, melanoma_threshold)
        )
        rows.extend(
            prediction_rows(variant, "test2", view, test2, test2_probabilities, melanoma_threshold)
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / "predictions.csv"
    pd.DataFrame(rows).to_csv(predictions_path, index=False)
    report = {
        "schema_version": 1,
        "experiment": f"dual-test evaluation — {variant}",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": variant,
        "training_report_sha256": sha256(training_report_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "split_sha256": sha256(args.split),
        "resize_cache_manifest_sha256": sha256(args.resize_cache_manifest)
        if args.resize_cache_manifest
        else None,
        "temperature_from_validation": temperature,
        "melanoma_threshold_from_validation": melanoma_threshold,
        "test_labels_used_for_model_view_or_threshold_selection": False,
        "recommended_view_from_validation": recommended_view,
        "training_warm_stress": training_report["validation_warm_stress"],
        "views": results,
        "predictions": str(predictions_path),
        "predictions_sha256": sha256(predictions_path),
        "validity": {
            "test1": "retrospective exposed public benchmark; not confirmatory",
            "test2": "retrospective exposed development benchmark; not confirmatory",
        },
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
