#!/usr/bin/env python3
"""Select a raw-probability ensemble only on internal validation, then score both exposed tests."""

from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from evaluate_full_clean_inception import binary_metrics, multiclass_metrics, test_frame
from inception_domain_common import CLASS_TO_INDEX, CLASSES, MALIGNANT, sha256
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from train_full_clean_inception import choose_melanoma_threshold


def probabilities_from_training(training_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # These locally generated archives store string image IDs as an object
    # array; loading the trusted project artifact therefore requires pickle.
    archive = np.load(training_dir / "validation_logits.npz", allow_pickle=True)
    report = json.loads((training_dir / "training_report.json").read_text(encoding="utf-8"))
    probabilities = torch.softmax(
        torch.from_numpy(archive["raw_logits"]).float() / float(report["temperature"]), dim=1
    ).numpy()
    return (
        archive["references"].astype(np.int64),
        archive["image_ids"].astype(str),
        probabilities.astype(np.float32),
    )


def probabilities_from_evaluation(
    evaluation_dir: Path, dataset: str
) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(evaluation_dir / "predictions.csv")
    frame = frame.loc[(frame.dataset == dataset) & (frame.inference_view == "raw")].copy()
    if frame.image_id.duplicated().any():
        raise RuntimeError(f"Duplicate raw predictions in {evaluation_dir} for {dataset}")
    columns = [f"probability_{name}" for name in CLASSES]
    return frame.image_id.astype(str).to_numpy(), frame[columns].to_numpy(dtype=np.float32)


def validation_metrics(references: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = probabilities.argmax(axis=1)
    reference_names = np.asarray([CLASSES[index] for index in references])
    prediction_names = np.asarray([CLASSES[index] for index in predictions])
    truth_malignant = np.isin(reference_names, list(MALIGNANT))
    prediction_malignant = np.isin(prediction_names, list(MALIGNANT))
    return {
        "accuracy": float(accuracy_score(references, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(references, predictions)),
        "macro_f1": float(
            f1_score(
                references,
                predictions,
                labels=np.arange(len(CLASSES)),
                average="macro",
                zero_division=0,
            )
        ),
        "malignant_sensitivity": float(
            (truth_malignant & prediction_malignant).sum() / max(truth_malignant.sum(), 1)
        ),
    }


def grid_weights(model_count: int, denominator: int) -> list[np.ndarray]:
    weights = []
    for cuts in itertools.combinations_with_replacement(range(model_count), denominator):
        counts = np.bincount(cuts, minlength=model_count)
        weights.append(counts.astype(np.float64) / denominator)
    return weights


def combine(stack: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.tensordot(weights.astype(np.float32), stack, axes=(0, 0)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        nargs=3,
        action="append",
        metavar=("ID", "TRAINING_DIR", "EVALUATION_DIR"),
        required=True,
    )
    parser.add_argument("--weight-step", type=float, default=0.05)
    parser.add_argument("--min-malignant-sensitivity", type=float, default=0.85)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(args.model) < 2:
        raise RuntimeError("At least two models are required")
    denominator = round(1.0 / args.weight_step)
    if not np.isclose(denominator * args.weight_step, 1.0):
        raise ValueError("--weight-step must evenly divide one")

    model_ids: list[str] = []
    validation_parts: list[np.ndarray] = []
    test_parts: dict[str, list[np.ndarray]] = {"test1": [], "test2": []}
    references: np.ndarray | None = None
    validation_ids: np.ndarray | None = None
    test_ids: dict[str, np.ndarray] = {}
    provenance: list[dict[str, str]] = []
    for model_id, training_text, evaluation_text in args.model:
        training_dir = Path(training_text)
        evaluation_dir = Path(evaluation_text)
        current_references, current_ids, current_probabilities = probabilities_from_training(
            training_dir
        )
        if references is None:
            references, validation_ids = current_references, current_ids
        elif not np.array_equal(references, current_references) or not np.array_equal(
            validation_ids, current_ids
        ):
            raise RuntimeError("Validation cases/order differ between models")
        model_ids.append(model_id)
        validation_parts.append(current_probabilities)
        for dataset in ("test1", "test2"):
            ids, probabilities = probabilities_from_evaluation(evaluation_dir, dataset)
            if dataset not in test_ids:
                test_ids[dataset] = ids
            elif not np.array_equal(test_ids[dataset], ids):
                raise RuntimeError(f"{dataset} cases/order differ between models")
            test_parts[dataset].append(probabilities)
        provenance.append(
            {
                "model": model_id,
                "training_report": str(training_dir / "training_report.json"),
                "training_report_sha256": sha256(training_dir / "training_report.json"),
                "evaluation_metrics": str(evaluation_dir / "metrics.json"),
                "evaluation_metrics_sha256": sha256(evaluation_dir / "metrics.json"),
            }
        )
    assert references is not None and validation_ids is not None
    validation_stack = np.stack(validation_parts)
    test_stacks = {name: np.stack(parts) for name, parts in test_parts.items()}

    candidates = []
    for weights in grid_weights(len(model_ids), denominator):
        probabilities = combine(validation_stack, weights)
        metrics = validation_metrics(references, probabilities)
        if metrics["malignant_sensitivity"] + 1e-12 < args.min_malignant_sensitivity:
            continue
        candidates.append(
            (
                metrics["macro_f1"],
                metrics["balanced_accuracy"],
                metrics["accuracy"],
                tuple(-weights),
                weights,
                metrics,
            )
        )
    if not candidates:
        raise RuntimeError("No ensemble satisfies the malignant-sensitivity constraint")
    selected = max(candidates, key=lambda item: item[:4])
    selected_weights = selected[4]
    equal_weights = np.full(len(model_ids), 1.0 / len(model_ids), dtype=np.float64)

    test1 = test_frame("test1")
    test2 = test_frame("test2")
    if not np.array_equal(test_ids["test1"], test1.image_id.astype(str).to_numpy()):
        raise RuntimeError("Test 1 order differs from benchmark")
    if not np.array_equal(test_ids["test2"], test2.image_id.astype(str).to_numpy()):
        raise RuntimeError("Test 2 order differs from benchmark")

    views: dict[str, object] = {}
    prediction_rows: list[dict[str, object]] = []
    for view, weights in (
        ("validation_selected_raw_ensemble", selected_weights),
        ("equal_weight_raw_ensemble", equal_weights),
    ):
        validation_probabilities = combine(validation_stack, weights)
        threshold, threshold_balanced = choose_melanoma_threshold(
            references, np.log(np.clip(validation_probabilities, 1e-8, 1.0))
        )
        test1_probabilities = combine(test_stacks["test1"], weights)
        test2_probabilities = combine(test_stacks["test2"], weights)
        views[view] = {
            "validation": {
                **validation_metrics(references, validation_probabilities),
                "melanoma_threshold": threshold,
                "melanoma_threshold_balanced_accuracy": threshold_balanced,
            },
            "test1": binary_metrics(
                test1.reference_binary.to_numpy(dtype=np.int64),
                test1_probabilities[:, CLASS_TO_INDEX["mel"]],
                threshold,
            ),
            "test2": multiclass_metrics(
                test2.reference_code.astype(str).to_numpy(), test2_probabilities
            ),
            "weights": {
                model_id: float(weight) for model_id, weight in zip(model_ids, weights, strict=True)
            },
        }
        for dataset, frame, probabilities in (
            ("test1", test1, test1_probabilities),
            ("test2", test2, test2_probabilities),
        ):
            for index, image_id in enumerate(frame.image_id.astype(str)):
                predicted_index = int(probabilities[index].argmax())
                row: dict[str, object] = {
                    "model": "validation_selected_inception_ensemble",
                    "dataset": dataset,
                    "inference_view": view,
                    "image_id": image_id,
                    "predicted_code": CLASSES[predicted_index],
                }
                row.update(
                    {
                        f"probability_{name}": float(probabilities[index, class_index])
                        for class_index, name in enumerate(CLASSES)
                    }
                )
                prediction_rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / "predictions.csv"
    pd.DataFrame(prediction_rows).to_csv(predictions_path, index=False)
    report = {
        "schema_version": 1,
        "experiment": "validation-only raw probability ensemble of full-clean Inception variants",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": "validation_selected_inception_ensemble",
        "recommended_view_from_validation": "validation_selected_raw_ensemble",
        "test_labels_used_for_model_view_or_threshold_selection": False,
        "selection": {
            "weight_step": args.weight_step,
            "candidate_count_after_safety": len(candidates),
            "min_malignant_sensitivity": args.min_malignant_sensitivity,
            "objective": [
                "macro_f1",
                "balanced_accuracy",
                "accuracy",
                "lexicographically_smallest_weights",
            ],
            "selected_weights": {
                model_id: float(weight)
                for model_id, weight in zip(model_ids, selected_weights, strict=True)
            },
        },
        "views": views,
        "provenance": provenance,
        "predictions": str(predictions_path),
        "predictions_sha256": sha256(predictions_path),
        "validity": {
            "test1": "retrospective exposed public benchmark; not confirmatory",
            "test2": "retrospective exposed development benchmark; not confirmatory",
        },
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
