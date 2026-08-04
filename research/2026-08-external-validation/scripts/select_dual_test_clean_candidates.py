#!/usr/bin/env python3
"""Freeze clean CNN/probe candidates without consulting either benchmark test."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
import torch
import torchvision
import train_shared_hierarchical_multiclinic as multiclinic
from dual_test_clean_common import BLACKLIST_PATH, OUTPUT_ROOT, ROOT
from run_locked_candidate_blind import infer_checkpoint
from select_dermlip_panderm_robust_ensemble import flat_to_hierarchy
from train_shared_hierarchical_convnext import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    MALIGNANT_CLASSES,
    calculate_metrics,
    choose_threshold,
    set_seed,
)

OUTPUT_DIR = OUTPUT_ROOT / "dual-test-clean-selection-v1"
REPORT_PATH = OUTPUT_DIR / "selection.json"
CANDIDATE_PATH = OUTPUT_DIR / "frozen_candidate.json"
CACHE_PATH = OUTPUT_DIR / "cnn_development_probabilities.npz"
HEAD_DIR = OUTPUT_ROOT / "dermlip-heads-dual-test-clean-v1"
COMPONENTS = (
    "multiclinic_internal_validation",
    "bcn100_exposed_development",
)
RAW_KEYS = (
    "binary_probabilities",
    "malignant_branch_probabilities",
    "benign_branch_probabilities",
)
MODELS = (
    {
        "name": "multisource_convnext",
        "checkpoint": ROOT
        / "recovery-2026-07-30/shared-hierarchical-convnext-multisource-v1/best.pt",
        "architecture": "convnext_tiny",
        "image_size": 224,
        "batch_size": 32,
        "tta": False,
    },
)
PROBES = (
    {
        "name": "panderm",
        "kind": "panderm",
        "model_repository": "redlessone/DermLIP_PanDerm-base-w-PubMed-256",
        "model_revision": "b079489efd7ec1f8f9c5553c117ab8d4335f99c3",
        "head_checkpoint": HEAD_DIR / "panderm.pt",
        "image_size": 224,
        "batch_size": 32,
    },
    {
        "name": "vitb16",
        "kind": "vitb16",
        "model_repository": "redlessone/DermLIP_ViT-B-16",
        "model_revision": "b7d427364122927b0d19faf45cec05eea5469226",
        "head_checkpoint": HEAD_DIR / "vitb16.pt",
        "image_size": 224,
        "batch_size": 64,
    },
)
SEED = 20260731


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def excluded_ids() -> set[str]:
    payload = json.loads(BLACKLIST_PATH.read_text(encoding="utf-8"))
    return {str(item["image_id"]).casefold() for item in payload["images"]}


def development_frame(ids: np.ndarray, references: np.ndarray) -> pd.DataFrame:
    frames = multiclinic.prepare_frames()
    validation = frames["validation"].copy()
    validation["component"] = COMPONENTS[0]
    bcn = frames["bcn100_development"].copy()
    bcn["component"] = COMPONENTS[1]
    frame = pd.concat((validation, bcn), ignore_index=True)
    frame = frame.loc[~frame.image_id.astype(str).str.casefold().isin(excluded_ids())].copy()
    indexed = frame.set_index(frame.image_id.astype(str), drop=False)
    missing = [image_id for image_id in ids.astype(str) if image_id not in indexed.index]
    if missing:
        raise RuntimeError(f"Development images missing from clean frame: {missing[:10]}")
    ordered = indexed.loc[ids.astype(str)].reset_index(drop=True)
    actual = ordered.dx.map(CLASS_TO_INDEX).to_numpy(dtype=np.int64)
    if not np.array_equal(actual, references):
        raise RuntimeError("Clean frame/reference order mismatch")
    if ordered.image_id.astype(str).str.casefold().isin(excluded_ids()).any():
        raise RuntimeError("A benchmark image survived in model selection")
    return ordered


def to_inference(raw: dict[str, np.ndarray], references: np.ndarray) -> dict[str, np.ndarray]:
    malignant_indices = [CLASS_TO_INDEX[name] for name in MALIGNANT_CLASSES]
    return {
        "references": references,
        "binary_references": np.isin(references, malignant_indices).astype(np.int64),
        "malignant_probabilities": raw["binary_probabilities"][:, 1],
        "malignant_predictions": raw["malignant_branch_probabilities"].argmax(axis=1),
        "benign_predictions": raw["benign_branch_probabilities"].argmax(axis=1),
    }


def blend(parts: list[dict[str, np.ndarray]], weights: tuple[float, ...]) -> dict[str, np.ndarray]:
    return {
        key: sum(weight * part[key] for part, weight in zip(parts, weights, strict=True))
        for key in RAW_KEYS
    }


def component_metrics(
    inference: dict[str, np.ndarray], components: np.ndarray, threshold: float
) -> dict[str, object]:
    result = {}
    for name in COMPONENTS:
        mask = components == name
        result[name] = calculate_metrics(
            {key: value[mask] for key, value in inference.items()}, threshold
        )
    return result


def candidate_record(
    raw: dict[str, np.ndarray], references: np.ndarray, components: np.ndarray
) -> dict[str, object]:
    inference = to_inference(raw, references)
    metrics = choose_threshold(inference, minimum_malignant_sensitivity=0.85)
    threshold = float(metrics["threshold"])
    return {
        "threshold": threshold,
        "development_metrics": metrics,
        "component_metrics": component_metrics(inference, components, threshold),
    }


def selection_key(record: dict[str, object]) -> tuple[float, ...]:
    components = record["component_metrics"]
    combined = record["development_metrics"]
    return (
        min(float(item["balanced_accuracy"]) for item in components.values()),
        min(float(item["accuracy"]) for item in components.values()),
        float(combined["balanced_accuracy"]),
        float(combined["macro_f1"]),
        float(combined["accuracy"]),
    )


def weight_grid(size: int, units: int = 10):
    if size == 1:
        yield (1.0,)
        return

    def rec(prefix: tuple[int, ...], remaining: int, slots: int):
        if slots == 1:
            yield prefix + (remaining,)
            return
        for value in range(remaining + 1):
            yield from rec(prefix + (value,), remaining - value, slots - 1)

    for values in rec((), units, size):
        yield tuple(value / units for value in values)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    heads = np.load(HEAD_DIR / "development_probabilities.npz", allow_pickle=False)
    ids = heads["image_id"].astype(str)
    references = heads["references"].astype(np.int64)
    components = heads["component"].astype(str)
    if set(components) != set(COMPONENTS):
        raise RuntimeError(f"Unexpected selection components: {set(components)}")
    frame = development_frame(ids, references)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if CACHE_PATH.exists():
        cache = np.load(CACHE_PATH, allow_pickle=False)
        if not np.array_equal(cache["image_id"].astype(str), ids):
            raise RuntimeError("CNN cache image order mismatch")
        cnn_raw = [{key: cache[f"{model['name']}__{key}"] for key in RAW_KEYS} for model in MODELS]
    else:
        cnn_raw = []
        for model in MODELS:
            if not model["checkpoint"].is_file():
                raise FileNotFoundError(model["checkpoint"])
            output = infer_checkpoint(
                model["checkpoint"],
                model["architecture"],
                frame,
                device,
                image_size=model["image_size"],
                batch_size=model["batch_size"],
                use_tta=model["tta"],
            )
            cnn_raw.append({key: output[key].astype(np.float32) for key in RAW_KEYS})
        np.savez_compressed(
            CACHE_PATH,
            image_id=ids.astype("U"),
            references=references,
            component=components.astype("U"),
            **{
                f"{model['name']}__{key}": raw[key]
                for model, raw in zip(MODELS, cnn_raw, strict=True)
                for key in RAW_KEYS
            },
        )

    robust_candidates = []
    for weights in weight_grid(len(MODELS)):
        record = candidate_record(blend(cnn_raw, weights), references, components)
        record["weights"] = {
            model["name"]: weight for model, weight in zip(MODELS, weights, strict=True)
        }
        robust_candidates.append(record)
    robust_selected = max(robust_candidates, key=selection_key)
    robust_weights = tuple(robust_selected["weights"][model["name"]] for model in MODELS)
    robust_raw = blend(cnn_raw, robust_weights)

    probe_raw = {
        name: flat_to_hierarchy(heads[name].astype(np.float32))
        for name in ("panderm", "vitb16", "fused")
    }
    individual = {
        model["name"]: candidate_record(raw, references, components)
        for model, raw in zip(MODELS, cnn_raw, strict=True)
    }
    individual.update(
        {name: candidate_record(raw, references, components) for name, raw in probe_raw.items()}
    )
    individual["robust_cnn"] = robust_selected

    top_parts = [robust_raw, probe_raw["panderm"], probe_raw["vitb16"]]
    top_names = ("robust_cnn", "panderm", "vitb16")
    combined_candidates = []
    for weights in weight_grid(len(top_parts)):
        record = candidate_record(blend(top_parts, weights), references, components)
        record["weights"] = dict(zip(top_names, weights, strict=True))
        combined_candidates.append(record)
    combined_selected = max(combined_candidates, key=selection_key)

    report = {
        "schema_version": 1,
        "experiment": "dual-test-clean model selection v1",
        "selection_data": list(COMPONENTS),
        "selection_support": len(ids),
        "forbidden_data": ["Test 1", "Test 2"],
        "robust_selected": robust_selected,
        "combined_selected": combined_selected,
        "individual": individual,
        "search": {
            "weights": "simplex step 0.1",
            "threshold": "maximize macro-F1 subject to malignant sensitivity >= 85%",
            "selection_key": (
                "worst-component balanced accuracy, then worst-component "
                "accuracy, then combined metrics"
            ),
        },
        "artifacts": {
            "blacklist_sha256": sha256(BLACKLIST_PATH),
            "heads_report_sha256": sha256(HEAD_DIR / "training_report.json"),
            "cnn_probabilities_sha256": sha256(CACHE_PATH),
        },
        "guardrails": [
            "Test 1 and Test 2 were excluded from training and selection",
            "public foundation-pretraining overlap cannot be excluded",
        ],
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    artifacts = {
        str(path.relative_to(ROOT)): sha256(path)
        for path in [
            *(model["checkpoint"] for model in MODELS),
            *(probe["head_checkpoint"] for probe in PROBES),
            HEAD_DIR / "fused_mlp.pt",
            REPORT_PATH,
            BLACKLIST_PATH,
        ]
    }
    candidate = {
        "schema_version": 1,
        "candidate_id": "dual-test-clean-frozen-v1",
        "status": "frozen_unscored",
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "class_names": CLASS_NAMES,
        "binary_threshold": combined_selected["threshold"],
        "selection_source": list(COMPONENTS),
        "selection_support": len(ids),
        "robust": {
            "threshold": robust_selected["threshold"],
            "models": [
                {
                    **{k: v for k, v in model.items() if k != "checkpoint"},
                    "checkpoint": str(model["checkpoint"].relative_to(ROOT)),
                    "weight": robust_selected["weights"][model["name"]],
                }
                for model in MODELS
            ],
        },
        "probes": [
            {
                **{k: v for k, v in probe.items() if k != "head_checkpoint"},
                "head_checkpoint": str(probe["head_checkpoint"].relative_to(ROOT)),
                "weight": combined_selected["weights"][probe["name"]],
            }
            for probe in PROBES
        ],
        "robust_weight": combined_selected["weights"]["robust_cnn"],
        "fused_mlp": {
            "checkpoint": str((HEAD_DIR / "fused_mlp.pt").relative_to(ROOT)),
            "threshold": individual["fused"]["threshold"],
        },
        "individual_thresholds": {name: record["threshold"] for name, record in individual.items()},
        "runtime_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pillow": PIL.__version__,
            "safetensors": package_version("safetensors"),
        },
        "artifacts_sha256": artifacts,
        "guardrails": report["guardrails"],
    }
    CANDIDATE_PATH.write_text(
        json.dumps(candidate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "candidate": str(CANDIDATE_PATH),
                "candidate_sha256": sha256(CANDIDATE_PATH),
                "robust": robust_selected,
                "combined": combined_selected,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
