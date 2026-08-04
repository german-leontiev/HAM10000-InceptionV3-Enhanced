#!/usr/bin/env python3
"""Retrain DermLIP linear/fused heads without either benchmark test."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from dual_test_clean_common import BENCHMARK_ROOT, BLACKLIST_PATH, OUTPUT_ROOT, ROOT
from train_dermlip_fused_head_multiclinic import FusionMLP
import train_monet_linear_multiclinic as selection_module
from train_monet_linear_multiclinic import choose_offset, selection_key
from train_shared_hierarchical_convnext import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    MALIGNANT_CLASSES,
    atomic_torch_save,
    set_seed,
)


PANDERM_DIR = OUTPUT_ROOT / "dermlip-panderm-linear-multiclinic-v1"
VITB_DIR = OUTPUT_ROOT / "dermlip-vitb16-linear-multiclinic-v1"
OUTPUT_DIR = OUTPUT_ROOT / "dermlip-heads-dual-test-clean-v1"
PRECOMMIT_PATH = OUTPUT_DIR / "precommit.json"
REPORT_PATH = OUTPUT_DIR / "training_report.json"
PROBABILITIES_PATH = OUTPUT_DIR / "development_probabilities.npz"
SELECTION_COMPONENTS = {
    "multiclinic_internal_validation",
    "bcn100_exposed_development",
}
INDIVIDUAL_SPECS = {
    "panderm": {
        "features": PANDERM_DIR / "features.npz",
        "manifest": PANDERM_DIR / "manifest.csv",
        "seed": 20260731,
        "learning_rate": 2e-3,
        "maximum_epochs": 40,
        "patience": 6,
    },
    "vitb16": {
        "features": VITB_DIR / "features.npz",
        "manifest": VITB_DIR / "manifest.csv",
        "seed": 20260731,
        "learning_rate": 2e-3,
        "maximum_epochs": 40,
        "patience": 6,
    },
}
FUSED_SPECS = {
    "fused_linear": {
        "architecture": "linear",
        "seed": 20260731,
        "learning_rate": 2e-3,
        "maximum_epochs": 50,
        "patience": 8,
    },
    "fused_mlp": {
        "architecture": "mlp",
        "seed": 20260732,
        "learning_rate": 1e-3,
        "maximum_epochs": 50,
        "patience": 8,
    },
}
HEAD_BATCH_SIZE = 512
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
CLASS_SAMPLER_EXPONENT = 0.50
SOURCE_SAMPLER_EXPONENT = 0.25


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_excluded_ids() -> set[str]:
    blacklist = json.loads(BLACKLIST_PATH.read_text(encoding="utf-8"))
    result = {str(item["image_id"]).casefold() for item in blacklist["images"]}
    audit = json.loads(
        (BENCHMARK_ROOT / "historical_overlap_audit.json").read_text(encoding="utf-8")
    )
    for manifest in audit["manifests"]:
        for hit in manifest["hits"]:
            result.add(str(hit["image_id"]).casefold())
    return result


def class_probabilities(logits: np.ndarray, offset: float) -> np.ndarray:
    adjusted = logits.copy()
    adjusted[:, [CLASS_TO_INDEX[name] for name in MALIGNANT_CLASSES]] += float(offset)
    adjusted -= adjusted.max(axis=1, keepdims=True)
    probabilities = np.exp(adjusted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities.astype(np.float32)


def build_head(architecture: str, feature_dimension: int) -> nn.Module:
    if architecture == "linear":
        return nn.Linear(feature_dimension, len(CLASS_NAMES))
    if architecture == "mlp":
        return FusionMLP(feature_dimension)
    raise ValueError(architecture)


def train_head(
    *,
    name: str,
    architecture: str,
    features: np.ndarray,
    references: np.ndarray,
    manifest: pd.DataFrame,
    train_mask: np.ndarray,
    selection_mask: np.ndarray,
    seed: int,
    learning_rate: float,
    maximum_epochs: int,
    patience: int,
    use_source_sampler: bool,
    device: torch.device,
) -> dict[str, object]:
    set_seed(seed)
    feature_tensor = torch.from_numpy(features.astype(np.float32)).to(device)
    label_tensor = torch.from_numpy(references.astype(np.int64)).to(device)
    train_indices = torch.from_numpy(np.flatnonzero(train_mask)).to(device)
    selection_indices = torch.from_numpy(np.flatnonzero(selection_mask)).to(device)
    train_labels = label_tensor[train_indices]
    class_counts = torch.bincount(train_labels, minlength=len(CLASS_NAMES)).float()
    sample_weights = torch.pow(
        1.0 / class_counts[train_labels], CLASS_SAMPLER_EXPONENT
    )
    if use_source_sampler:
        source_codes, _ = pd.factorize(manifest.loc[train_mask, "source"], sort=True)
        train_sources = torch.from_numpy(source_codes.astype(np.int64)).to(device)
        source_counts = torch.bincount(train_sources).float()
        sample_weights *= torch.pow(
            1.0 / source_counts[train_sources], SOURCE_SAMPLER_EXPONENT
        )
    head = build_head(architecture, features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    generator = torch.Generator(device=device).manual_seed(seed)
    best_result: dict[str, object] | None = None
    best_epoch = 0
    stale_epochs = 0
    history = []
    checkpoint_path = OUTPUT_DIR / f"{name}.pt"
    selection_references = references[selection_mask]
    selection_components = manifest.loc[selection_mask, "component"].astype(str).to_numpy()
    for epoch in range(1, maximum_epochs + 1):
        head.train()
        sampled = torch.multinomial(
            sample_weights,
            num_samples=len(train_indices),
            replacement=True,
            generator=generator,
        )
        running_loss = 0.0
        batch_count = 0
        for start in range(0, len(sampled), HEAD_BATCH_SIZE):
            positions = sampled[start : start + HEAD_BATCH_SIZE]
            indices = train_indices[positions]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(feature_tensor[indices]), label_tensor[indices])
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach())
            batch_count += 1
        head.eval()
        with torch.inference_mode():
            logits = head(feature_tensor[selection_indices]).float().cpu().numpy()
        result = choose_offset(logits, selection_references, selection_components)
        record = {
            "head": name,
            "epoch": epoch,
            "training_loss": running_loss / batch_count,
            **result,
        }
        history.append(record)
        print("EPOCH " + json.dumps(record, ensure_ascii=False), flush=True)
        if best_result is None or selection_key(result) > selection_key(best_result):
            best_result = result
            best_epoch = epoch
            stale_epochs = 0
            atomic_torch_save(
                {
                    "name": name,
                    "architecture": architecture,
                    "model_state_dict": head.state_dict(),
                    "feature_dimension": features.shape[1],
                    "class_names": CLASS_NAMES,
                    "best_epoch": best_epoch,
                    "development_result": best_result,
                    "selection_components": sorted(SELECTION_COMPONENTS),
                    "precommit_sha256": sha256(PRECOMMIT_PATH),
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break
    assert best_result is not None
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    head = build_head(architecture, features.shape[1]).to(device)
    head.load_state_dict(checkpoint["model_state_dict"], strict=True)
    head.eval()
    with torch.inference_mode():
        selection_logits = head(feature_tensor[selection_indices]).float().cpu().numpy()
    probabilities = class_probabilities(
        selection_logits, float(best_result["malignant_logit_offset"])
    )
    return {
        "name": name,
        "architecture": architecture,
        "seed": seed,
        "learning_rate": learning_rate,
        "best_epoch": best_epoch,
        "best_result": best_result,
        "history": history,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "selection_probabilities": probabilities,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # The historical selector required RDDIST as its third component.  This
    # clean benchmark deliberately forbids Test 2 from all model selection.
    selection_module.COMPONENTS = tuple(sorted(SELECTION_COMPONENTS))
    excluded_ids = load_excluded_ids()
    input_hashes = {
        str(path): sha256(path)
        for spec in INDIVIDUAL_SPECS.values()
        for path in (spec["features"], spec["manifest"])
    }
    manifests = {
        name: pd.read_csv(spec["manifest"], dtype=str)
        for name, spec in INDIVIDUAL_SPECS.items()
    }
    identity_columns = [
        "image_id",
        "lesion_id",
        "dx",
        "file_path",
        "source",
        "split",
        "component",
    ]
    if not manifests["panderm"][identity_columns].equals(
        manifests["vitb16"][identity_columns]
    ):
        raise RuntimeError("PanDerm and ViT-B manifests differ")
    manifest = manifests["panderm"].copy()
    caches = {
        name: np.load(spec["features"], allow_pickle=False)
        for name, spec in INDIVIDUAL_SPECS.items()
    }
    expected_ids = manifest.image_id.astype(str).to_numpy()
    for name, cache in caches.items():
        if not np.array_equal(cache["image_id"].astype(str), expected_ids):
            raise RuntimeError(f"{name} feature order mismatch")
    if not np.array_equal(caches["panderm"]["references"], caches["vitb16"]["references"]):
        raise RuntimeError("Feature reference arrays differ")
    references = caches["panderm"]["references"].astype(np.int64)
    excluded_mask = manifest.image_id.astype(str).str.casefold().isin(excluded_ids).to_numpy()
    component_values = manifest.component.astype(str).to_numpy()
    train_mask = (component_values == "train") & ~excluded_mask
    selection_mask = np.isin(component_values, sorted(SELECTION_COMPONENTS)) & ~excluded_mask
    if np.any(train_mask & selection_mask):
        raise RuntimeError("Train/selection overlap")
    if manifest.loc[train_mask | selection_mask, "image_id"].str.casefold().isin(excluded_ids).any():
        raise RuntimeError("Excluded image survived DermLIP filtering")

    if PRECOMMIT_PATH.exists():
        precommit = json.loads(PRECOMMIT_PATH.read_text(encoding="utf-8"))
        if precommit.get("blacklist_sha256") != sha256(BLACKLIST_PATH):
            raise RuntimeError("Existing DermLIP clean precommit blacklist differs")
    else:
        precommit = {
            "schema_version": 1,
            "experiment": "DermLIP heads dual-test-clean retraining v1",
            "status": "precommitted_before_training",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "blacklist_sha256": sha256(BLACKLIST_PATH),
            "input_hashes": input_hashes,
            "counts": {
                "original_manifest": len(manifest),
                "excluded_any_component": int(excluded_mask.sum()),
                "clean_train": int(train_mask.sum()),
                "clean_selection": int(selection_mask.sum()),
                "test2_rddist_excluded_from_selection": int(
                    (component_values == "rddist_exposed_development").sum()
                ),
            },
            "selection_components": sorted(SELECTION_COMPONENTS),
            "guardrails": [
                "neither Test 1 nor Test 2 is used for supervised head training",
                "neither Test 1 nor Test 2 is used for epoch, offset or architecture selection",
                "public foundation-pretraining overlap cannot be excluded",
            ],
        }
        PRECOMMIT_PATH.write_text(
            json.dumps(precommit, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    individual_results = {}
    for name, spec in INDIVIDUAL_SPECS.items():
        result = train_head(
            name=name,
            architecture="linear",
            features=caches[name]["embeddings"].astype(np.float32),
            references=references,
            manifest=manifest,
            train_mask=train_mask,
            selection_mask=selection_mask,
            seed=int(spec["seed"]),
            learning_rate=float(spec["learning_rate"]),
            maximum_epochs=int(spec["maximum_epochs"]),
            patience=int(spec["patience"]),
            use_source_sampler=False,
            device=device,
        )
        individual_results[name] = result

    fused_features = np.concatenate(
        (
            caches["panderm"]["embeddings"].astype(np.float32),
            caches["vitb16"]["embeddings"].astype(np.float32),
        ),
        axis=1,
    )
    fused_features /= np.maximum(
        np.linalg.norm(fused_features, axis=1, keepdims=True), 1e-12
    )
    fused_results = [
        train_head(
            name=name,
            architecture=str(spec["architecture"]),
            features=fused_features,
            references=references,
            manifest=manifest,
            train_mask=train_mask,
            selection_mask=selection_mask,
            seed=int(spec["seed"]),
            learning_rate=float(spec["learning_rate"]),
            maximum_epochs=int(spec["maximum_epochs"]),
            patience=int(spec["patience"]),
            use_source_sampler=True,
            device=device,
        )
        for name, spec in FUSED_SPECS.items()
    ]
    selected_fused = max(
        fused_results, key=lambda item: selection_key(item["best_result"])
    )
    selection_frame = manifest.loc[selection_mask].reset_index(drop=True)
    np.savez_compressed(
        PROBABILITIES_PATH,
        image_id=selection_frame.image_id.astype(str).to_numpy(dtype="U"),
        references=references[selection_mask],
        component=selection_frame.component.astype(str).to_numpy(dtype="U"),
        panderm=individual_results["panderm"]["selection_probabilities"],
        vitb16=individual_results["vitb16"]["selection_probabilities"],
        fused=selected_fused["selection_probabilities"],
        selected_fused=np.asarray([selected_fused["name"]], dtype="U"),
        precommit_sha256=np.asarray([sha256(PRECOMMIT_PATH)], dtype="U"),
    )
    for result in [*individual_results.values(), *fused_results]:
        result.pop("selection_probabilities", None)
    report = {
        "experiment": "DermLIP heads dual-test-clean retraining v1",
        "dataset_role": "selection excludes both Test 1 and Test 2",
        "counts": precommit["counts"],
        "individual_results": individual_results,
        "fused_results": fused_results,
        "selected_fused": selected_fused["name"],
        "artifacts": {
            "precommit_sha256": sha256(PRECOMMIT_PATH),
            "development_probabilities_sha256": sha256(PROBABILITIES_PATH),
        },
        "guardrails": precommit["guardrails"],
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
