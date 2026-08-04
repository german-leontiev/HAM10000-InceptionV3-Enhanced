#!/usr/bin/env python3
"""Train one frozen full-clean InceptionV3 variant without either retrospective test."""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from inception_domain_common import (
    CLASS_TO_INDEX,
    CLASSES,
    FocalLoss,
    ManifestDataset,
    apply_mixup_cutmix,
    build_model,
    build_transform,
    set_dropblock_probability,
    set_seed,
    sha256,
    split_outputs,
)
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from torch.utils.data import WeightedRandomSampler
from torch.utils.data._utils.collate import default_collate

ROOT = Path(".")
VARIANTS = ("baseline_exact", "improved_bug_compatible", "improved_fixed", "improved_color_robust")


class ThreadPrefetchLoader:
    """Decode/augment samples in threads without PyTorch shared-memory IPC."""

    def __init__(
        self,
        dataset: ManifestDataset,
        batch_size: int,
        *,
        shuffle: bool = False,
        sampler: WeightedRandomSampler | None = None,
        generator: torch.Generator | None = None,
        threads: int = 4,
        prefetch_batches: int = 2,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.sampler = sampler
        self.generator = generator
        self.threads = threads
        self.prefetch_batches = prefetch_batches

    def __len__(self) -> int:
        sample_count = len(self.sampler) if self.sampler is not None else len(self.dataset)
        return (sample_count + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.sampler is not None:
            indices = list(iter(self.sampler))
        elif self.shuffle:
            indices = torch.randperm(len(self.dataset), generator=self.generator).tolist()
        else:
            indices = list(range(len(self.dataset)))
        batches = [
            indices[start : start + self.batch_size]
            for start in range(0, len(indices), self.batch_size)
        ]
        output: queue.Queue[object] = queue.Queue(maxsize=self.prefetch_batches)
        sentinel = object()

        def produce() -> None:
            try:
                with ThreadPoolExecutor(max_workers=self.threads) as executor:
                    for batch_indices in batches:
                        items = list(executor.map(self.dataset.__getitem__, batch_indices))
                        output.put(default_collate(items))
            except BaseException as exc:
                output.put(exc)
            finally:
                output.put(sentinel)

        producer = threading.Thread(target=produce, name="image-prefetch", daemon=True)
        producer.start()
        while True:
            item = output.get()
            if item is sentinel:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
        producer.join()


def metrics_from_logits(references: np.ndarray, logits: np.ndarray) -> dict[str, object]:
    predictions = logits.argmax(axis=1)
    recalls = recall_score(
        references, predictions, labels=np.arange(len(CLASSES)), average=None, zero_division=0
    )
    return {
        "support": len(references),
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
        "per_class_recall": {name: float(recalls[index]) for index, name in enumerate(CLASSES)},
    }


def infer(
    model: nn.Module, loader: object, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    references: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    with torch.inference_mode():
        for images, labels, row_indices in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                batch_logits, _ = split_outputs(model(images))
            references.append(labels.numpy())
            logits.append(batch_logits.float().cpu().numpy())
            indices.append(row_indices.numpy())
    return np.concatenate(references), np.concatenate(logits), np.concatenate(indices)


def choose_melanoma_threshold(references: np.ndarray, logits: np.ndarray) -> tuple[float, float]:
    probabilities = torch.softmax(torch.from_numpy(logits), dim=1).numpy()[:, CLASS_TO_INDEX["mel"]]
    truth = (references == CLASS_TO_INDEX["mel"]).astype(np.int64)
    best = (-1.0, -1.0, 0.5)
    for threshold in np.linspace(0.02, 0.98, 193):
        prediction = (probabilities >= threshold).astype(np.int64)
        score = float(balanced_accuracy_score(truth, prediction))
        candidate = (score, -abs(float(threshold) - 0.5), float(threshold))
        if candidate > best:
            best = candidate
    return best[2], best[0]


def choose_temperature(references: np.ndarray, logits: np.ndarray) -> tuple[float, float]:
    logits_tensor = torch.from_numpy(logits)
    references_tensor = torch.from_numpy(references)
    best = (float("inf"), 1.0)
    for temperature in np.linspace(0.50, 3.00, 251):
        loss = float(
            nn.functional.cross_entropy(logits_tensor / float(temperature), references_tensor)
        )
        if (loss, abs(float(temperature) - 1.0)) < (best[0], abs(best[1] - 1.0)):
            best = (loss, float(temperature))
    return best[1], best[0]


def state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--precommit", type=Path, required=True)
    parser.add_argument("--color-reference", type=Path, required=True)
    parser.add_argument("--resize-cache-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Threaded image-decode workers; no multiprocessing IPC",
    )
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        help="Optional best.pt used only to initialize a new color-robust fine-tuning run",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Full training requires CUDA; refusing an accidental multi-day CPU run")
    frame = pd.read_csv(args.split)
    if args.resize_cache_manifest is not None:
        cache = pd.read_csv(args.resize_cache_manifest)
        if cache.image_id.duplicated().any() or len(cache) != len(frame):
            raise RuntimeError("Resize cache manifest cardinality mismatch")
        frame = frame.merge(
            cache[["image_id", "cache_file_path"]], on="image_id", validate="one_to_one"
        )
        if not frame.cache_file_path.map(lambda value: Path(str(value)).is_file()).all():
            raise FileNotFoundError("Resize cache has missing files")
        frame["file_path"] = frame.cache_file_path
    train_frame = frame.loc[frame.study_split == "train"].reset_index(drop=True)
    validation_frame = frame.loc[frame.study_split == "validation"].reset_index(drop=True)
    if set(train_frame.lesion_id.astype(str)) & set(validation_frame.lesion_id.astype(str)):
        raise RuntimeError("Train/validation lesion leakage")
    precommit = json.loads(args.precommit.read_text(encoding="utf-8"))
    if args.variant not in {item["id"] for item in precommit["model_variants"]}:
        raise RuntimeError(f"Variant {args.variant} was not precommitted")
    color_reference = json.loads(args.color_reference.read_text(encoding="utf-8"))
    train_color_mode = "color_robust" if args.variant == "improved_color_robust" else "raw"
    train_transform = build_transform(
        train=True, image_size=299, color_mode=train_color_mode, target=color_reference
    )
    raw_transform = build_transform(
        train=False, image_size=299, color_mode="raw", target=color_reference
    )
    warm_transform = build_transform(
        train=False, image_size=299, color_mode="warm_stress", target=color_reference
    )
    train_dataset = ManifestDataset(train_frame, train_transform)
    validation_dataset = ManifestDataset(validation_frame, raw_transform)
    warm_dataset = ManifestDataset(validation_frame, warm_transform)

    generator = torch.Generator().manual_seed(args.seed)
    improved = args.variant != "baseline_exact"
    if improved:
        counts = (
            train_frame.dx.map(CLASS_TO_INDEX).value_counts().sort_index().to_numpy(dtype=float)
        )
        class_weights = 1.0 / counts
        sample_weights = train_frame.dx.map(
            {name: float(class_weights[index]) for index, name in enumerate(CLASSES)}
        ).to_numpy(dtype=float)
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )
        train_loader = ThreadPrefetchLoader(
            train_dataset,
            args.batch_size,
            sampler=sampler,
            generator=generator,
            threads=max(1, args.workers),
        )
    else:
        train_loader = ThreadPrefetchLoader(
            train_dataset,
            args.batch_size,
            shuffle=True,
            generator=generator,
            threads=max(1, args.workers),
        )
    validation_loader = ThreadPrefetchLoader(
        validation_dataset,
        args.batch_size * 2,
        threads=max(1, args.workers),
    )
    warm_loader = ThreadPrefetchLoader(
        warm_dataset,
        args.batch_size * 2,
        threads=max(1, args.workers),
    )

    model = build_model(args.variant, pretrained=True).to(device)
    initialization: dict[str, object] | None = None
    if args.init_checkpoint is not None:
        if args.variant != "improved_color_robust":
            raise RuntimeError("--init-checkpoint is restricted to improved_color_robust")
        source = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        if source.get("variant") != "improved_fixed" or source.get("split_sha256") != sha256(
            args.split
        ):
            raise RuntimeError(
                "Color-robust initialization must be improved_fixed on the identical split"
            )
        model.load_state_dict(source["model_state_dict"])
        initialization = {
            "checkpoint": str(args.init_checkpoint),
            "checkpoint_sha256": sha256(args.init_checkpoint),
            "source_variant": source["variant"],
            "source_epoch": int(source["epoch"]),
        }
    criterion: nn.Module = FocalLoss(1.5, 0.05) if improved else nn.CrossEntropyLoss()
    if improved:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(10, args.max_epochs))
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        scheduler = None
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.output_dir / "best.pt"
    resume_path = args.output_dir / "resume.pt"
    report_path = args.output_dir / "training_report.json"
    history_path = args.output_dir / "history.csv"
    if report_path.exists():
        raise RuntimeError(f"Completed report already exists: {report_path}")

    start_epoch = 1
    best_epoch = 0
    best_macro_f1 = -1.0
    best_balanced = -1.0
    stale_epochs = 0
    history: list[dict[str, object]] = []
    if args.resume and resume_path.exists():
        resume = torch.load(resume_path, map_location=device, weights_only=False)
        if resume["variant"] != args.variant or resume["split_sha256"] != sha256(args.split):
            raise RuntimeError("Resume checkpoint does not match variant/split")
        model.load_state_dict(resume["model_state_dict"])
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        if scheduler is not None and resume.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(resume["scheduler_state_dict"])
        scaler.load_state_dict(resume["scaler_state_dict"])
        start_epoch = int(resume["epoch"]) + 1
        best_epoch = int(resume["best_epoch"])
        best_macro_f1 = float(resume["best_macro_f1"])
        best_balanced = float(resume["best_balanced_accuracy"])
        stale_epochs = int(resume["stale_epochs"])
        history = list(resume["history"])

    started = time.monotonic()
    for epoch in range(start_epoch, args.max_epochs + 1):
        epoch_started = time.monotonic()
        model.train()
        if improved:
            set_dropblock_probability(model, min(0.10, epoch / 15.0 * 0.10))
        mix_probability = min(0.5, max(0.0, (epoch - 2) / 8.0 * 0.5)) if improved else 0.0
        running_loss = 0.0
        for step, (images, labels, _) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if improved:
                images, labels_a, labels_b, lam = apply_mixup_cutmix(
                    images, labels, mix_probability
                )
            else:
                labels_a, labels_b, lam = labels, labels, 1.0
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits, auxiliary = split_outputs(model(images))
                main_loss = lam * criterion(logits, labels_a) + (1 - lam) * criterion(
                    logits, labels_b
                )
                if improved and auxiliary is not None:
                    auxiliary_loss = lam * criterion(auxiliary, labels_a) + (1 - lam) * criterion(
                        auxiliary, labels_b
                    )
                    loss = main_loss + 0.3 * auxiliary_loss
                else:
                    loss = main_loss
            scaler.scale(loss).backward()
            if improved:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach())
            if step % 100 == 0:
                print(
                    f"variant={args.variant} epoch={epoch} "
                    f"step={step}/{len(train_loader)} "
                    f"loss={running_loss / step:.5f}",
                    flush=True,
                )
        if scheduler is not None:
            scheduler.step()

        references, logits, indices = infer(model, validation_loader, device)
        if not np.array_equal(indices, np.arange(len(validation_frame))):
            raise RuntimeError("Validation order mismatch")
        validation_metrics = metrics_from_logits(references, logits)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / len(train_loader),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_balanced_accuracy": validation_metrics["balanced_accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
            "epoch_seconds": time.monotonic() - epoch_started,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        candidate = (
            float(validation_metrics["macro_f1"]),
            float(validation_metrics["balanced_accuracy"]),
            -epoch,
        )
        incumbent = (best_macro_f1, best_balanced, -best_epoch)
        if candidate > incumbent:
            best_epoch = epoch
            best_macro_f1 = float(validation_metrics["macro_f1"])
            best_balanced = float(validation_metrics["balanced_accuracy"])
            stale_epochs = 0
            torch.save(
                {
                    "schema_version": 1,
                    "variant": args.variant,
                    "epoch": epoch,
                    "class_names": list(CLASSES),
                    "model_state_dict": state_dict_cpu(model),
                    "validation_metrics": validation_metrics,
                    "split_sha256": sha256(args.split),
                    "precommit_sha256": sha256(args.precommit),
                    "color_reference_sha256": sha256(args.color_reference),
                },
                best_path,
            )
        else:
            stale_epochs += 1
        pd.DataFrame(history).to_csv(history_path, index=False)
        torch.save(
            {
                "variant": args.variant,
                "epoch": epoch,
                "model_state_dict": state_dict_cpu(model),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "scaler_state_dict": scaler.state_dict(),
                "best_epoch": best_epoch,
                "best_macro_f1": best_macro_f1,
                "best_balanced_accuracy": best_balanced,
                "stale_epochs": stale_epochs,
                "history": history,
                "split_sha256": sha256(args.split),
            },
            resume_path,
        )
        if stale_epochs >= args.patience:
            print(f"early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    references, raw_logits, raw_indices = infer(model, validation_loader, device)
    warm_references, warm_logits, warm_indices = infer(model, warm_loader, device)
    if not np.array_equal(raw_indices, warm_indices) or not np.array_equal(
        references, warm_references
    ):
        raise RuntimeError("Raw/warm validation order mismatch")
    raw_metrics = metrics_from_logits(references, raw_logits)
    warm_metrics = metrics_from_logits(warm_references, warm_logits)
    melanoma_threshold, melanoma_threshold_balanced = choose_melanoma_threshold(
        references, raw_logits
    )
    temperature, calibrated_nll = choose_temperature(references, raw_logits)
    np.savez_compressed(
        args.output_dir / "validation_logits.npz",
        references=references,
        raw_logits=raw_logits,
        warm_logits=warm_logits,
        image_ids=validation_frame.image_id.astype(str).to_numpy(),
    )
    checkpoint.update(
        {
            "temperature": temperature,
            "melanoma_threshold": melanoma_threshold,
            "melanoma_threshold_validation_balanced_accuracy": melanoma_threshold_balanced,
        }
    )
    torch.save(checkpoint, best_path)
    report = {
        "schema_version": 1,
        "experiment": f"full clean InceptionV3 — {args.variant}",
        "variant": args.variant,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0),
        "train_images": len(train_frame),
        "validation_images": len(validation_frame),
        "train_lesions": int(train_frame.lesion_id.nunique()),
        "validation_lesions": int(validation_frame.lesion_id.nunique()),
        "test_images_used_for_training_or_selection": False,
        "train_color_mode": train_color_mode,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "runtime_seconds": time.monotonic() - started,
        "validation_raw": raw_metrics,
        "validation_warm_stress": warm_metrics,
        "warm_stress_macro_f1_delta": float(warm_metrics["macro_f1"] - raw_metrics["macro_f1"]),
        "temperature": temperature,
        "calibrated_validation_nll": calibrated_nll,
        "melanoma_threshold": melanoma_threshold,
        "melanoma_threshold_validation_balanced_accuracy": melanoma_threshold_balanced,
        "checkpoint": str(best_path),
        "checkpoint_sha256": sha256(best_path),
        "split_sha256": sha256(args.split),
        "precommit_sha256": sha256(args.precommit),
        "color_reference_sha256": sha256(args.color_reference),
        "resize_cache_manifest": str(args.resize_cache_manifest)
        if args.resize_cache_manifest
        else None,
        "resize_cache_manifest_sha256": sha256(args.resize_cache_manifest)
        if args.resize_cache_manifest
        else None,
        "initialization": initialization,
        "source_compatibility": {
            "baseline_sha256": sha256(ROOT / "baseline.py"),
            "improved_sha256": sha256(ROOT / "improved.py"),
            "aux_logits_bug_preserved": args.variant == "improved_bug_compatible",
            "amp_and_early_stopping_added_for_compute_safety": True,
        },
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
