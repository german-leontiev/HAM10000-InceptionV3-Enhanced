#!/usr/bin/env python3
"""Measure acquisition/color shift between clean ISIC training data and both tests."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from inception_domain_common import pil_to_float, sha256, srgb_to_lab, valid_color_pixels
from PIL import Image
from scipy.stats import wasserstein_distance

ROOT = Path(".")
BENCHMARK = ROOT / "recovery-2026-07-31/dual-test-clean-benchmark-v1"
FEATURES = (
    "rgb_r",
    "rgb_g",
    "rgb_b",
    "lab_l",
    "lab_a",
    "lab_b",
    "chroma",
    "saturation",
    "red_excess",
    "blue_excess",
    "r_over_g",
    "b_over_g",
)


def describe_one(item: tuple[str, str, str, str, str]) -> dict[str, object]:
    dataset, image_id, path_text, diagnosis, attribution = item
    path = Path(path_text)
    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((160, 160), Image.Resampling.BILINEAR)
            rgb = pil_to_float(image)
        pixels = valid_color_pixels(rgb)
        lab = srgb_to_lab(pixels)
        maximum = pixels.max(axis=1)
        minimum = pixels.min(axis=1)
        saturation = np.where(maximum > 1e-4, (maximum - minimum) / maximum, 0.0)
        means = pixels.mean(axis=0)
        lab_mean = lab.mean(axis=0)
        lab_std = lab.std(axis=0)
        return {
            "dataset": dataset,
            "image_id": image_id,
            "file_path": str(path),
            "dx": diagnosis,
            "attribution": attribution,
            "valid_pixels": int(len(pixels)),
            "rgb_r": float(means[0]),
            "rgb_g": float(means[1]),
            "rgb_b": float(means[2]),
            "lab_l": float(lab_mean[0]),
            "lab_a": float(lab_mean[1]),
            "lab_b": float(lab_mean[2]),
            "lab_l_std": float(lab_std[0]),
            "lab_a_std": float(lab_std[1]),
            "lab_b_std": float(lab_std[2]),
            "chroma": float(np.sqrt(lab[:, 1] ** 2 + lab[:, 2] ** 2).mean()),
            "saturation": float(saturation.mean()),
            "red_excess": float(means[0] - 0.5 * (means[1] + means[2])),
            "blue_excess": float(means[2] - 0.5 * (means[0] + means[1])),
            "r_over_g": float(means[0] / max(means[1], 1e-4)),
            "b_over_g": float(means[2] / max(means[1], 1e-4)),
            "error": "",
        }
    except Exception as exc:  # retain failures as auditable rows
        return {
            "dataset": dataset,
            "image_id": image_id,
            "file_path": str(path),
            "dx": diagnosis,
            "attribution": attribution,
            "error": f"{type(exc).__name__}: {exc}",
        }


def test_frame(name: str) -> pd.DataFrame:
    folder = BENCHMARK / name
    manifest = pd.read_csv(folder / "blind_manifest.csv")
    references = pd.read_csv(folder / "references.csv")
    frame = manifest.merge(references, on=["position", "image_id"], validate="one_to_one")
    frame["dataset"] = name
    frame["file_path"] = frame.file_name.map(lambda value: str(folder / "images" / str(value)))
    frame["dx"] = frame.get("reference_code", "")
    frame["attribution"] = "retrospective_test"
    return frame[["dataset", "image_id", "file_path", "dx", "attribution"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=24000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260803)
    args = parser.parse_args()

    split = pd.read_csv(args.split)
    train = split.loc[split.study_split == "train"].copy()
    if args.train_limit and len(train) > args.train_limit:
        train = train.sample(n=args.train_limit, random_state=args.seed).sort_values("image_id")
    train["dataset"] = "train"
    input_frame = pd.concat(
        [
            train[["dataset", "image_id", "file_path", "dx", "attribution"]],
            test_frame("test1"),
            test_frame("test2"),
        ],
        ignore_index=True,
    )
    items = [
        tuple(str(value) for value in row) for row in input_frame.itertuples(index=False, name=None)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(describe_one, items, chunksize=24))
    features = pd.DataFrame(rows)
    errors = features.loc[features.error.fillna("") != ""]
    if len(errors):
        error_sample = errors.head().to_dict("records")
        raise RuntimeError(
            f"Color feature extraction failed for {len(errors)} images: {error_sample}"
        )

    summaries = []
    for dataset, frame in features.groupby("dataset", sort=False):
        for feature in FEATURES:
            values = frame[feature].to_numpy(dtype=float)
            summaries.append(
                {
                    "dataset": dataset,
                    "images": len(frame),
                    "feature": feature,
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "median": float(np.median(values)),
                    "q05": float(np.quantile(values, 0.05)),
                    "q95": float(np.quantile(values, 0.95)),
                }
            )
    summary = pd.DataFrame(summaries)

    train_features = features.loc[features.dataset == "train"]
    comparisons = []
    for dataset in ("test1", "test2"):
        target = features.loc[features.dataset == dataset]
        for feature in FEATURES:
            source_values = train_features[feature].to_numpy(dtype=float)
            target_values = target[feature].to_numpy(dtype=float)
            pooled = np.sqrt((source_values.var(ddof=1) + target_values.var(ddof=1)) / 2.0)
            comparisons.append(
                {
                    "comparison": f"train_vs_{dataset}",
                    "feature": feature,
                    "train_mean": float(source_values.mean()),
                    "test_mean": float(target_values.mean()),
                    "absolute_delta": float(target_values.mean() - source_values.mean()),
                    "standardized_mean_difference": float(
                        (target_values.mean() - source_values.mean()) / max(pooled, 1e-8)
                    ),
                    "wasserstein_distance": float(
                        wasserstein_distance(source_values, target_values)
                    ),
                }
            )
    comparison = pd.DataFrame(comparisons)

    lab_means = train_features[["lab_l", "lab_a", "lab_b"]].to_numpy(dtype=float)
    lab_stds = train_features[["lab_l_std", "lab_a_std", "lab_b_std"]].to_numpy(dtype=float)
    global_mean = lab_means.mean(axis=0)
    global_variance = np.maximum((lab_stds**2 + lab_means**2).mean(axis=0) - global_mean**2, 1e-6)
    reference = {
        "schema_version": 1,
        "derivation": (
            "macro-averaged train-image pixel moments; validation and both tests excluded"
        ),
        "sample_images": len(train_features),
        "lab_mean": [float(value) for value in global_mean],
        "lab_std": [float(value) for value in np.sqrt(global_variance)],
        "split_sha256": sha256(args.split),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_path = args.output_dir / "color_features.csv"
    summary_path = args.output_dir / "dataset_summary.csv"
    comparison_path = args.output_dir / "shift_comparison.csv"
    reference_path = args.output_dir / "train_color_reference.json"
    features.to_csv(feature_path, index=False)
    summary.to_csv(summary_path, index=False)
    comparison.to_csv(comparison_path, index=False)
    reference_path.write_text(
        json.dumps(reference, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    key_rows = comparison.loc[
        comparison.feature.isin(["lab_a", "lab_b", "red_excess", "r_over_g", "lab_l", "saturation"])
    ]
    report = {
        "experiment": "quantitative color and illumination domain-shift audit",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_sizes": {
            name: int(count) for name, count in features.dataset.value_counts().items()
        },
        "train_sampling": "deterministic random sample without validation images",
        "key_shift_rows": key_rows.to_dict("records"),
        "warmth_hypothesis": {
            "test2_higher_lab_a_than_train": bool(
                key_rows.loc[
                    (key_rows.comparison == "train_vs_test2") & (key_rows.feature == "lab_a"),
                    "absolute_delta",
                ].iloc[0]
                > 0
            ),
            "test2_higher_red_excess_than_train": bool(
                key_rows.loc[
                    (key_rows.comparison == "train_vs_test2") & (key_rows.feature == "red_excess"),
                    "absolute_delta",
                ].iloc[0]
                > 0
            ),
        },
        "artifacts": {
            "features": str(feature_path),
            "features_sha256": sha256(feature_path),
            "summary": str(summary_path),
            "comparison": str(comparison_path),
            "train_color_reference": str(reference_path),
            "train_color_reference_sha256": sha256(reference_path),
        },
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
