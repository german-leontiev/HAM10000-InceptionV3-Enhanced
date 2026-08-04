#!/usr/bin/env python3
"""Build a lossless 299x299 cache of the frozen clean split for repeated Inception runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resize_one(item: tuple[str, str, str]) -> dict[str, object]:
    image_id, source_text, target_text = item
    source = Path(source_text)
    target = Path(target_text)
    try:
        if target.is_file():
            with Image.open(target) as existing:
                if existing.size == (299, 299) and existing.mode == "RGB":
                    return {
                        "image_id": image_id,
                        "cache_file_path": str(target),
                        "status": "existing",
                        "size_bytes": target.stat().st_size,
                    }
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(f".tmp-{os.getpid()}.png")
        with Image.open(source) as image:
            resized = image.convert("RGB").resize((299, 299), Image.Resampling.BILINEAR)
            resized.save(temporary, format="PNG", compress_level=1)
        temporary.replace(target)
        return {
            "image_id": image_id,
            "cache_file_path": str(target),
            "status": "created",
            "size_bytes": target.stat().st_size,
        }
    except Exception as exc:
        return {
            "image_id": image_id,
            "cache_file_path": str(target),
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    split = pd.read_csv(args.split)
    if split.image_id.duplicated().any():
        raise RuntimeError("Duplicate image IDs in split")
    items = [
        (str(row.image_id), str(row.file_path), str(args.cache_dir / f"{row.image_id}.png"))
        for row in split.itertuples(index=False)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(resize_one, items, chunksize=12))
    cache = pd.DataFrame(rows)
    failures = cache.loc[cache.status == "error"]
    if len(failures):
        raise RuntimeError(f"Cache failures: {failures.head().to_dict('records')}")
    if len(cache) != len(split) or cache.image_id.nunique() != len(split):
        raise RuntimeError("Cache cardinality mismatch")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "cache_manifest.csv"
    cache[["image_id", "cache_file_path", "size_bytes", "status"]].to_csv(
        manifest_path, index=False
    )
    report = {
        "schema_version": 1,
        "experiment": "lossless Inception 299x299 resize cache",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": str(args.split),
        "split_sha256": sha256(args.split),
        "cache_dir": str(args.cache_dir),
        "images": len(cache),
        "created": int((cache.status == "created").sum()),
        "reused": int((cache.status == "existing").sum()),
        "total_size_bytes": int(cache.size_bytes.sum()),
        "format": "RGB PNG, 299x299, compress_level=1",
        "pixel_semantics": (
            "lossless cache of the original pipeline's first bilinear Resize((299,299)) operation"
        ),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
