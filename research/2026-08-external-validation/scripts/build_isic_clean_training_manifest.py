#!/usr/bin/env python3
"""Build a seven-class ISIC training pool with hash-based test exclusions.

Raw images are never deleted.  This script materialises the safe boundary as a
manifest plus an auditable exclusion table.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
DIAGNOSIS_3_MAP = {
    "Solar or actinic keratosis": "akiec",
    "Squamous cell carcinoma in situ": "akiec",
    "Basal cell carcinoma": "bcc",
    "Seborrheic keratosis": "bkl",
    "Pigmented benign keratosis": "bkl",
    "Lichen planus like keratosis": "bkl",
    "Solar lentigo": "bkl",
    "Dermatofibroma": "df",
    "Melanoma, NOS": "mel",
    "Melanoma in situ": "mel",
    "Melanoma Invasive": "mel",
    "Melanoma metastasis": "mel",
    "Nevus": "nv",
    "Hemangioma": "vasc",
    "Angiokeratoma": "vasc",
    "Lymphangioma": "vasc",
    "Vascular spider": "vasc",
    "Pyogenic granuloma": "vasc",
}
VASCULAR_DIAGNOSIS_2 = "Benign soft tissue proliferations - Vascular"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_test(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=/absolute/path/to/images")
    name, path = value.split("=", 1)
    return name, Path(path)


def mapped_class(row: dict[str, str]) -> str | None:
    result = DIAGNOSIS_3_MAP.get(row.get("diagnosis_3", ""))
    if result is not None:
        return result
    if row.get("diagnosis_2", "") == VASCULAR_DIAGNOSIS_2:
        return "vasc"
    return None


def image_inventory(root: Path) -> tuple[dict[str, Path], dict[str, list[str]]]:
    by_id: dict[str, Path] = {}
    collisions: dict[str, list[str]] = defaultdict(list)
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        collisions[path.stem].append(path.name)
        by_id.setdefault(path.stem, path.resolve())
    return by_id, {key: value for key, value in collisions.items() if len(value) > 1}


def test_ids(tests: list[tuple[str, Path]]) -> tuple[set[str], dict[str, str]]:
    ids: set[str] = set()
    source: dict[str, str] = {}
    for name, root_raw in tests:
        root = root_raw.resolve()
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                ids.add(path.stem)
                source[path.stem] = name
    return ids, source


def visual_exclusions(path: Path) -> tuple[set[str], dict[str, str]]:
    ids: set[str] = set()
    reasons: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("exclude_from_train", "")).lower() not in {"true", "1", "yes"}:
                continue
            image_id = str(row.get("archive_isic_id", ""))
            if image_id:
                ids.add(image_id)
                reasons[image_id] = str(row.get("match_kind", "visual_hash"))
    return ids, reasons


def hash_rows(
    database: Path,
) -> dict[str, tuple[str | None, str | None, str | None, str | None]]:
    connection = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    rows = {
        str(isic_id): (file_sha, pixel_sha, normalized_sha, error)
        for isic_id, file_sha, pixel_sha, normalized_sha, error in connection.execute(
            """
            SELECT isic_id, file_sha256, pixel_sha256, normalized_sha256, error
            FROM image_hashes
            """
        )
    }
    connection.close()
    return rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--hash-database", type=Path, required=True)
    parser.add_argument("--visual-exclusions", type=Path, required=True)
    parser.add_argument("--test", action="append", type=parse_test, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-exclusions", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    args = parser.parse_args()

    images, filename_collisions = image_inventory(args.images_dir.resolve())
    direct_test_ids, test_sources = test_ids(args.test)
    visual_ids, visual_reasons = visual_exclusions(args.visual_exclusions.resolve())
    hashes = hash_rows(args.hash_database.resolve())

    metadata_rows: list[dict[str, str]] = []
    metadata_by_id: dict[str, dict[str, str]] = {}
    with args.metadata.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"isic_id", "image_type", "diagnosis_2", "diagnosis_3"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"Metadata is missing columns: {sorted(missing)}")
        for row in reader:
            image_id = row["isic_id"]
            metadata_by_id[image_id] = row
            metadata_rows.append(row)

    test_lesions = {
        row.get("lesion_id", "")
        for image_id in direct_test_ids
        if (row := metadata_by_id.get(image_id)) is not None
        if row.get("lesion_id", "")
    }
    candidates: list[dict[str, str]] = []
    exclusions: list[dict[str, str]] = []
    for row in metadata_rows:
        image_id = row["isic_id"]
        dx = mapped_class(row)
        if row.get("image_type") != "dermoscopic" or dx is None:
            continue
        image_path = images.get(image_id)
        if image_path is None:
            exclusions.append({"image_id": image_id, "reason": "missing_local_file", "detail": ""})
            continue
        hash_record = hashes.get(image_id)
        if hash_record is None or hash_record[3] is not None or not any(hash_record[:3]):
            exclusions.append({"image_id": image_id, "reason": "hash_unavailable", "detail": ""})
            continue
        lesion_id = row.get("lesion_id", "") or image_id
        reason = ""
        detail = ""
        if image_id in direct_test_ids:
            reason = "test_isic_id"
            detail = test_sources.get(image_id, "")
        elif image_id in visual_ids:
            reason = "test_visual_hash"
            detail = visual_reasons.get(image_id, "")
        elif lesion_id in test_lesions:
            reason = "test_lesion_id"
            detail = lesion_id
        if reason:
            exclusions.append({"image_id": image_id, "reason": reason, "detail": detail})
            continue
        candidates.append(
            {
                "image_id": image_id,
                "lesion_id": lesion_id,
                "dx": dx,
                "file_path": str(image_path),
                "attribution": row.get("attribution", ""),
                "diagnosis_confirm_type": row.get("diagnosis_confirm_type", ""),
                "benign_malignant": row.get("benign_malignant", ""),
                "split": "train_candidate",
            }
        )

    # Remove byte-identical, pixel-identical, and identical normalised renderings.
    # The representative is deterministic, making repeated builds reproducible.
    candidates.sort(key=lambda item: item["image_id"])
    seen: dict[tuple[str, str], str] = {}
    manifest: list[dict[str, str]] = []
    for row in candidates:
        digest_set = hashes[row["image_id"]][:3]
        duplicate_of = ""
        duplicate_kind = ""
        for kind, digest in zip(
            ("file_sha256", "pixel_sha256", "normalized_sha256"),
            digest_set,
            strict=False,
        ):
            if not digest:
                continue
            prior = seen.get((kind, digest))
            if prior is not None:
                duplicate_of = prior
                duplicate_kind = kind
                break
        if duplicate_of:
            exclusions.append(
                {
                    "image_id": row["image_id"],
                    "reason": "archive_exact_duplicate",
                    "detail": f"{duplicate_kind}:{duplicate_of}",
                }
            )
            continue
        manifest.append(row)
        for kind, digest in zip(
            ("file_sha256", "pixel_sha256", "normalized_sha256"),
            digest_set,
            strict=False,
        ):
            if digest:
                seen.setdefault((kind, digest), row["image_id"])

    exclusions.sort(key=lambda item: (item["reason"], item["image_id"]))
    manifest_fields = [
        "image_id",
        "lesion_id",
        "dx",
        "file_path",
        "attribution",
        "diagnosis_confirm_type",
        "benign_malignant",
        "split",
    ]
    write_csv(args.output_manifest, manifest_fields, manifest)
    write_csv(args.output_exclusions, ["image_id", "reason", "detail"], exclusions)
    report = {
        "created_at": utc_now(),
        "metadata": str(args.metadata.resolve()),
        "images_dir": str(args.images_dir.resolve()),
        "hash_database": str(args.hash_database.resolve()),
        "visual_exclusions": str(args.visual_exclusions.resolve()),
        "local_image_files": len(images),
        "metadata_rows": len(metadata_rows),
        "mapped_dermoscopic_candidates_before_exclusions": len(candidates)
        + sum(
            item["reason"] in {"test_isic_id", "test_visual_hash", "test_lesion_id"}
            for item in exclusions
        ),
        "manifest_rows": len(manifest),
        "manifest_class_counts": dict(sorted(Counter(row["dx"] for row in manifest).items())),
        "histopathology_rows": sum(
            row["diagnosis_confirm_type"] == "histopathology" for row in manifest
        ),
        "exclusion_counts": dict(sorted(Counter(item["reason"] for item in exclusions).items())),
        "direct_test_ids": len(direct_test_ids),
        "test_lesion_ids": len(test_lesions),
        "visual_excluded_ids": len(visual_ids),
        "filename_id_collisions": filename_collisions,
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
