#!/usr/bin/env python3
"""Find exact and near-duplicate test images in a hashed ISIC archive."""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from isic_image_hashes import center_crop, image_hashes


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_test(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=/absolute/path/to/images")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("Use NAME=/absolute/path/to/images")
    return name, Path(path)


def uint64_hash(value: str) -> np.uint64:
    return np.uint64(int(value, 16))


def minimum_hamming(query: list[str], archives: list[np.ndarray]) -> np.ndarray:
    result = np.full(len(archives[0]), 65, dtype=np.uint8)
    for query_hash in query:
        encoded = uint64_hash(query_hash)
        for archive_hashes in archives:
            distances = np.bitwise_count(np.bitwise_xor(archive_hashes, encoded))
            result = np.minimum(result, distances)
    return result


def normalized_gray_variants(path: Path) -> list[np.ndarray]:
    with Image.open(path) as source:
        base = ImageOps.exif_transpose(source).convert("L")
        transforms = [
            base,
            base.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
            base.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
            base.transpose(Image.Transpose.ROTATE_90),
            base.transpose(Image.Transpose.ROTATE_180),
            base.transpose(Image.Transpose.ROTATE_270),
        ]
        variants = []
        for transformed in transforms:
            for fraction in (1.0, 0.90, 0.80):
                resized = center_crop(transformed, fraction).resize(
                    (256, 256), Image.Resampling.LANCZOS
                )
                array = np.asarray(resized, dtype=np.float32).reshape(-1)
                array -= array.mean()
                deviation = array.std()
                if deviation > 1e-6:
                    array /= deviation
                variants.append(array)
        return variants


def maximum_correlation(left: Path, right: Path) -> float:
    left_variants = np.stack(normalized_gray_variants(left))
    right_variants = np.stack(normalized_gray_variants(right))
    correlations = left_variants @ right_variants.T / left_variants.shape[1]
    return float(correlations.max())


def query_exact(
    connection: sqlite3.Connection, hashes: dict[str, object], isic_id: str
) -> dict[tuple[str, str], set[str]]:
    matches: dict[tuple[str, str], set[str]] = {}
    for field in ("file_sha256", "pixel_sha256", "normalized_sha256"):
        for relative_path, archive_id in connection.execute(
            f"SELECT relative_path, isic_id FROM image_hashes WHERE {field}=?",
            (hashes[field],),
        ):
            matches.setdefault((relative_path, archive_id), set()).add(field)
    for relative_path, archive_id in connection.execute(
        "SELECT relative_path, isic_id FROM image_hashes WHERE lower(isic_id)=lower(?)",
        (isic_id,),
    ):
        matches.setdefault((relative_path, archive_id), set()).add("isic_id")
    return matches


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "test_dataset",
        "test_file",
        "test_image_id",
        "archive_isic_id",
        "archive_relative_path",
        "match_kind",
        "phash_distance",
        "dhash_distance",
        "pixel_correlation",
        "confirmed_duplicate",
        "exclude_from_train",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--archive-images-dir", type=Path, required=True)
    parser.add_argument("--allow-manifest", type=Path)
    parser.add_argument("--allow-path-column", default="file_path")
    parser.add_argument("--test", action="append", type=parse_test, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--phash-candidate-distance", type=int, default=8)
    parser.add_argument("--dhash-candidate-distance", type=int, default=10)
    parser.add_argument("--correlation-threshold", type=float, default=0.97)
    args = parser.parse_args()

    archive_root = args.archive_images_dir.resolve()
    connection = sqlite3.connect(args.database.resolve())
    indexed_total = connection.execute("SELECT COUNT(*) FROM image_hashes").fetchone()[0]
    hash_failures = connection.execute(
        "SELECT COUNT(*) FROM image_hashes WHERE error IS NOT NULL"
    ).fetchone()[0]
    rows = connection.execute(
        """
        SELECT relative_path, isic_id, dhash64, phash64, phash90, phash80
        FROM image_hashes
        WHERE error IS NULL AND dhash64 IS NOT NULL AND phash64 IS NOT NULL
        ORDER BY relative_path
        """
    ).fetchall()
    if args.allow_manifest is not None:
        allowed_paths: set[str] = set()
        with args.allow_manifest.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if args.allow_path_column not in (reader.fieldnames or []):
                raise SystemExit(
                    f"Allow manifest has no {args.allow_path_column!r} column"
                )
            for row in reader:
                allowed_paths.add(str(Path(row[args.allow_path_column]).resolve()))
        rows = [
            row
            for row in rows
            if str(
                (Path(row[0]) if Path(row[0]).is_absolute() else archive_root / row[0]).resolve()
            )
            in allowed_paths
        ]
    if not rows:
        raise SystemExit("Hash database contains no usable images")
    relative_paths = [row[0] for row in rows]
    path_to_index = {path: index for index, path in enumerate(relative_paths)}
    archive_ids = [row[1] for row in rows]
    dhashes = np.fromiter((uint64_hash(row[2]) for row in rows), dtype=np.uint64)
    phashes = [
        np.fromiter((uint64_hash(row[index]) for row in rows), dtype=np.uint64)
        for index in (3, 4, 5)
    ]

    matches: list[dict[str, object]] = []
    tested_images = 0
    for test_name, test_root_raw in args.test:
        test_root = test_root_raw.resolve()
        test_paths = sorted(
            path
            for path in test_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        for test_path in test_paths:
            tested_images += 1
            test_id = test_path.stem
            hashes = image_hashes(test_path)
            exact = query_exact(connection, hashes, test_id)
            phash_distance = minimum_hamming(
                [str(hashes[key]) for key in ("phash64", "phash90", "phash80")],
                phashes,
            )
            dhash_distance = minimum_hamming([str(hashes["dhash64"])], [dhashes])
            candidate_indices = np.flatnonzero(
                (phash_distance <= min(4, args.phash_candidate_distance))
                | (
                    (phash_distance <= args.phash_candidate_distance)
                    & (dhash_distance <= args.dhash_candidate_distance)
                )
            )
            exact_by_index = {
                path_to_index[relative_path]
                for relative_path, _archive_id in exact
                if relative_path in path_to_index
            }
            candidate_indices = np.unique(
                np.concatenate(
                    (candidate_indices, np.fromiter(exact_by_index, dtype=np.int64))
                )
            )
            for index in candidate_indices:
                relative_path = relative_paths[int(index)]
                archive_id = archive_ids[int(index)]
                exact_kinds = exact.get((relative_path, archive_id), set())
                exact_content = bool(
                    exact_kinds
                    & {"file_sha256", "pixel_sha256", "normalized_sha256"}
                )
                archive_path = Path(relative_path)
                if not archive_path.is_absolute():
                    archive_path = archive_root / archive_path
                correlation = (
                    1.0
                    if exact_content
                    else maximum_correlation(test_path, archive_path)
                )
                perceptual_match = (
                    int(phash_distance[index]) <= args.phash_candidate_distance
                    and (
                        int(phash_distance[index]) <= 4
                        or int(dhash_distance[index]) <= args.dhash_candidate_distance
                    )
                    and correlation >= args.correlation_threshold
                )
                confirmed_duplicate = exact_content or perceptual_match
                # Scientific leakage prevention is intentionally conservative: every
                # close-hash candidate is excluded from train, even when the secondary
                # pixel check cannot prove that it is the same photograph.
                exclude = True
                if not confirmed_duplicate and exact_kinds == {"isic_id"}:
                    match_kind = "id_only_changed_content"
                elif exact_content:
                    match_kind = "+".join(sorted(exact_kinds))
                elif perceptual_match:
                    match_kind = "perceptual"
                else:
                    match_kind = "conservative_hash_guard"
                matches.append(
                    {
                        "test_dataset": test_name,
                        "test_file": test_path.relative_to(test_root).as_posix(),
                        "test_image_id": test_id,
                        "archive_isic_id": archive_id,
                        "archive_relative_path": relative_path,
                        "match_kind": match_kind,
                        "phash_distance": int(phash_distance[index]),
                        "dhash_distance": int(dhash_distance[index]),
                        "pixel_correlation": round(correlation, 8),
                        "confirmed_duplicate": confirmed_duplicate,
                        "exclude_from_train": exclude,
                    }
                )
            if tested_images % 10 == 0:
                print(
                    json.dumps(
                        {
                            "test_dataset": test_name,
                            "processed": tested_images,
                            "matches_so_far": len(matches),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    matches.sort(
        key=lambda row: (
            str(row["test_dataset"]),
            str(row["test_file"]),
            not bool(row["exclude_from_train"]),
            int(row["phash_distance"]),
        )
    )
    report = {
        "created_at": utc_now(),
        "database": str(args.database.resolve()),
        "archive_images_dir": str(archive_root),
        "allow_manifest": str(args.allow_manifest.resolve()) if args.allow_manifest else None,
        "archive_images_indexed": len(rows),
        "archive_rows_total": indexed_total,
        "archive_hash_failures": hash_failures,
        "test_images": tested_images,
        "thresholds": {
            "phash_candidate_distance": args.phash_candidate_distance,
            "dhash_candidate_distance": args.dhash_candidate_distance,
            "correlation_threshold": args.correlation_threshold,
        },
        "summary": {
            "candidate_pairs": len(matches),
            "confirmed_duplicate_pairs": sum(
                bool(row["confirmed_duplicate"]) for row in matches
            ),
            "excluded_archive_images": len(
                {
                    str(row["archive_relative_path"])
                    for row in matches
                    if row["exclude_from_train"]
                }
            ),
            "test_images_with_exclusions": len(
                {
                    (str(row["test_dataset"]), str(row["test_file"]))
                    for row in matches
                    if row["exclude_from_train"]
                }
            ),
        },
        "matches": matches,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(args.output_csv, matches)
    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
