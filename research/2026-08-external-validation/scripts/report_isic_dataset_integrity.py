#!/usr/bin/env python3
"""Create and strictly validate the final ISIC ingestion integrity report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_count(path: Path) -> int:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return sum(1 for _row in csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--s3-manifest", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--hash-database", type=Path, required=True)
    parser.add_argument("--clean-manifest", type=Path, required=True)
    parser.add_argument("--clean-audit", type=Path, required=True)
    parser.add_argument("--visual-exclusions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    local_files = [
        entry
        for entry in os.scandir(args.images_dir.resolve())
        if entry.is_file() and not entry.name.startswith(".")
    ]
    local_extensions = Counter(Path(entry.name).suffix.lower() for entry in local_files)
    local_bytes = sum(entry.stat().st_size for entry in local_files)

    s3_extensions: Counter[str] = Counter()
    s3_objects = 0
    s3_bytes = 0
    with args.s3_manifest.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            s3_objects += 1
            s3_bytes += int(row["size"])
            s3_extensions[Path(row["key"]).suffix.lower()] += 1

    connection = sqlite3.connect(f"file:{args.hash_database.resolve()}?mode=ro", uri=True)
    hash_rows = connection.execute("SELECT COUNT(*) FROM image_hashes").fetchone()[0]
    hash_failures = connection.execute(
        "SELECT COUNT(*) FROM image_hashes WHERE error IS NOT NULL"
    ).fetchone()[0]
    missing_file_sha = connection.execute(
        "SELECT COUNT(*) FROM image_hashes WHERE file_sha256 IS NULL"
    ).fetchone()[0]
    profiles = {
        str(profile): count
        for profile, count in connection.execute(
            "SELECT COALESCE(hash_profile, 'unavailable'), COUNT(*) "
            "FROM image_hashes GROUP BY hash_profile"
        )
    }
    connection.close()

    class_counts: Counter[str] = Counter()
    with args.clean_manifest.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            class_counts[row["dx"]] += 1
    clean_rows = sum(class_counts.values())
    clean_audit = json.loads(args.clean_audit.read_text(encoding="utf-8"))
    audit_summary = clean_audit["summary"]

    files_to_hash = {
        "s3_manifest": args.s3_manifest,
        "metadata": args.metadata,
        "hash_database": args.hash_database,
        "clean_manifest": args.clean_manifest,
        "clean_audit": args.clean_audit,
        "visual_exclusions": args.visual_exclusions,
    }
    checks = {
        "local_matches_s3_count": len(local_files) == s3_objects,
        "local_matches_s3_bytes": local_bytes == s3_bytes,
        "local_matches_s3_extensions": local_extensions == s3_extensions,
        "hash_rows_match_s3": hash_rows == s3_objects,
        "all_files_have_sha256": missing_file_sha == 0,
        "clean_audit_zero_candidates": audit_summary["candidate_pairs"] == 0,
        "clean_manifest_nonempty": clean_rows > 0,
    }
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "images": {
            "directory": str(args.images_dir.resolve()),
            "files": len(local_files),
            "bytes": local_bytes,
            "extensions": dict(sorted(local_extensions.items())),
        },
        "s3": {
            "objects": s3_objects,
            "bytes": s3_bytes,
            "extensions": dict(sorted(s3_extensions.items())),
        },
        "metadata_rows": csv_count(args.metadata),
        "hash_index": {
            "rows": hash_rows,
            "perceptual_failures": hash_failures,
            "missing_file_sha256": missing_file_sha,
            "profiles": profiles,
        },
        "clean_training_manifest": {
            "rows": clean_rows,
            "class_counts": dict(sorted(class_counts.items())),
            "audit_summary": audit_summary,
        },
        "sha256": {name: sha256(path.resolve()) for name, path in files_to_hash.items()},
        "checks": checks,
    }
    if not all(checks.values()):
        raise SystemExit(f"Integrity checks failed: {checks}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
