#!/usr/bin/env python3
"""Build a resumable SQLite hash index for a local ISIC image archive."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from isic_image_hashes import image_hashes, sha256_file


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def initialize(database: Path) -> sqlite3.Connection:
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS image_hashes (
            relative_path TEXT PRIMARY KEY,
            isic_id TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            file_sha256 TEXT,
            pixel_sha256 TEXT,
            normalized_sha256 TEXT,
            dhash64 TEXT,
            phash64 TEXT,
            phash90 TEXT,
            phash80 TEXT,
            width INTEGER,
            height INTEGER,
            hash_profile TEXT,
            error TEXT,
            indexed_at TEXT NOT NULL
        )
        """
    )
    columns = {
        row[1] for row in connection.execute("PRAGMA table_info(image_hashes)")
    }
    if "hash_profile" not in columns:
        connection.execute("ALTER TABLE image_hashes ADD COLUMN hash_profile TEXT")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS image_hashes_isic_id ON image_hashes(isic_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS image_hashes_file_sha256 ON image_hashes(file_sha256)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS image_hashes_pixel_sha256 ON image_hashes(pixel_sha256)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS image_hashes_normalized_sha256 ON image_hashes(normalized_sha256)"
    )
    connection.commit()
    return connection


def hash_one(
    root_text: str, relative_path: str, max_decode_dimension: int
) -> dict[str, object]:
    path = Path(root_text) / relative_path if root_text else Path(relative_path)
    base = {
        "relative_path": relative_path,
        "isic_id": path.stem,
        "file_size": path.stat().st_size,
        "indexed_at": utc_now(),
    }
    file_sha256 = sha256_file(path)
    try:
        base.update(
            image_hashes(
                path,
                max_decode_dimension=max_decode_dimension,
                file_sha256=file_sha256,
            )
        )
        base["error"] = None
    except Exception as exc:  # keep the long-running audit resumable
        base.update(
            {
                # Even when Pillow refuses a gigantic/unsupported image, retain
                # the streaming byte fingerprint for inventory verification.
                "file_sha256": file_sha256,
                "pixel_sha256": None,
                "normalized_sha256": None,
                "dhash64": None,
                "phash64": None,
                "phash90": None,
                "phash80": None,
                "width": None,
                "height": None,
                "hash_profile": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
    return base


def upsert(connection: sqlite3.Connection, row: dict[str, object]) -> None:
    connection.execute(
        """
        INSERT INTO image_hashes (
            relative_path, isic_id, file_size, file_sha256, pixel_sha256,
            normalized_sha256, dhash64, phash64, phash90, phash80,
            width, height, hash_profile, error, indexed_at
        ) VALUES (
            :relative_path, :isic_id, :file_size, :file_sha256, :pixel_sha256,
            :normalized_sha256, :dhash64, :phash64, :phash90, :phash80,
            :width, :height, :hash_profile, :error, :indexed_at
        )
        ON CONFLICT(relative_path) DO UPDATE SET
            isic_id=excluded.isic_id,
            file_size=excluded.file_size,
            file_sha256=excluded.file_sha256,
            pixel_sha256=excluded.pixel_sha256,
            normalized_sha256=excluded.normalized_sha256,
            dhash64=excluded.dhash64,
            phash64=excluded.phash64,
            phash90=excluded.phash90,
            phash80=excluded.phash80,
            width=excluded.width,
            height=excluded.height,
            hash_profile=excluded.hash_profile,
            error=excluded.error,
            indexed_at=excluded.indexed_at
        """,
        row,
    )


def image_paths(root: Path) -> list[str]:
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def manifest_paths(
    manifest: Path, path_column: str, where_values: list[tuple[str, str]]
) -> list[str]:
    result = set()
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or path_column not in reader.fieldnames:
            raise SystemExit(f"Missing path column {path_column!r} in {manifest}")
        for column, _value in where_values:
            if column not in reader.fieldnames:
                raise SystemExit(f"Missing filter column {column!r} in {manifest}")
        for row in reader:
            if any(row.get(column) != value for column, value in where_values):
                continue
            path = Path(str(row[path_column])).expanduser().resolve()
            if path.suffix.lower() in IMAGE_SUFFIXES:
                result.add(str(path))
    return sorted(result)


def parse_where(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use COLUMN=VALUE")
    column, expected = value.split("=", 1)
    return column, expected


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images-dir", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--path-column", default="file_path")
    parser.add_argument("--where", action="append", type=parse_where, default=[])
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 1)))
    parser.add_argument(
        "--max-decode-dimension",
        type=int,
        default=0,
        help=(
            "Use decoder-assisted downsampling above this size for perceptual hashes; "
            "0 keeps full-resolution pixel hashing"
        ),
    )
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    root = args.images_dir.resolve() if args.images_dir else None
    if root is not None and not root.is_dir():
        raise SystemExit(f"Images directory does not exist: {root}")
    if args.manifest is not None and not args.manifest.is_file():
        raise SystemExit(f"Manifest does not exist: {args.manifest}")
    connection = initialize(args.database.resolve())
    existing = {
        row[0]
        for row in connection.execute(
            "SELECT relative_path FROM image_hashes WHERE error IS NULL"
            if args.retry_errors
            else "SELECT relative_path FROM image_hashes"
        )
    }
    discovered = (
        image_paths(root)
        if root is not None
        else manifest_paths(args.manifest.resolve(), args.path_column, args.where)
    )
    pending = [relative for relative in discovered if relative not in existing]
    print(
        json.dumps(
            {
                "images_dir": str(root) if root is not None else None,
                "manifest": str(args.manifest.resolve()) if args.manifest else None,
                "discovered": len(discovered),
                "already_indexed": len(existing),
                "pending": len(pending),
                "workers": args.workers,
                "max_decode_dimension": args.max_decode_dimension,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    completed = 0
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for start in range(0, len(pending), args.workers * 8):
            batch = pending[start : start + args.workers * 8]
            futures = {
                executor.submit(
                    hash_one,
                    str(root) if root is not None else "",
                    relative,
                    args.max_decode_dimension,
                ): relative
                for relative in batch
            }
            for future in as_completed(futures):
                row = future.result()
                upsert(connection, row)
                completed += 1
                failures += int(row["error"] is not None)
            connection.commit()
            if completed and (completed % 1000 < len(batch) or completed == len(pending)):
                print(
                    json.dumps(
                        {
                            "completed_this_run": completed,
                            "pending_this_run": len(pending) - completed,
                            "failures_this_run": failures,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    summary = {
        "created_at": utc_now(),
        "images_dir": str(root) if root is not None else None,
        "manifest": str(args.manifest.resolve()) if args.manifest else None,
        "database": str(args.database.resolve()),
        "discovered": len(discovered),
        "indexed_total": connection.execute(
            "SELECT COUNT(*) FROM image_hashes"
        ).fetchone()[0],
        "failures_total": connection.execute(
            "SELECT COUNT(*) FROM image_hashes WHERE error IS NOT NULL"
        ).fetchone()[0],
        "completed_this_run": completed,
        "max_decode_dimension": args.max_decode_dimension,
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
