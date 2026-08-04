#!/usr/bin/env python3
"""Filter an existing development manifest using a leakage-audit exclusion CSV."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_test(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=/absolute/path/to/images")
    name, path = value.split("=", 1)
    return name, Path(path)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path, required=True)
    parser.add_argument("--test", action="append", type=parse_test, required=True)
    parser.add_argument("--path-column", default="file_path")
    parser.add_argument("--id-column", default="image_id")
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-removed", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    excluded_paths: set[str] = set()
    excluded_ids: set[str] = set()
    match_kinds: dict[str, set[str]] = {}
    with args.exclusions.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("exclude_from_train", "")).lower() not in {"true", "1", "yes"}:
                continue
            raw_path = str(row.get("archive_relative_path", ""))
            if raw_path:
                excluded_paths.add(str(Path(raw_path).resolve()))
            image_id = str(row.get("archive_isic_id", ""))
            if image_id:
                excluded_ids.add(image_id)
                match_kinds.setdefault(image_id, set()).add(str(row.get("match_kind", "")))

    direct_test_ids: set[str] = set()
    for _name, root_raw in args.test:
        for path in root_raw.resolve().rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                direct_test_ids.add(path.stem)

    with args.manifest.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        if args.path_column not in fields or args.id_column not in fields:
            raise SystemExit("Manifest is missing path/id columns")
        source_rows = list(reader)

    kept: list[dict[str, str]] = []
    removed: list[dict[str, str]] = []
    reason_counts: Counter[str] = Counter()
    removed_components: Counter[str] = Counter()
    for row in source_rows:
        image_id = row[args.id_column]
        resolved_path = str(Path(row[args.path_column]).resolve())
        reason = ""
        detail = ""
        if image_id in direct_test_ids:
            reason = "direct_test_id"
        elif resolved_path in excluded_paths or image_id in excluded_ids:
            reason = "visual_hash_guard"
            detail = "+".join(sorted(match_kinds.get(image_id, set())))
        if reason:
            removed.append({**row, "exclusion_reason": reason, "exclusion_detail": detail})
            reason_counts[reason] += 1
            removed_components[row.get("component", row.get("split", ""))] += 1
        else:
            kept.append(row)

    write_csv(args.output_manifest, fields, kept)
    write_csv(args.output_removed, fields + ["exclusion_reason", "exclusion_detail"], removed)
    report = {
        "created_at": utc_now(),
        "source_manifest": str(args.manifest.resolve()),
        "audit_exclusions": str(args.exclusions.resolve()),
        "source_rows": len(source_rows),
        "kept_rows": len(kept),
        "removed_rows": len(removed),
        "removed_by_reason": dict(sorted(reason_counts.items())),
        "removed_by_component": dict(sorted(removed_components.items())),
        "direct_test_ids": len(direct_test_ids),
        "audit_excluded_ids": len(excluded_ids),
        "audit_excluded_paths": len(excluded_paths),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
