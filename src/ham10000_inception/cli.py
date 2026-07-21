"""Command-line interface for leakage-resistant HAM10000 manifests."""

from __future__ import annotations

import argparse
from collections import Counter

from .data import assign_grouped_splits, read_metadata, write_split_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a train/validation/test manifest grouped by HAM10000 lesion_id."
    )
    parser.add_argument("metadata", help="Path to HAM10000_metadata.csv or .tab")
    parser.add_argument("--output", default="ham10000-split.csv")
    parser.add_argument("--image-directory", default="")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    samples = read_metadata(args.metadata, image_directory=args.image_directory)
    assignments = assign_grouped_splits(samples, seed=args.seed)
    counts = write_split_manifest(samples, assignments, args.output)
    lesion_counts = Counter(assignments.values())
    print(f"images={len(samples)} lesions={len(assignments)} output={args.output}")
    for split in ("train", "validation", "test"):
        print(f"{split}: images={counts[split]} lesions={lesion_counts[split]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

