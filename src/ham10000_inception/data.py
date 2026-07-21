"""HAM10000 metadata parsing and lesion-grouped splitting."""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class HamSample:
    """One HAM10000 image and the lesion group it belongs to."""

    lesion_id: str
    image_id: str
    diagnosis: str
    image_path: str = ""


def _delimiter(path: Path) -> str:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(4096)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;").delimiter
    except csv.Error:
        return "\t" if "\t" in sample else ","


def read_metadata(path: str | Path, *, image_directory: str = "") -> list[HamSample]:
    """Read official HAM10000 CSV/TSV metadata without loading image data."""

    metadata_path = Path(path)
    samples: list[HamSample] = []
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=_delimiter(metadata_path))
        required = {"lesion_id", "image_id", "dx"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"metadata is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            lesion_id = row["lesion_id"].strip().strip('"')
            image_id = row["image_id"].strip().strip('"')
            diagnosis = row["dx"].strip().strip('"')
            if not lesion_id or not image_id or not diagnosis:
                raise ValueError("lesion_id, image_id and dx must not be empty")
            image_path = str(Path(image_directory) / f"{image_id}.jpg") if image_directory else ""
            samples.append(HamSample(lesion_id, image_id, diagnosis, image_path))
    if not samples:
        raise ValueError("metadata contains no samples")
    if len({sample.image_id for sample in samples}) != len(samples):
        raise ValueError("image_id values must be unique")
    return samples


def _group_samples(samples: Iterable[HamSample]) -> dict[str, list[HamSample]]:
    groups: dict[str, list[HamSample]] = defaultdict(list)
    for sample in samples:
        groups[sample.lesion_id].append(sample)
    for lesion_id, members in groups.items():
        diagnoses = {sample.diagnosis for sample in members}
        if len(diagnoses) != 1:
            raise ValueError(f"lesion {lesion_id!r} has conflicting diagnoses")
    return dict(groups)


def assign_grouped_splits(
    samples: Iterable[HamSample],
    *,
    seed: int = 42,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, str]:
    """Assign every lesion to one split while approximately stratifying images.

    Groups are allocated independently within every diagnosis. The largest
    groups are considered first and assigned to the split furthest below its
    target image count; seeded random tie-breaking keeps the result stable.
    """

    if len(fractions) != 3 or any(value <= 0 for value in fractions):
        raise ValueError("fractions must contain three positive values")
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to one")
    groups = _group_samples(samples)
    by_class: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for lesion_id, members in groups.items():
        by_class[members[0].diagnosis].append((lesion_id, len(members)))
    too_small = sorted(label for label, members in by_class.items() if len(members) < 3)
    if too_small:
        raise ValueError(
            "each diagnosis needs at least three independent lesions; insufficient: "
            + ", ".join(too_small)
        )

    names = ("train", "validation", "test")
    assignments: dict[str, str] = {}
    for class_offset, label in enumerate(sorted(by_class)):
        class_groups = sorted(by_class[label])
        rng = random.Random(seed + class_offset)
        tie_breakers = {lesion_id: rng.random() for lesion_id, _ in class_groups}
        ordered = sorted(class_groups, key=lambda item: (-item[1], tie_breakers[item[0]]))
        total = sum(size for _, size in ordered)
        targets = [total * fraction for fraction in fractions]
        counts = [0, 0, 0]
        group_counts = [0, 0, 0]
        for lesion_id, size in ordered:
            empty = [index for index, count in enumerate(group_counts) if count == 0]
            if empty and len(ordered) - sum(group_counts) <= len(empty):
                split_index = empty[0]
            else:
                split_index = max(
                    range(3),
                    key=lambda index: (
                        (targets[index] - counts[index]) / targets[index],
                        -counts[index],
                        -index,
                    ),
                )
            assignments[lesion_id] = names[split_index]
            counts[split_index] += size
            group_counts[split_index] += 1
    return assignments


def write_split_manifest(
    samples: Iterable[HamSample], assignments: dict[str, str], output: str | Path
) -> Counter[str]:
    """Write a minimal, deterministic manifest and return split image counts."""

    rows = sorted(samples, key=lambda sample: sample.image_id)
    missing = sorted({sample.lesion_id for sample in rows}.difference(assignments))
    if missing:
        raise ValueError(f"missing split assignments for {len(missing)} lesions")
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("split", "lesion_id", "image_id", "dx", "image_path"))
        for sample in rows:
            split = assignments[sample.lesion_id]
            writer.writerow(
                (split, sample.lesion_id, sample.image_id, sample.diagnosis, sample.image_path)
            )
            counts[split] += 1
    return counts
