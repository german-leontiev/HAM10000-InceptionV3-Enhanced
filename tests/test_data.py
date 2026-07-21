import csv

import pytest

from ham10000_inception.data import (
    HamSample,
    assign_grouped_splits,
    read_metadata,
    write_split_manifest,
)


def _samples() -> list[HamSample]:
    return [
        HamSample(f"lesion-{label}-{group}", f"image-{label}-{group}-{image}", label)
        for label in ("a", "b")
        for group in range(8)
        for image in range(1 + group % 2)
    ]


def test_grouped_split_is_deterministic_and_has_no_leakage():
    samples = _samples()
    first = assign_grouped_splits(samples, seed=7)
    second = assign_grouped_splits(reversed(samples), seed=7)
    assert first == second
    assert set(first.values()) == {"train", "validation", "test"}
    assert len(first) == len({sample.lesion_id for sample in samples})


def test_manifest_contains_only_declared_columns(tmp_path):
    samples = _samples()
    output = tmp_path / "split.csv"
    assignments = assign_grouped_splits(samples)
    counts = write_split_manifest(samples, assignments, output)
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0].keys() == {"split", "lesion_id", "image_id", "dx", "image_path"}
    assert sum(counts.values()) == len(samples)


def test_metadata_parser_accepts_tsv(tmp_path):
    metadata = tmp_path / "metadata.tab"
    metadata.write_text(
        "lesion_id\timage_id\tdx\nL1\tI1\tmel\nL2\tI2\tnv\n", encoding="utf-8"
    )
    assert read_metadata(metadata) == [
        HamSample("L1", "I1", "mel"),
        HamSample("L2", "I2", "nv"),
    ]


def test_split_rejects_conflicting_lesion_labels():
    samples = [HamSample("L1", "I1", "a"), HamSample("L1", "I2", "b")]
    with pytest.raises(ValueError, match="conflicting"):
        assign_grouped_splits(samples)

