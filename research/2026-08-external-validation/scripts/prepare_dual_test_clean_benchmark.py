#!/usr/bin/env python3
"""Prepare two label-separated benchmark sets and audit historical overlap."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image

from dual_test_clean_common import (
    BENCHMARK_ROOT,
    BLACKLIST_PATH,
    PHYSICIAN_RESULTS_DOCX,
    ROOT,
    TEST1_ARCHIVE,
    TEST2_ARCHIVE,
    TEST2_REFERENCE_DOCX,
)


EXPECTED_HASHES = {
    TEST1_ARCHIVE: "19a5afba94c72c7be67ba8b77d77b2aed0191a1821faf2379cc30b50e5abac19",
    TEST2_ARCHIVE: "9b44de79627e401a53e290158aa604a1097e32906de9464e5b883729c210de49",
    TEST2_REFERENCE_DOCX: "d630ccc174ba801e1f41e92ecbdebfd0d67d56b7339a7a7b4c62b9fdb64cbad7",
    PHYSICIAN_RESULTS_DOCX: "5ad6ecbf369c59b72c778fa5a9a2755a3736431fb7df07948f18d2cd6be2d44e",
}
TRAINING_MANIFESTS = (
    ROOT
    / "recovery-2026-07-30/shared-hierarchical-convnext-multisource-v1/multisource_split.csv",
    ROOT
    / "recovery-2026-07-30/shared-hierarchical-convnext-multiclinic-v1/multiclinic_split.csv",
    ROOT
    / "recovery-2026-07-30/shared-hierarchical-efficientnet_v2_s-multiclinic-v1/multiclinic_split.csv",
    ROOT / "recovery-2026-07-31/dermlip-panderm-linear-multiclinic-v1/manifest.csv",
    ROOT / "recovery-2026-07-31/dermlip-vitb16-linear-multiclinic-v1/manifest.csv",
    ROOT / "recovery-2026-07-31/dermlip-fused-head-multiclinic-v1/manifest.csv",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
W_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
X_NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
TEST2_LABEL_MAP = {
    "АК": "akiec",
    "БКК": "bcc",
    "СК": "bkl",
    "ДФ": "df",
    "МЕЛАНОМА": "mel",
    "НЕВУС": "nv",
    "СП": "vasc",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def dhash64(payload: bytes) -> str:
    with Image.open(io.BytesIO(payload)) as image:
        gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(gray.getdata())
    value = 0
    for row in range(8):
        for column in range(8):
            value = (value << 1) | int(
                pixels[row * 9 + column] > pixels[row * 9 + column + 1]
            )
    return f"{value:016x}"


def write_bytes_new(path: Path, payload: bytes) -> None:
    if path.exists():
        if sha256(path) != sha256_bytes(payload):
            raise RuntimeError(f"Refusing to overwrite changed artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def write_json(path: Path, value: object) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != payload:
        raise RuntimeError(f"Refusing to overwrite changed JSON: {path}")
    path.write_text(payload, encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    payload = buffer.getvalue()
    if path.exists() and path.read_text(encoding="utf-8") != payload:
        raise RuntimeError(f"Refusing to overwrite changed CSV: {path}")
    path.write_text(payload, encoding="utf-8", newline="")


def docx_tables(path: Path) -> list[list[list[str]]]:
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    tables: list[list[list[str]]] = []
    for table in root.findall(".//w:tbl", W_NS):
        rows = []
        for table_row in table.findall("./w:tr", W_NS):
            cells = []
            for cell in table_row.findall("./w:tc", W_NS):
                cells.append(
                    "".join(
                        node.text or "" for node in cell.findall(".//w:t", W_NS)
                    ).strip()
                )
            rows.append(cells)
        tables.append(rows)
    return tables


def column_index(reference: str) -> int:
    letters = re.match(r"[A-Z]+", reference)
    if letters is None:
        raise ValueError(reference)
    value = 0
    for letter in letters.group(0):
        value = value * 26 + ord(letter) - ord("A") + 1
    return value - 1


def xlsx_rows(payload: bytes) -> list[list[object | None]]:
    with ZipFile(io.BytesIO(payload)) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("x:si", X_NS):
                shared.append(
                    "".join(node.text or "" for node in item.findall(".//x:t", X_NS))
                )
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    result: list[list[object | None]] = []
    for xml_row in sheet.findall(".//x:sheetData/x:row", X_NS):
        values: dict[int, object | None] = {}
        for cell in xml_row.findall("x:c", X_NS):
            index = column_index(str(cell.attrib["r"]))
            cell_type = cell.attrib.get("t")
            if cell_type == "inlineStr":
                value: object | None = "".join(
                    node.text or "" for node in cell.findall(".//x:t", X_NS)
                )
            else:
                value_node = cell.find("x:v", X_NS)
                if value_node is None or value_node.text is None:
                    value = None
                elif cell_type == "s":
                    value = shared[int(value_node.text)]
                elif cell_type in {"str", "e"}:
                    value = value_node.text
                else:
                    number = float(value_node.text)
                    value = int(number) if number.is_integer() else number
            values[index] = value
        width = max(values, default=-1) + 1
        result.append([values.get(index) for index in range(width)])
    return result


def prepare_test1() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    output = BENCHMARK_ROOT / "test1"
    image_dir = output / "images"
    with ZipFile(TEST1_ARCHIVE) as archive:
        image_members = [
            name
            for name in archive.namelist()
            if PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES
        ]
        if len(image_members) != 100:
            raise RuntimeError(f"Test 1 expected 100 images, got {len(image_members)}")
        images: dict[str, tuple[str, bytes]] = {}
        for member in image_members:
            image_id = PurePosixPath(member).stem
            if image_id in images:
                raise RuntimeError(f"Duplicate Test 1 image_id: {image_id}")
            images[image_id] = (PurePosixPath(member).name, archive.read(member))
        ground_truth_name = next(
            name
            for name in archive.namelist()
            if name.endswith("ISBI2016_ISIC_Part3_Test_GroundTruth.csv")
        )
        ground_truth = {
            row[0]: int(float(row[1]))
            for row in csv.reader(
                io.StringIO(archive.read(ground_truth_name).decode("utf-8-sig"))
            )
            if row
        }
        workbook_payloads = {
            PurePosixPath(name).name: archive.read(name)
            for name in archive.namelist()
            if name.lower().endswith(".xlsx")
        }

    ordered_ids = sorted(images)
    references = []
    manifest = []
    blacklist = []
    for position, image_id in enumerate(ordered_ids, start=1):
        file_name, payload = images[image_id]
        write_bytes_new(image_dir / file_name, payload)
        digest = sha256_bytes(payload)
        perceptual = dhash64(payload)
        manifest.append(
            {
                "position": position,
                "image_id": image_id,
                "file_name": file_name,
                "image_sha256": digest,
                "dhash64": perceptual,
            }
        )
        references.append(
            {
                "position": position,
                "image_id": image_id,
                "reference_code": "mel" if ground_truth[image_id] else "non_mel",
                "reference_binary": ground_truth[image_id],
            }
        )
        blacklist.append(
            {
                "dataset": "test1_isic2016_binary100",
                "image_id": image_id,
                "image_sha256": digest,
                "dhash64": perceptual,
            }
        )

    teacher_name = next(name for name in workbook_payloads if "препод" in name)
    general_name = next(name for name in workbook_payloads if "ВОП" in name.upper())
    teacher_rows = xlsx_rows(workbook_payloads[teacher_name])[2:102]
    general_rows = xlsx_rows(workbook_payloads[general_name])[2:102]
    if len(teacher_rows) != 100 or len(general_rows) != 100:
        raise RuntimeError("Test 1 physician tables must contain 100 rows")

    physician_predictions: list[dict[str, object]] = []
    for physician, rows in (
        ("врач общей практики", general_rows),
        ("преподаватель", teacher_rows),
    ):
        for position, row in enumerate(rows, start=1):
            image_id = ordered_ids[position - 1]
            if physician == "преподаватель":
                embedded = str(row[10]).split(",", 1)
                if embedded[0] != image_id or int(float(embedded[1])) != ground_truth[image_id]:
                    raise RuntimeError(
                        f"Teacher table identity mismatch at position {position}"
                    )
            three_score = float(row[1]) + float(row[2]) + float(row[3])
            abcd_score = (
                1.3 * float(row[5])
                + 0.1 * float(row[6])
                + 0.5 * float(row[7])
                + 0.5 * float(row[8])
            )
            physician_predictions.extend(
                (
                    {
                        "position": position,
                        "image_id": image_id,
                        "physician": physician,
                        "algorithm": "три признака",
                        "score": three_score,
                        "prediction_binary": int(three_score >= 2.0),
                    },
                    {
                        "position": position,
                        "image_id": image_id,
                        "physician": physician,
                        "algorithm": "ABCD",
                        "score": abcd_score,
                        "prediction_binary": int(abcd_score >= 5.45),
                    },
                )
            )

    write_csv(
        output / "blind_manifest.csv",
        manifest,
        ["position", "image_id", "file_name", "image_sha256", "dhash64"],
    )
    write_csv(
        output / "references.csv",
        references,
        ["position", "image_id", "reference_code", "reference_binary"],
    )
    write_csv(
        output / "physician_predictions.csv",
        physician_predictions,
        [
            "position",
            "image_id",
            "physician",
            "algorithm",
            "score",
            "prediction_binary",
        ],
    )
    return blacklist, physician_predictions


def prepare_test2() -> list[dict[str, object]]:
    output = BENCHMARK_ROOT / "test2"
    image_dir = output / "images"
    reference_table = docx_tables(TEST2_REFERENCE_DOCX)[0]
    references = []
    for row in reference_table[1:]:
        if not row or not row[0]:
            continue
        label = row[2].strip().upper()
        if label not in TEST2_LABEL_MAP:
            raise RuntimeError(f"Unknown Test 2 label: {row[2]!r}")
        references.append(
            {
                "position": int(row[0]),
                "image_id": row[1].strip(),
                "reference_code": TEST2_LABEL_MAP[label],
                "reference_label": row[2].strip(),
            }
        )
    if len(references) != 100 or [row["position"] for row in references] != list(
        range(1, 101)
    ):
        raise RuntimeError("Test 2 reference must contain ordered positions 1..100")

    with ZipFile(TEST2_ARCHIVE) as archive:
        members = {
            PurePosixPath(name).stem.casefold(): name
            for name in archive.namelist()
            if PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES
        }
        if len(members) != 100:
            raise RuntimeError(f"Test 2 expected 100 images, got {len(members)}")
        manifest = []
        blacklist = []
        for reference in references:
            image_id = str(reference["image_id"])
            member = members.get(image_id.casefold())
            if member is None:
                raise RuntimeError(f"Test 2 image missing: {image_id}")
            payload = archive.read(member)
            file_name = PurePosixPath(member).name
            write_bytes_new(image_dir / file_name, payload)
            digest = sha256_bytes(payload)
            perceptual = dhash64(payload)
            manifest.append(
                {
                    "position": reference["position"],
                    "image_id": image_id,
                    "file_name": file_name,
                    "image_sha256": digest,
                    "dhash64": perceptual,
                }
            )
            blacklist.append(
                {
                    "dataset": "test2_rddist_departmental7_100",
                    "image_id": image_id,
                    "image_sha256": digest,
                    "dhash64": perceptual,
                }
            )

    write_csv(
        output / "blind_manifest.csv",
        manifest,
        ["position", "image_id", "file_name", "image_sha256", "dhash64"],
    )
    write_csv(
        output / "references.csv",
        references,
        ["position", "image_id", "reference_code", "reference_label"],
    )
    physician_tables = docx_tables(PHYSICIAN_RESULTS_DOCX)
    write_json(
        output / "physician_aggregate.json",
        {
            "source": str(PHYSICIAN_RESULTS_DOCX),
            "source_sha256": sha256(PHYSICIAN_RESULTS_DOCX),
            "limitations": [
                "aggregate only; no physician-by-image response matrix",
                "paired case-level model-versus-physician inference is impossible",
            ],
            "tables": physician_tables,
        },
    )
    return blacklist


def audit_manifests(blacklist: list[dict[str, object]]) -> list[dict[str, object]]:
    ids = {str(item["image_id"]).casefold(): item for item in blacklist}
    hashes = {str(item["image_sha256"]): item for item in blacklist}
    hash_cache: dict[Path, str] = {}
    audit = []
    for manifest_path in TRAINING_MANIFESTS:
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        with manifest_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        hits = []
        for row_number, row in enumerate(rows, start=2):
            image_id = str(row.get("image_id", ""))
            matched = ids.get(image_id.casefold())
            match_kind = "image_id" if matched is not None else None
            file_path = Path(str(row.get("file_path", "")))
            file_hash = None
            if file_path.is_file():
                file_hash = hash_cache.get(file_path)
                if file_hash is None:
                    file_hash = sha256(file_path)
                    hash_cache[file_path] = file_hash
                hash_match = hashes.get(file_hash)
                if matched is None and hash_match is not None:
                    matched = hash_match
                    match_kind = "sha256"
                elif matched is not None and hash_match is matched:
                    match_kind = "image_id+sha256"
            if matched is not None:
                hits.append(
                    {
                        "row": row_number,
                        "image_id": image_id,
                        "split": row.get("split"),
                        "component": row.get("component"),
                        "source": row.get("source"),
                        "test_dataset": matched["dataset"],
                        "test_image_id": matched["image_id"],
                        "match_kind": match_kind,
                        "file_sha256": file_hash,
                    }
                )
        audit.append(
            {
                "manifest": str(manifest_path),
                "manifest_sha256": sha256(manifest_path),
                "row_count": len(rows),
                "overlap_count": len(hits),
                "overlap_by_split": dict(
                    Counter(str(item.get("split") or item.get("component")) for item in hits)
                ),
                "hits": hits,
            }
        )
    return audit


def main() -> None:
    BENCHMARK_ROOT.mkdir(parents=True, exist_ok=True)
    for path, expected in EXPECTED_HASHES.items():
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"Input SHA-256 mismatch for {path}: {actual}")
    test1_blacklist, _ = prepare_test1()
    test2_blacklist = prepare_test2()
    blacklist = test1_blacklist + test2_blacklist
    if len(blacklist) != 200:
        raise RuntimeError(f"Expected 200 blacklist rows, got {len(blacklist)}")
    overlap_audit = audit_manifests(blacklist)
    precommit = {
        "schema_version": 1,
        "experiment": "dual-test clean benchmark v1 preparation and overlap audit",
        "status": "prepared_before_clean_retraining",
        "prepared_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_roles": {
            "test1": "retrospective public ISIC 2016 binary melanoma benchmark",
            "test2": "retrospective departmental seven-class benchmark used previously in development",
        },
        "input_hashes": {str(path): digest for path, digest in EXPECTED_HASHES.items()},
        "test_counts": {"test1": 100, "test2": 100},
        "blacklist_policy": [
            "exclude all 200 image identities and exact SHA-256 matches from supervised train",
            "exclude both tests from validation, checkpoint selection, threshold selection and ensemble-weight selection in the clean rerun",
            "foundation-pretraining membership is unknown and is reported separately",
        ],
        "historical_overlap_summary": {
            Path(item["manifest"]).name + ":" + Path(item["manifest"]).parent.name: {
                "count": item["overlap_count"],
                "by_split": item["overlap_by_split"],
            }
            for item in overlap_audit
        },
        "limitations": [
            "Test 1 is public and has been exposed since 2024",
            "Test 2 labels and previous model results are exposed development data",
            "DermLIP public foundation-pretraining overlap cannot be excluded",
            "neither test can support a new independent superiority claim",
        ],
    }
    write_json(BLACKLIST_PATH, {"images": blacklist})
    write_json(BENCHMARK_ROOT / "historical_overlap_audit.json", {"manifests": overlap_audit})
    write_json(BENCHMARK_ROOT / "precommit.json", precommit)
    print(json.dumps(precommit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
