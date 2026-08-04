#!/usr/bin/env python3
"""Shared immutable inputs for the Test 1 / Test 2 clean benchmark."""
from __future__ import annotations

from pathlib import Path


ROOT = Path(".")
TEST1_ARCHIVE = Path(
    "data/external-tests/Фото и таблицы для статьи по ДС.zip"
)
TEST2_ARCHIVE = Path(
    "data/external-tests/RDDIST_035.zip"
)
TEST2_REFERENCE_DOCX = Path(
    "data/external-tests/"
    "ОТВЕТЫ_эталон_в_правильном_порядке_ПО_ДАТЕ_для_Германа.docx"
)
PHYSICIAN_RESULTS_DOCX = Path(
    "data/external-tests/"
    "Промежуточные_результаты_врачи.docx"
)
OUTPUT_ROOT = ROOT / "recovery-2026-07-31"
BENCHMARK_ROOT = OUTPUT_ROOT / "dual-test-clean-benchmark-v1"
BLACKLIST_PATH = BENCHMARK_ROOT / "test_blacklist.json"

