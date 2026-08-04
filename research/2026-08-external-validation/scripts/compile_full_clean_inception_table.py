#!/usr/bin/env python3
"""Compile one canonical source table for models, preprocessing views and physicians."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from inception_domain_common import CLASSES, sha256
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(".")
BENCHMARK = ROOT / "recovery-2026-07-31/dual-test-clean-benchmark-v1"
CLEAN_FOUNDATION_METRICS = ROOT / "recovery-2026-07-31/dual-test-clean-scoring-v1/metrics.json"
POST_UNBLINDING_METRICS = (
    ROOT / "recovery-2026-07-31/dual-test-feature-ensemble-official-scoring-v3/metrics.json"
)
TEST2_GROUP_TO_RECALL = {
    "Ординаторы — раунд 1 (без анамнеза)": "Орд. Р1",
    "Ординаторы — раунд 2 (с анамнезом)": "Орд. Р2",
    "Без опыта — раунд 1 (без анамнеза)": "Без оп. Р1",
    "Без опыта — раунд 2 (с анамнезом)": "Без оп. Р2",
    "С опытом — раунд 1 (без анамнеза)": "С оп. Р1",
    "С опытом — раунд 2 (с анамнезом)": "С оп. Р2",
}
LABEL_MAP = {
    "Невус": "nv",
    "Меланома": "mel",
    "БКК": "bcc",
    "СК": "bkl",
    "ДФ": "df",
    "АК": "akiec",
    "СП": "vasc",
}


def blank_row() -> dict[str, object]:
    columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
        "f2",
        "roc_auc",
        "average_precision",
        "macro_roc_auc_ovr",
        "malignant_sensitivity",
        "benign_specificity",
        "malignant_f2",
        *[f"recall_{name}" for name in CLASSES],
    ]
    return {column: np.nan for column in columns}


def model_rows(
    metrics_paths: list[Path], train_images: int, validation_images: int
) -> list[dict[str, object]]:
    rows = []
    for path in metrics_paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        model = str(report["model"])
        recommended = str(report["recommended_view_from_validation"])
        for view, result in report["views"].items():
            for test_name in ("test1", "test2"):
                metrics = result[test_name]
                row = {
                    **blank_row(),
                    "test": test_name,
                    "task": "melanoma_vs_rest" if test_name == "test1" else "seven_class",
                    "system_type": "AI",
                    "system_id": f"{model}__{view}",
                    "base_model": model,
                    "inference_view": view,
                    "selection_status": "selected_on_internal_validation"
                    if view == recommended
                    else "precommitted_diagnostic_view",
                    "support": int(metrics["support"]),
                    "train_images": train_images,
                    "validation_images": validation_images,
                    "validity_role": "retrospective_exposed_not_confirmatory",
                    "source_artifact": str(path),
                    "source_sha256": sha256(path),
                }
                for key, value in metrics.items():
                    if key in row and isinstance(value, (int, float)):
                        row[key] = float(value)
                for class_name, value in metrics.get("per_class_recall", {}).items():
                    row[f"recall_{class_name}"] = float(value)
                rows.append(row)
    return rows


def f2_from_confusion(tn: int, fp: int, fn: int, tp: int) -> float:
    return float(5 * tp / max(5 * tp + 4 * fn + fp, 1))


def prior_ai_rows(
    path: Path,
    model_key: str,
    system_id: str,
    selection_status: str,
    validity_role: str,
) -> list[dict[str, object]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    for test_name in ("test1", "test2"):
        metrics = report[test_name]["models"][model_key]
        row = {
            **blank_row(),
            "test": test_name,
            "task": "melanoma_vs_rest" if test_name == "test1" else "seven_class",
            "system_type": "AI",
            "system_id": system_id,
            "base_model": system_id,
            "inference_view": "frozen_combined",
            "selection_status": selection_status,
            "support": int(metrics["support"]),
            "train_images": np.nan,
            "validation_images": np.nan,
            "validity_role": validity_role,
            "source_artifact": str(path),
            "source_sha256": sha256(path),
        }
        for key, value in metrics.items():
            if key in row and isinstance(value, (int, float)):
                row[key] = float(value)
        if test_name == "test1":
            confusion = metrics["confusion"]
            row["f2"] = f2_from_confusion(
                int(confusion["tn"]),
                int(confusion["fp"]),
                int(confusion["fn"]),
                int(confusion["tp"]),
            )
        else:
            for class_name, value in metrics.get("per_class_recall", {}).items():
                row[f"recall_{class_name}"] = float(value)
            confusion = np.asarray(metrics["confusion"], dtype=np.int64)
            malignant = [CLASSES.index(name) for name in ("akiec", "bcc", "mel")]
            benign = [index for index in range(len(CLASSES)) if index not in malignant]
            tp = int(confusion[np.ix_(malignant, malignant)].sum())
            fn = int(confusion[np.ix_(malignant, benign)].sum())
            fp = int(confusion[np.ix_(benign, malignant)].sum())
            tn = int(confusion[np.ix_(benign, benign)].sum())
            row["malignant_f2"] = f2_from_confusion(tn, fp, fn, tp)
        rows.append(row)
    return rows


def test1_physician_rows() -> list[dict[str, object]]:
    references = pd.read_csv(BENCHMARK / "test1/references.csv")
    physician = pd.read_csv(BENCHMARK / "test1/physician_predictions.csv")
    truth = references.reference_binary.to_numpy(dtype=np.int64)
    rows = []
    for (name, algorithm), frame in physician.groupby(["physician", "algorithm"], sort=False):
        ordered = references[["image_id"]].merge(frame, on="image_id", validate="one_to_one")
        prediction = ordered.prediction_binary.to_numpy(dtype=np.int64)
        score = ordered.score.to_numpy(dtype=float)
        tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
        rows.append(
            {
                **blank_row(),
                "test": "test1",
                "task": "melanoma_vs_rest",
                "system_type": "physician",
                "system_id": f"{name} — {algorithm}",
                "base_model": "",
                "inference_view": "",
                "selection_status": "historical_physician_result",
                "support": len(truth),
                "train_images": np.nan,
                "validation_images": np.nan,
                "validity_role": "paired_historical_reference",
                "accuracy": float(accuracy_score(truth, prediction)),
                "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
                "sensitivity": float(recall_score(truth, prediction, zero_division=0)),
                "specificity": float(tn / (tn + fp)),
                "precision": float(precision_score(truth, prediction, zero_division=0)),
                "f1": float(f1_score(truth, prediction, zero_division=0)),
                "f2": float(fbeta_score(truth, prediction, beta=2, zero_division=0)),
                "roc_auc": float(roc_auc_score(truth, score)),
                "average_precision": float(average_precision_score(truth, score)),
                "source_artifact": str(BENCHMARK / "test1/physician_predictions.csv"),
                "source_sha256": sha256(BENCHMARK / "test1/physician_predictions.csv"),
            }
        )
    return rows


def test2_physician_rows() -> list[dict[str, object]]:
    path = BENCHMARK / "test2/physician_aggregate.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    group_table = report["tables"][0]
    recall_table = report["tables"][1]
    recall_columns = recall_table[0][1:]
    recalls: dict[str, dict[str, float]] = {column: {} for column in recall_columns}
    for source_row in recall_table[1:]:
        for column, value in zip(recall_columns, source_row[1:], strict=True):
            recalls[column][LABEL_MAP[source_row[0]]] = float(value) / 100.0
    rows = []
    for source_row in group_table[1:]:
        group = str(source_row[0])
        class_recalls = recalls[TEST2_GROUP_TO_RECALL[group]]
        row = {
            **blank_row(),
            "test": "test2",
            "task": "seven_class",
            "system_type": "physician_group",
            "system_id": group,
            "base_model": "",
            "inference_view": "",
            "selection_status": "historical_physician_aggregate",
            "support": int(source_row[1]),
            "train_images": np.nan,
            "validation_images": np.nan,
            "validity_role": "aggregate_only_unpaired",
            "accuracy": float(source_row[2]) / 100.0,
            "balanced_accuracy": float(np.mean(list(class_recalls.values()))),
            "source_artifact": str(path),
            "source_sha256": sha256(path),
        }
        row.update({f"recall_{name}": value for name, value in class_recalls.items()})
        rows.append(row)
    return rows


def fmt(value: object) -> str:
    return "—" if pd.isna(value) else f"{100 * float(value):.1f}%"


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, action="append", required=True)
    parser.add_argument("--precommit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-prior-best", action="store_true")
    args = parser.parse_args()
    precommit = json.loads(args.precommit.read_text(encoding="utf-8"))
    rows = model_rows(
        args.metrics, int(precommit["train_images"]), int(precommit["validation_images"])
    )
    if args.include_prior_best:
        rows.extend(
            prior_ai_rows(
                CLEAN_FOUNDATION_METRICS,
                "combined",
                "dual_test_clean_foundation_ensemble",
                "selected_on_clean_validation_and_bcn100",
                "retrospective_exposed_not_confirmatory_foundation_pretraining_overlap_unknown",
            )
        )
        rows.extend(
            prior_ai_rows(
                POST_UNBLINDING_METRICS,
                "test2_development_selected_feature_ensemble",
                "post_unblinding_feature_expert_optimum",
                "selected_on_test2_labels_post_unblinding",
                "post_unblinding_development_only_not_confirmatory",
            )
        )
    rows.extend(test1_physician_rows())
    rows.extend(test2_physician_rows())
    table = pd.DataFrame(rows)
    experienced_r1 = float(
        table.loc[
            (table.test == "test2") & (table.system_id == "С опытом — раунд 1 (без анамнеза)"),
            "accuracy",
        ].iloc[0]
    )
    experienced_r2 = float(
        table.loc[
            (table.test == "test2") & (table.system_id == "С опытом — раунд 2 (с анамнезом)"),
            "accuracy",
        ].iloc[0]
    )
    table["accuracy_delta_vs_experienced_r1"] = np.where(
        (table.test == "test2") & (table.system_type == "AI"),
        table.accuracy - experienced_r1,
        np.nan,
    )
    table["accuracy_delta_vs_experienced_r2"] = np.where(
        (table.test == "test2") & (table.system_type == "AI"),
        table.accuracy - experienced_r2,
        np.nan,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.output_dir / "source_results_table.csv"
    table.to_csv(table_path, index=False)
    selected = table.loc[
        (table.system_type == "AI")
        & table.selection_status.isin(
            ["selected_on_internal_validation", "selected_on_clean_validation_and_bcn100"]
        )
    ]
    lines = [
        "# Полный clean InceptionV3: единая исходная таблица",
        "",
        (
            "Ниже показаны только представления, выбранные по внутренней проверке. "
            "Полный CSV содержит все заранее зафиксированные виды предобработки "
            "и результаты врачей."
        ),
        "",
        (
            "| Модель | Тест | Вид | Доля правильных ответов | "
            "Средняя чувствительность | F1 | Чувствительность | "
            "Специфичность | F2 | ROC-AUC |"
        ),
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selected.itertuples(index=False):
        f1_value = row.macro_f1 if row.test == "test2" else row.f1
        sensitivity = row.malignant_sensitivity if row.test == "test2" else row.sensitivity
        specificity = row.benign_specificity if row.test == "test2" else row.specificity
        f2_value = row.malignant_f2 if row.test == "test2" else row.f2
        lines.append(
            f"| {row.base_model} | {row.test} | {row.inference_view} | {fmt(row.accuracy)} | "
            f"{fmt(row.balanced_accuracy)} | {fmt(f1_value)} | {fmt(sensitivity)} | "
            f"{fmt(specificity)} | {fmt(f2_value)} | "
            f"{fmt(row.roc_auc if row.test == 'test1' else row.macro_roc_auc_ovr)} |"
        )
    post_unblinding = table.loc[
        (table.system_type == "AI")
        & (table.selection_status == "selected_on_test2_labels_post_unblinding")
    ]
    lines.extend(
        [
            "",
            "## Post-unblinding development optimum — не основной результат",
            "",
            "| Модель | Тест | Accuracy | Balanced | Macro-F1 / F1 | Sens. malignant/mel | F2 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in post_unblinding.itertuples(index=False):
        f1_value = row.macro_f1 if row.test == "test2" else row.f1
        sensitivity = row.malignant_sensitivity if row.test == "test2" else row.sensitivity
        f2_value = row.malignant_f2 if row.test == "test2" else row.f2
        lines.append(
            f"| {row.base_model} | {row.test} | {fmt(row.accuracy)} | "
            f"{fmt(row.balanced_accuracy)} | "
            f"{fmt(f1_value)} | {fmt(sensitivity)} | {fmt(f2_value)} |"
        )
    lines.extend(
        [
            "",
            "## Опытные врачи на Test 2",
            "",
            "| Группа | Accuracy | Balanced accuracy |",
            "|---|---:|---:|",
        ]
    )
    experienced = table.loc[
        (table.test == "test2")
        & table.system_id.isin(
            ["С опытом — раунд 1 (без анамнеза)", "С опытом — раунд 2 (с анамнезом)"]
        )
    ]
    for row in experienced.itertuples(index=False):
        lines.append(f"| {row.system_id} | {fmt(row.accuracy)} | {fmt(row.balanced_accuracy)} |")
    lines.extend(
        [
            "",
            (
                "Тест 1 и Тест 2 ретроспективно раскрыты. Таблица корректно "
                "сравнивает текущие результаты, но не является новым независимым "
                "доказательством превосходства."
            ),
        ]
    )
    (args.output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = {
        "schema_version": 1,
        "experiment": "canonical full-clean Inception domain-shift comparison table",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_evaluations": len(args.metrics),
        "prior_best_rows_included": bool(args.include_prior_best),
        "row_count": len(table),
        "source_results_table": str(table_path),
        "source_results_table_sha256": sha256(table_path),
        "selected_ai_rows": selected.to_dict("records"),
        "experienced_physician_accuracy": {"round1": experienced_r1, "round2": experienced_r2},
        "independent_superiority_claim_supported": False,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(json_safe(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"table": str(table_path), "rows": len(table)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
