#!/usr/bin/env python3
"""Open references after blind inference and produce the two-test comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(".")
BENCHMARK = ROOT / "recovery-2026-07-31/dual-test-clean-benchmark-v1"
CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
MALIGNANT = {"akiec", "bcc", "mel"}
SEED = 20260731


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [float(center - radius), float(center + radius)]


def bootstrap_ci(
    metric, truth: np.ndarray, prediction: np.ndarray, rounds: int = 5000
) -> list[float]:
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(rounds):
        indices = rng.integers(0, len(truth), len(truth))
        sampled_truth = truth[indices]
        if len(np.unique(sampled_truth)) < len(np.unique(truth)):
            continue
        values.append(metric(sampled_truth, prediction[indices]))
    return [float(value) for value in np.quantile(values, [0.025, 0.975])]


def binary_metrics(
    truth: np.ndarray, prediction: np.ndarray, score: np.ndarray | None = None
) -> dict[str, object]:
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
    result = {
        "support": len(truth),
        "positives": int(truth.sum()),
        "accuracy": float(accuracy_score(truth, prediction)),
        "accuracy_ci95": wilson(int((truth == prediction).sum()), len(truth)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "balanced_accuracy_ci95": bootstrap_ci(balanced_accuracy_score, truth, prediction),
        "sensitivity": float(recall_score(truth, prediction, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "precision": float(precision_score(truth, prediction, zero_division=0)),
        "f1": float(f1_score(truth, prediction, zero_division=0)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if score is not None:
        result["roc_auc"] = float(roc_auc_score(truth, score))
        result["average_precision"] = float(average_precision_score(truth, score))
    return result


def multiclass_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, object]:
    confusion = confusion_matrix(truth, prediction, labels=CLASSES)
    recalls = recall_score(truth, prediction, labels=CLASSES, average=None, zero_division=0)
    binary_truth = np.isin(truth, list(MALIGNANT)).astype(np.int64)
    binary_prediction = np.isin(prediction, list(MALIGNANT)).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(binary_truth, binary_prediction, labels=[0, 1]).ravel()
    return {
        "support": len(truth),
        "accuracy": float(accuracy_score(truth, prediction)),
        "accuracy_ci95": wilson(int((truth == prediction).sum()), len(truth)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "balanced_accuracy_ci95": bootstrap_ci(balanced_accuracy_score, truth, prediction),
        "macro_f1": float(
            f1_score(truth, prediction, labels=CLASSES, average="macro", zero_division=0)
        ),
        "macro_f1_ci95": bootstrap_ci(
            lambda y, p: f1_score(y, p, labels=CLASSES, average="macro", zero_division=0),
            truth,
            prediction,
        ),
        "weighted_f1": float(
            f1_score(truth, prediction, labels=CLASSES, average="weighted", zero_division=0)
        ),
        "malignant_sensitivity": float(tp / (tp + fn)),
        "benign_specificity": float(tn / (tn + fp)),
        "per_class_recall": dict(zip(CLASSES, (float(value) for value in recalls), strict=True)),
        "confusion": confusion.astype(int).tolist(),
    }


def fmt(value: float) -> str:
    return f"{100 * value:.1f}"


def test1_score(prediction_path: Path) -> tuple[dict[str, object], pd.DataFrame]:
    references = pd.read_csv(BENCHMARK / "test1/references.csv")
    predictions = pd.read_csv(prediction_path)
    if predictions.image_id.duplicated().all():
        pass
    models = {}
    for model, frame in predictions.groupby("model", sort=False):
        merged = references.merge(frame, on="image_id", validate="one_to_one")
        predicted = (merged.predicted_code == "mel").astype(np.int64).to_numpy()
        models[model] = binary_metrics(
            merged.reference_binary.to_numpy(dtype=np.int64),
            predicted,
            merged.probability_mel.to_numpy(dtype=float),
        )

    humans_raw = pd.read_csv(BENCHMARK / "test1/physician_predictions.csv")
    humans = {}
    paired = {}
    truth = references.reference_binary.to_numpy(dtype=np.int64)
    for (physician, algorithm), frame in humans_raw.groupby(["physician", "algorithm"], sort=False):
        ordered = references[["image_id"]].merge(frame, on="image_id", validate="one_to_one")
        key = f"{physician} — {algorithm}"
        human_prediction = ordered.prediction_binary.to_numpy(dtype=np.int64)
        humans[key] = binary_metrics(truth, human_prediction, ordered.score.to_numpy(dtype=float))
        paired[key] = {}
        human_correct = human_prediction == truth
        for model, model_frame in predictions.groupby("model", sort=False):
            model_ordered = references[["image_id"]].merge(
                model_frame, on="image_id", validate="one_to_one"
            )
            model_prediction = (model_ordered.predicted_code == "mel").to_numpy(dtype=np.int64)
            model_correct = model_prediction == truth
            model_only = int((model_correct & ~human_correct).sum())
            human_only = int((human_correct & ~model_correct).sum())
            discordant = model_only + human_only
            p_value = (
                1.0
                if discordant == 0
                else float(binomtest(min(model_only, human_only), discordant, 0.5).pvalue)
            )
            paired[key][model] = {
                "accuracy_difference": float(model_correct.mean() - human_correct.mean()),
                "model_only_correct": model_only,
                "human_only_correct": human_only,
                "mcnemar_exact_p": p_value,
            }
    return {"models": models, "humans": humans, "paired": paired}, references


def test2_score(prediction_path: Path) -> tuple[dict[str, object], pd.DataFrame]:
    references = pd.read_csv(BENCHMARK / "test2/references.csv")
    predictions = pd.read_csv(prediction_path)
    models = {}
    for model, frame in predictions.groupby("model", sort=False):
        merged = references.merge(frame, on="image_id", validate="one_to_one")
        models[model] = multiclass_metrics(
            merged.reference_code.astype(str).to_numpy(),
            merged.predicted_code.astype(str).to_numpy(),
        )
    physician = json.loads(
        (BENCHMARK / "test2/physician_aggregate.json").read_text(encoding="utf-8")
    )
    group_rows = physician["tables"][0]
    groups = {
        row[0]: {
            "n": int(row[1]),
            "mean_accuracy": float(row[2]) / 100,
            "median_accuracy": float(row[3]) / 100,
            "sd": float(row[4]) / 100,
            "min": float(row[5]) / 100,
            "max": float(row[6]) / 100,
        }
        for row in group_rows[1:]
    }
    recall_rows = physician["tables"][1]
    columns = recall_rows[0][1:]
    label_map = {
        "Невус": "nv",
        "Меланома": "mel",
        "БКК": "bcc",
        "СК": "bkl",
        "ДФ": "df",
        "АК": "akiec",
        "СП": "vasc",
    }
    per_class = {column: {} for column in columns}
    for row in recall_rows[1:]:
        for column, value in zip(columns, row[1:], strict=True):
            per_class[column][label_map[row[0]]] = float(value) / 100
    physician_macro_recall = {
        column: float(np.mean(list(values.values()))) for column, values in per_class.items()
    }
    return {
        "models": models,
        "physician_groups": groups,
        "physician_per_class_recall": per_class,
        "physician_macro_recall": physician_macro_recall,
        "physician_limitations": physician["limitations"],
    }, references


def markdown_report(result: dict[str, object]) -> str:
    names = {
        "multisource_convnext": "ConvNeXt multisource",
        "clean_multiclinic_convnext": "ConvNeXt clean",
        "clean_multiclinic_efficientnet": "EfficientNet clean",
        "robust_cnn": "CNN ensemble",
        "panderm": "PanDerm head",
        "vitb16": "DermLIP ViT-B head",
        "fused_mlp": "DermLIP fused MLP",
        "combined": "Combined",
    }
    lines = [
        "# Сравнение моделей и людей на двух ретроспективных тестах",
        "",
        (
            "Дата расчёта: 2026-07-31. Все 200 тестовых изображений "
            "исключены из обучения базовых нейросетей."
        ),
        "",
        "## Тест 1 — ISIC 2016, меланома / не меланома, n=100",
        "",
        "| Модель/человек | Accuracy | Balanced acc. | Sens. | Spec. | F1 | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in result["test1"]["models"].items():
        lines.append(
            f"| {names.get(name, name)} | {fmt(metrics['accuracy'])} | "
            f"{fmt(metrics['balanced_accuracy'])} | {fmt(metrics['sensitivity'])} | "
            f"{fmt(metrics['specificity'])} | {fmt(metrics['f1'])} | "
            f"{fmt(metrics['roc_auc'])} |"
        )
    for name, metrics in result["test1"]["humans"].items():
        lines.append(
            f"| {name} | {fmt(metrics['accuracy'])} | "
            f"{fmt(metrics['balanced_accuracy'])} | {fmt(metrics['sensitivity'])} | "
            f"{fmt(metrics['specificity'])} | {fmt(metrics['f1'])} | "
            f"{fmt(metrics['roc_auc'])} |"
        )
    lines.extend(
        [
            "",
            "## Тест 2 — ведомственные RDDIST, 7 классов, n=100",
            "",
            (
                "| Модель | Доля правильных ответов | Средняя чувствительность | "
                "Макро-F1 | Взвешенная F1 | Чувствительность к злокачественным | "
                "Специфичность к доброкачественным |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, metrics in result["test2"]["models"].items():
        lines.append(
            f"| {names.get(name, name)} | {fmt(metrics['accuracy'])} | "
            f"{fmt(metrics['balanced_accuracy'])} | {fmt(metrics['macro_f1'])} | "
            f"{fmt(metrics['weighted_f1'])} | "
            f"{fmt(metrics['malignant_sensitivity'])} | "
            f"{fmt(metrics['benign_specificity'])} |"
        )
    lines.extend(
        [
            "",
            (
                "Сводная доля правильных ответов людей: ординаторы Р1 52,4%, "
                "Р2 65,2%; без опыта Р1 62,1%, Р2 72,3%; опытные Р1 72,0%, "
                "Р2 75,5%. По формулировке исходного документа Р1 — без анамнеза, "
                "Р2 — с анамнезом и клинической картиной."
            ),
            "",
            "## Интерпретация",
            "",
        ]
    )
    best1 = max(
        result["test1"]["models"].items(),
        key=lambda item: (item[1]["balanced_accuracy"], item[1]["accuracy"]),
    )
    best2 = max(
        result["test2"]["models"].items(),
        key=lambda item: (item[1]["balanced_accuracy"], item[1]["accuracy"]),
    )
    lines.append(
        f"- На тесте 1 лучший баланс классов у "
        f"**{names.get(best1[0], best1[0])}**: доля правильных ответов "
        f"{fmt(best1[1]['accuracy'])}%, средняя чувствительность "
        f"{fmt(best1[1]['balanced_accuracy'])}%, ROC-AUC {fmt(best1[1]['roc_auc'])}%."
    )
    lines.append(
        f"- На тесте 2 лучший баланс классов у "
        f"**{names.get(best2[0], best2[0])}**: доля правильных ответов "
        f"{fmt(best2[1]['accuracy'])}%, средняя чувствительность "
        f"{fmt(best2[1]['balanced_accuracy'])}%, макро-F1 "
        f"{fmt(best2[1]['macro_f1'])}%."
    )
    experienced_r1 = result["test2"]["physician_groups"]["С опытом — раунд 1 (без анамнеза)"][
        "mean_accuracy"
    ]
    experienced_r2 = result["test2"]["physician_groups"]["С опытом — раунд 2 (с анамнезом)"][
        "mean_accuracy"
    ]
    lines.append(
        f"- По доле правильных ответов теста 2 этот результат отличается "
        f"от среднего опытных врачей Р1 ({fmt(experienced_r1)}%) на "
        f"{100 * (best2[1]['accuracy'] - experienced_r1):+.1f} п.п., "
        f"от Р2 ({fmt(experienced_r2)}%) на "
        f"{100 * (best2[1]['accuracy'] - experienced_r2):+.1f} п.п."
    )
    selection_disclosure = (
        " Финальная конфигурация экспертов выбрана после раскрытия меток Test 2; "
        "её Test 2-метрики являются development-результатом."
        if result["validity"].get("test2_labels_used_for_expert_source_selection")
        else ""
    )
    lines.extend(
        [
            (
                "- Это ретроспективный аудит, а не независимое доказательство "
                "превосходства: оба набора ранее были доступны, Тест 1 публичный, "
                "Тест 2 уже участвовал в разработке; возможное пересечение "
                "публичного предварительного обучения DermLIP проверить нельзя."
            )
            + selection_disclosure,
            (
                "- Для Теста 2 нет ответов каждого врача по каждому изображению, "
                "поэтому парный тест и человеческую макроусреднённую F1-меру "
                "посчитать невозможно. Сравнение с людьми там описательное."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test1-predictions", type=Path, required=True)
    parser.add_argument("--test2-predictions", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    candidate = json.loads(args.candidate_manifest.read_text(encoding="utf-8"))
    test1, _ = test1_score(args.test1_predictions)
    test2, _ = test2_score(args.test2_predictions)
    result = {
        "schema_version": 1,
        "test1": test1,
        "test2": test2,
        "artifacts": {
            "candidate_manifest_sha256": sha256(args.candidate_manifest),
            "test1_predictions_sha256": sha256(args.test1_predictions),
            "test2_predictions_sha256": sha256(args.test2_predictions),
            "benchmark_precommit_sha256": sha256(BENCHMARK / "precommit.json"),
        },
        "validity": {
            "test_images_used_in_supervised_base_training": bool(
                candidate.get("validity", {}).get(
                    "test_images_used_in_supervised_base_training", False
                )
            ),
            "test2_labels_used_for_expert_source_selection": bool(
                candidate.get("validity", {}).get(
                    "test2_labels_used_for_expert_source_selection", False
                )
            ),
            "independent_superiority_claim_supported": False,
            "allowed_claim": candidate.get("validity", {}).get(
                "allowed_claim", "retrospective performance"
            ),
            "reasons": [
                "both tests were previously exposed",
                "Test 1 is public",
                "Test 2 was used in development and final expert-source selection",
                "foundation-pretraining overlap is unknown",
            ],
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "metrics.json"
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report_path = args.output_dir / "short_report_ru.md"
    report_path.write_text(markdown_report(result), encoding="utf-8")
    print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
