"""Dependency-free multiclass metrics and paired comparison."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MulticlassMetrics:
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    per_class_recall: tuple[float, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]


def multiclass_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], *, num_classes: int
) -> MulticlassMetrics:
    """Calculate transparent multiclass metrics with fixed class ordering."""

    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must have the same non-zero length")
    if num_classes < 2:
        raise ValueError("num_classes must be at least two")
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for truth, prediction in zip(y_true, y_pred, strict=True):
        if not 0 <= truth < num_classes or not 0 <= prediction < num_classes:
            raise ValueError("class index is outside the declared range")
        matrix[truth][prediction] += 1
    recalls: list[float] = []
    f1_scores: list[float] = []
    for class_index in range(num_classes):
        true_positive = matrix[class_index][class_index]
        support = sum(matrix[class_index])
        predicted = sum(row[class_index] for row in matrix)
        recall = true_positive / support if support else 0.0
        precision = true_positive / predicted if predicted else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1_scores.append(f1)
    correct = sum(matrix[index][index] for index in range(num_classes))
    return MulticlassMetrics(
        accuracy=correct / len(y_true),
        balanced_accuracy=sum(recalls) / num_classes,
        macro_f1=sum(f1_scores) / num_classes,
        per_class_recall=tuple(recalls),
        confusion_matrix=tuple(tuple(row) for row in matrix),
    )


def exact_mcnemar(
    y_true: Sequence[int], first: Sequence[int], second: Sequence[int]
) -> tuple[int, int, float]:
    """Return discordant counts and the exact two-sided McNemar p-value."""

    if not y_true or len(y_true) != len(first) or len(y_true) != len(second):
        raise ValueError("all prediction vectors must have the same non-zero length")
    first_only = 0
    second_only = 0
    for truth, first_prediction, second_prediction in zip(y_true, first, second, strict=True):
        first_correct = first_prediction == truth
        second_correct = second_prediction == truth
        first_only += int(first_correct and not second_correct)
        second_only += int(second_correct and not first_correct)
    discordant = first_only + second_only
    if discordant == 0:
        return first_only, second_only, 1.0
    smaller = min(first_only, second_only)
    tail = sum(math.comb(discordant, index) for index in range(smaller + 1)) / 2**discordant
    return first_only, second_only, min(1.0, 2 * tail)
