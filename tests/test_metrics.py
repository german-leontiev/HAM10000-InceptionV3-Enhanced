import pytest

from ham10000_inception.metrics import exact_mcnemar, multiclass_metrics


def test_multiclass_metrics_use_fixed_class_order():
    result = multiclass_metrics([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], num_classes=3)
    assert result.accuracy == pytest.approx(4 / 6)
    assert result.balanced_accuracy == pytest.approx((0.5 + 1 + 0.5) / 3)
    assert result.confusion_matrix == ((1, 1, 0), (0, 2, 0), (1, 0, 1))


def test_exact_mcnemar_uses_paired_correctness():
    truth = [0] * 5
    first = [0, 0, 1, 1, 1]
    second = [1, 1, 0, 0, 0]
    assert exact_mcnemar(truth, first, second) == (2, 3, 1.0)


def test_metrics_reject_misaligned_vectors():
    with pytest.raises(ValueError):
        exact_mcnemar([0], [0, 1], [0])

