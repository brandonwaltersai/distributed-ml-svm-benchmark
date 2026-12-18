from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Iterable
from sklearn.metrics import confusion_matrix

@dataclass(frozen=True)
class BinaryMetrics:
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    def as_dict(self):
        return asdict(self)

def from_counts(tn: int, fp: int, fn: int, tp: int) -> BinaryMetrics:
    if min(tn, fp, fn, tp) < 0:
        raise ValueError("Confusion counts cannot be negative")
    if tn + fp == 0 or tp + fn == 0:
        raise ValueError("Both classes are required in the evaluation set")
    divide = lambda a, b: a / b if b else 0.0
    return BinaryMetrics(
        accuracy=(tn + tp)/(tn + fp + fn + tp),
        balanced_accuracy=(divide(tn, tn + fp) + divide(tp, tp + fn))/2,
        precision=divide(tp, tp + fp),
        recall=divide(tp, tp + fn),
        f1=divide(2*tp, 2*tp + fp + fn),
    )

def evaluate_binary(y_true: Iterable[int], y_pred: Iterable[int]) -> BinaryMetrics:
    truth, pred = list(y_true), list(y_pred)
    if not set(truth + pred) <= {0, 1}:
        raise ValueError("Expected binary labels 0 and 1")
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0,1]).ravel()
    return from_counts(int(tn), int(fp), int(fn), int(tp))
