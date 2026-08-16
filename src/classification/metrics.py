from __future__ import annotations

from typing import Any

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support


def compute_classification_metrics(y_true: list[int], y_pred: list[int], class_names: list[str], phase: str) -> dict[str, Any]:
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    per_precision, per_recall, per_f1, per_support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    payload: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)) if y_true else float("nan"),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "confusion_matrix": matrix.astype(int).tolist(),
        "per_class": [
            {
                "class_name": class_name,
                "precision": float(per_precision[index]),
                "recall": float(per_recall[index]),
                "f1": float(per_f1[index]),
                "support": int(per_support[index]),
            }
            for index, class_name in enumerate(class_names)
        ],
        "classification_report": classification_report(y_true, y_pred, labels=labels, target_names=class_names, zero_division=0),
    }
    if phase == "phase1":
        payload.update(
            {
                "recall_infected": float(per_recall[1]),
                "f1_healthy": float(per_f1[0]),
                "f1_infected": float(per_f1[1]),
            }
        )
    return payload

