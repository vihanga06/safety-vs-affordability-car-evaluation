# Evaluation metrics: confusion matrix, accuracy, macro precision/recall/F1,
# per-class scores, fallback rate, conflict false approvals, non-unacc recall
# and Wilson 95% confidence intervals (Sokolova and Lapalme, 2009).

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import CLASS_LABELS


# Rows are true classes, columns are predicted classes.
def confusion_matrix(y_true, y_pred, labels=CLASS_LABELS):
    position = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[position[t], position[p]] += 1
    return cm


# 95% Wilson score interval for a binomial proportion.
def wilson_interval(successes, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return (centre - half, centre + half)


# Compute all metrics reported in the paper for one classifier on one data subset.
def score_predictions(y_true, y_pred, fallback_flags, n_rules, n_rules_with_default):
    n = len(y_true)
    if n == 0:
        raise ValueError("cannot score an empty subset")

    cm = confusion_matrix(y_true, y_pred)
    correct = int(np.trace(cm))

    per_class = {}
    precisions, recalls, f1s, supports = [], [], [], []
    for i, label in enumerate(CLASS_LABELS):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum()) - tp
        fn = int(cm[i, :].sum()) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        support = int(cm[i, :].sum())

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)
        per_class[label] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
        }

    # On subsets where some classes never appear (such as C1 and C2), active_macro_f1
    # averages only over the classes present in y_true or y_pred.
    present = set(y_true) | set(y_pred)
    active = [f1s[i] for i, label in enumerate(CLASS_LABELS) if label in present]

    n_fallback = int(sum(bool(f) for f in fallback_flags))
    low, high = wilson_interval(correct, n)

    # False approvals count true 'unacc' cars (row 0) predicted as acc, good or vgood (cols 1..3).
    true_unacc_count = int(cm[0, :].sum())
    false_approval_count = int(cm[0, 1:].sum())
    false_approval_rate = (
        round(false_approval_count / true_unacc_count, 6) if true_unacc_count > 0 else None
    )

    # Non-unacc recall is checked two ways: any approval (cols 1..3) and exact class match (diagonal).
    # Both are None when the subset has no non-unacc cars, such as C2 or seed 9 in C1.
    non_unacc_count = int(cm[1:, :].sum())
    non_unacc_approved_count = int(cm[1:, 1:].sum())
    non_unacc_exact_correct_count = int(sum(cm[i, i] for i in range(1, len(CLASS_LABELS))))
    non_unacc_approval_recall = (
        round(non_unacc_approved_count / non_unacc_count, 6) if non_unacc_count > 0 else None
    )
    non_unacc_exact_recall = (
        round(non_unacc_exact_correct_count / non_unacc_count, 6) if non_unacc_count > 0 else None
    )

    return {
        "n_samples": n,
        "accuracy": round(correct / n, 6),
        "accuracy_ci95": [round(low, 6), round(high, 6)],
        "macro_precision": round(float(np.mean(precisions)), 6),
        "macro_recall": round(float(np.mean(recalls)), 6),
        "macro_f1": round(float(np.mean(f1s)), 6),
        "active_macro_f1": round(float(np.mean(active)) if active else 0.0, 6),
        "weighted_f1": round(float(np.dot(f1s, supports)) / n, 6),
        "explicit_rule_count": n_rules,
        "total_rule_count": n_rules_with_default,
        "direct_rule_coverage_rate": round(1.0 - n_fallback / n, 6),
        "fallback_rate": round(n_fallback / n, 6),
        "fallback_count": n_fallback,
        "true_unacc_count": true_unacc_count,
        "false_approval_count": false_approval_count,
        "false_approval_rate": false_approval_rate,
        "non_unacc_count": non_unacc_count,
        "non_unacc_approved_count": non_unacc_approved_count,
        "non_unacc_exact_correct_count": non_unacc_exact_correct_count,
        "non_unacc_approval_recall": non_unacc_approval_recall,
        "non_unacc_exact_recall": non_unacc_exact_recall,
        "per_class": per_class,
        "confusion_matrix_labels": list(CLASS_LABELS),
        "confusion_matrix": cm.tolist(),
    }


# Write a labelled 4x4 confusion matrix CSV (used for optional per-subset exports).
def save_confusion_matrix(cm, path):
    frame = pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in CLASS_LABELS],
        columns=[f"pred_{c}" for c in CLASS_LABELS],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path)


# Quick check on a four-row example.
if __name__ == "__main__":
    sample_true = pd.Series(["unacc", "unacc", "acc", "good"])
    sample_pred = pd.Series(["unacc", "acc", "acc", "unacc"])
    res = score_predictions(sample_true, sample_pred, [False] * 4, 3, 4)
    print(f"Metrics check: accuracy={res['accuracy']:.4f}, macro_f1={res['macro_f1']:.4f}, "
          f"95% CI={res['accuracy_ci95']}")
