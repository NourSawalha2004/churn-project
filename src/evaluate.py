"""Shared evaluation helpers, so both of us report metrics the same way."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from config import COST_FN, COST_FP


def evaluate(y_true, y_score=None, y_pred=None, threshold: float = 0.5) -> dict:
    """Compute all required metrics.

    y_score: score for class 1 (predict_proba[:, 1] or decision_function). Needed for ROC-AUC.
    y_pred : hard labels. If missing, they are made from y_score >= threshold.
    """
    y_true = np.asarray(y_true)
    if y_pred is None:
        if y_score is None:
            raise ValueError("Give y_score or y_pred")
        y_pred = (np.asarray(y_score) >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score) if y_score is not None else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "total_cost": total_cost(fn, fp),
        "cost_per_customer": total_cost(fn, fp) / len(y_true),
    }


def total_cost(fn: int, fp: int) -> float:
    return fn * COST_FN + fp * COST_FP


def best_threshold(y_true, y_score, thresholds=None):
    """Pick the threshold with the lowest total cost. Call this on VALIDATION data only."""
    thresholds = np.linspace(0.05, 0.95, 91) if thresholds is None else thresholds
    costs = [evaluate(y_true, y_score, threshold=t)["total_cost"] for t in thresholds]
    i = int(np.argmin(costs))
    return float(thresholds[i]), float(costs[i])
