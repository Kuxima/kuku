"""Multi-label classification metrics."""

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score


def compute_metrics(y_true, y_pred, threshold=0.5):
    """Compute multi-label classification metrics.

    Args:
        y_true: (N, C) binary ground truth
        y_pred: (N, C) predicted probabilities
        threshold: decision threshold for F1/accuracy
    Returns:
        dict with metric names and values
    """
    y_pred_bin = (y_pred >= threshold).astype(int)

    metrics = {}
    metrics['auc'] = roc_auc_score(y_true, y_pred, average='macro')
    metrics['auprc'] = _average_precision(y_true, y_pred)
    metrics['f1'] = f1_score(y_true, y_pred_bin, average='macro', zero_division=0)
    metrics['accuracy'] = accuracy_score(y_true, y_pred_bin)
    metrics['precision'] = precision_score(y_true, y_pred_bin, average='macro', zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred_bin, average='macro', zero_division=0)

    # Per-class AUC
    for i in range(y_true.shape[1]):
        try:
            metrics[f'auc_class_{i}'] = roc_auc_score(y_true[:, i], y_pred[:, i])
        except ValueError:
            metrics[f'auc_class_{i}'] = 0.0

    return metrics


def _average_precision(y_true, y_pred):
    """Compute macro-averaged precision-recall AUC."""
    from sklearn.metrics import average_precision_score
    try:
        return average_precision_score(y_true, y_pred, average='macro')
    except ValueError:
        return 0.0


def find_optimal_threshold(y_true, y_pred, metric='f1'):
    """Find optimal decision threshold for each class.

    Returns:
        thresholds: (C,) optimal threshold per class
    """
    n_classes = y_true.shape[1]
    thresholds = np.zeros(n_classes)
    best_scores = np.zeros(n_classes)

    for c in range(n_classes):
        best_th = 0.5
        best_s = 0
        for th in np.arange(0.1, 0.9, 0.05):
            y_bin = (y_pred[:, c] >= th).astype(int)
            s = f1_score(y_true[:, c], y_bin, zero_division=0)
            if s > best_s:
                best_s = s
                best_th = th
        thresholds[c] = best_th
        best_scores[c] = best_s

    return thresholds, best_scores
