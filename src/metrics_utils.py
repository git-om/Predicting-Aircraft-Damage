"""
Helper functions for evaluating the classifiers.

Damage is rare (only a few % of reported strikes), so I don't rely on accuracy.
The main metric is PR-AUC (average precision) because it only looks at how
well the model ranks the damaging strikes, and a random model gets PR-AUC
equal to the positive rate (so it's easy to compare against the baseline).
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
)


def best_f1_threshold(y_true, y_prob):
    """Find the probability threshold that gives the best F1.

    I only call this on the VALIDATION set, then use that threshold
    on the test set (so the test set doesn't pick its own threshold).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # last precision/recall value has no threshold, so drop it
    precision = precision[:-1]
    recall = recall[:-1]
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = np.argmax(f1)
    return float(thresholds[best])


def all_metrics(y_true, y_prob, threshold):
    """Compute all the metrics I report for one model."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    # roc auc fails if there is only one class (e.g. majority baseline gives constant score)
    try:
        roc = roc_auc_score(y_true, y_prob)
    except ValueError:
        roc = np.nan

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": average_precision_score(y_true, y_prob),
        "roc_auc": roc,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "threshold": threshold,
    }


def bootstrap_ci(y_true, y_prob, metric_fn, n_boot=500, seed=0):
    """Bootstrap 95% confidence interval for a metric on a fixed test set.

    Resample the test rows with replacement n_boot times and recompute the
    metric. This tells me how much the score would move just because of
    which test examples we happened to get.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].sum() == 0:
            continue
        scores.append(metric_fn(y_true[idx], y_prob[idx]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))
