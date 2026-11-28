import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, precision_recall_curve, roc_auc_score)


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[int(np.argmax(f1[:-1]))])


def precision_at_k(y, p, k):
    k = min(k, len(p))
    top = np.argsort(-p)[:k]
    return float(np.asarray(y)[top].mean())


def full_report(name, y_val, p_val, y_test, p_test, ks=(100, 1000)):
    """Threshold is tuned on VAL only, then applied to TEST."""
    thr = best_threshold(y_val, p_val)
    pred = (p_test >= thr).astype(int)
    out = {"model": name,
           "PR_AUC": average_precision_score(y_test, p_test),
           "ROC_AUC": roc_auc_score(y_test, p_test),
           "F1": f1_score(y_test, pred, zero_division=0),
           "Precision": precision_score(y_test, pred, zero_division=0),
           "Recall": recall_score(y_test, pred, zero_division=0),
           "threshold": thr}
    for k in ks:
        out[f"P@{k}"] = precision_at_k(y_test, p_test, k)
    return out
