from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix


def compute_metrics(y_true, y_pred):
    return {
        "roc_auc": float(roc_auc_score(y_true, y_pred[:, 1])),
        "f1_score": float(f1_score(y_true, y_pred.argmax(axis=1))),
        "confusion_matrix": confusion_matrix(y_true, y_pred.argmax(axis=1)).tolist(),
    }
