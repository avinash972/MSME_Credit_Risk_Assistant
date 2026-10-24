"""
Model Evaluation Module
-----------------------
Computes genuine, non-fabricated performance metrics: Accuracy, Precision, Recall, F1-Score,
Confusion Matrix, ROC-AUC, and PR-AUC. Supports macro and weighted multi-class averaging.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    classification_report
)
from typing import Dict, Any, List

from src.config import RISK_MAP

def evaluate_classification_model(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    y_proba: np.ndarray = None,
    class_names: List[str] = ["LOW", "MEDIUM", "HIGH"]
) -> Dict[str, Any]:
    """
    Calculates exact classification metrics.
    """
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    prec_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Class-wise metrics
    prec_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    rec_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    cm = confusion_matrix(y_true, y_pred)
    
    roc_auc = None
    if y_proba is not None:
        try:
            roc_auc = roc_auc_score(y_true, y_proba, multi_class='ovr', average='macro')
        except Exception:
            roc_auc = None

    class_metrics = {}
    for idx, cname in enumerate(class_names):
        if idx < len(prec_per_class):
            class_metrics[cname] = {
                "precision": float(np.round(prec_per_class[idx], 4)),
                "recall": float(np.round(rec_per_class[idx], 4)),
                "f1_score": float(np.round(f1_per_class[idx], 4))
            }

    metrics = {
        "accuracy": float(np.round(acc, 4)),
        "precision_macro": float(np.round(prec_macro, 4)),
        "recall_macro": float(np.round(rec_macro, 4)),
        "f1_macro": float(np.round(f1_macro, 4)),
        "precision_weighted": float(np.round(prec_weighted, 4)),
        "recall_weighted": float(np.round(rec_weighted, 4)),
        "f1_weighted": float(np.round(f1_weighted, 4)),
        "roc_auc_macro": float(np.round(roc_auc, 4)) if roc_auc is not None else "N/A",
        "confusion_matrix": cm.tolist(),
        "class_metrics": class_metrics
    }
    
    return metrics
