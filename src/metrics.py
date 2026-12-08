"""Métricas multi-etiqueta y calibración de umbrales para las 5 superclases de PTB-XL."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import SUPERCLASSES


def find_optimal_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str] = SUPERCLASSES,
) -> dict[str, float]:
    """Calcula el umbral que maximiza F1 por clase sobre el conjunto de validación (fold 9)."""
    thresholds: dict[str, float] = {}
    for i, name in enumerate(class_names):
        yt = y_true[:, i]
        yp = y_prob[:, i]
        if len(np.unique(yt)) < 2:
            thresholds[name] = 0.5
            continue

        precision, recall, thresh = precision_recall_curve(yt, yp)
        if len(thresh) == 0:
            thresholds[name] = 0.5
            continue

        f1_vals = (2.0 * precision[:-1] * recall[:-1]) / np.clip(
            precision[:-1] + recall[:-1], a_min=1e-8, a_max=None
        )
        best_idx = int(np.argmax(f1_vals))
        thresholds[name] = float(np.clip(thresh[best_idx], 0.05, 0.95))
    return thresholds


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: dict[str, float] | None = None,
    class_names: Sequence[str] = SUPERCLASSES,
) -> dict:
    """Calcula AUROC, AUPRC, F1, sensibilidad y especificidad por clase y agregados."""
    y_true = np.asarray(y_true, dtype=np.float32)
    y_prob = np.asarray(y_prob, dtype=np.float32)
    thresholds = thresholds or {name: 0.5 for name in class_names}

    per_class: dict[str, dict[str, float]] = {}
    aurocs: list[float] = []
    auprcs: list[float] = []
    f1s: list[float] = []

    for i, name in enumerate(class_names):
        yt = y_true[:, i].astype(int)
        yp = y_prob[:, i]
        th = float(thresholds.get(name, 0.5))
        y_pred = (yp >= th).astype(int)

        if len(np.unique(yt)) >= 2:
            auroc = float(roc_auc_score(yt, yp))
            auprc = float(average_precision_score(yt, yp))
            aurocs.append(auroc)
            auprcs.append(auprc)
        else:
            auroc = float("nan")
            auprc = float("nan")

        f1 = float(f1_score(yt, y_pred, zero_division=0))
        prec = float(precision_score(yt, y_pred, zero_division=0))
        sens = float(recall_score(yt, y_pred, zero_division=0))

        tn = int(np.sum((yt == 0) & (y_pred == 0)))
        fp = int(np.sum((yt == 0) & (y_pred == 1)))
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        f1s.append(f1)
        per_class[name] = {
            "auroc": auroc,
            "auprc": auprc,
            "f1": f1,
            "precision": prec,
            "sensitivity": sens,
            "specificity": spec,
            "threshold": th,
            "support": int(yt.sum()),
        }

    # Métrica derivada de detección binaria de anomalía (cualquier clase != NORM)
    abnormal_auroc = float("nan")
    if "NORM" in class_names:
        norm_idx = list(class_names).index("NORM")
        other_indices = [i for i in range(len(class_names)) if i != norm_idx]
        y_abnormal_true = (y_true[:, other_indices].sum(axis=1) > 0).astype(int)
        # Puntuación de anomalía: probabilidad máxima entre las 4 superclases patológicas
        y_abnormal_score = y_prob[:, other_indices].max(axis=1)
        if len(np.unique(y_abnormal_true)) >= 2:
            abnormal_auroc = float(roc_auc_score(y_abnormal_true, y_abnormal_score))

    return {
        "macro_auroc": float(np.mean(aurocs)) if aurocs else float("nan"),
        "macro_auprc": float(np.mean(auprcs)) if auprcs else float("nan"),
        "macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "binary_anomaly_auroc": abnormal_auroc,
        "per_class": per_class,
    }


def format_metrics_table(metrics: dict, class_names: Sequence[str] = SUPERCLASSES) -> str:
    """Devuelve una tabla legible en consola con el resumen de métricas."""
    lines = [
        f"Macro AUROC          : {metrics['macro_auroc']:.4f}",
        f"Macro AUPRC          : {metrics['macro_auprc']:.4f}",
        f"Macro F1             : {metrics['macro_f1']:.4f}",
        f"AUROC Anomalía (bin) : {metrics['binary_anomaly_auroc']:.4f}",
        "",
        f"{'Clase':<7} {'AUROC':>7} {'AUPRC':>7} {'F1':>7} {'Sensib.':>8} {'Especif.':>9} {'Umbral':>7} {'Soporte':>8}",
        "-" * 68,
    ]
    for name in class_names:
        m = metrics["per_class"][name]
        lines.append(
            f"{name:<7} {m['auroc']:>7.4f} {m['auprc']:>7.4f} {m['f1']:>7.4f} "
            f"{m['sensitivity']:>8.4f} {m['specificity']:>9.4f} {m['threshold']:>7.2f} {m['support']:>8d}"
        )
    return "\n".join(lines)
