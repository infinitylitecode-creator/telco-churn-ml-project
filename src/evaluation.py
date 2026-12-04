"""Evaluación de modelos, generación de matrices de confusión y exportación de métricas."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import FIGURES_DIR, REPORTS_DIR


def evaluate_model(pipeline, X_test, y_test, model_label: str) -> dict:
    """Calcula score, precisión, recall, F1 y matriz de confusión."""
    y_pred = pipeline.predict(X_test)
    score = float(pipeline.score(X_test, y_test))
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(val) for val in cm.ravel()]

    return {
        "model": model_label,
        "score": round(score, 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def save_confusion_matrix_plot(cm_list, title: str, score: float, output_path: Path) -> Path:
    """Guarda la matriz de confusión en formato PNG a 300 DPI."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cm = np.array(cm_list)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=300)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn (0)", "Churn (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title(f"{title}\nScore (Accuracy): {score:.4f}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Clase Predicha", fontsize=10)
    ax.set_ylabel("Clase Real", fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close(fig)
    return path


def save_comparison_plot(metrics_by_model: dict, output_path: Path = FIGURES_DIR / "comparativa_modelos.png") -> Path:
    """Guarda gráfico comparativo de métricas entre Naïve Bayes y Árbol de Decisión."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    nb = metrics_by_model["naive_bayes"]
    dt = metrics_by_model["decision_tree"]

    labels = ["Score / Accuracy", "Precision", "Recall", "F1-Score"]
    nb_vals = [nb["score"], nb["precision"], nb["recall"], nb["f1_score"]]
    dt_vals = [dt["score"], dt["precision"], dt["recall"], dt["f1_score"]]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
    rects1 = ax.bar(x - width / 2, nb_vals, width, label="Naïve Bayes", color="#4C72B0")
    rects2 = ax.bar(x + width / 2, dt_vals, width, label="Árbol de Decisión", color="#2A9D8F")

    ax.set_ylabel("Valor de Métrica", fontsize=10)
    ax.set_title("Comparativa de Modelos en Conjunto de Prueba", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close(fig)
    return path


def save_metrics_report(metrics_by_model: dict, output_path: Path = REPORTS_DIR / "resultados_metricas.json") -> Path:
    """Exporta las métricas y matrices de confusión a un archivo JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics_by_model, f, indent=2, ensure_ascii=False)
    return path