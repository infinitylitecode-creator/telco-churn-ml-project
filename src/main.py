"""Orquestador principal del pipeline de predicción de abandono de clientes."""

from src.config import FIGURES_DIR, RAW_DATA_PATH, REPORTS_DIR
from src.data_loader import load_raw_data, validate_schema
from src.evaluation import (
    evaluate_model,
    save_comparison_plot,
    save_confusion_matrix_plot,
    save_metrics_report,
)
from src.models import train_models
from src.preprocessing import clean_dataset, split_features_target, split_train_test


def run_pipeline(encoding: str = "onehot") -> dict:
    """Ejecuta validación, limpieza, entrenamiento, evaluación y exportación de resultados."""
    df_raw = load_raw_data(RAW_DATA_PATH)
    summary = validate_schema(df_raw)

    df_clean = clean_dataset(df_raw, save_processed=False)
    X, y = split_features_target(df_clean)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    models = train_models(X_train, y_train, encoding=encoding)

    nb_metrics = evaluate_model(models["naive_bayes"], X_test, y_test, "Naïve Bayes (GaussianNB)")
    dt_metrics = evaluate_model(models["decision_tree"], X_test, y_test, "Árbol de Decisión (DecisionTree)")

    metrics_by_model = {
        "naive_bayes": nb_metrics,
        "decision_tree": dt_metrics,
    }

    save_confusion_matrix_plot(
        nb_metrics["confusion_matrix"],
        "Matriz de Confusión - Naïve Bayes",
        nb_metrics["score"],
        FIGURES_DIR / "cm_naive_bayes.png",
    )
    save_confusion_matrix_plot(
        dt_metrics["confusion_matrix"],
        "Matriz de Confusión - Árbol de Decisión",
        dt_metrics["score"],
        FIGURES_DIR / "cm_decision_tree.png",
    )
    save_comparison_plot(metrics_by_model, FIGURES_DIR / "comparativa_modelos.png")
    save_metrics_report(metrics_by_model, REPORTS_DIR / "resultados_metricas.json")

    best_by_score = (
        "Árbol de Decisión" if dt_metrics["score"] >= nb_metrics["score"] else "Naïve Bayes"
    )

    print("=== RESUMEN DE EJECUCIÓN (TELCO CUSTOMER CHURN) ===")
    print(f"Dataset validado: {summary['rows']} filas x {summary['cols']} columnas")
    print(f"Naïve Bayes      -> Score: {nb_metrics['score']:.4f} | CM: {nb_metrics['confusion_matrix']}")
    print(f"Árbol de Decisión-> Score: {dt_metrics['score']:.4f} | CM: {dt_metrics['confusion_matrix']}")
    print(f"Mejor modelo por Score: {best_by_score}")

    return metrics_by_model


if __name__ == "__main__":
    run_pipeline(encoding="onehot")