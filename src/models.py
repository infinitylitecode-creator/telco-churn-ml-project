"""Definición y entrenamiento de los modelos de clasificación (Naïve Bayes y Árbol de Decisión)."""

from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE
from src.preprocessing import build_preprocessor


def build_naive_bayes_pipeline(encoding: str = "onehot") -> Pipeline:
    """Construye un pipeline de clasificación con GaussianNB."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(encoding=encoding)),
            ("classifier", GaussianNB()),
        ]
    )


def build_decision_tree_pipeline(
    encoding: str = "onehot",
    max_depth: int = 5,
    min_samples_leaf: int = 20,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Construye un pipeline de clasificación con DecisionTreeClassifier."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(encoding=encoding)),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=random_state,
                ),
            ),
        ]
    )


def train_models(X_train, y_train, encoding: str = "onehot") -> dict[str, Pipeline]:
    """Entrena Naïve Bayes y Árbol de Decisión sobre los mismos datos de entrenamiento."""
    models = {
        "naive_bayes": build_naive_bayes_pipeline(encoding=encoding),
        "decision_tree": build_decision_tree_pipeline(encoding=encoding),
    }
    for pipeline in models.values():
        pipeline.fit(X_train, y_train)
    return models