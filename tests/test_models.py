"""Pruebas automatizadas para el entrenamiento y evaluación de los modelos."""

import pytest

from src.config import RAW_DATA_PATH
from src.data_loader import load_raw_data
from src.models import train_models
from src.preprocessing import clean_dataset, split_features_target, split_train_test


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="Dataset crudo no presente en data/raw/")
def test_naive_bayes_and_decision_tree_predictions():
    df_raw = load_raw_data(RAW_DATA_PATH)
    df_clean = clean_dataset(df_raw, save_processed=False)
    X, y = split_features_target(df_clean)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    models = train_models(X_train, y_train, encoding="onehot")

    for key in ("naive_bayes", "decision_tree"):
        pipe = models[key]
        preds = pipe.predict(X_test)
        score = pipe.score(X_test, y_test)

        assert len(preds) == len(X_test)
        assert set(preds).issubset({0, 1})
        assert 0.5 <= score <= 1.0