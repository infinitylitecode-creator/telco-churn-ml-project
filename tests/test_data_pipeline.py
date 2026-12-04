"""Pruebas automatizadas para carga, validación y preprocesamiento de datos."""

import pytest

from src.config import RAW_DATA_PATH, MIN_ROWS, MIN_COLS
from src.data_loader import load_raw_data, validate_schema
from src.preprocessing import (
    clean_dataset,
    split_features_target,
    split_train_test,
    build_preprocessor,
)


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="Dataset crudo no presente en data/raw/")
def test_real_dataset_schema_and_cleaning():
    df_raw = load_raw_data(RAW_DATA_PATH)
    summary = validate_schema(df_raw)

    assert summary["rows"] >= MIN_ROWS
    assert summary["cols"] >= MIN_COLS
    assert summary["duplicate_ids"] == 0

    df_clean = clean_dataset(df_raw, save_processed=False)
    assert df_clean["TotalCharges"].dtype == "float64"
    assert df_clean.isnull().sum().sum() == 0

    X, y = split_features_target(df_clean)
    assert X.shape == (len(df_raw), 19)
    assert set(y.unique()) == {0, 1}

    X_train, X_test, y_train, y_test = split_train_test(X, y)
    assert len(X_train) + len(X_test) == len(X)
    assert abs(y_train.mean() - y_test.mean()) < 0.01

    prep_onehot = build_preprocessor(encoding="onehot")
    X_train_t = prep_onehot.fit_transform(X_train)
    X_test_t = prep_onehot.transform(X_test)
    assert X_train_t.shape[1] == X_test_t.shape[1]
    assert X_train_t.shape[1] > 19