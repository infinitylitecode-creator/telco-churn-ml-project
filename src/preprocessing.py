"""Limpieza, transformación y división estratificada del dataset."""

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    TARGET_COL,
    TARGET_MAPPING,
    NUMERIC_COLS,
    BINARY_INT_COLS,
    CATEGORICAL_COLS,
    RANDOM_STATE,
    TEST_SIZE,
    PROCESSED_DATA_PATH,
)


def clean_dataset(
    df: pd.DataFrame,
    save_processed: bool = False,
    output_path: Path = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Limpia espacios en blanco, convierte TotalCharges a float e imputa clientes nuevos."""
    cleaned = df.copy()

    # Limpieza de espacios en columnas de texto
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # Conversión de TotalCharges (11 registros vacíos corresponden a tenure == 0)
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(0.0)

    # Validar que no queden valores nulos tras la limpieza
    if cleaned.isnull().sum().sum() > 0:
        raise ValueError("Persisten valores nulos después de la etapa de limpieza.")

    if save_processed:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(output_path, index=False)

    return cleaned


def split_features_target(df_clean: pd.DataFrame):
    """Separa matriz de características X (19 atributos) y vector objetivo y (binario)."""
    feature_cols = NUMERIC_COLS + BINARY_INT_COLS + CATEGORICAL_COLS
    X = df_clean[feature_cols].copy()
    y = df_clean[TARGET_COL].map(TARGET_MAPPING)

    if y.isnull().any():
        raise ValueError(f"Valores inesperados en '{TARGET_COL}': {df_clean[TARGET_COL].unique()}")

    return X, y.astype(int)


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """Divide los datos en entrenamiento y prueba conservando la proporción de clases."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_preprocessor(encoding: str = "onehot") -> ColumnTransformer:
    """Construye el transformador de columnas sin fuga de datos (fit solo en train).

    Args:
        encoding: 'onehot' (ideal para modelos lineales/probabilísticos o árboles sin sesgo ordinal)
                  u 'ordinal' (compacto en 19 columnas).
    """
    if encoding == "onehot":
        cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    elif encoding == "ordinal":
        cat_transformer = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        raise ValueError("El parámetro 'encoding' debe ser 'onehot' u 'ordinal'.")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("bin", "passthrough", BINARY_INT_COLS),
            ("cat", cat_transformer, CATEGORICAL_COLS),
        ]
    )
    return preprocessor