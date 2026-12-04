"""Carga y validación inicial del dataset IBM Telco Customer Churn."""

from pathlib import Path
import pandas as pd

from src.config import (
    RAW_DATA_PATH,
    MIN_ROWS,
    MIN_COLS,
    ID_COL,
    TARGET_COL,
    NUMERIC_COLS,
    BINARY_INT_COLS,
    CATEGORICAL_COLS,
)


def load_raw_data(filepath: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Carga el CSV crudo y valida que exista en la ruta especificada."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de datos en: {path}. "
            "Asegúrate de colocar WA_Fn-UseC_-Telco-Customer-Churn.csv en data/raw/."
        )
    df = pd.read_csv(path)
    return df


def validate_schema(df: pd.DataFrame) -> dict:
    """Valida dimensiones mínimas, columnas esperadas y unicidad de identificadores."""
    n_rows, n_cols = df.shape

    if n_rows < MIN_ROWS:
        raise ValueError(f"El dataset tiene {n_rows} registros; el mínimo exigido es {MIN_ROWS}.")
    if n_cols < MIN_COLS:
        raise ValueError(f"El dataset tiene {n_cols} atributos; el mínimo exigido es {MIN_COLS}.")

    expected_cols = {ID_COL, TARGET_COL, *NUMERIC_COLS, *BINARY_INT_COLS, *CATEGORICAL_COLS}
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Faltan columnas esperadas en el dataset: {sorted(missing_cols)}")

    duplicate_ids = int(df[ID_COL].duplicated().sum())
    if duplicate_ids > 0:
        raise ValueError(f"Se encontraron {duplicate_ids} registros duplicados en '{ID_COL}'.")

    blank_total_charges = int((df["TotalCharges"].astype(str).str.strip() == "").sum())

    return {
        "rows": n_rows,
        "cols": n_cols,
        "duplicate_ids": duplicate_ids,
        "blank_total_charges": blank_total_charges,
        "target_distribution": df[TARGET_COL].value_counts().to_dict(),
    }