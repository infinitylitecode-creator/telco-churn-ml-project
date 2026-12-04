"""Configuración centralizada del pipeline de Machine Learning."""

from pathlib import Path

# Rutas del proyecto
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_churn_clean.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

# Reglas de validación del proyecto
MIN_ROWS = 500
MIN_COLS = 20

# Esquema del dataset IBM Telco Customer Churn
ID_COL = "customerID"
TARGET_COL = "Churn"
TARGET_MAPPING = {"No": 0, "Yes": 1}

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_INT_COLS = ["SeniorCitizen"]
CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# Parámetros de reproducibilidad y división de datos
RANDOM_STATE = 42
TEST_SIZE = 0.25