# Predicción de Abandono de Clientes (Telco Customer Churn)

Proyecto de aprendizaje automático supervisado para predecir la rotación de clientes (*Customer Churn*) en telecomunicaciones mediante **Naïve Bayes (`GaussianNB`)** y **Árboles de Decisión (`DecisionTreeClassifier`)**, utilizando el conjunto de datos público **IBM Telco Customer Churn**.

## Estructura del Repositorio

```text
telco-churn-ml-project/
├── .github/workflows/ci.yml
├── data/
│   ├── raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/telco_churn_clean.csv
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   └── main.py
├── tests/
│   ├── __init__.py
│   ├── test_data_pipeline.py
│   └── test_models.py
├── outputs/
│   ├── figures/
│   └── reports/resultados_metricas.json
├── docs/notas_experimentos.md
├── .gitignore
├── requirements.txt
└── README.md
```

## Requisitos e Instalación

1. Clonar el repositorio y entrar al directorio raíz:
   ```bash
   git clone https://github.com/TU_USUARIO/telco-churn-ml-project.git
   cd telco-churn-ml-project
   ```
2. Crear y activar el entorno virtual:
   ```bash
   python -m venv venv
   # Windows (Git Bash):
   source venv/Scripts/activate
   # Linux / macOS:
   source venv/bin/activate
   ```
3. Instalar dependencias:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. Verificar que el dataset oficial se encuentre en `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 filas × 21 atributos).

## Ejecución y Pruebas

- **Ejecutar suite de pruebas automatizadas:**
  ```bash
  pytest -v
  ```
- **Ejecutar el pipeline completo y generar métricas/figuras:**
  ```bash
  python -m src.main
  ```

## Resumen de Resultados (`n = 1,761` instancias de prueba)

| Modelo | Score (Accuracy) | Precisión (Churn=1) | Recall (Churn=1) | F1-Score | Matriz de Confusión `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naïve Bayes (`GaussianNB`)** | 0.6979 | 0.4616 | **0.8373** | **0.5951** | `[[838, 456], [76, 391]]` |
| **Árbol de Decisión (`max_depth=5`)** | **0.7916** | **0.6196** | 0.5546 | 0.5853 | `[[1135, 159], [208, 259]]` |