# Predicción de Abandono de Clientes (*Customer Churn*) — Naïve Bayes vs. Árboles de Decisión

Proyecto de clasificación supervisada utilizando el conjunto de datos **IBM Telco Customer Churn** (`7,043` registros y `21` atributos) para comparar el desempeño predictivo de **Naïve Bayes (`GaussianNB`)** frente a **Árboles de Decisión (`DecisionTreeClassifier`)**.

---

## Estructura del Proyecto

```text
telco-churn-ml-project/
├── .github/workflows/ci.yml
├── data/
│   ├── raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/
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
│   └── reports/
├── .gitignore
├── requirements.txt
└── README.md