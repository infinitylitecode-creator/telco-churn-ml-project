# Bitácora Técnica de Experimentos y Decisiones de Ingeniería

## 1. Auditoría del Dataset (`IBM Telco Customer Churn`)
- **Dimensiones originales:** 7,043 registros × 21 atributos (cumple los umbrales de ≥ 500 registros y ≥ 20 atributos).
- **Distribución de clase objetivo (`Churn`):**
  - `No` (`0`): 5,174 clientes (73.46 %)
  - `Yes` (`1`): 1,869 clientes (26.54 %)
- **Saneamiento aplicado:**
  - `customerID`: 0 duplicados; excluido de `X` por ser identificador único sin capacidad predictiva.
  - `TotalCharges`: 11 cadenas en blanco (`" "`) detectadas en registros con `tenure == 0`; convertidas a `float64` e imputadas con `0.0`.

## 2. Protocolo de Validación y Preprocesamiento
- **Partición:** `train_test_split` estratificado (`test_size=0.25`, `random_state=42`) → `5,282` entrenamiento y `1,761` prueba.
- **Transformación:** `ColumnTransformer` ajustado exclusivamente sobre `X_train` (`StandardScaler` en 3 variables numéricas y `OneHotEncoder` en variables categóricas, generando 45 características finales).

## 3. Hiperparámetros y Hallazgos Comparativos
- **`GaussianNB`:** Configuración estándar sobre el espacio codificado. Destaca por su alta sensibilidad (`Recall = 0.8373`), detectando 391 de 467 casos reales de fuga (solo 76 falsos negativos), a costa de un mayor número de falsos positivos (456).
- **`DecisionTreeClassifier`:** Poda controlada mediante `max_depth=5`, `min_samples_leaf=20` y `random_state=42`. Logra el mejor desempeño global (`Score = 0.7916`) y precisión (`0.6196`), reduciendo falsos positivos a 159.
- **Conclusión de selección:** El **Árbol de Decisión** es superior en exactitud global y precisión; **Naïve Bayes** es preferible únicamente si la política comercial prioriza minimizar falsos negativos por encima del costo de contactar clientes que no iban a cancelar.