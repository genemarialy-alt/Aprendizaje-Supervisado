# Tarea Complementaria 1 — Aprendizaje Supervisado

**Carrera:** Ingeniería de Software — 7mo Semestre  
**Materia:** Base de Conocimiento — Docente: Isaac Torres  

Predicción de renuncia de empleados en los próximos 6 meses mediante clasificación supervisada sobre un dataset sintético coherente de 800 registros.

## Estructura del repositorio

```
├── tarea_1_supervisado.py   # Script completo: dataset, EDA, modelado, CV y GridSearchCV
├── dataset/
│   └── empleados.csv        # Dataset generado (800 empleados, 10 features + objetivo)
├── figuras/                 # Visualizaciones del EDA, ROC, matrices de confusión, importancias y CV
├── resultados/              # Tablas de métricas, estadísticas, predicciones y reporte de clasificación
└── requirements.txt         # Dependencias de Python
```

## Requisitos y ejecución

```bash
pip install -r requirements.txt
python tarea_1_supervisado.py
```

## Resumen de resultados

- **Dataset:** 800 empleados (19,1 % de renuncias), generado con 6 reglas de coherencia y semilla fija (`42`).
- **División:** 80 % entrenamiento / 20 % prueba (`random_state=42`, estratificado), con `StandardScaler` dentro de `Pipeline` ajustado únicamente sobre entrenamiento.
- **Modelos comparados:** Regresión Logística (AUC `0.864`, Recall `0.742`), Random Forest (F1 `0.600`, Accuracy `0.825`), Gradient Boosting (F1 `0.508`, AUC `0.803`).
- **Optimización (Random Forest):** CV 5-fold F1 `0.632 ± 0.042` → `GridSearchCV` (48 combinaciones, 4 hiperparámetros) alcanza F1 CV `0.656` y en prueba Accuracy `0.838`, F1 `0.606`, AUC `0.845`.
