# -*- coding: utf-8 -*-
"""
TAREA COMPLEMENTARIA 1 — APRENDIZAJE SUPERVISADO
Predicción de renuncia de empleados (RRHH)

Este script se ejecuta de inicio a fin y genera:
  - dataset/empleados.csv                 Dataset sintético coherente (800 registros)
  - figuras/*.png                         Todas las visualizaciones solicitadas
  - resultados/*.csv, *.json              Métricas, estadísticas y predicciones

Ejecución:
    python tarea_1_supervisado.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuración general
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
DIR_DATOS = os.path.join(BASE, "dataset")
DIR_FIG = os.path.join(BASE, "figuras")
DIR_RES = os.path.join(BASE, "resultados")
for d in (DIR_DATOS, DIR_FIG, DIR_RES):
    os.makedirs(d, exist_ok=True)

SEMILLA = 42
N_REGISTROS = 800

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 160,
                     "axes.titlesize": 11, "axes.labelsize": 9.5,
                     "font.size": 9})

FEATURES = [
    "edad", "años_en_empresa", "salario_mensual", "horas_extra_semana",
    "satisfaccion_laboral", "num_proyectos_año", "distancia_casa_trabajo_km",
    "ultima_evaluacion_desempeño", "capacitaciones_recibidas",
    "tiene_ascenso_ultimos_2_años",
]
OBJETIVO = "renuncia"


class GradientBoostingBalanceado(GradientBoostingClassifier):
    """Gradient Boosting con pesos de clase balanceados.

    sklearn no ofrece `class_weight` para Gradient Boosting, así que se calculan
    pesos inversamente proporcionales a la frecuencia de cada clase. De este
    modo la comparación con los otros dos modelos es justa frente al
    desbalanceo (19,1 % de renuncias).
    """

    def fit(self, X, y, sample_weight=None, **kwargs):
        if sample_weight is None:
            y = np.asarray(y)
            clases, conteos = np.unique(y, return_counts=True)
            pesos = {c: len(y) / (len(clases) * n)
                     for c, n in zip(clases, conteos)}
            sample_weight = np.array([pesos[v] for v in y])
        return super().fit(X, y, sample_weight=sample_weight, **kwargs)


# ===========================================================================
# 1. CREACIÓN DEL DATASET
# ===========================================================================
def generar_dataset(n=N_REGISTROS, semilla=SEMILLA, devolver_prob=False):
    """
    Construye un dataset sintético *con lógica de negocio*, no aleatorio puro.

    Reglas de coherencia implementadas
    ----------------------------------
    R1. La antigüedad es coherente con la edad: el empleado ingresó entre los
        21 y 40 años, por lo que `años_en_empresa` <= `edad` - 18.
    R2. El salario depende de la antigüedad y del desempeño (curva de carrera),
        con ruido salarial realista.
    R3. El desempeño sube con los proyectos y las capacitaciones y baja
        ligeramente con el exceso de horas extra (burnout).
    R4. Los ascensos son más probables con buen desempeño y antigüedad.
    R5. La satisfacción laboral cae con las horas extra y la distancia, y sube
        con ascensos, capacitaciones y un salario competitivo.
    R6. La renuncia se muestrea de una probabilidad logística que depende de:
        baja satisfacción (+), muchas horas extra (+), no haber sido ascendido
        (+), bajo desempeño (+), distancia (+), salario bajo (+), antigüedad (-).
    """
    rng = np.random.default_rng(semilla)

    # --- Variables base -----------------------------------------------------
    edad = rng.integers(22, 61, n)

    # R1: antigüedad coherente con la edad de ingreso
    edad_ingreso = np.clip(rng.normal(26, 3.2, n), 21, 40)
    anios = np.clip(np.round(edad - edad_ingreso), 0, 20).astype(int)
    anios = np.minimum(anios, edad - 18)

    num_proyectos = np.clip(np.round(rng.normal(4.5, 2.0, n)), 1, 10).astype(int)
    capacitaciones = np.clip(rng.poisson(1.8, n), 0, 5)

    # Las horas extra siguen una distribución asimétrica (pocos empleados
    # acumulan muchas horas, como en la realidad).
    horas_extra = np.clip(np.round(rng.gamma(2.0, 3.0, n)), 0, 20).astype(int)

    # R3: desempeño
    desempeno = (0.52 + 0.030 * num_proyectos + 0.028 * capacitaciones
                 - 0.005 * horas_extra + rng.normal(0, 0.13, n))
    desempeno = np.round(np.clip(desempeno, 0.0, 1.0), 2)

    # R2: salario coherente con antigüedad, desempeño y nivel del puesto
    # (junior / analista / senior / especialista), lo que amplía el rango
    # salarial de forma realista.
    factor_puesto = rng.choice([0.85, 1.0, 1.25, 1.55], n,
                               p=[0.30, 0.40, 0.20, 0.10])
    salario = ((620 + 55 * anios + 480 * desempeno) * factor_puesto
               + rng.normal(0, 140, n))
    salario = np.clip(np.round(salario / 10) * 10, 500, 4500)

    distancia = np.clip(np.round(rng.lognormal(3.0, 0.55, n)), 1, 80)

    # R4: ascensos
    p_ascenso = 1 / (1 + np.exp(-(-2.3 + 3.2 * desempeno + 0.07 * anios)))
    ascenso = (rng.random(n) < p_ascenso).astype(int)

    # R5: satisfacción latente -> escala 1-5
    satisf_cont = (3.55 - 0.085 * horas_extra + 0.55 * ascenso
                   + 0.10 * capacitaciones - 0.010 * distancia
                   + 0.00025 * (salario - 1400) + rng.normal(0, 0.65, n))
    satisfaccion = np.clip(np.round(satisf_cont), 1, 5).astype(int)

    # R6: probabilidad de renuncia (modelo logístico latente)
    logit = (-0.65
             + 1.25 * (3 - satisfaccion)          # insatisfacción
             + 0.110 * horas_extra                # sobrecarga
             - 1.45 * ascenso                     # falta de ascenso
             - 2.80 * (desempeno - 0.55)          # bajo desempeño
             + 0.018 * distancia                  # commute
             + 0.080 * (num_proyectos - 5)        # sobrecarga de proyectos
             - 0.250 * capacitaciones             # desarrollo
             + 0.00050 * (1500 - salario)         # salario relativo
             - 0.040 * anios                      # arraigo
             + rng.normal(0, 0.35, n))            # factores no observados
    prob_renuncia = 1 / (1 + np.exp(-logit))
    renuncia = (rng.random(n) < prob_renuncia).astype(int)

    df = pd.DataFrame({
        "edad": edad,
        "años_en_empresa": anios,
        "salario_mensual": salario,
        "horas_extra_semana": horas_extra,
        "satisfaccion_laboral": satisfaccion,
        "num_proyectos_año": num_proyectos,
        "distancia_casa_trabajo_km": distancia,
        "ultima_evaluacion_desempeño": desempeno,
        "capacitaciones_recibidas": capacitaciones,
        "tiene_ascenso_ultimos_2_años": ascenso,
        OBJETIVO: renuncia,
    })
    # Nota: `prob_renuncia` es la probabilidad latente usada para muestrear la
    # etiqueta; NO se guarda como columna para no filtrar la respuesta.
    if devolver_prob:
        return df, prob_renuncia
    return df


def validar_dataset(df):
    """Comprueba que se respeten los rangos y la coherencia declarada."""
    assert df["edad"].between(22, 60).all()
    assert df["años_en_empresa"].between(0, 20).all()
    assert (df["años_en_empresa"] <= df["edad"] - 18).all(), "Antigüedad incoherente"
    assert df["salario_mensual"].between(500, 4500).all()
    assert df["horas_extra_semana"].between(0, 20).all()
    assert df["satisfaccion_laboral"].between(1, 5).all()
    assert df["num_proyectos_año"].between(1, 10).all()
    assert df["distancia_casa_trabajo_km"].between(1, 80).all()
    assert df["ultima_evaluacion_desempeño"].between(0, 1).all()
    assert df["capacitaciones_recibidas"].between(0, 5).all()
    assert df["tiene_ascenso_ultimos_2_años"].isin([0, 1]).all()
    assert df[OBJETIVO].isin([0, 1]).all()
    print("[OK] Validación de rangos y coherencia superada.")


# ===========================================================================
# 2. ANÁLISIS EXPLORATORIO (EDA)
# ===========================================================================
def analisis_exploratorio(df):
    """Estadísticas, correlaciones, balance de clases y boxplots."""
    resultados = {}

    # --- 2.1 Estadísticas descriptivas completas ---------------------------
    desc = df[FEATURES + [OBJETIVO]].describe(
        percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]).T
    desc["rango"] = desc["max"] - desc["min"]
    desc.to_csv(os.path.join(DIR_RES, "estadisticas_descriptivas.csv"),
                encoding="utf-8-sig")
    print("\n--- Estadísticas descriptivas ---")
    print(desc[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(2))
    resultados["estadisticas"] = desc.round(3).reset_index().rename(
        columns={"index": "variable"}).to_dict(orient="records")

    # --- 2.2 Heatmap de correlación ---------------------------------------
    corr = df[FEATURES + [OBJETIVO]].corr()
    plt.figure(figsize=(9.2, 7.4))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, square=True,
                annot_kws={"size": 7}, cbar_kws={"shrink": 0.8})
    plt.title("Matriz de correlación de Pearson")
    plt.xticks(rotation=45, ha="right", fontsize=7.5)
    plt.yticks(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "02_heatmap_correlacion.png"))
    plt.close()

    corr_objetivo = corr[OBJETIVO].drop(OBJETIVO).sort_values(key=np.abs,
                                                             ascending=False)
    top3 = corr_objetivo.head(3)
    resultados["correlaciones_objetivo"] = corr_objetivo.round(4).to_dict()
    resultados["top3_correlaciones"] = [
        {"variable": v, "correlacion": round(float(c), 4)} for v, c in top3.items()]
    print("\n--- Top 3 correlaciones con renuncia ---")
    print(top3.round(3))

    plt.figure(figsize=(7.2, 3.4))
    colores = ["#B45309" if v > 0 else "#1E7145" for v in corr_objetivo.values]
    plt.barh(corr_objetivo.index[::-1], corr_objetivo.values[::-1],
             color=colores[::-1])
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Correlación de Pearson con 'renuncia'")
    plt.title("Correlación de cada variable con la renuncia")
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "03_correlacion_objetivo.png"))
    plt.close()

    # --- 2.3 Distribución de la variable objetivo -------------------------
    conteo = df[OBJETIVO].value_counts().sort_index()
    porcentaje = (conteo / len(df) * 100).round(1)
    resultados["balance_clases"] = {
        "se_queda": int(conteo.get(0, 0)),
        "renuncia": int(conteo.get(1, 0)),
        "porcentaje_renuncia": float(porcentaje.get(1, 0)),
        "ratio_desbalance": round(float(conteo.get(0, 1) / max(conteo.get(1, 1), 1)), 2),
    }
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    barras = ax.bar(["Se queda (0)", "Renuncia (1)"], conteo.values,
                    color=["#2E5496", "#B45309"], width=0.55)
    for barra, c, p in zip(barras, conteo.values, porcentaje.values):
        ax.text(barra.get_x() + barra.get_width() / 2, barra.get_height() + 4,
                f"{c} ({p}%)", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("Número de empleados")
    ax.set_title("Distribución de la variable objetivo")
    ax.set_ylim(0, max(conteo.values) * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "01_distribucion_renuncia.png"))
    plt.close()
    print(f"\nBalance de clases: {resultados['balance_clases']}")

    # --- 2.4 Boxplots por renuncia ----------------------------------------
    fig, ejes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    sns.boxplot(data=df, x=OBJETIVO, y="salario_mensual", hue=OBJETIVO,
                palette=["#2E5496", "#B45309"], legend=False, ax=ejes[0])
    ejes[0].set_title("Salario mensual según renuncia")
    ejes[0].set_xlabel("Renuncia (0 = se queda, 1 = renunció)")
    ejes[0].set_ylabel("Salario mensual (USD)")

    sns.boxplot(data=df, x=OBJETIVO, y="satisfaccion_laboral", hue=OBJETIVO,
                palette=["#2E5496", "#B45309"], legend=False, ax=ejes[1])
    ejes[1].set_title("Satisfacción laboral según renuncia")
    ejes[1].set_xlabel("Renuncia (0 = se queda, 1 = renunció)")
    ejes[1].set_ylabel("Satisfacción (1-5)")
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "04_boxplots.png"))
    plt.close()

    medias = df.groupby(OBJETIVO)[["salario_mensual", "satisfaccion_laboral",
                                   "horas_extra_semana",
                                   "ultima_evaluacion_desempeño"]].mean().round(2)
    resultados["medias_por_clase"] = medias.to_dict(orient="index")
    print("\n--- Medias por clase ---")
    print(medias)
    return resultados


# ===========================================================================
# 3. MODELADO
# ===========================================================================
def crear_modelos():
    """Tres algoritmos supervisados. El escalado va dentro del Pipeline para
    ajustarlo únicamente con el conjunto de entrenamiento (sin fuga de datos)."""
    return {
        "Regresión Logística": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                       random_state=SEMILLA)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=3, min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=SEMILLA, n_jobs=-1)),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingBalanceado(
                n_estimators=200, learning_rate=0.05, max_depth=3,
                subsample=0.9, random_state=SEMILLA)),
        ]),
    }


def evaluar(nombre, modelo, X_test, y_test):
    """Calcula las 5 métricas pedidas y devuelve predicciones y probabilidades."""
    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]
    metricas = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "auc_roc": round(float(roc_auc_score(y_test, y_prob)), 4),
    }
    print(f"  {nombre:22s} " + "  ".join(f"{k}={v:.3f}" for k, v in metricas.items()))
    return metricas, y_pred, y_prob


def modelado(df):
    """Entrena y evalúa los 3 modelos, y genera sus gráficos."""
    X = df[FEATURES]
    y = df[OBJETIVO]

    # 80/20 estratificado: mantiene la proporción de renuncias en ambos sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEMILLA, stratify=y)
    print(f"\nEntrenamiento: {len(X_train)} | Prueba: {len(X_test)}")

    modelos = crear_modelos()
    metricas, predicciones, probabilidades = {}, {}, {}
    print("\n--- Métricas sobre el conjunto de prueba ---")
    for nombre, modelo in modelos.items():
        modelo.fit(X_train, y_train)
        metricas[nombre], predicciones[nombre], probabilidades[nombre] = evaluar(
            nombre, modelo, X_test, y_test)

    # --- 9. Curvas ROC comparadas ----------------------------------------
    plt.figure(figsize=(5.8, 4.7))
    colores = {"Regresión Logística": "#2E5496", "Random Forest": "#1E7145",
               "Gradient Boosting": "#B45309"}
    for nombre in modelos:
        fpr, tpr, _ = roc_curve(y_test, probabilidades[nombre])
        plt.plot(fpr, tpr, label=f"{nombre} (AUC = {metricas[nombre]['auc_roc']:.3f})",
                 color=colores[nombre], linewidth=2)
    plt.plot([0, 1], [0, 1], "--", color="gray", linewidth=1,
             label="Azar (AUC = 0.500)")
    plt.xlabel("Tasa de falsos positivos (1 - especificidad)")
    plt.ylabel("Tasa de verdaderos positivos (recall)")
    plt.title("Curvas ROC de los tres modelos")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "05_curvas_roc.png"))
    plt.close()

    # --- 10. Matrices de confusión ---------------------------------------
    fig, ejes = plt.subplots(1, 3, figsize=(12.2, 3.3))
    for eje, nombre in zip(ejes, modelos):
        cm = confusion_matrix(y_test, predicciones[nombre])
        ConfusionMatrixDisplay(cm, display_labels=["Se queda", "Renuncia"]).plot(
            ax=eje, cmap="Blues", colorbar=False, values_format="d")
        eje.set_title(nombre, fontsize=11)
        eje.tick_params(labelsize=8.5)
        for texto in eje.texts:
            texto.set_fontsize(11)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "06_matrices_confusion.png"))
    plt.close()

    # --- 11. Importancia de variables (RF y GB) --------------------------
    importancias = {}
    fig, ejes = plt.subplots(1, 2, figsize=(12.4, 4.2))
    for eje, nombre in zip(ejes, ["Random Forest", "Gradient Boosting"]):
        clf = modelos[nombre].named_steps["clf"]
        imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values()
        importancias[nombre] = imp.round(4).to_dict()
        eje.barh(imp.index, imp.values, color="#2E5496")
        eje.set_title(f"Importancia de variables — {nombre}")
        eje.set_xlabel("Importancia relativa")
        eje.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "07_feature_importance.png"))
    plt.close()

    print("\n--- Importancia de variables (Random Forest) ---")
    print(pd.Series(importancias["Random Forest"]).sort_values(ascending=False).round(3))

    # Reporte de clasificación detallado del mejor modelo por F1
    mejor = max(metricas, key=lambda k: metricas[k]["f1"])
    reporte = classification_report(y_test, predicciones[mejor],
                                    target_names=["Se queda", "Renuncia"],
                                    zero_division=0)
    with open(os.path.join(DIR_RES, "classification_report_mejor_modelo.txt"),
              "w", encoding="utf-8") as f:
        f.write(f"Mejor modelo: {mejor}\n\n{reporte}")
    print(f"\nMejor modelo por F1: {mejor}")

    predicciones_df = pd.DataFrame({
        "y_real": y_test.values,
        **{f"pred_{n}": predicciones[n] for n in modelos},
        **{f"prob_{n}": np.round(probabilidades[n], 4) for n in modelos},
    })
    predicciones_df.to_csv(os.path.join(DIR_RES, "predicciones_test.csv"),
                           index=False, encoding="utf-8-sig")

    return {
        "metricas": metricas,
        "importancias": importancias,
        "mejor_modelo": mejor,
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "modelos": modelos,
        "y_prob": probabilidades,
        "tamano_train": int(len(X_train)),
        "tamano_test": int(len(X_test)),
    }


# ===========================================================================
# 4. CROSS-VALIDATION Y OPTIMIZACIÓN
# ===========================================================================
def optimizar(info):
    """k-fold (k=5) + GridSearchCV sobre el mejor modelo."""
    X_train, y_train = info["X_train"], info["y_train"]
    nombre = info["mejor_modelo"]
    modelo_base = info["modelos"][nombre]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    scores = cross_val_score(modelo_base, X_train, y_train, cv=cv,
                             scoring="f1", n_jobs=-1)
    resumen_cv = {
        "modelo": nombre,
        "f1_por_fold": [round(float(s), 4) for s in scores],
        "media": round(float(scores.mean()), 4),
        "std": round(float(scores.std()), 4),
        "k": 5,
    }
    print("\n--- Cross-validation (k=5) sobre entrenamiento ---")
    print(f"F1 por fold: {np.round(scores, 3)} | media={scores.mean():.3f} "
          f"± {scores.std():.3f}")

    # Rejilla con al menos 3 hiperparámetros
    if nombre == "Random Forest":
        rejilla = {
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [3, 5, 7, None],
            "clf__min_samples_leaf": [1, 3, 5],
            "clf__max_features": ["sqrt", None],
        }
    elif nombre == "Gradient Boosting":
        rejilla = {
            "clf__n_estimators": [100, 200, 300],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__max_depth": [2, 3, 4],
            "clf__subsample": [0.8, 1.0],
        }
    else:
        rejilla = {
            "clf__C": [0.01, 0.1, 1.0, 10.0],
            "clf__class_weight": [None, "balanced"],
            "clf__fit_intercept": [True, False],
        }

    busqueda = GridSearchCV(modelo_base, rejilla, cv=cv, scoring="f1",
                            n_jobs=-1, refit=True, return_train_score=False)
    busqueda.fit(X_train, y_train)
    print(f"Mejor F1 CV: {busqueda.best_score_:.3f} | params: {busqueda.best_params_}")

    # Evaluación del modelo optimizado en el conjunto de prueba
    metricas_opt, _, prob_opt = evaluar(nombre, busqueda.best_estimator_,
                                        info["X_test"], info["y_test"])
    metricas_base = info["metricas"][nombre]

    comparacion = []
    for metrica in ["accuracy", "precision", "recall", "f1", "auc_roc"]:
        comparacion.append({
            "metrica": metrica,
            "base": metricas_base[metrica],
            "optimizado": metricas_opt[metrica],
            "delta": round(metricas_opt[metrica] - metricas_base[metrica], 4),
        })

    # Tabla de los mejores 10 conjuntos de hiperparámetros
    res_cv = pd.DataFrame(busqueda.cv_results_)
    cols = [c for c in res_cv.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score", "rank_test_score"]
    top10 = (res_cv[cols].sort_values("rank_test_score").head(10)
             .round(4).to_dict(orient="records"))

    # Impacto de cada hiperparámetro: rango de F1 medio entre sus valores
    impactos = []
    for col in [c for c in res_cv.columns if c.startswith("param_")]:
        medias = res_cv.groupby(col)["mean_test_score"].mean()
        impactos.append({
            "hiperparametro": col.replace("param_clf__", ""),
            "rango_f1": round(float(medias.max() - medias.min()), 4),
            "mejor_valor": str(medias.idxmax()),
            "mejor_media": round(float(medias.max()), 4),
        })
    impactos.sort(key=lambda x: -x["rango_f1"])

    # Gráfico: base vs optimizado + top de la rejilla
    fig, ejes = plt.subplots(1, 2, figsize=(12.6, 4.2))
    etiquetas = ["Accuracy", "Precisión", "Recall", "F1", "AUC-ROC"]
    x = np.arange(len(etiquetas))
    ancho = 0.36
    ejes[0].bar(x - ancho / 2, [m["base"] for m in comparacion], ancho,
                label="Base", color="#8FAADC")
    ejes[0].bar(x + ancho / 2, [m["optimizado"] for m in comparacion], ancho,
                label="Optimizado", color="#1F3864")
    ejes[0].set_xticks(x, etiquetas, fontsize=8)
    ejes[0].set_ylim(0, 1.05)
    ejes[0].set_title(f"Modelo base vs optimizado ({nombre})")
    ejes[0].legend(fontsize=8)
    for i, m in enumerate(comparacion):
        ejes[0].text(i + ancho / 2, m["optimizado"] + 0.02,
                     f"{m['optimizado']:.2f}", ha="center", fontsize=7)

    top_graf = res_cv.sort_values("mean_test_score", ascending=False).head(12)
    etiquetas_top = [
        ", ".join(f"{k.replace('param_clf__', '')}={r[k]}"
                  for k in res_cv.columns if k.startswith("param_"))
        for _, r in top_graf.iterrows()
    ]
    ejes[1].barh(range(len(top_graf))[::-1], top_graf["mean_test_score"],
                 color="#1E7145")
    ejes[1].set_yticks(range(len(top_graf))[::-1], etiquetas_top, fontsize=6.5)
    ejes[1].set_xlabel("F1 medio en validación cruzada")
    ejes[1].set_title("Top 12 combinaciones de GridSearchCV")
    ejes[1].set_xlim(max(0, top_graf["mean_test_score"].min() - 0.05), 1.0)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "08_cv_y_optimizacion.png"))
    plt.close()

    return {
        "cv": resumen_cv,
        "rejilla": {k: [str(v) for v in vals] for k, vals in rejilla.items()},
        "n_combinaciones": int(len(res_cv)),
        "mejores_parametros": {k: str(v) for k, v in busqueda.best_params_.items()},
        "mejor_f1_cv": round(float(busqueda.best_score_), 4),
        "metricas_optimizado": metricas_opt,
        "comparacion": comparacion,
        "top10": top10,
        "impacto_hiperparametros": impactos,
        "prob_optimizado": np.round(prob_opt, 4).tolist(),
    }


# ===========================================================================
# EJECUCIÓN PRINCIPAL
# ===========================================================================
def main():
    print("=" * 72)
    print("TAREA 1 — APRENDIZAJE SUPERVISADO: PREDICCIÓN DE RENUNCIA")
    print("=" * 72)

    # 1. Dataset
    df = generar_dataset()
    validar_dataset(df)
    df.to_csv(os.path.join(DIR_DATOS, "empleados.csv"), index=False,
              encoding="utf-8-sig")
    print(f"[OK] Dataset guardado: {len(df)} registros, "
          f"{df[OBJETIVO].mean() * 100:.1f}% renuncias")

    # 2. EDA
    res_eda = analisis_exploratorio(df)

    # 3. Modelado
    info = modelado(df)

    # 4. CV + optimización
    res_opt = optimizar(info)

    # 5. Guardar resultados agregados para el informe
    resultados = {
        "n_registros": int(len(df)),
        "n_features": len(FEATURES),
        "features": FEATURES,
        "eda": res_eda,
        "modelado": {
            "metricas": info["metricas"],
            "importancias": info["importancias"],
            "mejor_modelo": info["mejor_modelo"],
            "tamano_train": info["tamano_train"],
            "tamano_test": info["tamano_test"],
        },
        "optimizacion": res_opt,
    }
    with open(os.path.join(DIR_RES, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)

    # Tabla comparativa de modelos en CSV
    tabla = pd.DataFrame(info["metricas"]).T
    tabla.index.name = "modelo"
    tabla.to_csv(os.path.join(DIR_RES, "metricas_modelos.csv"),
                 encoding="utf-8-sig")
    pd.DataFrame(res_opt["comparacion"]).to_csv(
        os.path.join(DIR_RES, "base_vs_optimizado.csv"), index=False,
        encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print("PROCESO COMPLETADO. Figuras en:", DIR_FIG)
    print("=" * 72)


if __name__ == "__main__":
    main()
