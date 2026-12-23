"""Monitorización: ventanas de datos con drift controlado, informe Evidently y
comparación del modelo actual frente a un candidato.

Uso (desde la raíz del proyecto, con el modelo ya entrenado):

    uv run python -m mlops_course.monitoring simular --escenario covariables
    uv run python -m mlops_course.monitoring informe
    uv run python -m mlops_course.monitoring comparar

Escenarios de `simular` (todos con semilla fija):
- estable:     muestra aleatoria de test -> no debería haber drift relevante.
- covariables: remuestreo sesgado hacia pacientes de más edad, con dolor
               torácico asintomático (cp=4) y angina inducida por ejercicio
               (exang=1). Cambia P(X) pero NO la relación real X -> Y.
- concepto:    mismas features que `estable`, pero cambia la etiqueta en un
               segmento (pacientes con dolor no anginoso, cp=3, que ahora sí
               tienen enfermedad). Cambia P(Y|X) sin que los histogramas de
               features lo muestren.
"""

import argparse

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from mlops_course.config import load_config, resolve_path
from mlops_course.data import (
    CATEGORICAS,
    FEATURES,
    NUMERICAS,
    TARGET,
    load_data,
    split_data,
    x_y,
)
from mlops_course.models import build_pipeline
from mlops_course.predict import load_model, predict_df
from mlops_course.train import evaluate, parametros_modelo

# El test solo tiene unos 60 pacientes: una ventana mucho mayor repetiría tanto
# las mismas filas que podría aparecer drift incluso en el escenario estable.
TAMANO_VENTANA = 150
MARGEN_PROMOCION = 0.01  # mejora mínima de ROC AUC para promover un candidato


def _particiones(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = load_data(resolve_path(cfg["datos"]["ruta"]))
    return split_data(
        df, cfg["datos"]["test_size"], cfg["datos"]["val_size"], cfg["semilla"]
    )


def simular_ventana(test: pd.DataFrame, escenario: str, semilla: int) -> pd.DataFrame:
    """Construye una ventana actual de tamaño fijo a partir de `test`.

    El remuestreo con reemplazo permite crear una ventana del tamaño configurado
    aunque `test` tenga menos filas. La semilla fija hace reproducible tanto la
    selección de filas como el cambio de etiquetas del escenario `concepto`.

    Args:
        test: Partición de test con features y target.
        escenario: `estable`, `covariables` o `concepto`.
        semilla: Semilla para las operaciones aleatorias.

    Returns:
        Copia remuestreada con índice consecutivo y, en el escenario `concepto`,
        posiblemente algunas etiquetas modificadas.

    Raises:
        ValueError: Si `escenario` no es uno de los valores admitidos.
    """
    rng = np.random.default_rng(semilla)

    if escenario in ("estable", "concepto"):
        ventana = test.sample(TAMANO_VENTANA, replace=True, random_state=semilla)
    elif escenario == "covariables":
        # Los pesos multiplicativos hacen más probable seleccionar filas que
        # cumplan varios criterios; no se alteran sus features ni sus etiquetas.
        pesos = (
            (test["age"] / test["age"].mean()) ** 4
            * np.where(test["cp"] == 4, 2.0, 1.0)
            * np.where(test["exang"] == 1, 2.0, 1.0)
        )
        ventana = test.sample(
            TAMANO_VENTANA, replace=True, weights=pesos, random_state=semilla
        )
    else:
        raise ValueError(f"Escenario desconocido: {escenario}")

    ventana = ventana.reset_index(drop=True)
    if escenario == "concepto":
        # Simula que cambia P(Y|X) para parte del segmento bianual, sin cambiar X.
        # anginoso (cp=3), sin cambiar X.
        segmento = ventana["cp"] == 3
        cambia = segmento & (rng.random(len(ventana)) < 0.4)
        ventana.loc[cambia, TARGET] = 1
    return ventana


def con_predicciones(model, df: pd.DataFrame, umbral: float) -> pd.DataFrame:
    """Añade al DataFrame la probabilidad predicha de enfermedad cardíaca.

    Vigilar esta columna permite observar cambios en las salidas del modelo
    (prediction drift), además de comparar las distribuciones de entrada.

    Args:
        model: Modelo ya entrenado, compatible con `predict_df`.
        df: Datos que contienen las features requeridas por el modelo.
        umbral: Umbral de decisión configurado para la predicción.

    Returns:
        Copia de `df` con la columna `probabilidad`.
    """
    return df.assign(probabilidad=predict_df(model, df, umbral)["probabilidad"])


def informe_drift(referencia: pd.DataFrame, actual: pd.DataFrame, salida) -> dict:
    """Compara referencia y ventana actual y guarda el informe de Evidently.

    Se analizan las features y la probabilidad predicha, no el target. En el
    resumen, un p-valor bajo su umbral indica drift; para las métricas de
    distancia, un valor por encima del umbral indica drift.

    Args:
        referencia: Datos de referencia con features y `probabilidad`.
        actual: Datos actuales con las mismas columnas.
        salida: Ruta de destino del informe HTML.

    Returns:
        Diccionario indexado por columna. Cada valor contiene el método, el
        resultado redondeado, el umbral aplicado y el indicador booleano
        `drift`.
    """
    definicion = DataDefinition(
        numerical_columns=[*NUMERICAS, "probabilidad"],
        categorical_columns=CATEGORICAS,
    )
    columnas = [*FEATURES, "probabilidad"]
    ref = Dataset.from_pandas(referencia[columnas], data_definition=definicion)
    act = Dataset.from_pandas(actual[columnas], data_definition=definicion)
    snapshot = Report([DataDriftPreset()]).run(current_data=act, reference_data=ref)
    salida.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(salida))
    print(f"Informe guardado en {salida}")

    resumen = {}
    for metrica in snapshot.dict()["metrics"]:
        config = metrica["config"]
        if metrica["metric_name"].startswith("ValueDrift("):
            metodo, umbral, valor = (
                config["method"],
                config["threshold"],
                metrica["value"],
            )
            # El sentido de la comparación depende del tipo de estadístico:
            # p-valor pequeño o distancia grande son evidencia de drift.
            drift = valor < umbral if "p_value" in metodo else valor > umbral
            resumen[config["column"]] = {
                "metodo": metodo,
                "valor": round(float(valor), 4),
                "umbral": umbral,
                "drift": bool(drift),
            }
    return resumen


def comparar_modelos(cfg: dict, train: pd.DataFrame, actual: pd.DataFrame) -> dict:
    """Evalúa un candidato frente al modelo actual con una ventana etiquetada.

    Una mitad de la ventana actual se trata como si sus etiquetas ya estuvieran
    disponibles y se añade a `train` para ajustar el candidato. La mitad
    restante se reserva para comparar ambos modelos sobre las mismas filas.
    Este ejemplo presupone que el target de `actual` está disponible; en un
    sistema real habría que esperar a que maduren las etiquetas.

    La decisión de promoción es solo una regla didáctica: el candidato debe
    mejorar ROC AUC al menos `MARGEN_PROMOCION` y no reducir F1. No despliega ni
    guarda automáticamente el candidato.

    Args:
        cfg: Configuración de modelo, umbral y semilla.
        train: Datos de entrenamiento originales.
        actual: Ventana actual con features y etiquetas.

    Returns:
        Diccionario con la versión del modelo actual, métricas de ambos modelos,
        la diferencia de ROC AUC y la decisión propuesta.
    """
    umbral = cfg["modelo"]["umbral"]
    actual_model, metadatos = load_model(cfg)

    maduras = actual.sample(frac=0.5, random_state=cfg["semilla"])
    evaluacion = actual.drop(maduras.index)

    # El pipeline incluye el preprocesamiento, que se ajusta junto con el
    # clasificador usando solo train más las filas maduras.
    candidato = build_pipeline(cfg["modelo"]["tipo"], parametros_modelo(cfg))
    candidato.fit(*x_y(pd.concat([train, maduras])))

    # Los dos modelos se miden en la misma partición y con el mismo umbral.
    m_actual = evaluate(actual_model, *x_y(evaluacion), umbral)
    m_candidato = evaluate(candidato, *x_y(evaluacion), umbral)
    mejora = m_candidato["roc_auc"] - m_actual["roc_auc"]
    promover = mejora >= MARGEN_PROMOCION and m_candidato["f1"] >= m_actual["f1"]
    return {
        "version_actual": metadatos["model_version"],
        "actual": m_actual,
        "candidato": m_candidato,
        "mejora_roc_auc": mejora,
        "decision": "promover candidato" if promover else "mantener modelo actual",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitorización y drift")
    parser.add_argument("accion", choices=["simular", "informe", "comparar"])
    parser.add_argument(
        "--escenario",
        default="covariables",
        choices=["estable", "covariables", "concepto"],
    )
    parser.add_argument("--entorno", default=None)
    args = parser.parse_args()

    cfg = load_config(args.entorno)
    mon = cfg["monitorizacion"]
    ruta_ref, ruta_act = resolve_path(mon["referencia"]), resolve_path(mon["actual"])
    train, _, test = _particiones(cfg)

    if args.accion == "simular":
        ruta_ref.parent.mkdir(parents=True, exist_ok=True)
        train.to_csv(ruta_ref, index=False)
        ventana = simular_ventana(test, args.escenario, cfg["semilla"])
        ventana.to_csv(ruta_act, index=False)
        print(f"Referencia (train): {len(train)} filas -> {ruta_ref}")
        print(f"Ventana actual ({args.escenario}): {len(ventana)} filas -> {ruta_act}")
        print(
            f"Prevalencia de enfermedad observada: ref {train[TARGET].mean():.3f}"
            f" | actual {ventana[TARGET].mean():.3f}"
        )

    elif args.accion == "informe":
        model, metadatos = load_model(cfg)
        umbral = cfg["modelo"]["umbral"]
        referencia = con_predicciones(model, pd.read_csv(ruta_ref), umbral)
        actual = con_predicciones(model, pd.read_csv(ruta_act), umbral)
        resumen = informe_drift(referencia, actual, resolve_path(mon["informe"]))
        print(f"Modelo {metadatos['model_version']} · drift por columna:")
        for columna, r in resumen.items():
            marca = "DRIFT" if r["drift"] else "ok"
            print(
                f"  {columna:<18} {marca:<5} {r['valor']:.4f}"
                f" (umbral {r['umbral']}, {r['metodo']})"
            )
        print(
            f"Media de probabilidad predicha: ref {referencia.probabilidad.mean():.3f}"
            f" | actual {actual.probabilidad.mean():.3f}"
        )

    else:
        r = comparar_modelos(cfg, train, pd.read_csv(ruta_act))
        print(
            f"Modelo actual (versión {r['version_actual']}) vs candidato, mismos datos:"
        )
        for nombre in ("roc_auc", "f1", "recall", "precision"):
            print(
                f"  {nombre}: actual {r['actual'][nombre]:.4f}"
                f" | candidato {r['candidato'][nombre]:.4f}"
            )
        print(f"Decisión propuesta: {r['decision']}")
        print(f"Mejora de ROC AUC del candidato: {r['mejora_roc_auc']:+.4f}")


if __name__ == "__main__":
    main()
