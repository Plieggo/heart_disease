"""Tests de ejemplo (bonus, no obligatorios).

Ejecutar desde la raíz del proyecto:

    uv run --group dev pytest
"""

import pandas as pd
import pytest
from pydantic import ValidationError

from mlops_course.config import load_config, resolve_path
from mlops_course.data import CATEGORIAS, CATEGORICAS, FEATURES, TARGET
from mlops_course.models import build_estimator, build_pipeline
from mlops_course.predict import predict_df
from mlops_course.schemas import Paciente, Prediccion

EJEMPLO = {
    "age": 59,
    "trestbps": 138,
    "chol": 271,
    "thalach": 182,
    "oldpeak": 0.0,
    "ca": 0,
    "sex": 1,
    "cp": 4,
    "fbs": 0,
    "restecg": 2,
    "exang": 0,
    "slope": 1,
    "thal": 3.0,
}


@pytest.fixture
def datos_pequenos() -> pd.DataFrame:
    filas = []
    for i in range(40):
        filas.append(
            {
                "age": 35 + i,
                "trestbps": 110 + i,
                "chol": 200 + 2 * i,
                "thalach": 180 - i,
                "oldpeak": i / 10,
                "ca": i % 4,
                **{c: CATEGORIAS[c][i % len(CATEGORIAS[c])] for c in CATEGORICAS},
                TARGET: int(i >= 20),
            }
        )
    return pd.DataFrame(filas)


def test_configuracion_dev_sin_rutas_absolutas():
    cfg = load_config("dev")
    assert cfg["entorno"] == "dev"
    assert not cfg["datos"]["ruta"].startswith("/")
    assert resolve_path(cfg["datos"]["ruta"]).exists()


def test_factory_rechaza_tipos_desconocidos():
    with pytest.raises(ValueError, match="no soportado"):
        build_estimator("modelo_inventado")


def test_pipeline_devuelve_probabilidad_y_clase(datos_pequenos):
    model = build_pipeline("regresion_logistica", {"max_iter": 500})
    model.fit(datos_pequenos[FEATURES], datos_pequenos["target"])
    resultado = predict_df(model, datos_pequenos, 0.5)
    assert list(resultado.columns) == ["probabilidad", "target"]
    assert len(resultado) == len(datos_pequenos)
    assert resultado["probabilidad"].between(0, 1).all()
    assert set(resultado["target"]) <= {0, 1}


def test_pipeline_tolera_categorias_nuevas(datos_pequenos):
    model = build_pipeline("regresion_logistica", {"max_iter": 500})
    model.fit(datos_pequenos[FEATURES], datos_pequenos["target"])
    nueva = datos_pequenos.head(1).assign(thal=5.0)
    assert predict_df(model, nueva, 0.5).shape == (1, 2)


def test_contrato_de_entrada_acepta_el_ejemplo():
    assert Paciente(**EJEMPLO).age == 59


@pytest.mark.parametrize(
    "cambio",
    [
        {"age": 150},
        {"chol": -1},
        {"oldpeak": float("nan")},
        {"cp": 5},
        {"thal": 4.0},
        {"campo_extra": 1},
    ],
)
def test_contrato_de_entrada_rechaza_valores_invalidos(cambio):
    with pytest.raises(ValidationError):
        Paciente(**(EJEMPLO | cambio))


def test_contrato_de_salida():
    Prediccion(target=1, probabilidad=0.7, umbral=0.5, model_version=3)
    with pytest.raises(ValidationError):
        Prediccion(target=1, probabilidad=1.7, umbral=0.5, model_version=3)
