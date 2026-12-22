"""Contrato de entrada/salida del servicio de predicción.

Lo comparten la API (valida la entrada y la respuesta) y la interfaz Streamlit
(valida la respuesta recibida). Solo depende de Pydantic: la UI no necesita
importar scikit-learn ni cargar el modelo.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Paciente(BaseModel):
    """Una fila de entrada: las trece features clínicas del modelo."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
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
            ]
        },
    )

    # Features del paciente que se usarán como entrada del modelo
    # Numéricas
    age: int = Field(ge=1, le=120, description="Edad en años")
    trestbps: int = Field(
        ge=50, le=250, description="Presión arterial en reposo (mm Hg)"
    )
    chol: int = Field(ge=50, le=700, description="Colesterol sérico (mg/dl)")
    thalach: int = Field(
        ge=50, le=250, description="Frecuencia cardiaca máxima alcanzada"
    )
    oldpeak: float = Field(
        ge=0,
        le=10,
        allow_inf_nan=False,
        description="Depresión del ST inducida por ejercicio respecto al reposo",
    )
    ca: int = Field(
        ge=0, le=3, description="Nº de vasos principales coloreados por fluoroscopia"
    )
    # Categóricas
    sex: Literal[0, 1] = Field(description="0 = mujer, 1 = hombre")
    cp: Literal[1, 2, 3, 4] = Field(
        description="Tipo de dolor torácico: 1 típica, 2 atípica, "
        "3 no anginoso, 4 asintomático"
    )
    fbs: Literal[0, 1] = Field(description="Glucemia en ayunas > 120 mg/dl")
    restecg: Literal[0, 1, 2] = Field(
        description="ECG en reposo: 0 normal, 1 anomalía ST-T, 2 hipertrofia VI"
    )
    exang: Literal[0, 1] = Field(description="Angina inducida por ejercicio")
    slope: Literal[1, 2, 3] = Field(
        description="Pendiente del ST en esfuerzo: 1 ascendente, 2 plana, "
        "3 descendente"
    )
    thal: Literal[3.0, 6.0, 7.0] = Field(
        description="Talasemia: 3 normal, 6 defecto fijo, 7 defecto reversible"
    )


class Prediccion(BaseModel):
    """Respuesta de POST /predict."""

    target: Literal[0, 1]
    probabilidad: float = Field(ge=0, le=1, allow_inf_nan=False)
    umbral: float = Field(ge=0, le=1, allow_inf_nan=False)
    model_version: int = Field(ge=1)
