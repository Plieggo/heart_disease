"""Interfaz Streamlit: formulario que consume la API por HTTP.

La UI NO carga el modelo ni calcula predicciones: envía la fila a POST /predict
y muestra lo que devuelve la API (probabilidad, clase, umbral y versión).

Arranque (con la API ya levantada, en otra terminal):

    uv run streamlit run src/mlops_course/ui.py --server.address 127.0.0.1 \
        --server.port 8501

`API_URL` permite apuntar a otra dirección (por defecto http://127.0.0.1:8000).
"""

import os

import requests
import streamlit as st
from pydantic import ValidationError

from mlops_course.schemas import Prediccion

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = (3, 15)  # (conexión, lectura) en segundos

# Etiquetas legibles para las categóricas (valor que se envía -> texto mostrado).
# Los valores deben coincidir con los Literal de Paciente en schemas.py.
SEXO = {0: "Mujer", 1: "Hombre"}
SI_NO = {0: "No", 1: "Sí"}
DOLOR_TORACICO = {
    1: "Angina típica",
    2: "Angina atípica",
    3: "Dolor no anginoso",
    4: "Asintomático",
}
ECG_REPOSO = {0: "Normal", 1: "Anomalía ST-T", 2: "Hipertrofia ventricular izq."}
PENDIENTE_ST = {1: "Ascendente", 2: "Plana", 3: "Descendente"}
TALASEMIA = {3.0: "Normal", 6.0: "Defecto fijo", 7.0: "Defecto reversible"}

def selector(etiqueta: str, opciones: dict, indice: int = 0):
    """Selectbox que devuelve el código del modelo y muestra el texto legible."""
    return st.selectbox(
        etiqueta, list(opciones), index=indice, format_func=opciones.__getitem__
    )

st.set_page_config(page_title="Predicción de enfermedad cardíaca", page_icon="🫀")
st.title("Predicción de enfermedad cardíaca")
st.caption(f"API: {API_URL}")

# st.form evita llamar a la API con cada cambio de widget: solo al pulsar el botón.
with st.form("paciente"):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Datos numéricos")
        age = st.number_input("Edad (años)", min_value=1, max_value=120, value=59)
        trestbps = st.number_input(
            "Presión arterial en reposo (mm Hg)", min_value=50, max_value=250, value=138
        )
        chol = st.number_input(
            "Colesterol sérico (mg/dl)", min_value=50, max_value=700, value=271
        )
        thalach = st.number_input(
            "Frecuencia cardiaca máxima", min_value=50, max_value=250, value=182
        )
        oldpeak = st.number_input(
            "Depresión ST (oldpeak)",
            min_value=0.0,
            max_value=10.0,
            value=0.0,
            step=0.1,
        )
        ca = st.number_input(
            "Vasos coloreados por fluoroscopia", min_value=0, max_value=3, value=0
        )

    with col2:
        st.subheader("Datos categóricos")
        sex = selector("Sexo", SEXO, indice=1)
        cp = selector("Tipo de dolor torácico", DOLOR_TORACICO, indice=3)
        fbs = selector("Glucemia en ayunas > 120 mg/dl", SI_NO)
        restecg = selector("ECG en reposo", ECG_REPOSO, indice=2)
        exang = selector("Angina inducida por ejercicio", SI_NO)
        slope = selector("Pendiente del ST en esfuerzo", PENDIENTE_ST)
        thal = selector("Talasemia", TALASEMIA)

    enviado = st.form_submit_button("Predecir")

if enviado:
    payload = {
        "age": int(age),
        "trestbps": int(trestbps),
        "chol": int(chol),
        "thalach": int(thalach),
        "oldpeak": float(oldpeak),
        "ca": int(ca),
        "sex": int(sex),
        "cp": int(cp),
        "fbs": int(fbs),
        "restecg": int(restecg),
        "exang": int(exang),
        "slope": int(slope),
        "thal": float(thal),
    }
    # Llamamos a la API y manejamos posibles errores de conexión o tiempo de espera.
    response = None

    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=TIMEOUT)
        response.raise_for_status()

    # Capturamos errores de conexión y tiempo de espera por separado.
    except requests.Timeout:
        st.error("La API tardó demasiado. No se obtuvo una predicción.")
    except requests.ConnectionError:
        st.error("No se puede conectar con la API. Comprueba API_URL y el servicio.")
    except requests.HTTPError:
        # p. ej. 422 si la entrada no cumple el esquema Paciente, o 5xx del servidor
        st.error(
            f"La API devolvió un error ({response.status_code}). "
            "No se muestra predicción."
        )
    except requests.RequestException:
        # Cualquier otro fallo de requests (URL inválida, conexión cortada...)
        st.error(
            "Error inesperado al llamar a la API. No se muestra predicción."
        )
    else:

        # Intentamos validar la respuesta de la API con el esquema Prediccion
        try:
            resultado = Prediccion.model_validate(response.json())
        except (requests.exceptions.JSONDecodeError, ValidationError):

            # Mostramos un error si la respuesta no cumple con el contrato
            st.error(
                "Respuesta incompatible con el contrato. No se muestra predicción."
            )
        else:
            # Se muestra exactamente lo que devuelve la API; no se recalcula nada.
            ## Mostramos la predicción validada por el esquema Prediccion
            st.metric(
                "Probabilidad de enfermedad cardiaca",f"{resultado.probabilidad:.2%}"
            )

            # Mostramos la barra de progreso según la probabilidad de enfermedad
            st.progress(resultado.probabilidad)

             # Clase predicha (target): 1 = enfermedad, 0 = sin enfermedad
            if resultado.target == 1:
                st.warning("Clase predicha: **con enfermedad cardiaca** (target = 1)")
            else:
                st.success("Clase predicha: **sin enfermedad cardiaca** (target = 0)")

            # Mostramos los metadatos del modelo (umbral y versión)
            st.caption(
                f"Umbral: {resultado.umbral:g} · Modelo: {resultado.model_version}"
            )

            # Mostramos información adicional sobre la predicción
            st.info(
                "Es una predicción del modelo, no un diagnóstico médico. "
                "Consulte siempre con un profesional sanitario."
            )

