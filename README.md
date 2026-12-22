# Proyecto final MLOps: clasificación de enfermedad cardíaca (Heart Disease)

Proyecto académico del módulo de MLOps (Máster en Data Analytics & Data Science, Pontia).
Contiene un flujo MLOps pequeño y reproducible: se entrena y se guarda un pipeline,
se registran los experimentos en MLflow, y se hacen predicciones por lotes, por HTTP
y desde una interfaz web (Streamlit). Opcionalmente, se genera un informe de drift.

> ⚠️ **Solo para uso académico.** Este proyecto no es una herramienta de diagnóstico
> y no debe usarse para tomar decisiones clínicas.

```text
datos ──▶ entrenamiento (pipeline + MLflow) ──▶ artefacto ──▶ batch · API · interfaz ──▶ (drift, opcional)
```

## Autor

| Autor | GitHub |
|---|---|
| Sergio Serrano Pliego | [@Plieggo](https://github.com/Plieggo) |

Proyecto realizado de forma individual.

- **Repositorio:** <https://github.com/Plieggo/heart_disease>
- **Commit de entrega:** `[hash]`
- **Vídeo de la demo** (máx. 10 min: API, interfaz y MLflow): [enlace o ruta en el repositorio]

---

## 1. Datos

| Campo | Valor |
|---|---|
| Fuente | [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease), subconjunto Cleveland (`processed.cleveland.data`) |
| Archivo | [`data/alt/heart_disease.csv`](data/alt/heart_disease.csv) |
| Versión | **cleveland-binary-v1** (copia común facilitada por el profesor) |
| Hash SHA-256 | `csv_sha256` en [`heart_disease.metadata.json`](data/alt/heart_disease.metadata.json) |
| Licencia | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Cita | Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C52P4X> |

- **303 filas**, 13 variables predictoras y la columna `target`.
- `target`: **0** = ausencia de enfermedad (164 casos), **1** = presencia (139 casos).
  Viene de la etiqueta original `num` (`0 → 0`; `1–4 → 1`).
- Valores ausentes: 4 en `ca` y 2 en `thal` (campos vacíos que pandas lee como `NaN`).
  Se imputan **dentro del pipeline**, ajustado solo con entrenamiento.
- Variables categóricas codificadas como números (`sex`, `cp`, `fbs`, `restecg`,
  `exang`, `slope`, `thal`): se tratan como categorías, no como valores continuos.
- `target` nunca se usa como predictora ni se acepta en las entradas de inferencia.

El diccionario completo de variables está en [`data/alt/README.md`](data/alt/README.md).

**Comprobar la integridad del CSV** (no necesita dependencias):

```bash
python -c "import hashlib,json,pathlib; p=pathlib.Path('data/alt'); m=json.loads((p/'heart_disease.metadata.json').read_text()); h=hashlib.sha256((p/'heart_disease.csv').read_bytes()).hexdigest(); print(h); assert h == m['csv_sha256'], 'CSV modificado'"
```

**Partición:** 80 % entrenamiento / 20 % test, estratificada, semilla 42 (242 / 61 filas).
El test se reserva para la evaluación final. Para comparar configuraciones se usa
validación cruzada dentro de entrenamiento.

### EDA breve

Puede consultarse en [`notebooks/alt_heart_disease.ipynb`](notebooks/alt_heart_disease.ipynb).

- Columnas y tipos: [resumen]
- Valores ausentes: `ca` (4), `thal` (2)
- Duplicados: [n.º encontrados y cómo se evita que queden repartidos entre train y test]
- Observaciones relevantes: [p. ej. distribución de clases, variables más asociadas al target]

---

## 2. Estructura del proyecto

```text
.
├── README.md                 # este documento (también es el informe de entrega)
├── pyproject.toml / uv.lock  # dependencias con versiones fijadas
├── .python-version           # versión de Python
├── Makefile                  # atajos opcionales
├── configs/                  # configuración por entorno (sin secretos)
│   ├── dev.yaml              #   la que se usa por defecto
│   └── preprod.yaml
├── data/alt/                 # dataset común, metadatos y diccionario
├── notebooks/                # exploración (EDA)
├── src/mlops_course/
│   ├── config.py             # carga de configs/<entorno>.yaml
│   ├── data.py               # carga, validación y partición
│   ├── models.py             # pipeline (preprocesado + modelo)
│   ├── train.py              # entrenamiento, búsqueda y registro en MLflow
│   ├── predict.py            # inferencia batch
│   ├── schemas.py            # contrato de entrada/salida (Pydantic)
│   ├── api.py                # API FastAPI (/health, /predict)
│   ├── ui.py                 # interfaz Streamlit
│   └── monitoring.py         # análisis de drift (opcional)
├── tests/                    # comprobaciones automatizadas (opcional)
├── artifacts/                # (se genera) pipeline y metadatos
└── reports/                  # (se genera) predicciones, logs e informe de drift
```

---

## 3. Preparación del entorno

Requisitos: [uv](https://docs.astral.sh/uv/) y Git. Python [versión] se instala
mediante `uv`, según `.python-version`.

```bash
git clone [URL del repositorio]
cd [carpeta]
uv sync                                  # crea .venv a partir de uv.lock
uv run python scripts/smoke_test.py      # comprueba el entorno
```

Todos los comandos se ejecutan **desde la raíz del proyecto**. `make` es opcional.

| Variable | Por defecto | Uso |
|---|---|---|
| `APP_ENV` | `dev` | Selecciona `configs/<APP_ENV>.yaml` |
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | Backend de MLflow |

---

## 4. Ejecución

| Paso | Atajo | Comando |
|---|---|---|
| Entrenar (baseline + modelo) | `make train` | `uv run python -m mlops_course.train` |
| Búsqueda de hiperparámetros | `make search` | `uv run python -m mlops_course.train --busqueda` |
| Ver experimentos | `make mlflow` | `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001` |
| Inferencia batch | `make batch` | `uv run python -m mlops_course.predict` |
| API | `make api` | `uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000` |
| Interfaz (Streamlit) | `make ui` | `uv run streamlit run src/mlops_course/ui.py --server.address 127.0.0.1 --server.port 8501` |
| Informe de drift (opcional) | `make monitor` | `uv run python -m mlops_course.monitoring simular --escenario covariables`, después `... informe` |
| Tests | `make test` | `uv run pytest` |
| Lint | `make lint` | `uv run ruff check .` y `uv run ruff format --check .` |

En PowerShell, para cambiar de entorno: `$env:APP_ENV="preprod"; uv run python -m mlops_course.train`.

---

## 5. Artefacto y experimentación

- **Pipeline único** (Scikit-learn + Joblib) en `artifacts/model.joblib`:
  imputación → codificación de categóricas / escalado de numéricas → clasificador.
- **Metadatos** en `artifacts/metadata.json`: versión del modelo, configuración,
  hash de los datos, commit de Git, métricas y fecha.
- **Registro de experimentos:** MLflow local (`mlflow.db`), con el experimento `[nombre]`.

### Resultados en test

| Run | Modelo | Configuración | Recall (1) | Precision (1) | F1 (1) |
|---|---|---|---:|---:|---:|
| [id] | `DummyClassifier` (baseline) | `strategy=[...]` | [ ] | [ ] | [ ] |
| [id] | Regresión logística | `C=[...]`, `class_weight=[...]` | [ ] | [ ] | [ ] |
| [id] | [Random Forest / otra variante] | [...] | [ ] | [ ] | [ ] |

Matriz de confusión del modelo elegido:

|  | Pred. 0 | Pred. 1 |
|---|---:|---:|
| **Real 0** | [TN] | [FP] |
| **Real 1** | [FN] | [TP] |

**Falsos negativos frente a falsos positivos.** En este caso, un falso negativo
(no detectar enfermedad cuando la hay) se considera más costoso que un falso
positivo, así que se prioriza el **recall de la clase positiva**, sin perder
demasiada precisión. [Justificación del umbral o configuración elegidos y
comparación con la baseline.]

---

## 6. Inferencia

Las dos vías cargan **el mismo pipeline guardado** y no reentrenan.

### Batch

```bash
uv run python -m mlops_course.predict   # entrada: [ruta CSV] → salida: reports/[predicciones].csv
```

La salida conserva el orden de las filas de entrada y añade `prediccion`,
`probabilidad` (de la clase 1) y `version_modelo`.

### Interfaz web (Streamlit)

```bash
uv run streamlit run src/mlops_course/ui.py --server.address 127.0.0.1 --server.port 8501
# http://127.0.0.1:8501
```

[Qué permite hacer la interfaz y cómo se conecta con la API o el pipeline.]

### API HTTP

```bash
uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000
# documentación interactiva: http://127.0.0.1:8000/docs
```

**`GET /health`**

```bash
curl http://127.0.0.1:8000/health
```

```json
{"status": "ok", "modelo_cargado": true, "version_modelo": "[version]"}
```

**`POST /predict`: ejemplo válido**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233, "fbs": 1,
       "restecg": 2, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3,
       "ca": 0, "thal": 6}'
```

```json
{"prediccion": 0, "probabilidad": 0.0, "version_modelo": "[version]"}
```

**`POST /predict`: ejemplo inválido** (`cp` fuera de rango y `target` incluido)

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 63, "sex": 1, "cp": 9, "trestbps": 145, "chol": 233, "fbs": 1,
       "restecg": 2, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3,
       "ca": 0, "thal": 6, "target": 1}'
```

Respuesta `422` con un mensaje que indica qué campo falla y por qué. Si el
artefacto no está disponible, la API responde `503` con un mensaje explicativo.

### Registro de inferencia

Cada ejecución añade una línea a `reports/[inferencia_log].csv` con la fecha, la
versión del modelo, el número de registros procesados y los errores. **No se
guardan los valores clínicos de las entradas.**

---

## 7. Monitorización y drift (opcional)

- **Referencia:** datos de entrenamiento.
- **Lote actual:** copia de datos reservados, con un cambio controlado en
  [variable(s), p. ej. `chol` +X %, `age` +Y años]. El dataset original y el test
  no se modifican.
- **Método:** [Evidently / KS para numéricas y chi² para categóricas], con
  criterio de alerta [p. ej. p-valor < 0,05 o PSI > 0,2].
- **Informe:** `reports/drift_report.html`

**Resultados:** [variables señaladas, magnitud del cambio].

**Interpretación.** Que haya drift en las entradas **no implica necesariamente
que el modelo rinda peor**: sin etiquetas del lote actual no se puede medir esa
pérdida, y una alerta no justifica reentrenar de forma automática. Además, con
tan pocas filas (61 en test, [n] en el lote actual) los tests estadísticos son
poco fiables.
**Actuación propuesta:** [p. ej. revisar el origen del cambio, conseguir etiquetas
de una muestra y evaluar el rendimiento antes de decidir si se reentrena].

---

## 8. Calidad y trazabilidad

- Parámetros y rutas en `configs/`, sin rutas absolutas ni secretos en el código.
- Cada artefacto queda vinculado a su configuración, al hash de los datos y al
  commit, mediante `metadata.json` y MLflow.
- Tests opcionales (`uv run pytest`) que comprueban:
  - que el pipeline guardado se carga,
  - que una entrada válida produce una predicción,
  - que una entrada inválida se rechaza.
- Git no incluye `.venv/`, `artifacts/`, `reports/`, `mlflow.db` ni `mlruns/`.

---

## 9. Decisiones, limitación y siguiente paso

- **Decisiones principales:** [modelo elegido y por qué, tratamiento de las
  categóricas, métrica priorizada, umbral].
- **Limitación relevante:** el dataset es pequeño (303 filas) y antiguo (1988),
  y procede de un único centro. Las métricas tienen mucha varianza y no
  demuestran validez clínica.
- **Siguiente paso prioritario:** [p. ej. calibrar las probabilidades, validar
  con datos externos o automatizar los tests en CI].
