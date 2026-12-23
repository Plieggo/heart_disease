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
- **Commit de entrega:** `e104949`
- **Vídeo de la demo** (máx. 5 min: API, interfaz y MLflow): [demo/demo.mp4](demo/demo.mp4)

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

**Partición:** estratificada y con semilla 42.

- **Entrenamiento:** 193 filas (64 %).
- **Validación:** 49 filas (16 %), para comparar y elegir modelo.
- **Test:** 61 filas (20 %), reservado para la evaluación final.

### EDA breve

Puede consultarse en [`notebooks/eda_heart_disease.ipynb`](notebooks/eda_heart_disease.ipynb).

- Columnas y tipos: 14 columnas, todas guardadas como números: 6 son cantidades (`age`, `trestbps`,
  `chol`, `thalach`, `oldpeak`, `ca`), 7 son categorías escritas con números (`sex`, `cp`, `fbs`,
  `restecg`, `exang`, `slope`, `thal`) y la última es `target`, que indica si hay enfermedad o no.
- Valores ausentes: `ca` (4), `thal` (2)
- Duplicados: sin líneas duplicadas ni líneas idénticas con distinto resultado
- Observaciones relevantes: las clases están casi equilibradas (164 y 139).
  `oldpeak`, `ca` y `exang` se asocian positivamente con la enfermedad y
  `thalach` negativamente. Entre las categorías destacan `cp = 4` y `thal = 7`,
  con más del 70 % de casos con enfermedad.

---

## 2. Estructura del proyecto

```text
.
├── README.md                 # este documento (también es el informe de entrega)
├── demo/
│   └── demo.mp4              # vídeo de la demo
├── pyproject.toml / uv.lock  # dependencias con versiones fijadas
├── .python-version           # versión de Python
├── Makefile                  # atajos opcionales
├── SETUP.md                  # instalación paso a paso
├── configs/                  # configuración por entorno (sin secretos)
│   ├── dev.yaml              # se usa por defecto
│   ├── preprod.yaml
│   └── example.yaml          # plantilla documentada
├── data/alt/                 # dataset común, metadatos y diccionario
├── notebooks/                # EDA y notebook de partida
├── scripts/smoke_test.py      # comprueba el entorno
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
├── registros/experimentos.csv # registro CSV de cada entrenamiento versionado
├── artifacts/                # (se genera) pipeline y metadatos
└── reports/                  # (se genera) predicciones e informe de drift
```

---

## 3. Preparación del entorno

Requisitos: [uv](https://docs.astral.sh/uv/) y Git. Python 3.12 se instala
mediante `uv`, según `.python-version`.

```bash
git clone https://github.com/Plieggo/heart_disease
cd heart_disease
uv sync                                  # crea .venv a partir de uv.lock
uv run python scripts/smoke_test.py      # comprueba el entorno
```

Todos los comandos se ejecutan **desde la raíz del proyecto**. `make` es opcional.

| Variable | Por defecto | Uso |
|---|---|---|
| `APP_ENV` | `dev` | Selecciona `configs/<APP_ENV>.yaml` |
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | Backend de MLflow |
| `API_URL` | `http://127.0.0.1:8000` | Dirección de la API que usa la interfaz |

---

## 4. Ejecución

| Paso | Atajo | Comando |
|---|---|---|
| Entrenar (modelo del YAML) | `make train` | `uv run python -m mlops_course.train` |
| Búsqueda de hiperparámetros | `make search` | `uv run python -m mlops_course.train --busqueda` |
| Entrenar otro modelo | — | `uv run python -m mlops_course.train --modelo random_forest` |
| Entrenar en preproducción | — | `uv run python -m mlops_course.train --entorno preprod` |
| Ver experimentos | `make mlflow` | `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001` |
| Inferencia batch | `make batch` | `uv run python -m mlops_course.predict` |
| API | `make api` | `uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000` |
| Interfaz (Streamlit) | `make ui` | `uv run streamlit run src/mlops_course/ui.py --server.address 127.0.0.1 --server.port 8501` |
| Informe de drift  | `make monitor` | `uv run python -m mlops_course.monitoring simular --escenario covariables`, después `... informe` y ` ... comparar` |
| Tests | `make test` | `uv run pytest` |
| Lint | `make lint` | `uv run ruff check .` y `uv run ruff format --check .` |

En PowerShell, para cambiar de entorno: `$env:APP_ENV="preprod"; uv run python -m mlops_course.train`.

---

## 5. Artefacto y experimentación

- **Pipeline único** (Scikit-learn + Joblib) en `artifacts/model.joblib`:
  imputación → codificación de categóricas / escalado de numéricas → clasificador.
- **Metadatos** en `artifacts/metadata.json`: versión del modelo, configuración,
  hash de los datos, commit de Git, métricas y fecha.
- **Registro de experimentos:** MLflow local (`mlflow.db`), con el experimento `heart-disease`.
- **Registro en CSV:** además de MLflow, cada entrenamiento añade una fila a
  `registros/experimentos.csv`, una tabla con el modelo, sus parámetros y sus métricas.
  La columna `entorno` indica si se hizo en `dev` o en `preprod`.

### Resultados (validación y test)

| Run | Modelo | Configuración | Recall (1) | Precision (1) | F1 (1) | AUC val | AUC test |
|---|---|---|---:|---:|---:|---:|---:|
| v5 | Regresión logística | parámetros fijos (`C=1.0`) | 0.773 | 0.850 | 0.810 | 0.939 | 0.951 |
| v6 | Random forest | `n_estimators=200` (preprod) | 0.773 | 0.739 | 0.756 | 0.892 | 0.952 |
| v7 | Regresión logística | búsqueda (`C=0.1`, `class_weight=balanced`) | 0.818 | 0.900 | 0.857 | 0.931 | 0.959 |

Modelo elegido por validación (v7). En test el random forest sale algo mejor,
pero con 61 filas la diferencia no es concluyente (ver sección 9).

### Matriz de confusión del modelo elegido (v7, regresión logística), sobre validación

|  | Pred. 0 | Pred. 1 |
|---|---:|---:|
| **Real 0** | 25 | 2 |
| **Real 1** | 4 | 18 |

**Falsos negativos frente a falsos positivos.** En este caso, un falso negativo
(no detectar enfermedad cuando la hay) se considera más costoso que un falso
positivo, así que se prioriza el **recall de la clase positiva**, sin perder
demasiada precisión. Se usa el umbral por defecto (0.5). Con la búsqueda, v7 en validación pasa de 5 a 4 falsos negativos y de 3 a 2 falsos positivos respecto a v5.

---

## 6. Inferencia

Las tres vías (batch, interfaz y API) cargan **el mismo pipeline guardado** y no reentrenan.

### Batch

```bash
uv run python -m mlops_course.predict   # entrada: data/heart_nuevos.csv → salida: reports/predicciones.csv
```

La salida conserva el orden de las filas de entrada y añade `probabilidad` (de
la clase 1, es decir, de tener enfermedad), `target` (clase predicha según el
umbral), `umbral` y `model_version`.

### Interfaz web (Streamlit)

```bash
uv run streamlit run src/mlops_course/ui.py --server.address 127.0.0.1 --server.port 8501
# http://127.0.0.1:8501
```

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
{"status": "ok", "model_version": 7}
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
{"target": 0, "probabilidad": 0.4354, "umbral": 0.5, "model_version": 7}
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

---

## 7. Monitorización y drift

- **Referencia:** los 193 pacientes de entrenamiento (se genera en
  `data/heart_referencia.csv`).
- **Lote actual:** 150 filas remuestreadas del test (61 pacientes), con un
  sesgo controlado hacia pacientes de más edad, con dolor torácico asintomático
  (`cp = 4`) y angina inducida por ejercicio (`exang = 1`). No se modifican ni
  las variables ni las etiquetas: solo cambia qué filas se seleccionan. El
  dataset original y el test no se modifican.
- **Método:** informe de Evidently sobre las 13 variables y la probabilidad
  predicha por el modelo, no sobre el target. Test de Kolmogorov-Smirnov para
  las numéricas y chi-cuadrado o Z-test para las categóricas, con umbral de
  p-valor 0.05.
- **Informe:** `reports/drift_report.html`

```bash
uv run python -m mlops_course.monitoring simular --escenario covariables
uv run python -m mlops_course.monitoring informe
uv run python -m mlops_course.monitoring comparar
```

**Resultados:** 11 de las 14 columnas analizadas marcan drift. Solo `chol`,
`sex` y `fbs` quedan sin cambios significativos. La probabilidad media predicha
sube de 0.483 en referencia a 0.688 en el lote actual, y la prevalencia de
enfermedad pasa de 0.461 a 0.660.

**Comparación con un candidato:** el candidato (mismo algoritmo reentrenado con
parte de la ventana) mejora en esa ventana el ROC AUC de 0.971 a 0.988 (+0.016)
y el F1 de 0.906 a 0.962, por lo que la regla propone promoverlo. Es solo
orientativa: la ventana se crea con repetición de filas y la misma fila puede
caer en las dos mitades de la comparación, lo que infla las métricas. No se
promueve ningún candidato y el modelo en uso sigue siendo v7.

**Interpretación.** Que haya drift en las entradas **no implica necesariamente
que el modelo rinda peor**: sin etiquetas del lote actual no se puede medir esa
pérdida, y una alerta no justifica reentrenar de forma automática. Además, con
tan pocas filas (61 en test y 150 en el lote actual, repetidas) los tests
estadísticos son poco fiables.
**Actuación propuesta:** conseguir etiquetas reales de una muestra del lote
actual y medir el rendimiento del modelo antes de decidir si se reentrena.

## 8. Calidad y trazabilidad

- Parámetros y rutas en `configs/`, sin rutas absolutas ni secretos en el código.
- Cada artefacto queda vinculado a su configuración, al hash de los datos y al
  commit, mediante `metadata.json` y MLflow.
- Tests (`uv run pytest`, 12 casos) que comprueban:
  - que la configuración no usa rutas absolutas,
  - que el pipeline devuelve probabilidad y clase, y tolera categorías nuevas,
  - que el contrato de entrada acepta un ejemplo válido y rechaza valores inválidos,
  - que el contrato de salida es correcto.
- Git no incluye `.venv/`, `artifacts/`, `reports/`, `mlflow.db` ni `mlruns/`.

---

## 9. Decisiones, limitación y siguiente paso

- **Decisiones principales:** Se escoge regresión logística frente a random forest, aunque este tenga mejor resultado en test, porque en validación funciona mejor la regresión logística y además es más sencilla de interpretar.
- **Limitación relevante:** el dataset es pequeño (303 filas) y antiguo (1988),
  y procede de un único centro. Las métricas tienen mucha varianza y no
  demuestran validez clínica.
- **Siguiente paso prioritario:** repetir la comparación entre modelos con
  validación cruzada, para decidir con menos ruido que con 49 filas de validación.
