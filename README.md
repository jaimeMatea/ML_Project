# Exoplanet Lab — Clasificación de exoplanetas mediante Machine Learning

## 1. Descripción del proyecto

**Exoplanet Lab** es un proyecto de Machine Learning que utiliza datos del catálogo de exoplanetas de la NASA para estudiar y clasificar planetas extrasolares según su periodo orbital.

El objetivo principal es desarrollar modelos capaces de predecir si un exoplaneta tiene una **órbita corta o larga**, utilizando diferentes propiedades físicas del planeta y de su estrella anfitriona.

El proyecto combina técnicas de aprendizaje supervisado y no supervisado para comparar algoritmos, evaluar su rendimiento e identificar patrones entre las características de los sistemas planetarios.

Además, incorpora una aplicación interactiva desarrollada con **Streamlit**, que permite introducir las características de un exoplaneta y obtener una predicción del modelo.

## 2. Objetivos

Los principales objetivos del proyecto son:

- Explorar y analizar un conjunto de datos astronómicos procedente de la NASA.
- Preparar los datos y tratar los valores ausentes.
- Construir un modelo de clasificación binaria para predecir el tipo de órbita.
- Comparar diferentes algoritmos supervisados mediante métricas de evaluación.
- Optimizar los hiperparámetros de los modelos mediante GridSearchCV.
- Aplicar K-Means para descubrir agrupaciones de planetas sin utilizar etiquetas.
- Interpretar las variables más relevantes y los patrones encontrados.
- Desarrollar una aplicación interactiva para realizar predicciones.

## 3. Fuente de datos

Los datos utilizados proceden de **[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)**, concretamente de la tabla `pscomppars`.

Esta tabla contiene información sobre planetas extrasolares y sus estrellas anfitrionas, incluyendo parámetros físicos, orbitales y observacionales.

**Características del conjunto de datos:**

| Característica | Valor |
|---|---:|
| Exoplanetas analizados | 6.115 |
| Estrellas anfitrionas | 4.521 |
| Variables predictoras | 12 |
| Clases objetivo | 2 |

## 4. Variable objetivo

Se ha creado una variable objetivo denominada `short_orbit`, que permite transformar el problema en una clasificación binaria.

La clasificación se establece mediante el siguiente criterio:

- **Clase 1 — Órbita corta:** periodo orbital igual o inferior a 10 días.
- **Clase 0 — Órbita larga:** periodo orbital superior a 10 días.

La distribución de las clases es relativamente equilibrada:

| Clase | Número de planetas | Porcentaje |
|---|---:|---:|
| Órbita larga (0) | 3.168 | 51,81 % |
| Órbita corta (1) | 2.947 | 48,19 % |

El umbral de 10 días constituye una decisión metodológica del proyecto y no una clasificación astronómica universal.

## 5. Variables utilizadas

Se han seleccionado 12 variables predictoras relacionadas con las características físicas del planeta, su estrella anfitriona y su sistema.

| Variable | Descripción |
|---|---|
| `pl_rade` | Radio del planeta |
| `pl_bmasse` | Masa del planeta |
| `pl_dens` | Densidad del planeta |
| `pl_orbeccen` | Excentricidad orbital |
| `st_teff` | Temperatura efectiva de la estrella |
| `st_lum` | Luminosidad estelar |
| `st_rad` | Radio estelar |
| `st_mass` | Masa estelar |
| `st_age` | Edad estelar |
| `st_met` | Metalicidad estelar |
| `st_logg` | Gravedad superficial estelar |
| `sy_dist` | Distancia del sistema a la Tierra |

Se han excluido determinadas variables para evitar introducir información que pudiera facilitar artificialmente la predicción:

- `pl_orbper`: se utiliza para construir la variable objetivo, por lo que no puede formar parte de las variables predictoras.
- `pl_orbsmax`: se excluye por su relación física directa con el periodo orbital.
- `pl_insol` y `pl_eqt`: se excluyen por su relación indirecta con las características orbitales.

## 6. Metodología

El proyecto sigue un flujo de trabajo de Machine Learning estructurado en diferentes etapas.

### 6.1. Exploración y preparación de datos

Se realiza un análisis exploratorio (EDA) para estudiar la distribución de las variables, sus relaciones, los valores ausentes y las posibles correlaciones.

También se prepara la variable objetivo y se seleccionan las características utilizadas durante el entrenamiento.

### 6.2. División del conjunto de datos

Se utiliza `StratifiedGroupKFold` para dividir los datos en entrenamiento y prueba.

Esta estrategia permite mantener una distribución similar de las clases y, al mismo tiempo, evitar que planetas pertenecientes a una misma estrella aparezcan tanto en entrenamiento como en prueba.

De esta forma se reduce el riesgo de fuga de información (*data leakage*) entre sistemas planetarios.

### 6.3. Tratamiento de valores ausentes

Se comparan dos técnicas de imputación:

- **KNNImputer:** estima los valores ausentes utilizando la información de los registros más similares.
- **IterativeImputer:** estima los valores ausentes mediante un proceso iterativo de modelización de las variables.

Ambos métodos se integran en pipelines de Scikit-learn para garantizar que el preprocesamiento se ajuste exclusivamente con los datos de entrenamiento de cada partición.

### 6.4. Modelos supervisados

Se entrenan y comparan diferentes algoritmos de clasificación:

1. Decision Tree.
2. Random Forest.
3. Logistic Regression.
4. Support Vector Machine (SVM).
5. Gradient Boosting.
6. Voting Classifier (Hard y Soft).

Se utiliza `GridSearchCV` para optimizar los hiperparámetros de los modelos mediante validación cruzada.

La métrica prioritaria durante la optimización es el **Recall**, ya que interesa identificar correctamente el mayor número posible de planetas pertenecientes a la clase de órbita corta.

### 6.5. Aprendizaje no supervisado: K-Means

También se aplica K-Means para identificar agrupaciones de exoplanetas según sus características físicas y estelares.

A diferencia de los modelos supervisados, este algoritmo no utiliza la variable `short_orbit` durante el entrenamiento.

Se selecciona K=2 tras comparar diferentes números de clusters mediante la métrica Silhouette.

Posteriormente, se estudian las características de los grupos y su posible asociación con la variable objetivo.

## 7. Resultados

### 7.1. Comparación de modelos supervisados

Los modelos se evalúan utilizando las siguientes métricas:

- **Accuracy:** proporción total de predicciones correctas.
- **Precision:** proporción de predicciones positivas que realmente pertenecen a la clase positiva.
- **Recall:** proporción de positivos reales identificados correctamente.
- **F1-score:** equilibrio entre Precision y Recall.
- **ROC-AUC:** capacidad del modelo para distinguir entre ambas clases.

Principales resultados obtenidos sobre el conjunto de prueba:

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| SVM · KNN | 72,94 % | 70,54 % | **75,21 %** | 72,80 % | 79,73 % |
| Gradient Boosting · Iterative | **76,12 %** | **76,01 %** | 73,68 % | **74,83 %** | 83,22 % |
| Voting Hard | 75,96 % | 75,04 % | 75,04 % | 75,04 % | — |
| Voting Soft | 76,04 % | 75,34 % | 74,70 % | 75,02 % | **83,37 %** |

Los resultados muestran diferentes equilibrios entre las métricas:

- **SVM + KNN:** obtiene el mayor Recall entre los modelos individuales, con un 75,21 %.
- **Gradient Boosting + Iterative:** consigue el mejor Accuracy y F1 entre los modelos individuales.
- **Voting Soft:** alcanza el mayor ROC-AUC, con un 83,37 %.
- **Voting Hard:** obtiene un Recall del 75,04 %.

No existe un único modelo que destaque en todas las métricas. La elección depende de la prioridad que se establezca para el problema.

### 7.2. Interpretación de variables

Se utiliza la técnica de *Permutation Importance* para estudiar la influencia de las variables en el rendimiento predictivo de los modelos.

El radio del planeta (`pl_rade`) destaca como una de las variables más relevantes, especialmente en el modelo Gradient Boosting.

Estos resultados permiten identificar qué características aportan más información a las predicciones, aunque no implican una relación causal.

### 7.3. Resultados de K-Means

El análisis no supervisado identifica dos grupos principales de planetas.

Las características generales observadas son:

- **Cluster 0:** planetas de menor radio y masa, y mayor densidad.
- **Cluster 1:** planetas de mayor radio y masa, menor densidad y mayor excentricidad orbital.

Principales resultados:

| Métrica | Resultado |
|---|---:|
| Número de clusters | 2 |
| Silhouette Score | 0,3427 |
| V de Cramér | 0,10446 |
| p-value | 2,743 × 10⁻¹³ |

La puntuación Silhouette indica una separación moderada entre los grupos. Por otro lado, la V de Cramér muestra una asociación débil, aunque estadísticamente significativa, entre los clusters y la variable objetivo.

Es importante destacar que K-Means descubre agrupaciones basadas en las características de los planetas, no clasificaciones directas de órbita corta y larga.

## 8. Aplicación interactiva: Streamlit

El proyecto incluye una aplicación desarrollada con Streamlit denominada **Exoplanet Lab**.

La aplicación permite visualizar los principales resultados del análisis y probar el modelo de clasificación.

Sus principales funcionalidades son:

- Presentación del problema y los objetivos del proyecto.
- Explicación del valor y las posibles aplicaciones.
- Descripción de la metodología utilizada.
- Visualización y comparación de las métricas de los modelos.
- Análisis de la importancia de las variables.
- Interpretación de los resultados de K-Means.
- Predicción interactiva de nuevos exoplanetas.
- Clasificación de múltiples planetas mediante la carga de archivos CSV.

## 9. Tecnologías utilizadas

| Tecnología | Aplicación |
|---|---|
| Python | Lenguaje principal |
| Pandas | Manipulación y análisis de datos |
| NumPy | Operaciones numéricas |
| Scikit-learn | Modelos y evaluación de Machine Learning |
| Matplotlib / Seaborn | Visualización durante el análisis |
| Plotly | Gráficos interactivos |
| Streamlit | Desarrollo de la aplicación |
| Joblib | Serialización y almacenamiento de modelos |
| Jupyter Notebook | Experimentación y desarrollo |

## 10. Estructura del proyecto

La organización general del proyecto es la siguiente:

```text
ML_Project/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── train/
│   └── test/
│
├── notebooks/
│   ├── 01_Fuentes.ipynb
│   ├── 02_LimpiezaEDA.ipynb
│   └── 03_Entrenamiento_Evaluacion.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_processing.py
│   ├── training.py
│   └── evaluation.py
│
├── models/
│   ├── trained_model_*.pkl
│   └── final_model.pkl
│
├── app_streamlit/
│   ├── app_planets.py
│   └── modelo_exoplanetas_svm_knn.pkl
│
├── docs/
│
└── README.md
```

*Nota: la estructura representa la organización prevista del proyecto. Los nombres de los archivos pueden variar según la versión final del repositorio.*

## 11. Instalación y ejecución

### Requisitos previos

Se recomienda utilizar Python y un entorno virtual para instalar las dependencias del proyecto.

### 1. Clonar el repositorio

```bash
git clone URL_DEL_REPOSITORIO
cd ML_Project
```

### 2. Crear un entorno virtual

```bash
python -m venv .venv
```

Activarlo en Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Instalar dependencias

Si existe un archivo `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 4. Ejecutar la aplicación

Desde la carpeta `app_streamlit`:

```bash
python -m streamlit run app_planets.py
```

La aplicación se abrirá en el navegador, normalmente en:

```text
http://localhost:8501
```

**Importante:** el archivo del modelo entrenado debe estar disponible en la misma carpeta que `app_planets.py`, con el nombre esperado por la aplicación.

## 12. Limitaciones y posibles mejoras

Aunque los resultados obtenidos son prometedores, existen algunas limitaciones:

- Los datos proceden de observaciones astronómicas y pueden presentar valores ausentes, errores de medición y sesgos de detección.
- El umbral de 10 días es una decisión metodológica que condiciona la clasificación.
- Las métricas obtenidas dependen de la división concreta entre entrenamiento y prueba.
- El conjunto de prueba se ha consultado durante la comparación de modelos y el análisis de variables, por lo que una evaluación independiente adicional permitiría estimar mejor la capacidad de generalización.
- Las importancias de las variables reflejan utilidad predictiva, no causalidad.
- Los clusters de K-Means representan agrupaciones estadísticas y no categorías físicas universales.

Como futuras líneas de trabajo se proponen:

1. Realizar una validación cruzada agrupada anidada y reservar un conjunto de prueba final independiente.
2. Incorporar nuevas variables astronómicas.
3. Estudiar la calibración de las probabilidades.
4. Optimizar el umbral de clasificación según las necesidades del problema.
5. Ampliar la aplicación para incorporar actualizaciones de datos del NASA Exoplanet Archive.

## 13. Conclusiones

Este proyecto demuestra cómo las técnicas de Machine Learning pueden utilizarse para analizar grandes conjuntos de datos astronómicos y encontrar patrones
