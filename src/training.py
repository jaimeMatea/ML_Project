"""
training.py
-----------
Entrena y guarda los modelos a partir de los datos de `data/processed`.

Replica el notebook 03_Entrenamiento_Evaluacion.ipynb:
  1. División train/test con StratifiedGroupKFold (agrupando por estrella, `hostname`),
     guardando ambos conjuntos en `data/train` y `data/test`.
  2. 5 modelos supervisados (Decision Tree, Random Forest, Regresión Logística,
     SVM y Gradient Boosting), cada uno con imputación KNN e Iterativa,
     optimizados con GridSearchCV (scoring = recall).
  3. VotingClassifier (hard y soft) con RF + SVM + GB.
  4. K-Means (no supervisado) con K elegido por Silhouette.
  5. Guardado de los modelos en `models/trained_model_n.pkl` y del modelo
     elegido como `models/final_model.pkl`.

Uso:
    python src/training.py
"""

import json

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import (GradientBoostingClassifier,RandomForestClassifier,VotingClassifier,)
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data_processing import (FEATURES,GROUP_COL,MODELS_DIR,TARGET,TEST_FILE,TRAIN_FILE,load_processed_data,)

RANDOM_STATE = 42
N_SPLITS = 5
KMEANS_K_RANGE = range(2, 9)

# Modelo que se guarda como final_model.pkl (en el notebook: SVM + KNNImputer,
# el de mayor recall). Formato: "<modelo>_<imputador>".
FINAL_MODEL_KEY = "svm_knn"

# Columnas que se guardan en los CSV de train/test (incluye hostname para poder
# agrupar por estrella y pl_name para identificar cada planeta)
SAVED_COLUMNS = ["pl_name", GROUP_COL] + FEATURES + [TARGET]


# ---------------------------------------------------------------------------
# Configuración de los modelos supervisados
# ---------------------------------------------------------------------------
# nombre -> (función que crea el estimador, rejilla de hiperparámetros, doble escalado)
# El doble escalado (antes y después de imputar) se usa en los modelos sensibles
# a la escala: Regresión Logística y SVM.
MODEL_SPECS = {
    "decision_tree": (
        lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
        {
            "model__max_depth": [3, 5, 10, None],
            "model__min_samples_split": [2, 10, 20],
            "model__min_samples_leaf": [1, 5, 10],
            "model__criterion": ["gini", "entropy"],
        },
        False,
    ),
    "random_forest": (
        lambda: RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [5, 10, 20, None],
            "model__min_samples_split": [2, 10],
            "model__min_samples_leaf": [1, 5],
            "model__max_features": ["sqrt", "log2"],
        },
        False,
    ),
    "logistic_regression": (
        lambda: LogisticRegression(random_state=RANDOM_STATE, max_iter=2000),
        {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__solver": ["lbfgs"],
            "model__class_weight": [None],
        },
        True,
    ),
    "svm": (
        lambda: SVC(random_state=RANDOM_STATE, probability=True),
        {
            "model__C": [0.1, 1, 10, 100],
            "model__kernel": ["linear", "rbf"],
            "model__gamma": ["scale", "auto"],
        },
        True,
    ),
    "gradient_boosting": (
        lambda: GradientBoostingClassifier(random_state=RANDOM_STATE),
        {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.01, 0.1],
            "model__max_depth": [2, 3, 5],
            "model__min_samples_split": [2, 10],
            "model__min_samples_leaf": [1, 5],
            "model__subsample": [0.8, 1.0],
        },
        False,
    ),
}

IMPUTERS = ("knn", "iterative")


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------
def make_imputer(name: str):
    """Crea el imputador indicado ('knn' o 'iterative')."""
    if name == "knn":
        return KNNImputer(n_neighbors=5)
    return IterativeImputer(random_state=RANDOM_STATE, max_iter=10)


def make_preprocessing_steps(imputer_name: str, double_scaler: bool) -> list:
    """Pasos de preprocesado: escalado -> imputación -> (escalado)."""
    if double_scaler:
        return [
            ("scaler_pre", StandardScaler()),
            ("imputer", make_imputer(imputer_name)),
            ("scaler_post", StandardScaler()),
        ]
    return [
        ("scaler", StandardScaler()),
        ("imputer", make_imputer(imputer_name)),
    ]


def split_data(df: pd.DataFrame):
    """
    División train/test. Varios planetas pueden pertenecer a la misma estrella,
    por lo que se usa StratifiedGroupKFold: mantiene la proporción de clases y
    evita que una misma estrella aparezca en train y en test.
    Se toma la primera de las 5 particiones generadas.
    """
    X, y, groups = df[FEATURES], df[TARGET], df[GROUP_COL]

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(sgkf.split(X, y, groups))

    train_df = df.iloc[train_idx][SAVED_COLUMNS]
    test_df = df.iloc[test_idx][SAVED_COLUMNS]

    shared = set(train_df[GROUP_COL]) & set(test_df[GROUP_COL])
    print(f"Train: {train_df.shape} | Test: {test_df.shape} | Estrellas compartidas: {len(shared)}")
    print("Clase 1 en train: {:.2f}% | en test: {:.2f}%".format(
        train_df[TARGET].mean() * 100, test_df[TARGET].mean() * 100))

    return train_df, test_df


def save_splits(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Guarda los datasets de entrenamiento y prueba."""
    TRAIN_FILE.parent.mkdir(parents=True, exist_ok=True)
    TEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)
    print(f"Guardados: {TRAIN_FILE} y {TEST_FILE}")


def train_supervised_models(X_train, y_train, groups_train) -> dict:
    """Entrena los 5 modelos supervisados con cada imputador (10 GridSearch)."""
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fitted = {}

    for model_name, (make_model, param_grid, double_scaler) in MODEL_SPECS.items():
        for imputer_name in IMPUTERS:
            key = f"{model_name}_{imputer_name}"
            print(f"\n>>> Entrenando {key}")

            steps = make_preprocessing_steps(imputer_name, double_scaler)
            pipe = Pipeline(steps + [("model", make_model())])

            grid = GridSearchCV(
                estimator=pipe, param_grid=param_grid, scoring="recall",
                cv=cv, n_jobs=-1, verbose=1, refit=True,
            )
            grid.fit(X_train, y_train, groups=groups_train)

            print(f"    Mejor recall CV: {grid.best_score_:.4f}")
            print(f"    Mejores parámetros: {grid.best_params_}")
            fitted[key] = grid.best_estimator_

    return fitted


def train_voting_models(fitted: dict, X_train, y_train) -> dict:
    """Voting Classifier (hard y soft) con RF + SVM + Gradient Boosting."""
    estimators = [
        ("rf", fitted["random_forest_iterative"]),
        ("svm", fitted["svm_knn"]),
        ("gb", fitted["gradient_boosting_iterative"]),
    ]
    voting = {}
    for mode in ("hard", "soft"):
        print(f"\n>>> Entrenando voting_{mode}")
        clf = VotingClassifier(estimators=estimators, voting=mode)
        clf.fit(X_train, y_train)
        voting[f"voting_{mode}"] = clf
    return voting


def make_kmeans_preprocessor() -> Pipeline:
    return Pipeline([
        ("scaler_pre", StandardScaler()),
        ("imputer", make_imputer("iterative")),
        ("scaler_post", StandardScaler()),
    ])


def train_kmeans(X_train) -> Pipeline:
    """K-Means (no supervisado): K elegido por mayor Silhouette entre 2 y 8."""
    print("\n>>> Entrenando kmeans")
    X_prep = make_kmeans_preprocessor().fit_transform(X_train)

    silhouettes = {}
    for k in KMEANS_K_RANGE:
        labels = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit_predict(X_prep)
        silhouettes[k] = silhouette_score(X_prep, labels)
        print(f"    K={k} | Silhouette={silhouettes[k]:.4f}")

    best_k = max(silhouettes, key=silhouettes.get)
    print(f"    K seleccionado: {best_k}")

    pipe = Pipeline(
        make_kmeans_preprocessor().steps
        + [("model", KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10))]
    )
    return pipe.fit(X_train)


def save_models(supervised: dict, unsupervised: dict) -> None:
    """
    Guarda cada modelo como models/trained_model_<n>.pkl, el modelo elegido como
    models/final_model.pkl y un models_index.json que relaciona cada id con su modelo
    (lo usa evaluation.py).
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    index = []

    all_models = [(k, m, "supervised") for k, m in supervised.items()]
    all_models += [(k, m, "unsupervised") for k, m in unsupervised.items()]

    for n, (key, model, kind) in enumerate(all_models, start=1):
        filename = f"trained_model_{n}.pkl"
        joblib.dump(model, MODELS_DIR / filename)
        index.append({"id": n, "name": key, "type": kind, "file": filename})
        print(f"Guardado {filename}  ->  {key}")

    if FINAL_MODEL_KEY not in supervised:
        raise KeyError(f"FINAL_MODEL_KEY '{FINAL_MODEL_KEY}' no existe. Opciones: {list(supervised)}")

    joblib.dump(supervised[FINAL_MODEL_KEY], MODELS_DIR / "final_model.pkl")
    print(f"Guardado final_model.pkl  ->  {FINAL_MODEL_KEY}")

    with open(MODELS_DIR / "models_index.json", "w", encoding="utf-8") as f:
        json.dump({"final_model": FINAL_MODEL_KEY, "models": index}, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main() -> None:
    df = load_processed_data()

    train_df, test_df = split_data(df)
    save_splits(train_df, test_df)

    X_train, y_train, groups_train = train_df[FEATURES], train_df[TARGET], train_df[GROUP_COL]

    supervised = train_supervised_models(X_train, y_train, groups_train)
    supervised.update(train_voting_models(supervised, X_train, y_train))
    unsupervised = {"kmeans": train_kmeans(X_train)}

    save_models(supervised, unsupervised)
    print("\nEntrenamiento finalizado.")


if __name__ == "__main__":
    main()
