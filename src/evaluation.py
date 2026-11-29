"""
evaluation.py
-------------
Evalúa los modelos entrenados con los datos de prueba de `data/test`.

  - Modelos supervisados: Accuracy, Precision, Recall, F1 y ROC-AUC.
  - K-Means (no supervisado): test chi-cuadrado y V de Cramér entre clusters y target.
  - Modelo final: matriz de confusión, classification report y permutation importance.

Los resultados se guardan en `docs/`.

Uso:
    python src/evaluation.py
"""

import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data_processing import DOCS_DIR, FEATURES, MODELS_DIR, TARGET, TEST_FILE

RANDOM_STATE = 42


def load_test_data():
    """Carga el conjunto de prueba guardado por training.py."""
    if not TEST_FILE.exists():
        raise FileNotFoundError(f"No existe {TEST_FILE}. Ejecuta antes: python src/training.py")
    test_df = pd.read_csv(TEST_FILE)
    return test_df[FEATURES], test_df[TARGET]


def load_models_index() -> dict:
    index_path = MODELS_DIR / "models_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"No existe {index_path}. Ejecuta antes: python src/training.py")
    with open(index_path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_supervised(model, X_test, y_test) -> dict:
    """Métricas de clasificación. El ROC-AUC es None si el modelo no da probabilidades (hard voting)."""
    y_pred = model.predict(X_test)

    roc_auc = None
    if hasattr(model, "predict_proba"):
        roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc,
    }


def evaluate_kmeans(model, X_test, y_test) -> dict:
    """Relación entre los clusters y el target (solo se usa para interpretar)."""
    clusters = model.predict(X_test)
    table = pd.crosstab(clusters, y_test)

    chi2, p_value, _, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    cramers_v = np.sqrt(chi2 / (n * min(table.shape[0] - 1, table.shape[1] - 1)))

    print("\nK-MEANS: clusters vs short_orbit (test)")
    print(table)
    print(f"Chi-cuadrado: {chi2:.4f} | p-valor: {p_value:.4g} | V de Cramér: {cramers_v:.4f}")

    return {"Chi2": chi2, "p-valor": p_value, "V de Cramér": cramers_v}


def report_final_model(model, X_test, y_test) -> None:
    """Informe detallado y permutation importance del modelo final."""
    y_pred = model.predict(X_test)

    print("\n" + "=" * 60)
    print("MODELO FINAL")
    print("=" * 60)
    print("\nMatriz de confusión")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification report")
    print(classification_report(y_test, y_pred, zero_division=0))

    perm = permutation_importance(
        model, X_test, y_test, scoring="recall",
        n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1,
    )
    df_perm = pd.DataFrame({
        "Variable": X_test.columns,
        "Importancia": perm.importances_mean,
        "Desviacion": perm.importances_std,
    }).sort_values("Importancia", ascending=False)

    print("\nPermutation importance (disminución del recall)")
    print(df_perm.to_string(index=False))

    df_perm.to_csv(DOCS_DIR / "permutation_importance_final_model.csv", index=False)


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    X_test, y_test = load_test_data()
    index = load_models_index()

    rows = []
    for item in index["models"]:
        model = joblib.load(MODELS_DIR / item["file"])

        if item["type"] == "supervised":
            metrics = evaluate_supervised(model, X_test, y_test)
            rows.append({"Id": item["id"], "Modelo": item["name"], **metrics})
        else:
            evaluate_kmeans(model, X_test, y_test)

    results = pd.DataFrame(rows).sort_values("Recall", ascending=False).reset_index(drop=True)

    print("\nRESULTADOS EN TEST (ordenados por recall)")
    print(results.round(4).to_string(index=False))
    results.to_csv(DOCS_DIR / "evaluation_metrics.csv", index=False)

    final_model = joblib.load(MODELS_DIR / "final_model.pkl")
    print(f"\nModelo final: {index['final_model']}")
    report_final_model(final_model, X_test, y_test)

    print(f"\nMétricas guardadas en {DOCS_DIR}")


if __name__ == "__main__":
    main()
