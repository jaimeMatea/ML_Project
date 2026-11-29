"""
data_processing.py
------------------
Procesa los datos de `data/raw` y guarda el resultado en `data/processed`.

Replica las transformaciones del notebook 02_LimpiezaEDA.ipynb:
  1. Selección de columnas relevantes (planeta, estrella y sistema).
  2. Eliminación de planetas sin periodo orbital o con periodo <= 0.
  3. Creación de la variable objetivo `short_orbit`
     (1 = periodo orbital <= 10 días, 0 = periodo orbital > 10 días).

Este módulo también define las rutas y constantes compartidas con
`training.py` y `evaluation.py`.

Uso:
    python src/data_processing.py
"""

from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Rutas del proyecto (relativas a la raíz, independientes de dónde se ejecute)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TRAIN_DIR = ROOT_DIR / "data" / "train"
TEST_DIR = ROOT_DIR / "data" / "test"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"

# Si este fichero no existe, se usa el primer .csv que haya en data/raw
RAW_FILE = RAW_DIR / "exoplanets_raw.csv"
PROCESSED_FILE = PROCESSED_DIR / "exoplanets_processed.csv"
TRAIN_FILE = TRAIN_DIR / "train.csv"
TEST_FILE = TEST_DIR / "test.csv"

# ---------------------------------------------------------------------------
# Constantes del problema
# ---------------------------------------------------------------------------
# Columnas que se conservan del archivo original de la NASA
COLUMNS = [
    "pl_name",      # Nombre del exoplaneta
    "hostname",     # Estrella alrededor de la que orbita
    "pl_rade",      # Radio del planeta (radios terrestres)
    "pl_bmasse",    # Masa del planeta (masas terrestres)
    "pl_dens",      # Densidad del planeta
    "pl_orbper",    # Periodo orbital (días)
    "pl_orbsmax",   # Semieje mayor de la órbita (UA)
    "pl_insol",     # Radiación recibida respecto a la Tierra
    "pl_eqt",       # Temperatura de equilibrio (K)
    "pl_orbeccen",  # Excentricidad orbital
    "st_teff",      # Temperatura efectiva de la estrella (K)
    "st_lum",       # Luminosidad de la estrella (log respecto al Sol)
    "st_rad",       # Radio de la estrella (radios solares)
    "st_mass",      # Masa de la estrella
    "st_age",       # Edad de la estrella
    "st_met",       # Metalicidad de la estrella
    "st_logg",      # Gravedad superficial de la estrella
    "sy_dist",      # Distancia al sistema (pc)
]

# Variables predictoras. Se excluyen pl_orbper (con ella se construye el target)
# y pl_orbsmax (relacionada físicamente con el periodo) para evitar fuga de información.
FEATURES = [
    "pl_rade", "pl_bmasse", "pl_dens", "pl_orbeccen",
    "st_teff", "st_lum", "st_rad", "st_mass",
    "st_age", "st_met", "st_logg", "sy_dist",
]

TARGET = "short_orbit"
GROUP_COL = "hostname"          # Varios planetas pueden compartir estrella
ORBIT_THRESHOLD_DAYS = 10       # Umbral entre órbita corta y larga


# ---------------------------------------------------------------------------
# Funciones
# ---------------------------------------------------------------------------
def find_raw_file() -> Path:
    """Devuelve la ruta del CSV original en data/raw."""
    if RAW_FILE.exists():
        return RAW_FILE

    csv_files = sorted(RAW_DIR.glob("*.csv"))
    if csv_files:
        return csv_files[0]

    raise FileNotFoundError(
        f"No se ha encontrado ningún CSV en {RAW_DIR}. "
        "Ejecuta antes el notebook 01_Fuentes.ipynb o copia el archivo a data/raw."
    )


def load_raw_data(path: Path | None = None) -> pd.DataFrame:
    """Carga los datos originales sin modificar."""
    path = Path(path) if path else find_raw_file()
    df = pd.read_csv(path)
    print(f"Datos originales cargados desde {path.name}: {df.shape}")
    return df


def process_data(df: pd.DataFrame) -> pd.DataFrame:
    """Selecciona columnas, limpia el periodo orbital y crea el target."""
    df = df[COLUMNS].copy()

    # Sin periodo orbital no se puede construir la variable objetivo
    df = df.dropna(subset=["pl_orbper"])
    df = df[df["pl_orbper"] > 0]

    # Variable objetivo: 1 = órbita corta (<= 10 días), 0 = órbita larga
    df[TARGET] = (df["pl_orbper"] <= ORBIT_THRESHOLD_DAYS).astype(int)

    return df.reset_index(drop=True)


def save_processed_data(df: pd.DataFrame, path: Path = PROCESSED_FILE) -> None:
    """Guarda los datos procesados en data/processed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Datos procesados guardados en {path}")


def load_processed_data(path: Path = PROCESSED_FILE) -> pd.DataFrame:
    """Carga los datos procesados (usado por training.py)."""
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Ejecuta antes: python src/data_processing.py"
        )
    return pd.read_csv(path)


def main() -> None:
    df_raw = load_raw_data()
    df = process_data(df_raw)

    print("Dimensiones tras el procesado:", df.shape)
    print("\nDistribución de clases (%):")
    print((df[TARGET].value_counts(normalize=True) * 100).round(2))

    save_processed_data(df)


if __name__ == "__main__":
    main()
