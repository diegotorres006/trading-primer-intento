from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATASET_V4A_CANDIDATES = [
    BASE_DIR / "dataset_v4a.csv",
]

V4A_OOS_PREDICTIONS_CANDIDATES = [
    BASE_DIR / "oos_predictions_v4a.csv",
]

M1_CANDIDATES = [
    BASE_DIR / "EURUSD_M1_2016_2023.csv",
    BASE_DIR / "EURUSD_M1_2016_2023.csv.txt",
]

RESULTS_ROOT = BASE_DIR / "results_v6a_diagnostics"

EXPECTED_V4A_ROWS = 65877
EXPECTED_DEVELOPMENT_ROWS = 49404
EXPECTED_OOS_ROWS_PER_TARGET = 39334
EXPECTED_WINDOWS = list(range(7))
EXPECTED_V3_LONG_POSITIVES = 3672
EXPECTED_V3_SHORT_POSITIVES = 3739

# Frozen V6A protocol
EXPANSION_TRAIN_PERCENTILE_THRESHOLD = 0.90
CONFIRMATION_MINUTES = 120          # 20% of the frozen 10-hour horizon
HORIZON_MINUTES = 600               # 10 H1 bars after signal close
ENTRY_DELAY_TO_NEXT_M1 = True       # causal confirmation; avoid same-minute path ambiguity
FIRST_PASSAGE_ATR = 1.0             # symmetric diagnostic only; not SL/TP optimization

# V6A hard diagnostic filters, frozen before official execution.
MIN_SELECTED_CONFIRMED_ROWS = 1000
MIN_SELECTED_MEAN_EDGE_ATR = 0.20
MIN_SELECTED_DOMINANCE_RATE = 0.55
MIN_POSITIVE_EDGE_WINDOWS = 5
MIN_SELECTED_MFE_LIFT_VS_ALL = 1.10

# Safety/audit
MAX_ALLOWED_OOS_YEAR = 2023
M1_REQUIRED_COLUMNS = ["TimestampUTC", "Open", "High", "Low", "Close"]


def resolve_existing(candidates, label):
    for path in candidates:
        if path.exists():
            return path
    names = " | ".join(str(p.name) for p in candidates)
    raise FileNotFoundError(f"No se encontro {label}. Esperado: {names}")
