from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SOURCE_DATASET_PATH = BASE_DIR / "dataset_v3.csv"
SOURCE_AUDIT_PATH = BASE_DIR / "dataset_v3_audit.json"
OUTPUT_DATASET_PATH = BASE_DIR / "dataset_v3c.csv"
OUTPUT_AUDIT_PATH = BASE_DIR / "dataset_v3c_audit.json"
RESULTS_DIR = BASE_DIR / "results_v3c_diagnostics"

TIMESTAMP_COLUMN = "timestamp_utc"
ATR_COLUMN = "atr_14"
PIP_SIZE_COLUMN = "pip_size"

DEVELOPMENT_START = "2016-01-26 01:00:00"
DEVELOPMENT_END = "2023-12-31 23:59:59"
VALIDATION_START = "2024-01-01 00:00:00"
VALIDATION_END = "2024-12-31 23:59:59"
TEST_START = "2025-01-01 00:00:00"
TEST_END = "2026-08-25 18:00:00"

EXPECTED_DATASET_ROWS = 65877
EXPECTED_DEVELOPMENT_ROWS = 49404
EXPECTED_PURGED_DEVELOPMENT_ROWS = 49394
EXPECTED_DEV_LONG_POSITIVES_V3 = 3672
EXPECTED_DEV_SHORT_POSITIVES_V3 = 3739

V3_TARGET_LONG = "target_tp_before_sl_long_10"
V3_TARGET_SHORT = "target_tp_before_sl_short_10"

TARGET_R_LONG = "target_realized_r_long_10"
TARGET_R_SHORT = "target_realized_r_short_10"
EXIT_REASON_LONG = "realized_r_exit_reason_long_10"
EXIT_REASON_SHORT = "realized_r_exit_reason_short_10"

HORIZON_BARS = 10
SL_ATR_MULTIPLIER = 1.5
TP_ATR_MULTIPLIER = 4.0

APPLY_TRADING_COSTS = True
SPREAD_PIPS = 0.5
SLIPPAGE_PIPS = 0.2
COMMISSION_MODE = "NOTIONAL_RATE_PER_SIDE"
COMMISSION_RATE_PER_SIDE = 0.000035

WF_MIN_TRAIN_SIZE = 10000
WF_VALIDATION_SIZE = 6000
WF_STEP_SIZE = 6000
WF_MIN_PARTIAL_VALIDATION_SIZE = 3000
WF_EXPANDING = True
WF_SHUFFLE = False

LONG_MODEL = {
    "learning_rate": 0.01,
    "max_depth": 3,
    "n_estimators": 200,
    "subsample": 0.8,
}

SHORT_MODEL = {
    "learning_rate": 0.01,
    "max_depth": 3,
    "n_estimators": 100,
    "subsample": 0.8,
}

REGRESSION_OBJECTIVE = "reg:squarederror"
REGRESSION_EVAL_METRIC = "rmse"
RANDOM_STATE = 42
N_JOBS = -1
TREE_METHOD = "hist"

# Predeclarados antes de observar resultados V3C.
# Se evalua cada direccion de forma independiente.
MIN_OOS_ROWS = 30000
MIN_SPEARMAN = 0.05
MIN_TRAIN_Q90_ROWS = 300
MIN_TRAIN_Q90_MEAN_R = 0.00
MIN_TOP_BOTTOM_SPREAD_R = 0.10
MIN_BIN_MONOTONICITY = 0.50
MIN_POSITIVE_Q90_WINDOWS = 4
MIN_POSITIVE_SPEARMAN_WINDOWS = 4

PERCENTILE_BINS = 10
TOP_PERCENTILE_THRESHOLD = 0.90
BOTTOM_PERCENTILE_THRESHOLD = 0.10

FEATURES = [
    "body_ratio",
    "close_position_in_range",
    "open_position_in_range",
    "bullish",
    "bearish",
    "doji",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "return_1_pct",
    "return_5_pct",
    "return_10_pct",
    "return_20_pct",
    "rsi_14",
    "macd_atr",
    "macd_hist_atr",
    "atr_ratio_252",
    "rolling_std_20",
    "close_vs_ema20_atr",
    "close_vs_ema50_atr",
    "close_vs_ema100_atr",
    "close_vs_ema200_atr",
    "ema20_vs_ema50_atr",
    "ema50_vs_ema100_atr",
    "ema100_vs_ema200_atr",
    "distance_from_previous_high_atr",
    "distance_from_previous_low_atr",
    "distance_to_high_5_atr",
    "distance_to_low_5_atr",
    "distance_to_high_10_atr",
    "distance_to_low_10_atr",
    "distance_to_high_20_atr",
    "distance_to_low_20_atr",
    "distance_to_high_50_atr",
    "distance_to_low_50_atr",
    "breakout_high_5",
    "breakout_low_5",
    "breakout_high_10",
    "breakout_low_10",
    "breakout_high_20",
    "breakout_low_20",
    "breakout_high_50",
    "breakout_low_50",
    "position_in_range_10",
    "position_in_range_20",
    "position_in_range_50",
    "position_in_range_100",
    "hour_sin",
    "hour_cos",
    "asian_session",
    "london_session",
    "new_york_session",
    "regime_uptrend",
    "regime_downtrend",
    "regime_range",
    "regime_high_vol",
    "regime_low_vol",
    "regime_normal_vol",
]
