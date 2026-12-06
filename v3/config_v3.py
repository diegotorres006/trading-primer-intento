from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SOURCE_DATASET_PATH = BASE_DIR / "dataset_v2.csv"
V3_DATASET_PATH = BASE_DIR / "dataset_v3.csv"
V3_AUDIT_PATH = BASE_DIR / "dataset_v3_audit.json"

RESULTS_DIR = BASE_DIR / "results_v3_diagnostics"

DEVELOPMENT_START = "2016-01-26 01:00:00"
DEVELOPMENT_END = "2023-12-31 23:59:59"
VALIDATION_START = "2024-01-01 00:00:00"
VALIDATION_END = "2024-12-31 23:59:59"
TEST_START = "2025-01-01 00:00:00"
TEST_END = "2026-08-25 18:00:00"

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

RANDOM_STATE = 42
N_JOBS = -1
TREE_METHOD = "hist"

MODEL_SEARCH_SPACE = {
    "learning_rate": [0.01, 0.05],
    "max_depth": [3, 5],
    "n_estimators": [100, 200],
    "subsample": [0.8, 1.0],
}

MIN_ROC_AUC = 0.52
MIN_PR_AUC_LIFT = 1.10
MIN_TOP_DECILE_LIFT = 1.25
MIN_POSITIVE_PREDICTIVE_WINDOWS = 4
MIN_OOS_ROWS = 10000

DIAGNOSTIC_SCORE_WEIGHTS = {
    "roc_auc": 0.20,
    "pr_auc_lift": 0.40,
    "top_decile_lift": 0.30,
    "brier_skill": 0.10,
}

REGIME_NAMES = [
    "ALL",
    "TREND_ALIGNED",
    "RANGE",
    "HIGH_VOL",
    "LIQUID_SESSION",
    "TREND_ALIGNED_HIGH_VOL",
]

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

TARGET_LONG = "target_tp_before_sl_long_10"
TARGET_SHORT = "target_tp_before_sl_short_10"
OUTCOME_LONG = "barrier_outcome_long_10"
OUTCOME_SHORT = "barrier_outcome_short_10"

OUTCOME_NONE = 0
OUTCOME_TP = 1
OUTCOME_SL = -1

MAX_EXPERIMENTS = 1000
