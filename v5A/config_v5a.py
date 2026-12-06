from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SOURCE_DATASET_PATH = BASE_DIR / "dataset_v4a.csv"
OUTPUT_DATASET_PATH = BASE_DIR / "dataset_v5a.csv"
OUTPUT_AUDIT_PATH = BASE_DIR / "dataset_v5a_audit.json"
RESULTS_DIR = BASE_DIR / "results_v5a_diagnostics"

TIMESTAMP_COLUMN = "timestamp_utc"
ATR_COLUMN = "atr_14"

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
TARGET_UP = "target_up_excursion_10_atr"
TARGET_DOWN = "target_down_excursion_10_atr"
TARGET_DIRECTIONAL_BIAS = "target_directional_bias_10_atr"

HORIZON_BARS = 10

WF_MIN_TRAIN_SIZE = 10000
WF_VALIDATION_SIZE = 6000
WF_STEP_SIZE = 6000
WF_MIN_PARTIAL_VALIDATION_SIZE = 3000
WF_EXPANDING = True
WF_SHUFFLE = False

# Mismo modelo de V4B. Solo cambian las features.
DIRECTIONAL_MODEL = {
    "learning_rate": 0.01,
    "max_depth": 3,
    "n_estimators": 200,
    "subsample": 0.8,
}

REGRESSION_OBJECTIVE = "reg:squarederror"
REGRESSION_EVAL_METRIC = "rmse"
RANDOM_STATE = 42
N_JOBS = -1
TREE_METHOD = "hist"

# Exactamente los mismos filtros predeclarados de V4B.
MIN_OOS_ROWS = 30000
MIN_SPEARMAN = 0.10
MIN_PEARSON = 0.10
MIN_POSITIVE_SPEARMAN_WINDOWS = 5
MIN_TOP_DECILE_ACTUAL_BIAS_ATR = 0.50
MAX_BOTTOM_DECILE_ACTUAL_BIAS_ATR = -0.50
MIN_TOP_BOTTOM_SPREAD_ATR = 1.00
MIN_BIN_MONOTONICITY = 0.70

PERCENTILE_BINS = 10
TOP_PERCENTILE_THRESHOLD = 0.90
BOTTOM_PERCENTILE_THRESHOLD = 0.10

BASE_FEATURES = [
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

H4_FEATURES = [
    "h4_return_1_pct",
    "h4_return_2_pct",
    "h4_return_3_pct",
    "h4_return_6_pct",
    "h4_rsi_14",
    "h4_macd_hist_atr",
    "h4_ema20_slope_atr",
    "h4_ema50_slope_atr",
    "h4_ema20_vs_ema50_atr",
    "h1_close_vs_h4_ema20_atr",
    "h1_close_vs_h4_ema50_atr",
    "h4_position_in_range_20",
    "h1_distance_to_h4_high_atr",
    "h1_distance_to_h4_low_atr",
    "h4_trend_up",
    "h4_trend_down",
]

D1_FEATURES = [
    "d1_return_1_pct",
    "d1_return_3_pct",
    "d1_return_5_pct",
    "d1_return_10_pct",
    "d1_rsi_14",
    "d1_macd_hist_atr",
    "d1_ema20_slope_atr",
    "d1_ema50_slope_atr",
    "d1_ema20_vs_ema50_atr",
    "h1_close_vs_d1_ema20_atr",
    "h1_close_vs_d1_ema50_atr",
    "h1_close_vs_d1_ema200_atr",
    "d1_position_in_range_20",
    "h1_distance_to_prev_day_high_atr",
    "h1_distance_to_prev_day_low_atr",
    "h1_distance_to_prev_day_close_atr",
    "d1_trend_up",
    "d1_trend_down",
]

SESSION_FEATURES = [
    "h1_vs_daily_open_atr",
    "h1_distance_to_day_high_so_far_atr",
    "h1_distance_to_day_low_so_far_atr",
    "day_range_so_far_atr",
    "h1_vs_weekly_open_atr",
    "h1_vs_asian_open_atr",
    "h1_distance_to_asian_high_atr",
    "h1_distance_to_asian_low_atr",
    "asian_range_atr",
    "h1_vs_london_open_atr",
    "h1_distance_to_london_high_atr",
    "h1_distance_to_london_low_atr",
    "london_range_atr",
    "h1_vs_ny_open_atr",
    "h1_distance_to_ny_high_atr",
    "h1_distance_to_ny_low_atr",
    "ny_range_atr",
]

FEATURES = BASE_FEATURES + H4_FEATURES + D1_FEATURES + SESSION_FEATURES

# Benchmark oficial V4B. Solo para reportar delta; no modifica los filtros.
V4B_BENCHMARK = {
    "spearman": -0.002086540902086007,
    "pearson": -0.01222795546645942,
    "train_q90_mean_actual_bias_atr": -0.03108810997523961,
    "train_q10_mean_actual_bias_atr": -0.0671750402706329,
    "top_bottom_spread_atr": 0.03608693029539328,
    "bin_monotonicity": 0.01818181818181818,
    "positive_spearman_windows": 4,
}
