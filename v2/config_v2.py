RAW_DATASET_PATH = "dataset_clean-200.csv"
V2_DATASET_PATH = "dataset_v2.csv"
DATASET_AUDIT_FILE = "dataset_v2_audit.json"

TIMESTAMP_COLUMN = "timestamp_utc"

DEVELOPMENT_START = "2016-01-26 01:00:00"
DEVELOPMENT_END = "2023-12-31 23:59:59"

VALIDATION_START = "2024-01-01 00:00:00"
VALIDATION_END = "2024-12-31 23:59:59"

TEST_START = "2025-01-01 00:00:00"
TEST_END = "2026-08-25 18:00:00"

HORIZON_BARS = 10
ATR_COLUMN = "atr_14"

TARGET_LONG = "target_long_success_10"
TARGET_SHORT = "target_short_success_10"

SL_ATR_MULTIPLIER = 1.5
TP_ATR_MULTIPLIER = 4.0

V2_FEATURES = [
    "body_ratio",
    "close_position_in_range",
    "open_position_in_range",
    "bullish",
    "bearish",
    "doji",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "close_vs_ema20",
    "close_vs_ema50",
    "close_vs_ema100",
    "close_vs_ema200",
    "ema20_vs_ema50",
    "ema50_vs_ema100",
    "ema100_vs_ema200",
    "above_ema20",
    "above_ema50",
    "above_ema100",
    "above_ema200",
    "distance_from_previous_high",
    "distance_from_previous_low",
    "distance_to_high_5",
    "distance_to_low_5",
    "distance_to_high_10",
    "distance_to_low_10",
    "distance_to_high_20",
    "distance_to_low_20",
    "distance_to_high_50",
    "distance_to_low_50",
    "breakout_high_5",
    "breakout_low_5",
    "breakout_high_10",
    "breakout_low_10",
    "breakout_high_20",
    "breakout_low_20",
    "breakout_high_50",
    "breakout_low_50"
]

BASE_MODEL_PARAMS = {
    "learning_rate": 0.01,
    "max_depth": 3,
    "n_estimators": 200,
    "subsample": 1.0
}

MODEL_SEARCH_SPACE = {
    "learning_rate": [0.01, 0.05],
    "max_depth": [3, 5],
    "n_estimators": [100, 200, 300],
    "subsample": [0.8, 1.0]
}

BASE_THRESHOLDS = {
    "THRESHOLD_LONG": 0.50,
    "THRESHOLD_SHORT": 0.50
}

THRESHOLD_SEARCH_SPACE = {
    "THRESHOLD_LONG": [0.45, 0.50, 0.55, 0.60],
    "THRESHOLD_SHORT": [0.45, 0.50, 0.55, 0.60]
}

CONFLICT_POLICY = "NO_TRADE"

WF_MIN_TRAIN_SIZE = 10000
WF_VALIDATION_SIZE = 6000
WF_STEP_SIZE = 6000
WF_WINDOW_EXPANDING = True
WF_SHUFFLE = False

WF_MIN_PARTIAL_VALIDATION_SIZE = 3000

APPLY_TRADING_COSTS = True
SPREAD_PIPS = 0.5
SLIPPAGE_PIPS = 0.2
COMMISSION_RATE_PER_SIDE = 0.000035
COMMISSION_MODE = "NOTIONAL_RATE_PER_SIDE"

INITIAL_CAPITAL = 10000.0
RISK_PER_TRADE_PERCENT = 1.0
MAX_OPEN_POSITIONS = 1

RANKING_MIN_WF_TRADES = 100
RANKING_MIN_POSITIVE_WF_WINDOWS = 3

MIN_WF_TRADES = 100
MAX_DRAWDOWN = 0.15
MIN_PROFIT_FACTOR = 1.20
MIN_SHARPE = 1.00
MIN_EXPECTANCY_R = 0.05
MIN_WF_POSITIVE_WINDOW_RATIO = 0.55

MIN_VALIDATION_TRADES = 30
VALIDATION_MAX_DRAWDOWN = 0.15
VALIDATION_MIN_PROFIT_FACTOR = 1.20
VALIDATION_MIN_SHARPE = 1.00
VALIDATION_MIN_EXPECTANCY_R = 0.05

MODEL_SELECTION_SCORE_WEIGHTS = {
    "profit_factor": 0.25,
    "sharpe_ratio": 0.20,
    "expectancy_r": 0.25,
    "wf_positive_window_ratio": 0.15,
    "wf_stability_score": 0.10,
    "max_drawdown": 0.05
}

METRIC_DIRECTIONS = {
    "profit_factor": 1,
    "sharpe_ratio": 1,
    "expectancy_r": 1,
    "wf_positive_window_ratio": 1,
    "wf_stability_score": 1,
    "max_drawdown": -1
}

PHASE_2_TOP_MODELS = 5
PHASE_3_TOP_MODELS = 5

MAX_EXPERIMENTS_LIMIT = 150

RESULTS_DIR = "results_v2"
EXPERIMENTS_FILE = "experiments_log_v2.csv"
WALK_FORWARD_FILE = "walk_forward_metrics_v2.csv"
VALIDATION_RESULTS_FILE = "validation_metrics_v2.csv"
TEST_RESULTS_FILE = "test_metrics_v2.csv"
TEST_TRADES_FILE = "test_trades_v2.csv"
FEATURE_IMPORTANCE_LONG_FILE = "feature_importance_long_v2.csv"
FEATURE_IMPORTANCE_SHORT_FILE = "feature_importance_short_v2.csv"
FINAL_MODEL_CONFIGURATION_FILE = "final_model_config_v2.json"
EXECUTION_METADATA_FILE = "execution_metadata_v2.json"
LOG_FILE = "analysis_system_v2.log"

RANDOM_SEED = 42
DETERMINISTIC_EXECUTION = True
