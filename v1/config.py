DATASET_PATH = "dataset_clean-200.csv"

TARGETS_TO_TEST = [
    "target_up_5",
    "target_up_10",
    "target_up_20"
]

FEATURE_GROUP_TEMPORAL = [
    "month", "day", "day_of_week", "hour_utc", "minute_utc",
    "week_of_year", "day_of_year", "is_monday", "is_tuesday",
    "is_wednesday", "is_thursday", "is_friday", "is_weekend",
    "hour_sin", "hour_cos",
    "asian_session", "london_session", "new_york_session"
]

FEATURE_GROUP_PRICE_DYNAMICS = [
    "pip_size",
    "candle_range",
    "candle_range_pips",
    "body",
    "body_abs",
    "body_pips",
    "body_ratio",
    "upper_wick",
    "upper_wick_pips",
    "lower_wick",
    "lower_wick_pips",
    "close_position_in_range",
    "open_position_in_range",
    "bullish",
    "bearish",
    "doji",
    "upper_wick_ratio",
    "lower_wick_ratio"
]

FEATURE_GROUP_RETURNS = [
    "return_1",
    "return_2",
    "return_3",
    "return_5",
    "return_10",
    "return_20",
    "return_1_pct",
    "return_5_pct",
    "return_10_pct",
    "return_20_pct"
]

FEATURE_GROUP_MOMENTUM = [
    "rsi_7",
    "rsi_14",
    "rsi_21",
    "macd",
    "macd_signal",
    "macd_histogram"
]

FEATURE_GROUP_VOLATILITY = [
    "atr_7",
    "atr_14",
    "atr_21",
    "atr_14_pips",
    "rolling_std_10",
    "rolling_std_20",
    "rolling_std_50"
]

FEATURE_GROUP_VOLUME = [
    "tick_volume",
    "volume_sma_5",
    "volume_sma_10",
    "volume_sma_20",
    "volume_sma_50",
    "volume_ratio_5",
    "volume_ratio_20"
]

FEATURE_GROUP_STRUCTURE = [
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

FEATURE_GROUP_RANGE_POS = [
    "position_in_range_10",
    "position_in_range_20",
    "position_in_range_50",
    "position_in_range_100"
]

FINAL_FEATURES = (
    FEATURE_GROUP_TEMPORAL
    + FEATURE_GROUP_PRICE_DYNAMICS
    + FEATURE_GROUP_RETURNS
    + FEATURE_GROUP_MOMENTUM
    + FEATURE_GROUP_VOLATILITY
    + FEATURE_GROUP_VOLUME
    + FEATURE_GROUP_STRUCTURE
    + FEATURE_GROUP_RANGE_POS
)

FEATURE_COMBINATIONS_TO_TEST = {
    "comb_1_momentum_vol_volume": (
        FEATURE_GROUP_MOMENTUM
        + FEATURE_GROUP_VOLATILITY
        + FEATURE_GROUP_VOLUME
    ),
    "comb_2_price_structure": (
        FEATURE_GROUP_PRICE_DYNAMICS
        + FEATURE_GROUP_STRUCTURE
    ),
    "comb_3_temporal_returns_range": (
        FEATURE_GROUP_TEMPORAL
        + FEATURE_GROUP_RETURNS
        + FEATURE_GROUP_RANGE_POS
    ),
    "comb_4_price_momentum_volatility": (
        FEATURE_GROUP_PRICE_DYNAMICS
        + FEATURE_GROUP_MOMENTUM
        + FEATURE_GROUP_VOLATILITY
    ),
    "comb_5_all_features": FINAL_FEATURES
}

TRAIN_START = "2016-01-26 01:00:00"
TRAIN_END = "2021-12-31 23:59:59"

VALIDATION_START = "2022-01-01 00:00:00"
VALIDATION_END = "2023-12-31 23:59:59"

TEST_START = "2024-01-01 00:00:00"
TEST_END = "2026-08-25 18:00:00"

WF_MIN_TRAIN_SIZE = 10000
WF_VALIDATION_SIZE = 2000
WF_STEP_SIZE = 2000
WF_WINDOW_EXPANDING = True
WF_SHUFFLE = False
WF_CALCULATE_WINDOWS_DYNAMICALLY = True
WF_MIN_WINDOWS_REQUIRED = 3

ML_ALGORITHM = "XGBoost"

MODEL_SEARCH_SPACE = {
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [3, 5, 7],
    "n_estimators": [100, 200, 300],
    "subsample": [0.8, 1.0]
}

XGBOOST_BASE_PARAMS = {
    "learning_rate": 0.05,
    "max_depth": 5,
    "n_estimators": 200,
    "subsample": 1.0
}

XGBOOST_OBJECTIVE = "binary:logistic"
XGBOOST_EVAL_METRIC = "logloss"

RANDOM_SEED = 42
DETERMINISTIC_EXECUTION = True
XGBOOST_N_JOBS = 1

EXPERIMENTAL_FLOW = [
    "PHASE_1_BASELINE",
    "PHASE_2_HYPERPARAMETERS",
    "PHASE_3_THRESHOLDS",
    "PHASE_4_RISK",
    "PHASE_5_VALIDATION",
    "PHASE_6_TEST"
]

PHASE_1_BASELINE = {
    "description": "Evaluacion inicial de targets y combinaciones de features mediante Walk-Forward interno exclusivamente dentro de TRAIN",
    "base_params": XGBOOST_BASE_PARAMS,
    "base_thresholds": {
        "THRESHOLD_LONG": 0.60,
        "THRESHOLD_SHORT": 0.40
    },
    "base_risk": {
        "SL_ATR_MULTIPLIER": 1.5,
        "TP_ATR_MULTIPLIER": 3.0
    },
    "max_candidates_to_advance": 5
}

PHASE_2_HYPERPARAMETERS = {
    "description": "Busqueda de hiperparametros exclusivamente mediante Walk-Forward interno dentro de TRAIN",
    "search_space": MODEL_SEARCH_SPACE,
    "max_candidates_to_advance": 5
}

PHASE_3_THRESHOLDS = {
    "description": "Busqueda de thresholds exclusivamente mediante Walk-Forward interno dentro de TRAIN",
    "search_space": "SIGNAL_SEARCH_SPACE",
    "max_candidates_to_advance": 5
}

PHASE_4_RISK = {
    "description": "Busqueda de SL y TP exclusivamente mediante Walk-Forward interno dentro de TRAIN",
    "search_space": "RISK_SEARCH_SPACE",
    "max_candidates_to_advance": 3
}

PHASE_5_VALIDATION = {
    "description": "Evaluacion unica y aislada del candidato final sobre VALIDATION",
    "max_candidates_to_advance": 1
}

PHASE_6_TEST = {
    "description": "Evaluacion unica y aislada del candidato final sobre TEST sin ninguna modificacion posterior",
    "max_candidates_to_advance": 0
}

SIGNAL_LONG = 1
SIGNAL_SHORT = -1
SIGNAL_NO_TRADE = 0

SIGNAL_SEARCH_SPACE = {
    "THRESHOLD_LONG": [0.55, 0.60, 0.65],
    "THRESHOLD_SHORT": [0.35, 0.40, 0.45]
}

LOGIC_REJECT_INVALID_THRESHOLDS = (
    "THRESHOLD_LONG <= THRESHOLD_SHORT"
)

LOGIC_SIGNAL_LONG = (
    "probability >= THRESHOLD_LONG"
)

LOGIC_SIGNAL_SHORT = (
    "probability <= THRESHOLD_SHORT"
)

LOGIC_SIGNAL_NO_TRADE = (
    "THRESHOLD_SHORT < probability < THRESHOLD_LONG"
)

APPLY_TRADING_COSTS_IN_SIMULATION = True

COMMISSION_PER_TRADE = 0.000035
SPREAD_PIPS = 0.5
SLIPPAGE_PIPS = 0.2

COSTS_APPLIED_ON_ENTRY = True
COSTS_APPLIED_ON_EXIT = True
PREVENT_DOUBLE_COST_APPLICATION = True

RISK_PER_TRADE_PERCENT = 1.0
INITIAL_CAPITAL = 10000.0
MAX_OPEN_POSITIONS = 1

RISK_BASED_POSITION_SIZING = True
RISK_CALCULATION_BASE = "current_equity"
MAX_RISK_PER_TRADE_PERCENT = 1.0

RISK_SEARCH_SPACE = {
    "SL_ATR_MULTIPLIER": [1.0, 1.5, 2.0],
    "TP_ATR_MULTIPLIER": [1.5, 2.0, 3.0, 4.0]
}

MIN_RISK_REWARD_RATIO = 1.5

LOGIC_REJECT_INVALID_RR = (
    "TP_ATR_MULTIPLIER / SL_ATR_MULTIPLIER < MIN_RISK_REWARD_RATIO"
)

INTRABAR_SL_TP_POLICY = "CONSERVATIVE"

INTRABAR_POLICY_DESCRIPTION = (
    "Si una misma vela alcanza SL y TP y no existe informacion intrabar "
    "que permita determinar el orden real, asumir primero SL"
)

MIN_TRADES = 100

MAX_DRAWDOWN = 0.15
MIN_PROFIT_FACTOR = 1.2
MIN_SHARPE = 1.0
MIN_EXPECTANCY_R = 0.05

MIN_WF_STABILITY = 0.60
MIN_POSITIVE_WF_WINDOWS = 7
RANKING_MIN_POSITIVE_WF_WINDOWS = 3
MIN_WIN_RATE = 0.0

USE_TRAIN_VAL_DIFF_AS_HARD_FILTER = False

DEFINITION_PROFIT_FACTOR = (
    "gross_profit / abs(gross_loss) if gross_loss < 0 else "
    "float('inf') if gross_profit > 0 else 0.0"
)

DEFINITION_EXPECTANCY_R = (
    "mean(realized_R_multiple_per_trade)"
)

DEFINITION_WF_STABILITY = (
    "1.0 / (1.0 + std(net_profit_per_window) / "
    "(abs(mean(net_profit_per_window)) + 1e-9))"
)

DEFINITION_POSITIVE_WF_WINDOW = (
    "net_profit > 0 and total_trades > 0"
)

DEFINITION_MAX_TRAIN_VAL_DIFF = (
    "abs(metric_train - metric_val) / "
    "(max(abs(metric_train), abs(metric_val)) + 1e-9)"
)

DEFINITION_SHARPE_RATIO = (
    "mean(daily_returns) / (std(daily_returns) + 1e-9) * sqrt(252)"
)

SHARPE_RETURN_FREQUENCY = "daily"
SHARPE_ANNUALIZATION_FACTOR = 252

DEFINITION_MAX_DRAWDOWN = (
    "max((equity_peak - equity_current) / equity_peak)"
)

APPLY_MAX_TRAIN_VAL_DIFF_TO = [
    "win_rate",
    "profit_factor",
    "sharpe_ratio",
    "expectancy_r"
]

ENFORCE_FEATURE_SANITY_CHECKS = True
ENFORCE_TEMPORAL_CAUSALITY = True
ENFORCE_TARGET_ALIGNMENT = True
ENFORCE_NO_LOOKAHEAD = True
ENFORCE_NO_DATA_LEAKAGE = True

REJECT_CONSTANT_FEATURES = True
REJECT_DUPLICATED_FEATURES = True
REJECT_DUPLICATED_TIMESTAMPS = True
REJECT_UNSORTED_TIMESTAMPS = True
REJECT_INFINITE_VALUES = True
REJECT_REQUIRED_NAN_VALUES = True

VERIFY_FEATURE_AVAILABLE_AT_DECISION_TIME = True
VERIFY_ROLLING_FEATURE_CAUSALITY = True
VERIFY_TARGET_FUTURE_ALIGNMENT = True

ALLOW_FEATURE_ENGINEERING_AFTER_SPLIT = False
FIT_PREPROCESSING_ONLY_ON_TRAIN = True

VALIDATION_USED_FOR_OPTIMIZATION = False
ALLOW_OPTIMIZATION_ON_VALIDATION = False

TEST_USED_FOR_OPTIMIZATION = False
ALLOW_OPTIMIZATION_ON_TEST = False

TEST_CAN_BE_EXECUTED_ONLY_ON_FINAL_CANDIDATE = True
TEST_EXECUTION_COUNT_MAX = 1

HALT_IF_NO_CANDIDATE_PASSES_WF = True
HALT_IF_NO_CANDIDATE_PASSES_VALIDATION = True
HALT_IF_TEST_CONFIGURATION_DIFFERS_FROM_FINAL = True

NORMALIZE_METRICS_BEFORE_SCORING = True

NORMALIZATION_FORMULA_POSITIVE_METRIC = (
    "(x - min(x)) / (max(x) - min(x) + 1e-9)"
)

NORMALIZATION_FORMULA_NEGATIVE_METRIC = (
    "(max(x) - x) / (max(x) - min(x) + 1e-9)"
)

METRIC_DIRECTIONS = {
    "profit_factor": 1,
    "sharpe_ratio": 1,
    "expectancy_r": 1,
    "wf_stability_score": 1,
    "max_drawdown": -1
}

MODEL_SELECTION_SCORE_WEIGHTS = {
    "profit_factor": 0.25,
    "sharpe_ratio": 0.25,
    "expectancy_r": 0.20,
    "wf_stability_score": 0.15,
    "max_drawdown": 0.15
}

SELECTION_PIPELINE_PRIORITY = [
    "INTEGRITY_CHECKS",
    "TEMPORAL_LEAKAGE_CHECKS",
    "HARD_ROBUSTNESS_FILTERS",
    "WF_STABILITY_FILTER",
    "POSITIVE_WF_WINDOWS_FILTER",
    "NORMALIZED_SCORE_RANKING",
    "SINGLE_VALIDATION_EVALUATION",
    "SINGLE_TEST_EXECUTION"
]

HARD_FILTERS_APPLIED_BEFORE_SCORING = True

METRICS_TO_CALCULATE = [
    "total_trades",
    "win_rate",
    "gross_profit",
    "gross_loss",
    "profit_factor",
    "expectancy_r",
    "net_profit",
    "max_drawdown",
    "sharpe_ratio",
    "average_trade",
    "wf_stability_score",
    "positive_wf_windows",
    "wf_total_windows",
    "wf_positive_window_ratio"
]

WF_METRICS_TO_CALCULATE = [
    "total_trades",
    "win_rate",
    "profit_factor",
    "expectancy_r",
    "net_profit",
    "max_drawdown",
    "sharpe_ratio",
    "average_trade"
]

EXPERIMENT_SELECTION_COLUMNS = [
    "experiment_id",
    "phase",
    "target",
    "feature_combination",
    "learning_rate",
    "max_depth",
    "n_estimators",
    "subsample",
    "threshold_long",
    "threshold_short",
    "sl_atr_multiplier",
    "tp_atr_multiplier",
    "risk_reward_ratio",
    "total_trades",
    "win_rate",
    "profit_factor",
    "expectancy_r",
    "net_profit",
    "max_drawdown",
    "sharpe_ratio",
    "wf_stability_score",
    "positive_wf_windows",
    "selection_score",
    "status",
    "rejection_reason"
]

MAX_EXPERIMENTS_LIMIT = 500
COUNT_EVERY_MODEL_EVALUATION_AS_EXPERIMENT = True
HALT_WHEN_EXPERIMENT_LIMIT_REACHED = True

RESULTS_DIR = "results"

EXPERIMENTS_FILE = "experiments_log.csv"
WALK_FORWARD_FILE = "walk_forward_metrics.csv"
FEATURE_IMPORTANCE_FILE = "feature_importance.csv"
TEST_RESULTS_FILE = "test_metrics.csv"

LOG_FILE = "analysis_system.log"

PRESERVE_PREVIOUS_RESULTS = True
UNIQUE_RUN_ID = True
PREVENT_RESULT_OVERWRITE = True

SAVE_FINAL_MODEL_CONFIGURATION = True
FINAL_MODEL_CONFIGURATION_FILE = "final_model_config.json"

SAVE_FINAL_FEATURE_LIST = True
FINAL_FEATURE_LIST_FILE = "final_features.json"

SAVE_DATASET_AUDIT = True
DATASET_AUDIT_FILE = "dataset_audit.json"

SAVE_INTEGRITY_REPORT = True
INTEGRITY_REPORT_FILE = "integrity_report.json"

SAVE_EXECUTION_METADATA = True
EXECUTION_METADATA_FILE = "execution_metadata.json"

REQUIRE_DATASET_TIMESTAMP_COLUMN = True
TIMESTAMP_SORT_ASCENDING = True
TIMESTAMP_UNIQUE_REQUIRED = True

TRAIN_VALIDATION_GAP_REQUIRED = False
VALIDATION_TEST_GAP_REQUIRED = False

TARGET_LOOKAHEAD_ALLOWED = True
TARGET_LOOKAHEAD_MUST_BE_EXCLUDED_FROM_FEATURES = True

FEATURE_LOOKBACK_MAX_BARS = 200

REQUIRE_ALL_FEATURES_TO_BE_PRESENT = True
DROP_ROWS_ONLY_FOR_INITIAL_INDICATOR_WARMUP = True
NEVER_FORWARD_FILL_TARGETS = True
NEVER_BACKFILL_FEATURES = True

POSITION_EXIT_POLICY = "FIRST_TOUCH"
POSITION_ENTRY_POLICY = "NEXT_BAR_OPEN"

USE_NEXT_BAR_OPEN_FOR_ENTRY = True
PREVENT_SAME_BAR_LOOKAHEAD = True

SL_PRICE_REFERENCE = "ENTRY_PRICE"
TP_PRICE_REFERENCE = "ENTRY_PRICE"

ATR_REFERENCE = "ATR_AT_SIGNAL_TIME"
ATR_LOOKAHEAD_ALLOWED = False

EQUITY_UPDATE_AFTER_EACH_TRADE = True
DRAWDOWN_CALCULATION_ON_EQUITY_CURVE = True

MAX_OPEN_POSITIONS = 1
NO_PYRAMIDING = True
NO_HEDGING = True

REQUIRE_POSITIVE_WF_WINDOWS = True

WF_STABILITY_MIN_WINDOWS = 3

MODEL_SELECTION_REQUIRES_ALL_HARD_FILTERS = True

MODEL_SELECTION_TIE_BREAKERS = [
    "lower_max_drawdown",
    "higher_profit_factor",
    "higher_sharpe_ratio",
    "higher_expectancy_r",
    "higher_total_trades"
]

PHASE_5_VALIDATION_MUST_NOT_CHANGE_CONFIGURATION = True
PHASE_6_TEST_MUST_NOT_CHANGE_CONFIGURATION = True

FEATURE_IMPORTANCE_METHOD = "gain"
FEATURE_IMPORTANCE_ONLY_FINAL_CANDIDATE = True

LOG_INTEGRITY_FAILURES = True
LOG_REJECTED_EXPERIMENTS = True
LOG_WALK_FORWARD_WINDOWS = True
LOG_VALIDATION_RESULT = True
LOG_TEST_RESULT = True

REQUIRED_LOG_FIELDS = [
    "run_id",
    "experiment_id",
    "phase",
    "target",
    "feature_combination",
    "train_start",
    "train_end",
    "validation_start",
    "validation_end",
    "test_start",
    "test_end",
    "wf_window_id",
    "wf_train_start",
    "wf_train_end",
    "wf_validation_start",
    "wf_validation_end",
    "model_parameters",
    "threshold_long",
    "threshold_short",
    "sl_atr_multiplier",
    "tp_atr_multiplier",
    "risk_reward_ratio",
    "total_trades",
    "win_rate",
    "profit_factor",
    "expectancy_r",
    "net_profit",
    "max_drawdown",
    "sharpe_ratio",
    "wf_stability_score",
    "positive_wf_windows",
    "selection_score",
    "status",
    "rejection_reason"
]

CONFIG_VERSION = "2.0"
CONFIG_STRICT_MODE = True
FAIL_FAST_ON_CONFIGURATION_ERROR = True
FAIL_FAST_ON_DATA_INTEGRITY_ERROR = True
FAIL_FAST_ON_LEAKAGE_DETECTION = True
FAIL_FAST_ON_INVALID_METRIC = True
FAIL_FAST_ON_INVALID_RISK = True
FAIL_FAST_ON_INVALID_SIGNAL_CONFIGURATION = True