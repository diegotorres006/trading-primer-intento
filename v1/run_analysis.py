import os
import json
import uuid
import math
import logging
import platform
from datetime import datetime, timezone
from itertools import product

import numpy as np
import pandas as pd
import xgboost as xgb

import config as config


class ConfigError(Exception):
    pass


class DataIntegrityError(Exception):
    pass


class LeakageError(Exception):
    pass


class ExperimentLimitError(Exception):
    pass


class ExecutionError(Exception):
    pass


class TradingPipeline:

    def __init__(self):
        self.run_id = str(uuid.uuid4())
        self.run_started_at = datetime.now(timezone.utc)

        self.experiment_count = 0
        self.test_execution_count = 0

        results_root = self._cfg("RESULTS_DIR", "results")

        run_name = (
            f"run_"
            f"{self.run_started_at.strftime('%Y%m%d_%H%M%S')}_"
            f"{self.run_id[:8]}"
        )

        self.run_dir = os.path.join(
            results_root,
            run_name
        )

        os.makedirs(
            self.run_dir,
            exist_ok=True
        )

        self.logger = self._setup_logging()

        self.dataset = None
        self.train_data = None
        self.validation_data = None
        self.test_data = None

        self.timestamp_col = None

        self.experiments_log = []
        self.wf_metrics_log = []

        self.final_candidate = None
        self.validation_result = None
        self.test_result = None

        self._validate_config()

    def _cfg(self, name, default=None):
        return getattr(
            config,
            name,
            default
        )

    def _setup_logging(self):
        logger = logging.getLogger(
            f"TradingPipeline_{self.run_id}"
        )

        logger.setLevel(
            logging.INFO
        )

        logger.propagate = False

        if logger.handlers:
            logger.handlers.clear()

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )

        log_name = os.path.basename(
            self._cfg(
                "LOG_FILE",
                "analysis_system.log"
            )
        )

        log_path = os.path.join(
            self.run_dir,
            log_name
        )

        file_handler = logging.FileHandler(
            log_path,
            encoding="utf-8"
        )

        file_handler.setFormatter(
            formatter
        )

        console_handler = logging.StreamHandler()

        console_handler.setFormatter(
            formatter
        )

        logger.addHandler(
            file_handler
        )

        logger.addHandler(
            console_handler
        )

        return logger

    def _validate_config(self):

        required = [
            "DATASET_PATH",
            "TARGETS_TO_TEST",
            "FEATURE_COMBINATIONS_TO_TEST",
            "TRAIN_START",
            "TRAIN_END",
            "VALIDATION_START",
            "VALIDATION_END",
            "TEST_START",
            "TEST_END",
            "WF_MIN_TRAIN_SIZE",
            "WF_VALIDATION_SIZE",
            "WF_STEP_SIZE",
            "MODEL_SEARCH_SPACE",
            "SIGNAL_SEARCH_SPACE",
            "RISK_SEARCH_SPACE",
            "MIN_RISK_REWARD_RATIO",
            "MIN_TRADES",
            "MAX_DRAWDOWN",
            "MIN_PROFIT_FACTOR",
            "MIN_SHARPE",
            "MIN_WF_STABILITY",
            "MIN_POSITIVE_WF_WINDOWS",
            "MAX_EXPERIMENTS_LIMIT",
            "RANDOM_SEED",
            "PHASE_1_BASELINE",
            "PHASE_2_HYPERPARAMETERS",
            "PHASE_3_THRESHOLDS",
            "PHASE_4_RISK",
        ]

        missing = [
            name
            for name in required
            if not hasattr(config, name)
        ]

        if missing:
            raise ConfigError(
                f"Faltan variables obligatorias: {missing}"
            )

        if self._cfg("WF_SHUFFLE", False):
            raise ConfigError(
                "WF_SHUFFLE debe ser False"
            )

        if config.WF_MIN_TRAIN_SIZE <= 0:
            raise ConfigError(
                "WF_MIN_TRAIN_SIZE debe ser > 0"
            )

        if config.WF_VALIDATION_SIZE <= 0:
            raise ConfigError(
                "WF_VALIDATION_SIZE debe ser > 0"
            )

        if config.WF_STEP_SIZE <= 0:
            raise ConfigError(
                "WF_STEP_SIZE debe ser > 0"
            )

        if config.WF_STEP_SIZE < config.WF_VALIDATION_SIZE:
            raise ConfigError(
                "WF_STEP_SIZE debe ser >= WF_VALIDATION_SIZE "
                "para evitar ventanas OOS solapadas"
            )

        if config.MAX_EXPERIMENTS_LIMIT <= 0:
            raise ConfigError(
                "MAX_EXPERIMENTS_LIMIT debe ser > 0"
            )

        if self._cfg(
            "RISK_PER_TRADE_PERCENT",
            1.0
        ) <= 0:
            raise ConfigError(
                "RISK_PER_TRADE_PERCENT debe ser > 0"
            )

        if self._cfg(
            "INITIAL_CAPITAL",
            10000.0
        ) <= 0:
            raise ConfigError(
                "INITIAL_CAPITAL debe ser > 0"
            )

        if self._cfg(
            "MAX_OPEN_POSITIONS",
            1
        ) != 1:
            raise ConfigError(
                "Este simulador requiere MAX_OPEN_POSITIONS = 1"
            )

        self.logger.info(
            "Configuracion validada"
        )

    def _timestamp(self, value):
        return pd.Timestamp(
            value,
            tz="UTC"
        )

    def _detect_timestamp_column(
        self,
        df
    ):

        if "timestamp_utc" in df.columns:
            return "timestamp_utc"

        if "timestamp" in df.columns:
            return "timestamp"

        raise DataIntegrityError(
            "No existe timestamp_utc ni timestamp"
        )

    def load_and_validate_data(self):

        if not os.path.exists(
            config.DATASET_PATH
        ):
            raise DataIntegrityError(
                f"No existe: {config.DATASET_PATH}"
            )

        df = pd.read_csv(
            config.DATASET_PATH
        )

        if df.empty:
            raise DataIntegrityError(
                "Dataset vacio"
            )

        timestamp_col = (
            self._detect_timestamp_column(
                df
            )
        )

        df[timestamp_col] = pd.to_datetime(
            df[timestamp_col],
            utc=True,
            errors="coerce"
        )

        if df[timestamp_col].isna().any():
            raise DataIntegrityError(
                "Existen timestamps invalidos"
            )

        df = (
            df
            .sort_values(timestamp_col)
            .reset_index(drop=True)
        )

        if df[timestamp_col].duplicated().any():
            raise DataIntegrityError(
                "Existen timestamps duplicados"
            )

        if not df[
            timestamp_col
        ].is_monotonic_increasing:
            raise DataIntegrityError(
                "Dataset no ordenado"
            )

        required_market_columns = [
            "open",
            "high",
            "low",
            "close",
            "atr_14",
            "pip_size"
        ]

        missing_market = [
            column
            for column in required_market_columns
            if column not in df.columns
        ]

        if missing_market:
            raise DataIntegrityError(
                f"Faltan columnas: {missing_market}"
            )

        for target in config.TARGETS_TO_TEST:

            if target not in df.columns:
                raise DataIntegrityError(
                    f"Target inexistente: {target}"
                )

        numeric = df.select_dtypes(
            include=[np.number]
        )

        if np.isinf(
            numeric.to_numpy()
        ).any():
            raise DataIntegrityError(
                "Valores infinitos encontrados"
            )

        invalid_ohlc = (
            (df["high"] < df["open"]) |
            (df["high"] < df["close"]) |
            (df["low"] > df["open"]) |
            (df["low"] > df["close"]) |
            (df["high"] < df["low"])
        )

        if invalid_ohlc.any():
            raise DataIntegrityError(
                f"OHLC invalidas: "
                f"{int(invalid_ohlc.sum())}"
            )

        for combination_name, features in (
            config.FEATURE_COMBINATIONS_TO_TEST.items()
        ):

            for feature in features:

                lower = feature.lower()

                if lower.startswith(
                    "future_"
                ):
                    raise LeakageError(
                        f"{combination_name}: "
                        f"feature futura {feature}"
                    )

                if lower.startswith(
                    "target_"
                ):
                    raise LeakageError(
                        f"{combination_name}: "
                        f"target como feature {feature}"
                    )

                if feature not in df.columns:
                    raise DataIntegrityError(
                        f"{combination_name}: "
                        f"feature inexistente {feature}"
                    )

        train_start = self._timestamp(
            config.TRAIN_START
        )

        train_end = self._timestamp(
            config.TRAIN_END
        )

        validation_start = self._timestamp(
            config.VALIDATION_START
        )

        validation_end = self._timestamp(
            config.VALIDATION_END
        )

        test_start = self._timestamp(
            config.TEST_START
        )

        test_end = self._timestamp(
            config.TEST_END
        )

        if not (
            train_start
            < train_end
            < validation_start
            < validation_end
            < test_start
            < test_end
        ):
            raise LeakageError(
                "TRAIN/VALIDATION/TEST incorrectos"
            )

        train_mask = (
            (df[timestamp_col] >= train_start)
            &
            (df[timestamp_col] <= train_end)
        )

        validation_mask = (
            (df[timestamp_col] >= validation_start)
            &
            (df[timestamp_col] <= validation_end)
        )

        test_mask = (
            (df[timestamp_col] >= test_start)
            &
            (df[timestamp_col] <= test_end)
        )

        self.dataset = df

        self.timestamp_col = (
            timestamp_col
        )

        self.train_data = (
            df.loc[train_mask]
            .copy()
            .reset_index(drop=True)
        )

        self.validation_data = (
            df.loc[validation_mask]
            .copy()
            .reset_index(drop=True)
        )

        self.test_data = (
            df.loc[test_mask]
            .copy()
            .reset_index(drop=True)
        )

        if self.train_data.empty:
            raise DataIntegrityError(
                "TRAIN vacio"
            )

        if self.validation_data.empty:
            raise DataIntegrityError(
                "VALIDATION vacio"
            )

        if self.test_data.empty:
            raise DataIntegrityError(
                "TEST vacio"
            )

        self.logger.info(
            f"Dataset cargado: {len(df)} filas"
        )

        self.logger.info(
            f"TRAIN: {len(self.train_data)} filas"
        )

        self.logger.info(
            f"VALIDATION: "
            f"{len(self.validation_data)} filas"
        )

        self.logger.info(
            f"TEST: {len(self.test_data)} filas"
        )

        self._save_dataset_audit()

    def _save_dataset_audit(self):

        audit = {
            "run_id": self.run_id,
            "dataset_path": config.DATASET_PATH,
            "rows_total": len(self.dataset),
            "rows_train": len(self.train_data),
            "rows_validation": len(
                self.validation_data
            ),
            "rows_test": len(self.test_data),
            "first_timestamp": str(
                self.dataset[
                    self.timestamp_col
                ].min()
            ),
            "last_timestamp": str(
                self.dataset[
                    self.timestamp_col
                ].max()
            ),
            "columns": list(
                self.dataset.columns
            ),
            "targets": list(
                config.TARGETS_TO_TEST
            ),
            "feature_combinations": {
                name: list(features)
                for name, features
                in config.FEATURE_COMBINATIONS_TO_TEST.items()
            }
        }

        filename = self._cfg(
            "DATASET_AUDIT_FILE",
            "dataset_audit.json"
        )

        with open(
            os.path.join(
                self.run_dir,
                filename
            ),
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                audit,
                file,
                indent=4,
                default=str
            )

    def _target_horizon(
        self,
        target
    ):

        try:
            return int(
                target.rsplit(
                    "_",
                    1
                )[1]
            )

        except Exception as exc:
            raise ConfigError(
                f"Horizonte invalido: {target}"
            ) from exc

    def _sanitize_features(
        self,
        df,
        features
    ):

        unique = []
        seen = set()

        for feature in features:

            if feature not in seen:
                unique.append(
                    feature
                )
                seen.add(
                    feature
                )

        missing = [
            feature
            for feature in unique
            if feature not in df.columns
        ]

        if missing:
            raise DataIntegrityError(
                f"Features inexistentes: {missing}"
            )

        forbidden = [
            feature
            for feature in unique
            if (
                feature.startswith(
                    "target_"
                )
                or
                feature.startswith(
                    "future_"
                )
            )
        ]

        if forbidden:
            raise LeakageError(
                f"Leakage: {forbidden}"
            )

        if df[
            unique
        ].isna().any().any():

            bad = df[
                unique
            ].columns[
                df[
                    unique
                ].isna().any()
            ].tolist()

            raise DataIntegrityError(
                f"NaN en features: {bad}"
            )

        constant_features = [
            feature
            for feature in unique
            if df[
                feature
            ].nunique(
                dropna=False
            ) <= 1
        ]

        usable = [
            feature
            for feature in unique
            if feature not in constant_features
        ]

        if not usable:
            raise DataIntegrityError(
                "No quedaron features utilizables"
            )

        return (
            usable,
            constant_features
        )

    def build_wf_windows(
        self,
        data
    ):

        n = len(data)

        min_train = int(
            config.WF_MIN_TRAIN_SIZE
        )

        validation_size = int(
            config.WF_VALIDATION_SIZE
        )

        step = int(
            config.WF_STEP_SIZE
        )

        if step < validation_size:
            raise ConfigError(
                "WF_STEP_SIZE produce "
                "validaciones solapadas"
            )

        windows = []

        train_end = min_train

        while True:

            validation_start = (
                train_end
            )

            validation_end = (
                validation_start
                +
                validation_size
            )

            if validation_end > n:
                break

            if self._cfg(
                "WF_WINDOW_EXPANDING",
                True
            ):

                train_start = 0

            else:

                train_start = (
                    train_end
                    -
                    min_train
                )

            train_idx = np.arange(
                train_start,
                train_end
            )

            validation_idx = np.arange(
                validation_start,
                validation_end
            )

            windows.append(
                {
                    "train_idx": train_idx,
                    "validation_idx": (
                        validation_idx
                    )
                }
            )

            train_end += step

        minimum_windows = max(
            3,
            int(
                config.MIN_POSITIVE_WF_WINDOWS
            )
        )

        if len(windows) < minimum_windows:
            raise DataIntegrityError(
                f"WF insuficiente: "
                f"{len(windows)} ventanas"
            )

        return windows

    def _purge_training_tail(
        self,
        df,
        target
    ):

        horizon = self._target_horizon(
            target
        )

        if len(df) <= horizon:
            raise LeakageError(
                "Datos insuficientes para purge"
            )

        return df.iloc[
            :-horizon
        ].copy()

    def _prepare_training_data(
        self,
        df,
        features,
        target
    ):

        train = self._purge_training_tail(
            df,
            target
        )

        train = train.dropna(
            subset=features + [target]
        ).copy()

        if train.empty:
            raise DataIntegrityError(
                "Training vacio"
            )

        unique_targets = train[
            target
        ].unique()

        if len(unique_targets) < 2:
            raise DataIntegrityError(
                "Target con una sola clase"
            )

        return train

    def _create_model_params(
        self,
        model_params
    ):

        params = {
            "objective": (
                "binary:logistic"
            ),
            "eval_metric": (
                "logloss"
            ),
            "learning_rate": float(
                model_params.get(
                    "learning_rate",
                    0.05
                )
            ),
            "max_depth": int(
                model_params.get(
                    "max_depth",
                    5
                )
            ),
            "subsample": float(
                model_params.get(
                    "subsample",
                    1.0
                )
            ),
            "seed": int(
                config.RANDOM_SEED
            ),
            "nthread": 1,
            "tree_method": "hist"
        }

        rounds = int(
            model_params.get(
                "n_estimators",
                200
            )
        )

        return params, rounds

    def train_and_predict(
        self,
        training_df,
        prediction_df,
        features,
        target,
        model_params
    ):

        train = (
            self._prepare_training_data(
                training_df,
                features,
                target
            )
        )

        if prediction_df[
            features
        ].isna().any().any():

            raise DataIntegrityError(
                "NaN en prediction data"
            )

        dtrain = xgb.DMatrix(
            train[features],
            label=train[target],
            feature_names=features
        )

        dpredict = xgb.DMatrix(
            prediction_df[features],
            feature_names=features
        )

        params, rounds = (
            self._create_model_params(
                model_params
            )
        )

        model = xgb.train(
            params,
            dtrain,
            num_boost_round=rounds,
            verbose_eval=False
        )

        predictions = model.predict(
            dpredict
        )

        if len(predictions) != len(
            prediction_df
        ):
            raise ExecutionError(
                "Numero incorrecto "
                "de predicciones"
            )

        return (
            predictions,
            model
        )

    def _validate_signal_params(
        self,
        params
    ):

        long_threshold = float(
            params[
                "THRESHOLD_LONG"
            ]
        )

        short_threshold = float(
            params[
                "THRESHOLD_SHORT"
            ]
        )

        if not (
            0
            <
            short_threshold
            <
            long_threshold
            <
            1
        ):
            return False

        return True

    def _validate_risk_params(
        self,
        params
    ):

        sl = float(
            params[
                "SL_ATR_MULTIPLIER"
            ]
        )

        tp = float(
            params[
                "TP_ATR_MULTIPLIER"
            ]
        )

        if sl <= 0 or tp <= 0:
            return False

        if (
            tp / sl
            <
            config.MIN_RISK_REWARD_RATIO
        ):
            return False

        return True

    def _pip_size(
        self,
        row
    ):

        value = float(
            row["pip_size"]
        )

        if (
            not np.isfinite(value)
            or
            value <= 0
        ):
            raise DataIntegrityError(
                "pip_size invalido"
            )

        return value

    def _commission_per_unit(
        self,
        price
    ):

        rate = float(
            self._cfg(
                "COMMISSION_PER_TRADE",
                0.0
            )
        )

        mode = self._cfg(
            "COMMISSION_MODE",
            "NOTIONAL_RATE_PER_SIDE"
        )

        if mode == "NONE":
            return 0.0

        if mode == (
            "NOTIONAL_RATE_PER_SIDE"
        ):
            return (
                abs(price)
                *
                rate
            )

        raise ConfigError(
            f"COMMISSION_MODE invalido: "
            f"{mode}"
        )

    def _execution_price(
        self,
        raw_price,
        direction,
        is_entry,
        pip_size
    ):

        spread_pips = float(
            self._cfg(
                "SPREAD_PIPS",
                0.0
            )
        )

        slippage_pips = float(
            self._cfg(
                "SLIPPAGE_PIPS",
                0.0
            )
        )

        half_spread = (
            spread_pips
            *
            pip_size
            /
            2.0
        )

        slippage = (
            slippage_pips
            *
            pip_size
        )

        if direction == (
            config.SIGNAL_LONG
        ):

            if is_entry:
                return (
                    raw_price
                    +
                    half_spread
                    +
                    slippage
                )

            return (
                raw_price
                -
                half_spread
                -
                slippage
            )

        if direction == (
            config.SIGNAL_SHORT
        ):

            if is_entry:
                return (
                    raw_price
                    -
                    half_spread
                    -
                    slippage
                )

            return (
                raw_price
                +
                half_spread
                +
                slippage
            )

        raise ExecutionError(
            "Direccion invalida"
        )

    def _signal_from_probability(
        self,
        probability,
        params
    ):

        if probability >= (
            params[
                "THRESHOLD_LONG"
            ]
        ):
            return config.SIGNAL_LONG

        if probability <= (
            params[
                "THRESHOLD_SHORT"
            ]
        ):
            return config.SIGNAL_SHORT

        return config.SIGNAL_NO_TRADE

    def _resolve_bar_exit(
        self,
        row,
        position
    ):

        direction = position[
            "direction"
        ]

        open_price = float(
            row["open"]
        )

        high = float(
            row["high"]
        )

        low = float(
            row["low"]
        )

        sl = position[
            "sl_price"
        ]

        tp = position[
            "tp_price"
        ]

        if direction == (
            config.SIGNAL_LONG
        ):

            if open_price <= sl:
                return (
                    open_price,
                    "SL_GAP"
                )

            if open_price >= tp:
                return (
                    open_price,
                    "TP_GAP"
                )

            sl_hit = (
                low <= sl
            )

            tp_hit = (
                high >= tp
            )

            if (
                sl_hit
                and
                tp_hit
            ):
                return (
                    sl,
                    "SL_AMBIGUOUS"
                )

            if sl_hit:
                return (
                    sl,
                    "SL"
                )

            if tp_hit:
                return (
                    tp,
                    "TP"
                )

        elif direction == (
            config.SIGNAL_SHORT
        ):

            if open_price >= sl:
                return (
                    open_price,
                    "SL_GAP"
                )

            if open_price <= tp:
                return (
                    open_price,
                    "TP_GAP"
                )

            sl_hit = (
                high >= sl
            )

            tp_hit = (
                low <= tp
            )

            if (
                sl_hit
                and
                tp_hit
            ):
                return (
                    sl,
                    "SL_AMBIGUOUS"
                )

            if sl_hit:
                return (
                    sl,
                    "SL"
                )

            if tp_hit:
                return (
                    tp,
                    "TP"
                )

        return (
            None,
            None
        )

    def _close_trade(
        self,
        position,
        raw_exit_price,
        exit_timestamp,
        exit_reason,
        equity,
        pip_size
    ):

        direction = position[
            "direction"
        ]

        exit_price = (
            self._execution_price(
                raw_exit_price,
                direction,
                False,
                pip_size
            )
        )

        entry_price = position[
            "entry_execution_price"
        ]

        size = position[
            "position_size"
        ]

        if direction == (
            config.SIGNAL_LONG
        ):

            gross_per_unit = (
                exit_price
                -
                entry_price
            )

        else:

            gross_per_unit = (
                entry_price
                -
                exit_price
            )

        gross_pnl = (
            gross_per_unit
            *
            size
        )

        entry_commission = (
            self._commission_per_unit(
                entry_price
            )
            *
            size
        )

        exit_commission = (
            self._commission_per_unit(
                exit_price
            )
            *
            size
        )

        commission = (
            entry_commission
            +
            exit_commission
        )

        net_pnl = (
            gross_pnl
            -
            commission
        )

        equity_before = equity

        equity_after = (
            equity
            +
            net_pnl
        )

        risk_amount = position[
            "risk_amount"
        ]

        realized_r = (
            net_pnl / risk_amount
            if risk_amount > 0
            else 0.0
        )

        return_pct = (
            net_pnl / equity_before
            if equity_before > 0
            else 0.0
        )

        trade = {
            "entry_timestamp": (
                position[
                    "entry_timestamp"
                ]
            ),
            "exit_timestamp": (
                exit_timestamp
            ),
            "direction": direction,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "sl_price": position[
                "sl_price"
            ],
            "tp_price": position[
                "tp_price"
            ],
            "position_size": size,
            "risk_amount": risk_amount,
            "gross_pnl": gross_pnl,
            "commission": commission,
            "pnl": net_pnl,
            "realized_r": realized_r,
            "return_pct": return_pct,
            "exit_reason": exit_reason
        }

        return (
            trade,
            equity_after
        )

    def run_trading_simulation(
        self,
        df,
        predictions,
        signal_params,
        risk_params,
        target_horizon
    ):

        if len(df) != len(
            predictions
        ):
            raise ExecutionError(
                "Predicciones desalineadas"
            )

        if not self._validate_signal_params(
            signal_params
        ):
            raise ExecutionError(
                "Thresholds invalidos"
            )

        if not self._validate_risk_params(
            risk_params
        ):
            raise ExecutionError(
                "Riesgo invalido"
            )

        equity = float(
            self._cfg(
                "INITIAL_CAPITAL",
                10000.0
            )
        )

        peak_equity = equity

        max_drawdown = 0.0

        position = None

        trades = []

        equity_curve = [
            equity
        ]

        risk_percent = float(
            self._cfg(
                "RISK_PER_TRADE_PERCENT",
                1.0
            )
        )

        for i in range(
            1,
            len(df)
        ):

            row = df.iloc[i]

            was_flat_at_open = (
                position is None
            )

            if position is not None:

                raw_exit, reason = (
                    self._resolve_bar_exit(
                        row,
                        position
                    )
                )

                held_bars = (
                    i
                    -
                    position[
                        "entry_index"
                    ]
                    +
                    1
                )

                if raw_exit is None:

                    if (
                        held_bars
                        >=
                        target_horizon
                    ):

                        raw_exit = float(
                            row["close"]
                        )

                        reason = (
                            "TIME_EXIT"
                        )

                if raw_exit is not None:

                    pip_size = (
                        self._pip_size(
                            row
                        )
                    )

                    trade, equity = (
                        self._close_trade(
                            position,
                            raw_exit,
                            row[
                                self.timestamp_col
                            ],
                            reason,
                            equity,
                            pip_size
                        )
                    )

                    trades.append(
                        trade
                    )

                    peak_equity = max(
                        peak_equity,
                        equity
                    )

                    if peak_equity > 0:

                        drawdown = (
                            peak_equity
                            -
                            equity
                        ) / peak_equity

                        max_drawdown = max(
                            max_drawdown,
                            drawdown
                        )

                    equity_curve.append(
                        equity
                    )

                    position = None

                    if equity <= 0:
                        break

            if not was_flat_at_open:
                continue

            probability = float(
                predictions[
                    i - 1
                ]
            )

            signal = (
                self._signal_from_probability(
                    probability,
                    signal_params
                )
            )

            if signal == (
                config.SIGNAL_NO_TRADE
            ):
                continue

            signal_row = df.iloc[
                i - 1
            ]

            atr = float(
                signal_row[
                    "atr_14"
                ]
            )

            if (
                not np.isfinite(atr)
                or
                atr <= 0
            ):
                continue

            pip_size = (
                self._pip_size(
                    row
                )
            )

            raw_entry = float(
                row["open"]
            )

            entry_price = (
                self._execution_price(
                    raw_entry,
                    signal,
                    True,
                    pip_size
                )
            )

            sl_distance = (
                atr
                *
                float(
                    risk_params[
                        "SL_ATR_MULTIPLIER"
                    ]
                )
            )

            tp_distance = (
                atr
                *
                float(
                    risk_params[
                        "TP_ATR_MULTIPLIER"
                    ]
                )
            )

            if (
                sl_distance <= 0
                or
                tp_distance <= 0
            ):
                continue

            if signal == (
                config.SIGNAL_LONG
            ):

                sl_price = (
                    entry_price
                    -
                    sl_distance
                )

                tp_price = (
                    entry_price
                    +
                    tp_distance
                )

            else:

                sl_price = (
                    entry_price
                    +
                    sl_distance
                )

                tp_price = (
                    entry_price
                    -
                    tp_distance
                )

            if (
                sl_price <= 0
                or
                tp_price <= 0
            ):
                continue

            risk_amount = (
                equity
                *
                risk_percent
                /
                100.0
            )

            if risk_amount <= 0:
                continue

            estimated_stop = (
                self._execution_price(
                    sl_price,
                    signal,
                    False,
                    pip_size
                )
            )

            if signal == (
                config.SIGNAL_LONG
            ):

                stop_loss_per_unit = (
                    entry_price
                    -
                    estimated_stop
                )

            else:

                stop_loss_per_unit = (
                    estimated_stop
                    -
                    entry_price
                )

            commission_per_unit = (
                self._commission_per_unit(
                    entry_price
                )
                +
                self._commission_per_unit(
                    estimated_stop
                )
            )

            total_risk_per_unit = (
                stop_loss_per_unit
                +
                commission_per_unit
            )

            if total_risk_per_unit <= 0:
                continue

            position_size = (
                risk_amount
                /
                total_risk_per_unit
            )

            if (
                not np.isfinite(
                    position_size
                )
                or
                position_size <= 0
            ):
                continue

            position = {
                "direction": signal,
                "entry_index": i,
                "entry_timestamp": (
                    row[
                        self.timestamp_col
                    ]
                ),
                "entry_execution_price": (
                    entry_price
                ),
                "sl_price": sl_price,
                "tp_price": tp_price,
                "position_size": (
                    position_size
                ),
                "risk_amount": (
                    risk_amount
                )
            }

            raw_exit, reason = (
                self._resolve_bar_exit(
                    row,
                    position
                )
            )

            if raw_exit is not None:

                trade, equity = (
                    self._close_trade(
                        position,
                        raw_exit,
                        row[
                            self.timestamp_col
                        ],
                        reason,
                        equity,
                        pip_size
                    )
                )

                trades.append(
                    trade
                )

                peak_equity = max(
                    peak_equity,
                    equity
                )

                if peak_equity > 0:

                    drawdown = (
                        peak_equity
                        -
                        equity
                    ) / peak_equity

                    max_drawdown = max(
                        max_drawdown,
                        drawdown
                    )

                equity_curve.append(
                    equity
                )

                position = None

                if equity <= 0:
                    break

        if (
            position is not None
            and
            len(df) > 0
        ):

            row = df.iloc[-1]

            pip_size = (
                self._pip_size(
                    row
                )
            )

            trade, equity = (
                self._close_trade(
                    position,
                    float(
                        row["close"]
                    ),
                    row[
                        self.timestamp_col
                    ],
                    "END_OF_PERIOD",
                    equity,
                    pip_size
                )
            )

            trades.append(
                trade
            )

            peak_equity = max(
                peak_equity,
                equity
            )

            if peak_equity > 0:

                drawdown = (
                    peak_equity
                    -
                    equity
                ) / peak_equity

                max_drawdown = max(
                    max_drawdown,
                    drawdown
                )

            equity_curve.append(
                equity
            )

        return self._calculate_metrics(
            trades,
            max_drawdown,
            equity_curve
        )

    def _calculate_daily_sharpe(
        self,
        trades
    ):

        if not trades:
            return 0.0, []

        daily = {}

        for trade in trades:

            timestamp = pd.Timestamp(
                trade[
                    "exit_timestamp"
                ]
            )

            day = timestamp.date()

            daily.setdefault(
                day,
                []
            )

            daily[
                day
            ].append(
                trade[
                    "return_pct"
                ]
            )

        daily_returns = []

        for day in sorted(
            daily
        ):

            compounded = 1.0

            for value in daily[
                day
            ]:

                compounded *= (
                    1.0
                    +
                    value
                )

            daily_returns.append(
                compounded
                -
                1.0
            )

        if len(
            daily_returns
        ) < 2:
            return (
                0.0,
                daily_returns
            )

        std = np.std(
            daily_returns,
            ddof=1
        )

        if (
            not np.isfinite(std)
            or
            std <= 0
        ):
            return (
                0.0,
                daily_returns
            )

        sharpe = (
            np.mean(
                daily_returns
            )
            /
            std
            *
            math.sqrt(
                252.0
            )
        )

        if not np.isfinite(
            sharpe
        ):
            sharpe = 0.0

        return (
            float(sharpe),
            daily_returns
        )

    def _calculate_metrics(
        self,
        trades,
        max_drawdown,
        equity_curve
    ):

        if not trades:

            return {
                "total_trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "win_rate": 0.0,
                "gross_profit": 0.0,
                "gross_loss": 0.0,
                "profit_factor": 0.0,
                "expectancy": 0.0,
                "expectancy_r": 0.0,
                "sum_realized_r": 0.0,
                "net_profit": 0.0,
                "max_drawdown": 0.0,
                "sharpe_ratio": 0.0,
                "average_trade": 0.0,
                "final_equity": float(
                    self._cfg(
                        "INITIAL_CAPITAL",
                        10000.0
                    )
                ),
                "daily_returns": []
            }

        pnl = np.array(
            [
                trade["pnl"]
                for trade in trades
            ],
            dtype=float
        )

        realized_r = np.array(
            [
                trade[
                    "realized_r"
                ]
                for trade in trades
            ],
            dtype=float
        )

        wins = pnl[
            pnl > 0
        ]

        losses = pnl[
            pnl <= 0
        ]

        total_trades = len(
            trades
        )

        winning_trades = len(
            wins
        )

        losing_trades = len(
            losses
        )

        gross_profit = (
            float(
                wins.sum()
            )
            if winning_trades
            else 0.0
        )

        gross_loss = (
            float(
                losses.sum()
            )
            if losing_trades
            else 0.0
        )

        net_profit = float(
            pnl.sum()
        )

        win_rate = (
            winning_trades
            /
            total_trades
        )

        if gross_loss < 0:

            profit_factor = (
                gross_profit
                /
                abs(
                    gross_loss
                )
            )

        elif gross_profit > 0:

            profit_factor = (
                float("inf")
            )

        else:

            profit_factor = 0.0

        expectancy = (
            net_profit
            /
            total_trades
        )

        expectancy_r = float(
            realized_r.mean()
        )

        sum_realized_r = float(
            realized_r.sum()
        )

        sharpe, daily_returns = (
            self._calculate_daily_sharpe(
                trades
            )
        )

        return {
            "total_trades": int(
                total_trades
            ),
            "winning_trades": int(
                winning_trades
            ),
            "losing_trades": int(
                losing_trades
            ),
            "win_rate": float(
                win_rate
            ),
            "gross_profit": (
                gross_profit
            ),
            "gross_loss": (
                gross_loss
            ),
            "profit_factor": float(
                profit_factor
            ),
            "expectancy": float(
                expectancy
            ),
            "expectancy_r": float(
                expectancy_r
            ),
            "sum_realized_r": float(
                sum_realized_r
            ),
            "net_profit": float(
                net_profit
            ),
            "max_drawdown": float(
                max_drawdown
            ),
            "sharpe_ratio": float(
                sharpe
            ),
            "average_trade": float(
                expectancy
            ),
            "final_equity": float(
                equity_curve[-1]
            ),
            "daily_returns": (
                daily_returns
            )
        }

    def _aggregate_wf_metrics(
        self,
        metrics_list
    ):

        if not metrics_list:
            raise ExecutionError(
                "Sin metricas WF"
            )

        total_trades = sum(
            m["total_trades"]
            for m in metrics_list
        )

        winning_trades = sum(
            m["winning_trades"]
            for m in metrics_list
        )

        losing_trades = sum(
            m["losing_trades"]
            for m in metrics_list
        )

        gross_profit = sum(
            m["gross_profit"]
            for m in metrics_list
        )

        gross_loss = sum(
            m["gross_loss"]
            for m in metrics_list
        )

        net_profit = sum(
            m["net_profit"]
            for m in metrics_list
        )

        total_r = sum(
            m["sum_realized_r"]
            for m in metrics_list
        )

        win_rate = (
            winning_trades
            /
            total_trades
            if total_trades > 0
            else 0.0
        )

        if gross_loss < 0:

            profit_factor = (
                gross_profit
                /
                abs(
                    gross_loss
                )
            )

        elif gross_profit > 0:

            profit_factor = (
                float("inf")
            )

        else:

            profit_factor = 0.0

        expectancy = (
            net_profit
            /
            total_trades
            if total_trades > 0
            else 0.0
        )

        expectancy_r = (
            total_r
            /
            total_trades
            if total_trades > 0
            else 0.0
        )

        max_drawdown = max(
            m["max_drawdown"]
            for m in metrics_list
        )

        daily_returns = []

        for metrics in metrics_list:

            daily_returns.extend(
                metrics[
                    "daily_returns"
                ]
            )

        if len(
            daily_returns
        ) > 1:

            std_daily = np.std(
                daily_returns,
                ddof=1
            )

            if (
                np.isfinite(
                    std_daily
                )
                and
                std_daily > 0
            ):

                sharpe = (
                    np.mean(
                        daily_returns
                    )
                    /
                    std_daily
                    *
                    math.sqrt(
                        252.0
                    )
                )

            else:

                sharpe = 0.0

        else:

            sharpe = 0.0

        net_profits = np.array(
            [
                m[
                    "net_profit"
                ]
                for m in metrics_list
            ],
            dtype=float
        )

        positive_windows = sum(
            1
            for m in metrics_list
            if (
                m[
                    "net_profit"
                ] > 0
                and
                m[
                    "total_trades"
                ] > 0
            )
        )

        mean_profit = float(
            np.mean(
                net_profits
            )
        )

        std_profit = float(
            np.std(
                net_profits
            )
        )

        wf_stability_score = (
            1.0
            /
            (
                1.0
                +
                std_profit
                /
                (
                    abs(
                        mean_profit
                    )
                    +
                    1e-9
                )
            )
        )

        return {
            "total_trades": int(
                total_trades
            ),
            "winning_trades": int(
                winning_trades
            ),
            "losing_trades": int(
                losing_trades
            ),
            "win_rate": float(
                win_rate
            ),
            "gross_profit": float(
                gross_profit
            ),
            "gross_loss": float(
                gross_loss
            ),
            "profit_factor": float(
                profit_factor
            ),
            "expectancy": float(
                expectancy
            ),
            "expectancy_r": float(
                expectancy_r
            ),
            "net_profit": float(
                net_profit
            ),
            "max_drawdown": float(
                max_drawdown
            ),
            "sharpe_ratio": float(
                sharpe
            ),
            "average_trade": float(
                expectancy
            ),
            "wf_stability_score": float(
                wf_stability_score
            ),
            "positive_wf_windows": int(
                positive_windows
            ),
            "wf_total_windows": int(
                len(
                    metrics_list
                )
            ),
            "wf_positive_window_ratio": float(
                positive_windows
                /
                len(
                    metrics_list
                )
            ),
            "wf_mean_net_profit": (
                mean_profit
            ),
            "wf_std_net_profit": (
                std_profit
            ),
            "wf_best_net_profit": float(
                np.max(
                    net_profits
                )
            ),
            "wf_worst_net_profit": float(
                np.min(
                    net_profits
                )
            )
        }

    def _ranking_eligibility(
        self,
        metrics
    ):

        if (
            metrics.get(
                "total_trades",
                0
            )
            <
            config.MIN_TRADES
        ):

            return (
                False,
                "RANKING_MIN_TRADES"
            )

        if (
            metrics.get(
              "positive_wf_windows",
                0
              )
      <
      self._cfg(
           "RANKING_MIN_POSITIVE_WF_WINDOWS",
          3
       )
        ):

          return (
        False,
        "RANKING_MIN_POSITIVE_WF_WINDOWS"
    )

        return (
            True,
            ""
        )

    def _minimum_expectancy_r(
        self
    ):

        if hasattr(
            config,
            "MIN_EXPECTANCY_R"
        ):

            return float(
                config.MIN_EXPECTANCY_R
            )

        return None

    def _minimum_expectancy_money(
        self
    ):

        if hasattr(
            config,
            "MIN_EXPECTANCY"
        ):

            return float(
                config.MIN_EXPECTANCY
            )

        return None

    def _apply_wf_hard_filters(
        self,
        metrics
    ):

        if (
            metrics[
                "total_trades"
            ]
            <
            config.MIN_TRADES
        ):
            return (
                False,
                "MIN_TRADES"
            )

        if (
            metrics[
                "max_drawdown"
            ]
            >
            config.MAX_DRAWDOWN
        ):
            return (
                False,
                "MAX_DRAWDOWN"
            )

        if (
            metrics[
                "profit_factor"
            ]
            <
            config.MIN_PROFIT_FACTOR
        ):
            return (
                False,
                "MIN_PROFIT_FACTOR"
            )

        if (
            metrics[
                "sharpe_ratio"
            ]
            <
            config.MIN_SHARPE
        ):
            return (
                False,
                "MIN_SHARPE"
            )

        min_r = (
            self._minimum_expectancy_r()
        )

        if (
            min_r is not None
            and
            metrics[
                "expectancy_r"
            ] < min_r
        ):
            return (
                False,
                "MIN_EXPECTANCY_R"
            )

        min_money = (
            self._minimum_expectancy_money()
        )

        if (
            min_money is not None
            and
            metrics[
                "expectancy"
            ] < min_money
        ):
            return (
                False,
                "MIN_EXPECTANCY"
            )

        if (
            metrics[
                "positive_wf_windows"
            ]
            <
            config.MIN_POSITIVE_WF_WINDOWS
        ):
            return (
                False,
                "MIN_POSITIVE_WF_WINDOWS"
            )

        return (
            True,
            ""
        )

    def _apply_validation_filters(
        self,
        metrics
    ):

        if (
            metrics[
                "total_trades"
            ]
            <
            config.MIN_TRADES
        ):
            return (
                False,
                "MIN_TRADES"
            )

        if (
            metrics[
                "max_drawdown"
            ]
            >
            config.MAX_DRAWDOWN
        ):
            return (
                False,
                "MAX_DRAWDOWN"
            )

        if (
            metrics[
                "profit_factor"
            ]
            <
            config.MIN_PROFIT_FACTOR
        ):
            return (
                False,
                "MIN_PROFIT_FACTOR"
            )

        if (
            metrics[
                "sharpe_ratio"
            ]
            <
            config.MIN_SHARPE
        ):
            return (
                False,
                "MIN_SHARPE"
            )

        min_r = (
            self._minimum_expectancy_r()
        )

        if (
            min_r is not None
            and
            metrics[
                "expectancy_r"
            ] < min_r
        ):
            return (
                False,
                "MIN_EXPECTANCY_R"
            )

        min_money = (
            self._minimum_expectancy_money()
        )

        if (
            min_money is not None
            and
            metrics[
                "expectancy"
            ] < min_money
        ):
            return (
                False,
                "MIN_EXPECTANCY"
            )

        return (
            True,
            ""
        )

    def _reserve_experiment(
        self
    ):

        if (
            self.experiment_count
            >=
            config.MAX_EXPERIMENTS_LIMIT
        ):

            raise ExperimentLimitError(
                f"Limite de experimentos "
                f"{config.MAX_EXPERIMENTS_LIMIT} "
                f"alcanzado"
            )

        self.experiment_count += 1

    def _build_experiment_result(
        self,
        experiment_id,
        phase,
        target,
        combination_name,
        features,
        constant_features,
        model_params,
        signal_params,
        risk_params,
        metrics,
        status,
        rejection_reason
    ):

        risk_rr = (
            float(
                risk_params.get(
                    "TP_ATR_MULTIPLIER",
                    0
                )
            )
            /
            max(
                float(
                    risk_params.get(
                        "SL_ATR_MULTIPLIER",
                        1
                    )
                ),
                1e-12
            )
        )

        result = {
            "run_id": self.run_id,
            "experiment_id": (
                experiment_id
            ),
            "phase": phase,
            "target": target,
            "feature_combination": (
                combination_name
            ),
            "feature_count": len(
                features
            ),
            "features": list(
                features
            ),
            "constant_features_removed": list(
                constant_features
            ),
            "learning_rate": (
                model_params.get(
                    "learning_rate"
                )
            ),
            "max_depth": (
                model_params.get(
                    "max_depth"
                )
            ),
            "n_estimators": (
                model_params.get(
                    "n_estimators"
                )
            ),
            "subsample": (
                model_params.get(
                    "subsample"
                )
            ),
            "THRESHOLD_LONG": (
                signal_params.get(
                    "THRESHOLD_LONG"
                )
            ),
            "THRESHOLD_SHORT": (
                signal_params.get(
                    "THRESHOLD_SHORT"
                )
            ),
            "SL_ATR_MULTIPLIER": (
                risk_params.get(
                    "SL_ATR_MULTIPLIER"
                )
            ),
            "TP_ATR_MULTIPLIER": (
                risk_params.get(
                    "TP_ATR_MULTIPLIER"
                )
            ),
            "risk_reward_ratio": (
                risk_rr
            ),
            "status": status,
            "rejection_reason": (
                rejection_reason
            ),
            "ranking_eligible": False,
            "ranking_rejection_reason": "",
            "selection_score": 0.0
        }

        result.update(
            metrics
        )

        if metrics:

            eligible, ranking_reason = (
                self._ranking_eligibility(
                    metrics
                )
            )

            result[
                "ranking_eligible"
            ] = eligible

            result[
                "ranking_rejection_reason"
            ] = ranking_reason

        return result

    def run_wf_experiment(
        self,
        phase,
        target,
        combination_name,
        features,
        model_params,
        signal_params,
        risk_params,
        apply_hard_filters=False
    ):

        self._reserve_experiment()

        experiment_id = str(
            uuid.uuid4()
        )

        if not self._validate_signal_params(
            signal_params
        ):

            result = (
                self._build_experiment_result(
                    experiment_id,
                    phase,
                    target,
                    combination_name,
                    features,
                    [],
                    model_params,
                    signal_params,
                    risk_params,
                    {},
                    "REJECTED",
                    "INVALID_THRESHOLDS"
                )
            )

            self.experiments_log.append(
                result
            )

            return result

        if not self._validate_risk_params(
            risk_params
        ):

            result = (
                self._build_experiment_result(
                    experiment_id,
                    phase,
                    target,
                    combination_name,
                    features,
                    [],
                    model_params,
                    signal_params,
                    risk_params,
                    {},
                    "REJECTED",
                    "INVALID_RISK_REWARD"
                )
            )

            self.experiments_log.append(
                result
            )

            return result

        try:

            features, constants = (
                self._sanitize_features(
                    self.train_data,
                    features
                )
            )

            windows = (
                self.build_wf_windows(
                    self.train_data
                )
            )

            horizon = (
                self._target_horizon(
                    target
                )
            )

            window_metrics = []

            for window_id, window in enumerate(
                windows
            ):

                train_df = (
                    self.train_data.iloc[
                        window[
                            "train_idx"
                        ]
                    ]
                    .copy()
                )

                wf_validation_df = (
                    self.train_data.iloc[
                        window[
                            "validation_idx"
                        ]
                    ]
                    .copy()
                )

                predictions, _ = (
                    self.train_and_predict(
                        train_df,
                        wf_validation_df,
                        features,
                        target,
                        model_params
                    )
                )

                metrics = (
                    self.run_trading_simulation(
                        wf_validation_df,
                        predictions,
                        signal_params,
                        risk_params,
                        horizon
                    )
                )

                clean_metrics = {
                    key: value
                    for key, value
                    in metrics.items()
                    if key != (
                        "daily_returns"
                    )
                }

                clean_metrics.update(
                    {
                        "run_id": (
                            self.run_id
                        ),
                        "experiment_id": (
                            experiment_id
                        ),
                        "phase": phase,
                        "window_id": (
                            window_id
                        ),
                        "target": target,
                        "feature_combination": (
                            combination_name
                        ),
                        "train_start": str(
                            train_df[
                                self.timestamp_col
                            ].min()
                        ),
                        "train_end": str(
                            train_df[
                                self.timestamp_col
                            ].max()
                        ),
                        "validation_start": str(
                            wf_validation_df[
                                self.timestamp_col
                            ].min()
                        ),
                        "validation_end": str(
                            wf_validation_df[
                                self.timestamp_col
                            ].max()
                        )
                    }
                )

                self.wf_metrics_log.append(
                    clean_metrics
                )

                window_metrics.append(
                    metrics
                )

            aggregated = (
                self._aggregate_wf_metrics(
                    window_metrics
                )
            )

            if apply_hard_filters:

                accepted, reason = (
                    self._apply_wf_hard_filters(
                        aggregated
                    )
                )

            else:

                accepted = True
                reason = ""

            result = (
                self._build_experiment_result(
                    experiment_id,
                    phase,
                    target,
                    combination_name,
                    features,
                    constants,
                    model_params,
                    signal_params,
                    risk_params,
                    aggregated,
                    (
                        "ACCEPTED"
                        if accepted
                        else
                        "REJECTED"
                    ),
                    reason
                )
            )

            self.experiments_log.append(
                result
            )

            return result

        except Exception as exc:

            result = (
                self._build_experiment_result(
                    experiment_id,
                    phase,
                    target,
                    combination_name,
                    features,
                    [],
                    model_params,
                    signal_params,
                    risk_params,
                    {},
                    "ERROR",
                    str(exc)
                )
            )

            self.experiments_log.append(
                result
            )

            self.logger.error(
                f"{phase} | "
                f"{target} | "
                f"{combination_name} | "
                f"{exc}"
            )

            return result

    def _normalized_metric(
        self,
        values,
        direction
    ):

        values = np.asarray(
            values,
            dtype=float
        )

        finite = np.isfinite(
            values
        )

        if not finite.any():

            return np.full(
                len(values),
                0.5
            )

        finite_values = values[
            finite
        ]

        finite_min = float(
            np.min(
                finite_values
            )
        )

        finite_max = float(
            np.max(
                finite_values
            )
        )

        clean = values.copy()

        positive_replacement = (
            finite_max
            +
            max(
                1.0,
                abs(
                    finite_max
                ) * 0.10
            )
        )

        negative_replacement = (
            finite_min
            -
            max(
                1.0,
                abs(
                    finite_min
                ) * 0.10
            )
        )

        clean[
            np.isposinf(
                clean
            )
        ] = positive_replacement

        clean[
            np.isneginf(
                clean
            )
        ] = negative_replacement

        clean[
            np.isnan(
                clean
            )
        ] = finite_min

        minimum = float(
            np.min(
                clean
            )
        )

        maximum = float(
            np.max(
                clean
            )
        )

        span = (
            maximum
            -
            minimum
        )

        if span <= 1e-12:

            return np.full(
                len(clean),
                0.5
            )

        if direction >= 0:

            return (
                clean
                -
                minimum
            ) / span

        return (
            maximum
            -
            clean
        ) / span

    def rank_candidates(
        self,
        results
    ):

        accepted = [
            result
            for result in results
            if (
                result.get(
                    "status"
                ) == "ACCEPTED"
                and
                result.get(
                    "ranking_eligible",
                    False
                )
            )
        ]

        if not accepted:
            return []

        weights = self._cfg(
            "MODEL_SELECTION_SCORE_WEIGHTS",
            {
                "profit_factor": 0.25,
                "sharpe_ratio": 0.25,
                "expectancy_r": 0.20,
                "wf_stability_score": 0.15,
                "max_drawdown": 0.15
            }
        )

        directions = self._cfg(
            "METRIC_DIRECTIONS",
            {
                "profit_factor": 1,
                "sharpe_ratio": 1,
                "expectancy_r": 1,
                "wf_stability_score": 1,
                "max_drawdown": -1
            }
        )

        normalized = {}

        for metric in weights:

            values = [
                result.get(
                    metric,
                    0.0
                )
                for result in accepted
            ]

            normalized[
                metric
            ] = (
                self._normalized_metric(
                    values,
                    directions.get(
                        metric,
                        1
                    )
                )
            )

        for index, result in enumerate(
            accepted
        ):

            score = 0.0

            for metric, weight in (
                weights.items()
            ):

                score += (
                    normalized[
                        metric
                    ][index]
                    *
                    float(
                        weight
                    )
                )

            result[
                "selection_score"
            ] = float(
                score
            )

        accepted.sort(
            key=lambda r: (
                r.get(
                    "selection_score",
                    0.0
                ),
                -r.get(
                    "max_drawdown",
                    1.0
                ),
                r.get(
                    "profit_factor",
                    0.0
                ),
                r.get(
                    "sharpe_ratio",
                    0.0
                ),
                r.get(
                    "expectancy_r",
                    0.0
                ),
                r.get(
                    "total_trades",
                    0
                )
            ),
            reverse=True
        )

        return accepted

    def _base_model_params(
        self
    ):

        return dict(
            config.PHASE_1_BASELINE[
                "base_params"
            ]
        )

    def _base_signal_params(
        self
    ):

        return dict(
            config.PHASE_1_BASELINE[
                "base_thresholds"
            ]
        )

    def _base_risk_params(
        self
    ):

        return dict(
            config.PHASE_1_BASELINE[
                "base_risk"
            ]
        )

    def phase_1(
        self
    ):

        self.logger.info(
            "PHASE 1 START"
        )

        results = []

        for target in (
            config.TARGETS_TO_TEST
        ):

            for (
                combination_name,
                features
            ) in (
                config.FEATURE_COMBINATIONS_TO_TEST.items()
            ):

                result = (
                    self.run_wf_experiment(
                        "PHASE_1_BASELINE",
                        target,
                        combination_name,
                        features,
                        self._base_model_params(),
                        self._base_signal_params(),
                        self._base_risk_params(),
                        apply_hard_filters=False
                    )
                )

                results.append(
                    result
                )

        ranked = (
            self.rank_candidates(
                results
            )
        )

        limit = int(
            config.PHASE_1_BASELINE[
                "max_candidates_to_advance"
            ]
        )

        selected = ranked[
            :limit
        ]

        self.logger.info(
            f"PHASE 1 END | "
            f"elegibles={len(ranked)} | "
            f"candidatos={len(selected)}"
        )

        return selected

    def phase_2(
        self,
        candidates
    ):

        self.logger.info(
            "PHASE 2 START"
        )

        keys = list(
            config.MODEL_SEARCH_SPACE.keys()
        )

        values = [
            config.MODEL_SEARCH_SPACE[
                key
            ]
            for key in keys
        ]

        parameter_sets = [
            dict(
                zip(
                    keys,
                    values_set
                )
            )
            for values_set
            in product(
                *values
            )
        ]

        best_per_family = []

        for candidate_index, candidate in enumerate(
            candidates
        ):

            target = candidate[
                "target"
            ]

            combination_name = (
                candidate[
                    "feature_combination"
                ]
            )

            features = (
                config.FEATURE_COMBINATIONS_TO_TEST[
                    combination_name
                ]
            )

            family_results = []

            self.logger.info(
                f"PHASE 2 | familia "
                f"{candidate_index + 1}/"
                f"{len(candidates)} | "
                f"{target} | "
                f"{combination_name}"
            )

            for model_params in (
                parameter_sets
            ):

                result = (
                    self.run_wf_experiment(
                        "PHASE_2_HYPERPARAMETERS",
                        target,
                        combination_name,
                        features,
                        model_params,
                        self._base_signal_params(),
                        self._base_risk_params(),
                        apply_hard_filters=False
                    )
                )

                family_results.append(
                    result
                )

            ranked_family = (
                self.rank_candidates(
                    family_results
                )
            )

            if ranked_family:

                best = (
                    ranked_family[0]
                )

                best_per_family.append(
                    best
                )

                self.logger.info(
                    f"PHASE 2 | mejor familia | "
                    f"{target} | "
                    f"{combination_name} | "
                    f"trades="
                    f"{best['total_trades']} | "
                    f"PF="
                    f"{best['profit_factor']:.4f} | "
                    f"score="
                    f"{best['selection_score']:.4f}"
                )

            else:

                self.logger.warning(
                    f"PHASE 2 | familia eliminada | "
                    f"{target} | "
                    f"{combination_name} | "
                    f"ninguna configuracion "
                    f"cumple elegibilidad minima"
                )

        ranked = (
            self.rank_candidates(
                best_per_family
            )
        )

        limit = int(
            config.PHASE_2_HYPERPARAMETERS[
                "max_candidates_to_advance"
            ]
        )

        selected = ranked[
            :limit
        ]

        self.logger.info(
            f"PHASE 2 END | "
            f"familias supervivientes="
            f"{len(selected)}"
        )

        return selected

    def phase_3(
        self,
        candidates
    ):

        self.logger.info(
            "PHASE 3 START"
        )

        long_values = (
            config.SIGNAL_SEARCH_SPACE[
                "THRESHOLD_LONG"
            ]
        )

        short_values = (
            config.SIGNAL_SEARCH_SPACE[
                "THRESHOLD_SHORT"
            ]
        )

        best_per_family = []

        for candidate_index, candidate in enumerate(
            candidates
        ):

            target = candidate[
                "target"
            ]

            combination_name = (
                candidate[
                    "feature_combination"
                ]
            )

            features = (
                config.FEATURE_COMBINATIONS_TO_TEST[
                    combination_name
                ]
            )

            model_params = {
                "learning_rate": (
                    candidate[
                        "learning_rate"
                    ]
                ),
                "max_depth": (
                    candidate[
                        "max_depth"
                    ]
                ),
                "n_estimators": (
                    candidate[
                        "n_estimators"
                    ]
                ),
                "subsample": (
                    candidate[
                        "subsample"
                    ]
                )
            }

            family_results = []

            self.logger.info(
                f"PHASE 3 | familia "
                f"{candidate_index + 1}/"
                f"{len(candidates)} | "
                f"{target} | "
                f"{combination_name}"
            )

            for (
                long_threshold,
                short_threshold
            ) in product(
                long_values,
                short_values
            ):

                signal_params = {
                    "THRESHOLD_LONG": float(
                        long_threshold
                    ),
                    "THRESHOLD_SHORT": float(
                        short_threshold
                    )
                }

                if not (
                    self._validate_signal_params(
                        signal_params
                    )
                ):
                    continue

                result = (
                    self.run_wf_experiment(
                        "PHASE_3_THRESHOLDS",
                        target,
                        combination_name,
                        features,
                        model_params,
                        signal_params,
                        self._base_risk_params(),
                        apply_hard_filters=False
                    )
                )

                family_results.append(
                    result
                )

            ranked_family = (
                self.rank_candidates(
                    family_results
                )
            )

            if ranked_family:

                best = (
                    ranked_family[0]
                )

                best_per_family.append(
                    best
                )

                self.logger.info(
                    f"PHASE 3 | mejor familia | "
                    f"{target} | "
                    f"{combination_name} | "
                    f"LONG="
                    f"{best['THRESHOLD_LONG']} | "
                    f"SHORT="
                    f"{best['THRESHOLD_SHORT']} | "
                    f"trades="
                    f"{best['total_trades']} | "
                    f"PF="
                    f"{best['profit_factor']:.4f} | "
                    f"Sharpe="
                    f"{best['sharpe_ratio']:.4f}"
                )

            else:

                self.logger.warning(
                    f"PHASE 3 | familia eliminada | "
                    f"{target} | "
                    f"{combination_name}"
                )

        ranked = (
            self.rank_candidates(
                best_per_family
            )
        )

        limit = int(
            config.PHASE_3_THRESHOLDS[
                "max_candidates_to_advance"
            ]
        )

        selected = ranked[
            :limit
        ]

        self.logger.info(
            f"PHASE 3 END | "
            f"familias supervivientes="
            f"{len(selected)}"
        )

        return selected

    def phase_4(
        self,
        candidates
    ):

        self.logger.info(
            "PHASE 4 START"
        )

        sl_values = (
            config.RISK_SEARCH_SPACE[
                "SL_ATR_MULTIPLIER"
            ]
        )

        tp_values = (
            config.RISK_SEARCH_SPACE[
                "TP_ATR_MULTIPLIER"
            ]
        )

        all_valid_results = []

        for candidate_index, candidate in enumerate(
            candidates
        ):

            target = candidate[
                "target"
            ]

            combination_name = (
                candidate[
                    "feature_combination"
                ]
            )

            features = (
                config.FEATURE_COMBINATIONS_TO_TEST[
                    combination_name
                ]
            )

            model_params = {
                "learning_rate": (
                    candidate[
                        "learning_rate"
                    ]
                ),
                "max_depth": (
                    candidate[
                        "max_depth"
                    ]
                ),
                "n_estimators": (
                    candidate[
                        "n_estimators"
                    ]
                ),
                "subsample": (
                    candidate[
                        "subsample"
                    ]
                )
            }

            signal_params = {
                "THRESHOLD_LONG": (
                    candidate[
                        "THRESHOLD_LONG"
                    ]
                ),
                "THRESHOLD_SHORT": (
                    candidate[
                        "THRESHOLD_SHORT"
                    ]
                )
            }

            family_results = []

            self.logger.info(
                f"PHASE 4 | familia "
                f"{candidate_index + 1}/"
                f"{len(candidates)} | "
                f"{target} | "
                f"{combination_name}"
            )

            for sl, tp in product(
                sl_values,
                tp_values
            ):

                risk_params = {
                    "SL_ATR_MULTIPLIER": float(
                        sl
                    ),
                    "TP_ATR_MULTIPLIER": float(
                        tp
                    )
                }

                if not (
                    self._validate_risk_params(
                        risk_params
                    )
                ):
                    continue

                result = (
                    self.run_wf_experiment(
                        "PHASE_4_RISK",
                        target,
                        combination_name,
                        features,
                        model_params,
                        signal_params,
                        risk_params,
                        apply_hard_filters=True
                    )
                )

                family_results.append(
                    result
                )

            ranked_family = (
                self.rank_candidates(
                    family_results
                )
            )

            if ranked_family:

                best_family = (
                    ranked_family[0]
                )

                all_valid_results.append(
                    best_family
                )

                self.logger.info(
                    f"PHASE 4 | familia PASA filtros | "
                    f"{target} | "
                    f"{combination_name} | "
                    f"SL="
                    f"{best_family['SL_ATR_MULTIPLIER']} | "
                    f"TP="
                    f"{best_family['TP_ATR_MULTIPLIER']} | "
                    f"Trades="
                    f"{best_family['total_trades']} | "
                    f"PF="
                    f"{best_family['profit_factor']:.4f} | "
                    f"Sharpe="
                    f"{best_family['sharpe_ratio']:.4f} | "
                    f"DD="
                    f"{best_family['max_drawdown']:.4f}"
                )

            else:

                rejection_reasons = {}

                for result in family_results:

                    reason = result.get(
                        "rejection_reason",
                        ""
                    )

                    if reason:

                        rejection_reasons[
                            reason
                        ] = (
                            rejection_reasons.get(
                                reason,
                                0
                            )
                            +
                            1
                        )

                self.logger.warning(
                    f"PHASE 4 | familia rechazada | "
                    f"{target} | "
                    f"{combination_name} | "
                    f"razones={rejection_reasons}"
                )

        ranked = (
            self.rank_candidates(
                all_valid_results
            )
        )

        limit = int(
            config.PHASE_4_RISK[
                "max_candidates_to_advance"
            ]
        )

        selected = ranked[
            :limit
        ]

        self.logger.info(
            f"PHASE 4 END | "
            f"familias que superan filtros="
            f"{len(selected)}"
        )

        return selected

    def phase_5_validation(
        self,
        candidates
    ):

        if not candidates:
            return None

        self.logger.info(
            "PHASE 5 VALIDATION START"
        )

        candidate = (
            candidates[0]
        )

        combination_name = (
            candidate[
                "feature_combination"
            ]
        )

        features, constants = (
            self._sanitize_features(
                self.train_data,
                config.FEATURE_COMBINATIONS_TO_TEST[
                    combination_name
                ]
            )
        )

        model_params = {
            "learning_rate": (
                candidate[
                    "learning_rate"
                ]
            ),
            "max_depth": (
                candidate[
                    "max_depth"
                ]
            ),
            "n_estimators": (
                candidate[
                    "n_estimators"
                ]
            ),
            "subsample": (
                candidate[
                    "subsample"
                ]
            )
        }

        signal_params = {
            "THRESHOLD_LONG": (
                candidate[
                    "THRESHOLD_LONG"
                ]
            ),
            "THRESHOLD_SHORT": (
                candidate[
                    "THRESHOLD_SHORT"
                ]
            )
        }

        risk_params = {
            "SL_ATR_MULTIPLIER": (
                candidate[
                    "SL_ATR_MULTIPLIER"
                ]
            ),
            "TP_ATR_MULTIPLIER": (
                candidate[
                    "TP_ATR_MULTIPLIER"
                ]
            )
        }

        predictions, _ = (
            self.train_and_predict(
                self.train_data,
                self.validation_data,
                features,
                candidate[
                    "target"
                ],
                model_params
            )
        )

        horizon = (
            self._target_horizon(
                candidate[
                    "target"
                ]
            )
        )

        metrics = (
            self.run_trading_simulation(
                self.validation_data,
                predictions,
                signal_params,
                risk_params,
                horizon
            )
        )

        accepted, reason = (
            self._apply_validation_filters(
                metrics
            )
        )

        clean_metrics = {
            key: value
            for key, value
            in metrics.items()
            if key != (
                "daily_returns"
            )
        }

        result = (
            self._build_experiment_result(
                str(
                    uuid.uuid4()
                ),
                "PHASE_5_VALIDATION",
                candidate[
                    "target"
                ],
                combination_name,
                features,
                constants,
                model_params,
                signal_params,
                risk_params,
                clean_metrics,
                (
                    "ACCEPTED"
                    if accepted
                    else
                    "REJECTED"
                ),
                reason
            )
        )

        self.experiments_log.append(
            result
        )

        self.validation_result = (
            result
        )

        if not accepted:

            self.logger.warning(
                f"VALIDATION RECHAZADA | "
                f"reason={reason} | "
                f"trades="
                f"{metrics['total_trades']} | "
                f"PF="
                f"{metrics['profit_factor']:.4f} | "
                f"Sharpe="
                f"{metrics['sharpe_ratio']:.4f} | "
                f"DD="
                f"{metrics['max_drawdown']:.4f}"
            )

            return None

        self.logger.info(
            f"VALIDATION ACEPTADA | "
            f"trades="
            f"{metrics['total_trades']} | "
            f"PF="
            f"{metrics['profit_factor']:.4f} | "
            f"Sharpe="
            f"{metrics['sharpe_ratio']:.4f} | "
            f"DD="
            f"{metrics['max_drawdown']:.4f}"
        )

        return candidate

    def phase_6_test(
        self,
        candidate
    ):

        if candidate is None:
            return None

        if self.test_execution_count >= 1:

            raise LeakageError(
                "TEST ya fue ejecutado"
            )

        self.test_execution_count += 1

        self.logger.info(
            "PHASE 6 TEST START"
        )

        combination_name = (
            candidate[
                "feature_combination"
            ]
        )

        full_training = pd.concat(
            [
                self.train_data,
                self.validation_data
            ],
            ignore_index=True
        )

        features, constants = (
            self._sanitize_features(
                full_training,
                config.FEATURE_COMBINATIONS_TO_TEST[
                    combination_name
                ]
            )
        )

        model_params = {
            "learning_rate": (
                candidate[
                    "learning_rate"
                ]
            ),
            "max_depth": (
                candidate[
                    "max_depth"
                ]
            ),
            "n_estimators": (
                candidate[
                    "n_estimators"
                ]
            ),
            "subsample": (
                candidate[
                    "subsample"
                ]
            )
        }

        signal_params = {
            "THRESHOLD_LONG": (
                candidate[
                    "THRESHOLD_LONG"
                ]
            ),
            "THRESHOLD_SHORT": (
                candidate[
                    "THRESHOLD_SHORT"
                ]
            )
        }

        risk_params = {
            "SL_ATR_MULTIPLIER": (
                candidate[
                    "SL_ATR_MULTIPLIER"
                ]
            ),
            "TP_ATR_MULTIPLIER": (
                candidate[
                    "TP_ATR_MULTIPLIER"
                ]
            )
        }

        predictions, final_model = (
            self.train_and_predict(
                full_training,
                self.test_data,
                features,
                candidate[
                    "target"
                ],
                model_params
            )
        )

        horizon = (
            self._target_horizon(
                candidate[
                    "target"
                ]
            )
        )

        metrics = (
            self.run_trading_simulation(
                self.test_data,
                predictions,
                signal_params,
                risk_params,
                horizon
            )
        )

        clean_metrics = {
            key: value
            for key, value
            in metrics.items()
            if key != (
                "daily_returns"
            )
        }

        result = (
            self._build_experiment_result(
                str(
                    uuid.uuid4()
                ),
                "PHASE_6_TEST",
                candidate[
                    "target"
                ],
                combination_name,
                features,
                constants,
                model_params,
                signal_params,
                risk_params,
                clean_metrics,
                "TEST_COMPLETE",
                ""
            )
        )

        self.experiments_log.append(
            result
        )

        self.test_result = result

        test_filename = (
            self._cfg(
                "TEST_RESULTS_FILE",
                "test_metrics.csv"
            )
        )

        pd.DataFrame(
            [
                self._serializable_row(
                    result
                )
            ]
        ).to_csv(
            os.path.join(
                self.run_dir,
                test_filename
            ),
            index=False
        )

        self._save_final_configuration(
            candidate,
            features
        )

        self._save_feature_importance(
            final_model
        )

        self.logger.info(
            f"TEST COMPLETE | "
            f"trades="
            f"{metrics['total_trades']} | "
            f"PF="
            f"{metrics['profit_factor']:.4f} | "
            f"Sharpe="
            f"{metrics['sharpe_ratio']:.4f} | "
            f"DD="
            f"{metrics['max_drawdown']:.4f} | "
            f"NetProfit="
            f"{metrics['net_profit']:.2f}"
        )

        return result

    def _save_final_configuration(
        self,
        candidate,
        features
    ):

        data = {
            "run_id": self.run_id,
            "target": (
                candidate[
                    "target"
                ]
            ),
            "feature_combination": (
                candidate[
                    "feature_combination"
                ]
            ),
            "features": list(
                features
            ),
            "model_params": {
                "learning_rate": (
                    candidate[
                        "learning_rate"
                    ]
                ),
                "max_depth": (
                    candidate[
                        "max_depth"
                    ]
                ),
                "n_estimators": (
                    candidate[
                        "n_estimators"
                    ]
                ),
                "subsample": (
                    candidate[
                        "subsample"
                    ]
                )
            },
            "signal_params": {
                "THRESHOLD_LONG": (
                    candidate[
                        "THRESHOLD_LONG"
                    ]
                ),
                "THRESHOLD_SHORT": (
                    candidate[
                        "THRESHOLD_SHORT"
                    ]
                )
            },
            "risk_params": {
                "SL_ATR_MULTIPLIER": (
                    candidate[
                        "SL_ATR_MULTIPLIER"
                    ]
                ),
                "TP_ATR_MULTIPLIER": (
                    candidate[
                        "TP_ATR_MULTIPLIER"
                    ]
                )
            },
            "risk_reward_ratio": (
                candidate[
                    "risk_reward_ratio"
                ]
            )
        }

        filename = self._cfg(
            "FINAL_MODEL_CONFIGURATION_FILE",
            "final_model_config.json"
        )

        with open(
            os.path.join(
                self.run_dir,
                filename
            ),
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                default=str
            )

        feature_filename = (
            self._cfg(
                "FINAL_FEATURE_LIST_FILE",
                "final_features.json"
            )
        )

        with open(
            os.path.join(
                self.run_dir,
                feature_filename
            ),
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                list(
                    features
                ),
                file,
                indent=4
            )

    def _save_feature_importance(
        self,
        model
    ):

        importance = (
            model.get_score(
                importance_type="gain"
            )
        )

        rows = [
            {
                "feature": feature,
                "gain": gain
            }
            for feature, gain
            in importance.items()
        ]

        dataframe = pd.DataFrame(
            rows
        )

        if not dataframe.empty:

            dataframe = (
                dataframe.sort_values(
                    "gain",
                    ascending=False
                )
            )

        filename = self._cfg(
            "FEATURE_IMPORTANCE_FILE",
            "feature_importance.csv"
        )

        dataframe.to_csv(
            os.path.join(
                self.run_dir,
                filename
            ),
            index=False
        )

    def _serializable_row(
        self,
        row
    ):

        output = {}

        for key, value in (
            row.items()
        ):

            if isinstance(
                value,
                (
                    dict,
                    list,
                    tuple
                )
            ):

                output[
                    key
                ] = json.dumps(
                    value,
                    default=str
                )

            elif isinstance(
                value,
                (
                    np.integer,
                    np.floating
                )
            ):

                output[
                    key
                ] = value.item()

            else:

                output[
                    key
                ] = value

        return output

    def save_results(
        self
    ):

        if self.experiments_log:

            experiments = pd.DataFrame(
                [
                    self._serializable_row(
                        row
                    )
                    for row
                    in self.experiments_log
                ]
            )

            experiments.to_csv(
                os.path.join(
                    self.run_dir,
                    self._cfg(
                        "EXPERIMENTS_FILE",
                        "experiments_log.csv"
                    )
                ),
                index=False
            )

        if self.wf_metrics_log:

            wf = pd.DataFrame(
                [
                    self._serializable_row(
                        row
                    )
                    for row
                    in self.wf_metrics_log
                ]
            )

            wf.to_csv(
                os.path.join(
                    self.run_dir,
                    self._cfg(
                        "WALK_FORWARD_FILE",
                        "walk_forward_metrics.csv"
                    )
                ),
                index=False
            )

        metadata = {
            "run_id": self.run_id,
            "started_at": (
                self.run_started_at.isoformat()
            ),
            "finished_at": (
                datetime.now(
                    timezone.utc
                ).isoformat()
            ),
            "experiments_executed": (
                self.experiment_count
            ),
            "test_executions": (
                self.test_execution_count
            ),
            "python_version": (
                platform.python_version()
            ),
            "pandas_version": (
                pd.__version__
            ),
            "numpy_version": (
                np.__version__
            ),
            "xgboost_version": (
                xgb.__version__
            ),
            "results_directory": (
                self.run_dir
            ),
            "commission_interpretation": (
                self._cfg(
                    "COMMISSION_MODE",
                    "NOTIONAL_RATE_PER_SIDE"
                )
            )
        }

        filename = self._cfg(
            "EXECUTION_METADATA_FILE",
            "execution_metadata.json"
        )

        with open(
            os.path.join(
                self.run_dir,
                filename
            ),
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4,
                default=str
            )

    def execute(
        self
    ):

        self.logger.info(
            f"RUN START | {self.run_id}"
        )

        try:

            self.load_and_validate_data()

            phase_1_candidates = (
                self.phase_1()
            )

            self.save_results()

            if not phase_1_candidates:

                self.logger.warning(
                    "Ningun candidato "
                    "elegible en PHASE 1"
                )

                return

            phase_2_candidates = (
                self.phase_2(
                    phase_1_candidates
                )
            )

            self.save_results()

            if not phase_2_candidates:

                self.logger.warning(
                    "Ningun candidato "
                    "elegible en PHASE 2"
                )

                return

            phase_3_candidates = (
                self.phase_3(
                    phase_2_candidates
                )
            )

            self.save_results()

            if not phase_3_candidates:

                self.logger.warning(
                    "Ningun candidato "
                    "elegible en PHASE 3"
                )

                return

            phase_4_candidates = (
                self.phase_4(
                    phase_3_candidates
                )
            )

            self.save_results()

            if not phase_4_candidates:

                self.logger.warning(
                    "Ningun candidato "
                    "supera PHASE 4"
                )

                return

            self.final_candidate = (
                phase_4_candidates[0]
            )

            self.logger.info(
                f"CANDIDATO FINAL TRAIN/WF | "
                f"target="
                f"{self.final_candidate['target']} | "
                f"features="
                f"{self.final_candidate['feature_combination']} | "
                f"PF="
                f"{self.final_candidate['profit_factor']:.4f} | "
                f"Sharpe="
                f"{self.final_candidate['sharpe_ratio']:.4f} | "
                f"DD="
                f"{self.final_candidate['max_drawdown']:.4f} | "
                f"Trades="
                f"{self.final_candidate['total_trades']}"
            )

            validated_candidate = (
                self.phase_5_validation(
                    [
                        self.final_candidate
                    ]
                )
            )

            self.save_results()

            if validated_candidate is None:

                self.logger.warning(
                    "Candidato fallo VALIDATION. "
                    "TEST NO sera ejecutado."
                )

                return

            self.phase_6_test(
                validated_candidate
            )

        except ExperimentLimitError as exc:

            self.logger.error(
                str(exc)
            )

        except Exception as exc:

            self.logger.exception(
                f"ERROR CRITICO: {exc}"
            )

            raise

        finally:

            self.save_results()

            self.logger.info(
                f"RUN END | "
                f"resultados="
                f"{self.run_dir}"
            )


if __name__ == "__main__":

    np.random.seed(
        config.RANDOM_SEED
    )

    pipeline = (
        TradingPipeline()
    )

    pipeline.execute()