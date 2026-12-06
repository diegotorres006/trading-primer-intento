import json
import logging
import math
import os
import platform
import uuid
from datetime import datetime, timezone
from itertools import product

import numpy as np
import pandas as pd
import xgboost as xgb

import config_v2 as config
from trading_logic_v2 import (
    SIGNAL_LONG,
    SIGNAL_SHORT,
    SIGNAL_NO_TRADE,
    build_position,
    choose_signal,
    pnl_per_unit,
    resolve_bar_exit_values,
    risk_per_unit_at_stop
)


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


class V2Pipeline:

    def __init__(self):
        self.run_id = str(uuid.uuid4())
        self.started_at = datetime.now(timezone.utc)

        run_name = (
            f"run_v2_"
            f"{self.started_at.strftime('%Y%m%d_%H%M%S')}_"
            f"{self.run_id[:8]}"
        )

        self.run_dir = os.path.join(
            config.RESULTS_DIR,
            run_name
        )

        os.makedirs(
            self.run_dir,
            exist_ok=True
        )

        self.logger = self._setup_logging()

        self.dataset = None
        self.development = None
        self.validation = None
        self.test = None

        self.features = None
        self.constant_features = []

        self.experiment_count = 0
        self.model_fit_count = 0
        self.test_execution_count = 0

        self.experiments_log = []
        self.wf_metrics_log = []

        self.bundle_cache = {}

        self.final_candidate = None
        self.validation_result = None
        self.test_result = None

        self._validate_config()

    def _setup_logging(self):
        logger = logging.getLogger(
            f"V2Pipeline_{self.run_id}"
        )

        logger.setLevel(logging.INFO)
        logger.propagate = False

        if logger.handlers:
            logger.handlers.clear()

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )

        file_handler = logging.FileHandler(
            os.path.join(
                self.run_dir,
                config.LOG_FILE
            ),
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
        if config.WF_SHUFFLE:
            raise ConfigError(
                "WF_SHUFFLE debe ser False"
            )

        if (
            config.WF_STEP_SIZE
            <
            config.WF_VALIDATION_SIZE
        ):
            raise ConfigError(
                "WF_STEP_SIZE debe ser >= WF_VALIDATION_SIZE"
            )

        if config.MAX_OPEN_POSITIONS != 1:
            raise ConfigError(
                "V2 requiere MAX_OPEN_POSITIONS = 1"
            )

        if not (
            0
            <
            config.RISK_PER_TRADE_PERCENT
            <=
            100
        ):
            raise ConfigError(
                "RISK_PER_TRADE_PERCENT invalido"
            )

        if config.INITIAL_CAPITAL <= 0:
            raise ConfigError(
                "INITIAL_CAPITAL debe ser > 0"
            )

        if config.HORIZON_BARS <= 0:
            raise ConfigError(
                "HORIZON_BARS debe ser > 0"
            )

        if config.SL_ATR_MULTIPLIER <= 0:
            raise ConfigError(
                "SL_ATR_MULTIPLIER debe ser > 0"
            )

        if config.TP_ATR_MULTIPLIER <= 0:
            raise ConfigError(
                "TP_ATR_MULTIPLIER debe ser > 0"
            )

        if (
            config.TP_ATR_MULTIPLIER
            <=
            config.SL_ATR_MULTIPLIER
        ):
            raise ConfigError(
                "TP_ATR_MULTIPLIER debe ser mayor que SL_ATR_MULTIPLIER"
            )

        if config.CONFLICT_POLICY not in {
            "NO_TRADE",
            "HIGHER_PROBABILITY"
        }:
            raise ConfigError(
                "CONFLICT_POLICY invalido"
            )

        self.logger.info(
            "Configuracion V2 validada"
        )

    def _timestamp(self, value):
        ts = pd.Timestamp(value)

        if ts.tzinfo is None:
            return ts.tz_localize("UTC")

        return ts.tz_convert("UTC")

    def load_data(self):
        if not os.path.exists(
            config.V2_DATASET_PATH
        ):
            raise DataIntegrityError(
                f"No existe {config.V2_DATASET_PATH}. "
                f"Ejecuta primero prepare_dataset_v2.py"
            )

        df = pd.read_csv(
            config.V2_DATASET_PATH
        )

        if df.empty:
            raise DataIntegrityError(
                "dataset_v2.csv esta vacio"
            )

        required = {
            config.TIMESTAMP_COLUMN,
            "open",
            "high",
            "low",
            "close",
            config.ATR_COLUMN,
            "pip_size",
            config.TARGET_LONG,
            config.TARGET_SHORT,
            *config.V2_FEATURES
        }

        missing = sorted(
            required.difference(
                df.columns
            )
        )

        if missing:
            raise DataIntegrityError(
                f"Faltan columnas: {missing}"
            )

        df[
            config.TIMESTAMP_COLUMN
        ] = pd.to_datetime(
            df[
                config.TIMESTAMP_COLUMN
            ],
            utc=True,
            errors="coerce"
        )

        if df[
            config.TIMESTAMP_COLUMN
        ].isna().any():
            raise DataIntegrityError(
                "Timestamps invalidos"
            )

        df.sort_values(
            config.TIMESTAMP_COLUMN,
            inplace=True
        )

        df.reset_index(
            drop=True,
            inplace=True
        )

        if df[
            config.TIMESTAMP_COLUMN
        ].duplicated().any():
            raise DataIntegrityError(
                "Timestamps duplicados"
            )

        invalid_ohlc = (
            (df["high"] < df["open"])
            |
            (df["high"] < df["close"])
            |
            (df["low"] > df["open"])
            |
            (df["low"] > df["close"])
            |
            (df["high"] < df["low"])
        )

        if invalid_ohlc.any():
            raise DataIntegrityError(
                f"OHLC invalidas: {int(invalid_ohlc.sum())}"
            )

        forbidden_features = [
            feature
            for feature in config.V2_FEATURES
            if (
                feature.startswith("future_")
                or
                feature.startswith("target_")
            )
        ]

        if forbidden_features:
            raise LeakageError(
                f"Features con leakage: {forbidden_features}"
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

        dev_start = self._timestamp(
            config.DEVELOPMENT_START
        )

        dev_end = self._timestamp(
            config.DEVELOPMENT_END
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
            dev_start
            <
            dev_end
            <
            validation_start
            <
            validation_end
            <
            test_start
            <
            test_end
        ):
            raise LeakageError(
                "Fechas DEVELOPMENT/VALIDATION/TEST invalidas"
            )

        development = df.loc[
            (
                df[
                    config.TIMESTAMP_COLUMN
                ]
                >=
                dev_start
            )
            &
            (
                df[
                    config.TIMESTAMP_COLUMN
                ]
                <=
                dev_end
            )
        ].copy()

        validation = df.loc[
            (
                df[
                    config.TIMESTAMP_COLUMN
                ]
                >=
                validation_start
            )
            &
            (
                df[
                    config.TIMESTAMP_COLUMN
                ]
                <=
                validation_end
            )
        ].copy()

        test = df.loc[
            (
                df[
                    config.TIMESTAMP_COLUMN
                ]
                >=
                test_start
            )
            &
            (
                df[
                    config.TIMESTAMP_COLUMN
                ]
                <=
                test_end
            )
        ].copy()

        development.reset_index(
            drop=True,
            inplace=True
        )

        validation.reset_index(
            drop=True,
            inplace=True
        )

        test.reset_index(
            drop=True,
            inplace=True
        )

        if development.empty:
            raise DataIntegrityError(
                "DEVELOPMENT vacio"
            )

        if validation.empty:
            raise DataIntegrityError(
                "VALIDATION vacio"
            )

        if test.empty:
            raise DataIntegrityError(
                "TEST vacio"
            )

        features, constants = (
            self._sanitize_features(
                development,
                config.V2_FEATURES
            )
        )

        self.dataset = df
        self.development = development
        self.validation = validation
        self.test = test
        self.features = features
        self.constant_features = constants

        self.logger.info(
            f"Dataset V2: {len(df)} filas"
        )

        self.logger.info(
            f"DEVELOPMENT: {len(development)} filas"
        )

        self.logger.info(
            f"VALIDATION: {len(validation)} filas"
        )

        self.logger.info(
            f"TEST: {len(test)} filas"
        )

        self.logger.info(
            f"Features utilizables: {len(features)}"
        )

        if constants:
            self.logger.info(
                f"Features constantes eliminadas: {constants}"
            )

        self._log_development_target_distribution()

    def _log_development_target_distribution(self):
        purged = self._prepare_training_data(
            self.development
        )

        for target in (
            config.TARGET_LONG,
            config.TARGET_SHORT
        ):
            valid = purged[target]

            positive_rate = float(
                (valid == 1).mean()
            )

            self.logger.info(
                f"{target} DEVELOPMENT_PURGED | "
                f"valid={len(valid)} | "
                f"positive_rate={positive_rate:.4f}"
            )

    def _sanitize_features(
        self,
        df,
        features
    ):
        unique = []
        seen = set()

        for feature in features:
            if feature in seen:
                continue

            seen.add(feature)
            unique.append(feature)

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
                feature.startswith("future_")
                or
                feature.startswith("target_")
            )
        ]

        if forbidden:
            raise LeakageError(
                f"Leakage en features: {forbidden}"
            )

        bad_nan = df[
            unique
        ].columns[
            df[
                unique
            ].isna().any()
        ].tolist()

        if bad_nan:
            raise DataIntegrityError(
                f"NaN en features: {bad_nan}"
            )

        constants = [
            feature
            for feature in unique
            if df[
                feature
            ].nunique(
                dropna=False
            )
            <=
            1
        ]

        usable = [
            feature
            for feature in unique
            if feature not in constants
        ]

        if not usable:
            raise DataIntegrityError(
                "No quedaron features utilizables"
            )

        return usable, constants

    def build_wf_windows(self):
        n = len(
            self.development
        )

        min_train = int(
            config.WF_MIN_TRAIN_SIZE
        )

        validation_size = int(
            config.WF_VALIDATION_SIZE
        )

        step = int(
            config.WF_STEP_SIZE
        )

        min_partial_validation_size = int(
            getattr(
                config,
                "WF_MIN_PARTIAL_VALIDATION_SIZE",
                3000
            )
        )

        if min_train <= 0:
            raise ConfigError(
                "WF_MIN_TRAIN_SIZE debe ser > 0"
            )

        if validation_size <= 0:
            raise ConfigError(
                "WF_VALIDATION_SIZE debe ser > 0"
            )

        if step <= 0:
            raise ConfigError(
                "WF_STEP_SIZE debe ser > 0"
            )

        if min_partial_validation_size <= 0:
            raise ConfigError(
                "WF_MIN_PARTIAL_VALIDATION_SIZE debe ser > 0"
            )

        windows = []

        train_end = min_train

        while train_end < n:
            validation_start = train_end

            remaining = (
                n
                -
                validation_start
            )

            if remaining <= 0:
                break

            if remaining >= validation_size:
                validation_end = (
                    validation_start
                    +
                    validation_size
                )
            else:
                if (
                    remaining
                    <
                    min_partial_validation_size
                ):
                    break

                validation_end = n

            if config.WF_WINDOW_EXPANDING:
                train_start = 0
            else:
                train_start = (
                    train_end
                    -
                    min_train
                )

            windows.append(
                {
                    "train_start": train_start,
                    "train_end": train_end,
                    "validation_start": validation_start,
                    "validation_end": validation_end
                }
            )

            if validation_end == n:
                break

            train_end += step

        if len(windows) < 3:
            raise DataIntegrityError(
                f"Solo hay {len(windows)} ventanas WF"
            )

        return windows

    def _prepare_training_data(
        self,
        df
    ):
        horizon = int(
            config.HORIZON_BARS
        )

        if len(df) <= horizon:
            raise DataIntegrityError(
                "Training insuficiente para purge"
            )

        train = df.iloc[
            :-horizon
        ].copy()

        train.dropna(
            subset=(
                self.features
                +
                [
                    config.TARGET_LONG,
                    config.TARGET_SHORT
                ]
            ),
            inplace=True
        )

        if train.empty:
            raise DataIntegrityError(
                "Training vacio despues de purge"
            )

        for target in (
            config.TARGET_LONG,
            config.TARGET_SHORT
        ):
            if train[
                target
            ].nunique() < 2:
                raise DataIntegrityError(
                    f"{target} tiene una sola clase"
                )

        return train

    def _xgb_params(
        self,
        model_params
    ):
        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "learning_rate": float(
                model_params[
                    "learning_rate"
                ]
            ),
            "max_depth": int(
                model_params[
                    "max_depth"
                ]
            ),
            "subsample": float(
                model_params[
                    "subsample"
                ]
            ),
            "seed": int(
                config.RANDOM_SEED
            ),
            "nthread": 1,
            "tree_method": "hist"
        }

        rounds = int(
            model_params[
                "n_estimators"
            ]
        )

        return params, rounds

    def train_two_models(
        self,
        training_df,
        prediction_df,
        model_params
    ):
        train = (
            self._prepare_training_data(
                training_df
            )
        )

        if prediction_df[
            self.features
        ].isna().any().any():
            raise DataIntegrityError(
                "NaN en prediction_df"
            )

        dtrain_long = xgb.DMatrix(
            train[
                self.features
            ],
            label=train[
                config.TARGET_LONG
            ],
            feature_names=self.features
        )

        dtrain_short = xgb.DMatrix(
            train[
                self.features
            ],
            label=train[
                config.TARGET_SHORT
            ],
            feature_names=self.features
        )

        dpredict = xgb.DMatrix(
            prediction_df[
                self.features
            ],
            feature_names=self.features
        )

        params, rounds = (
            self._xgb_params(
                model_params
            )
        )

        model_long = xgb.train(
            params,
            dtrain_long,
            num_boost_round=rounds,
            verbose_eval=False
        )

        model_short = xgb.train(
            params,
            dtrain_short,
            num_boost_round=rounds,
            verbose_eval=False
        )

        self.model_fit_count += 2

        prob_long = model_long.predict(
            dpredict
        )

        prob_short = model_short.predict(
            dpredict
        )

        if (
            len(prob_long)
            !=
            len(prediction_df)
            or
            len(prob_short)
            !=
            len(prediction_df)
        ):
            raise ExecutionError(
                "Predicciones desalineadas"
            )

        return (
            prob_long,
            prob_short,
            model_long,
            model_short
        )

    def _model_key(
        self,
        model_params
    ):
        return (
            float(
                model_params[
                    "learning_rate"
                ]
            ),
            int(
                model_params[
                    "max_depth"
                ]
            ),
            int(
                model_params[
                    "n_estimators"
                ]
            ),
            float(
                model_params[
                    "subsample"
                ]
            )
        )

    def generate_wf_bundle(
        self,
        model_params
    ):
        key = self._model_key(
            model_params
        )

        if key in self.bundle_cache:
            return self.bundle_cache[
                key
            ]

        bundle = []

        for window_id, window in enumerate(
            self.build_wf_windows()
        ):
            train_df = (
                self.development.iloc[
                    window[
                        "train_start"
                    ]:
                    window[
                        "train_end"
                    ]
                ]
                .copy()
                .reset_index(drop=True)
            )

            validation_df = (
                self.development.iloc[
                    window[
                        "validation_start"
                    ]:
                    window[
                        "validation_end"
                    ]
                ]
                .copy()
                .reset_index(drop=True)
            )

            (
                prob_long,
                prob_short,
                _,
                _
            ) = self.train_two_models(
                train_df,
                validation_df,
                model_params
            )

            bundle.append(
                {
                    "window_id": (
                        window_id
                    ),
                    "train_start": str(
                        train_df[
                            config.TIMESTAMP_COLUMN
                        ].min()
                    ),
                    "train_end": str(
                        train_df[
                            config.TIMESTAMP_COLUMN
                        ].max()
                    ),
                    "validation_start": str(
                        validation_df[
                            config.TIMESTAMP_COLUMN
                        ].min()
                    ),
                    "validation_end": str(
                        validation_df[
                            config.TIMESTAMP_COLUMN
                        ].max()
                    ),
                    "df": validation_df,
                    "prob_long": (
                        prob_long
                    ),
                    "prob_short": (
                        prob_short
                    )
                }
            )

        self.bundle_cache[
            key
        ] = bundle

        return bundle

    def _close_trade(
        self,
        position,
        raw_exit,
        exit_timestamp,
        exit_reason,
        pip_size,
        equity
    ):
        per_unit = pnl_per_unit(
            position,
            raw_exit,
            pip_size
        )

        size = float(
            position[
                "position_size"
            ]
        )

        gross_pnl = (
            per_unit[
                "gross_pnl_per_unit"
            ]
            *
            size
        )

        commission = (
            per_unit[
                "commission_per_unit"
            ]
            *
            size
        )

        net_pnl = (
            per_unit[
                "net_pnl_per_unit"
            ]
            *
            size
        )

        equity_before = equity
        equity_after = (
            equity
            +
            net_pnl
        )

        risk_amount = float(
            position[
                "risk_amount"
            ]
        )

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
            "direction": (
                position[
                    "direction"
                ]
            ),
            "entry_execution_price": (
                position[
                    "entry_execution_price"
                ]
            ),
            "exit_execution_price": (
                per_unit[
                    "exit_execution_price"
                ]
            ),
            "raw_sl_trigger": (
                position[
                    "raw_sl_trigger"
                ]
            ),
            "raw_tp_trigger": (
                position[
                    "raw_tp_trigger"
                ]
            ),
            "position_size": size,
            "risk_amount": (
                risk_amount
            ),
            "gross_pnl": (
                gross_pnl
            ),
            "commission": (
                commission
            ),
            "pnl": (
                net_pnl
            ),
            "realized_r": (
                realized_r
            ),
            "return_pct": (
                return_pct
            ),
            "exit_reason": (
                exit_reason
            )
        }

        return (
            trade,
            equity_after
        )

    def simulate(
        self,
        df,
        prob_long,
        prob_short,
        thresholds,
        return_trades=False
    ):
        if (
            len(df)
            !=
            len(prob_long)
            or
            len(df)
            !=
            len(prob_short)
        ):
            raise ExecutionError(
                "Probabilidades desalineadas"
            )

        threshold_long = float(
            thresholds[
                "THRESHOLD_LONG"
            ]
        )

        threshold_short = float(
            thresholds[
                "THRESHOLD_SHORT"
            ]
        )

        if not (
            0
            <
            threshold_long
            <
            1
            and
            0
            <
            threshold_short
            <
            1
        ):
            raise ExecutionError(
                "Thresholds invalidos"
            )

        equity = float(
            config.INITIAL_CAPITAL
        )

        peak_equity = equity
        max_drawdown = 0.0

        position = None
        trades = []

        horizon = int(
            config.HORIZON_BARS
        )

        last_signal_index = (
            len(df)
            -
            1
            -
            horizon
        )

        risk_fraction = (
            float(
                config.RISK_PER_TRADE_PERCENT
            )
            /
            100.0
        )

        opens = df[
            "open"
        ].to_numpy(
            dtype=float
        )

        highs = df[
            "high"
        ].to_numpy(
            dtype=float
        )

        lows = df[
            "low"
        ].to_numpy(
            dtype=float
        )

        closes = df[
            "close"
        ].to_numpy(
            dtype=float
        )

        atrs = df[
            config.ATR_COLUMN
        ].to_numpy(
            dtype=float
        )

        pip_sizes = df[
            "pip_size"
        ].to_numpy(
            dtype=float
        )

        timestamps = df[
            config.TIMESTAMP_COLUMN
        ].to_numpy()

        for i in range(
            1,
            len(df)
        ):
            was_flat_at_open = (
                position is None
            )

            if position is not None:
                raw_exit, exit_reason = (
                    resolve_bar_exit_values(
                        opens[i],
                        highs[i],
                        lows[i],
                        position
                    )
                )

                held_bars = (
                    i
                    -
                    int(
                        position[
                            "entry_index"
                        ]
                    )
                    +
                    1
                )

                if (
                    raw_exit is None
                    and
                    held_bars >= horizon
                ):
                    raw_exit = closes[i]
                    exit_reason = "TIME_EXIT"

                if raw_exit is not None:
                    trade, equity = (
                        self._close_trade(
                            position,
                            raw_exit,
                            timestamps[i],
                            exit_reason,
                            pip_sizes[i],
                            equity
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

                    position = None

                    if equity <= 0:
                        break

            if not was_flat_at_open:
                continue

            signal_index = (
                i - 1
            )

            if (
                signal_index
                >
                last_signal_index
            ):
                continue

            signal = choose_signal(
                prob_long[
                    signal_index
                ],
                prob_short[
                    signal_index
                ],
                threshold_long,
                threshold_short
            )

            if signal == SIGNAL_NO_TRADE:
                continue

            atr = atrs[
                signal_index
            ]

            if (
                not np.isfinite(
                    atr
                )
                or
                atr <= 0
            ):
                continue

            pip_size = pip_sizes[i]

            blueprint = build_position(
                raw_entry=opens[i],
                atr=atr,
                pip_size=pip_size,
                direction=signal,
                entry_index=i,
                entry_timestamp=timestamps[i]
            )

            risk_amount = (
                equity
                *
                risk_fraction
            )

            if risk_amount <= 0:
                continue

            risk_per_unit = (
                risk_per_unit_at_stop(
                    blueprint,
                    pip_size
                )
            )

            position_size = (
                risk_amount
                /
                risk_per_unit
            )

            if (
                not np.isfinite(
                    position_size
                )
                or
                position_size <= 0
            ):
                continue

            blueprint[
                "risk_amount"
            ] = risk_amount

            blueprint[
                "position_size"
            ] = position_size

            position = blueprint

            raw_exit, exit_reason = (
                resolve_bar_exit_values(
                    opens[i],
                    highs[i],
                    lows[i],
                    position
                )
            )

            if raw_exit is not None:
                trade, equity = (
                    self._close_trade(
                        position,
                        raw_exit,
                        timestamps[i],
                        exit_reason,
                        pip_sizes[i],
                        equity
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

                position = None

                if equity <= 0:
                    break

        if position is not None:
            raise ExecutionError(
                "Quedo una posicion abierta al final. "
                "Revisar last_signal_index/horizon."
            )

        metrics = (
            self._calculate_metrics(
                trades,
                max_drawdown
            )
        )

        if return_trades:
            return metrics, trades

        return metrics

    def _calculate_daily_sharpe(
        self,
        trades
    ):
        if not trades:
            return 0.0, []

        daily_returns = {}

        for trade in trades:
            day = pd.Timestamp(
                trade[
                    "exit_timestamp"
                ]
            ).date()

            daily_returns.setdefault(
                day,
                []
            )

            daily_returns[
                day
            ].append(
                float(
                    trade[
                        "return_pct"
                    ]
                )
            )

        compounded = []

        for day in sorted(
            daily_returns
        ):
            value = 1.0

            for daily_trade_return in (
                daily_returns[
                    day
                ]
            ):
                value *= (
                    1.0
                    +
                    daily_trade_return
                )

            compounded.append(
                value - 1.0
            )

        if len(compounded) < 2:
            return 0.0, compounded

        std = float(
            np.std(
                compounded,
                ddof=1
            )
        )

        if (
            not np.isfinite(std)
            or
            std <= 0
        ):
            return 0.0, compounded

        sharpe = (
            float(
                np.mean(
                    compounded
                )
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
            compounded
        )

    def _calculate_metrics(
        self,
        trades,
        max_drawdown
    ):
        if not trades:
            return {
                "total_trades": 0,
                "long_trades": 0,
                "short_trades": 0,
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
                    config.INITIAL_CAPITAL
                ),
                "daily_returns": []
            }

        pnl = np.array(
            [
                trade[
                    "pnl"
                ]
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

        long_trades = sum(
            1
            for trade in trades
            if trade[
                "direction"
            ] == SIGNAL_LONG
        )

        short_trades = sum(
            1
            for trade in trades
            if trade[
                "direction"
            ] == SIGNAL_SHORT
        )

        gross_profit = (
            float(
                wins.sum()
            )
            if len(wins)
            else 0.0
        )

        gross_loss = (
            float(
                losses.sum()
            )
            if len(losses)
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
            profit_factor = float(
                "inf"
            )
        else:
            profit_factor = 0.0

        net_profit = float(
            pnl.sum()
        )

        expectancy = (
            net_profit
            /
            total_trades
        )

        expectancy_r = float(
            realized_r.mean()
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
            "long_trades": int(
                long_trades
            ),
            "short_trades": int(
                short_trades
            ),
            "winning_trades": int(
                len(wins)
            ),
            "losing_trades": int(
                len(losses)
            ),
            "win_rate": float(
                len(wins)
                /
                total_trades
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
            "expectancy_r": (
                expectancy_r
            ),
            "sum_realized_r": float(
                realized_r.sum()
            ),
            "net_profit": (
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
                config.INITIAL_CAPITAL
                +
                net_profit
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
            m[
                "total_trades"
            ]
            for m in metrics_list
        )

        long_trades = sum(
            m[
                "long_trades"
            ]
            for m in metrics_list
        )

        short_trades = sum(
            m[
                "short_trades"
            ]
            for m in metrics_list
        )

        winning_trades = sum(
            m[
                "winning_trades"
            ]
            for m in metrics_list
        )

        losing_trades = sum(
            m[
                "losing_trades"
            ]
            for m in metrics_list
        )

        gross_profit = sum(
            m[
                "gross_profit"
            ]
            for m in metrics_list
        )

        gross_loss = sum(
            m[
                "gross_loss"
            ]
            for m in metrics_list
        )

        net_profit = sum(
            m[
                "net_profit"
            ]
            for m in metrics_list
        )

        total_r = sum(
            m[
                "sum_realized_r"
            ]
            for m in metrics_list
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
            profit_factor = float(
                "inf"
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
            m[
                "max_drawdown"
            ]
            for m in metrics_list
        )

        pooled_daily_returns = []

        for metrics in metrics_list:
            pooled_daily_returns.extend(
                metrics[
                    "daily_returns"
                ]
            )

        if len(
            pooled_daily_returns
        ) > 1:
            daily_std = float(
                np.std(
                    pooled_daily_returns,
                    ddof=1
                )
            )

            if (
                np.isfinite(
                    daily_std
                )
                and
                daily_std > 0
            ):
                sharpe = (
                    float(
                        np.mean(
                            pooled_daily_returns
                        )
                    )
                    /
                    daily_std
                    *
                    math.sqrt(
                        252.0
                    )
                )
            else:
                sharpe = 0.0
        else:
            sharpe = 0.0

        window_net = np.array(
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
                ]
                >
                0
                and
                m[
                    "total_trades"
                ]
                >
                0
            )
        )

        mean_profit = float(
            np.mean(
                window_net
            )
        )

        std_profit = float(
            np.std(
                window_net
            )
        )

        if mean_profit <= 0:
            stability = 0.0
        else:
            stability = (
                1.0
                /
                (
                    1.0
                    +
                    std_profit
                    /
                    (
                        mean_profit
                        +
                        1e-9
                    )
                )
            )

        total_windows = len(
            metrics_list
        )

        return {
            "total_trades": int(
                total_trades
            ),
            "long_trades": int(
                long_trades
            ),
            "short_trades": int(
                short_trades
            ),
            "winning_trades": int(
                winning_trades
            ),
            "losing_trades": int(
                losing_trades
            ),
            "win_rate": float(
                winning_trades
                /
                total_trades
                if total_trades > 0
                else 0.0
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
                stability
            ),
            "positive_wf_windows": int(
                positive_windows
            ),
            "wf_total_windows": int(
                total_windows
            ),
            "wf_positive_window_ratio": float(
                positive_windows
                /
                total_windows
            ),
            "wf_mean_net_profit": (
                mean_profit
            ),
            "wf_std_net_profit": (
                std_profit
            ),
            "wf_best_net_profit": float(
                np.max(
                    window_net
                )
            ),
            "wf_worst_net_profit": float(
                np.min(
                    window_net
                )
            )
        }

    def _reserve_experiment(self):
        if (
            self.experiment_count
            >=
            config.MAX_EXPERIMENTS_LIMIT
        ):
            raise ExperimentLimitError(
                "MAX_EXPERIMENTS_LIMIT alcanzado"
            )

        self.experiment_count += 1

    def _ranking_eligibility(
        self,
        metrics
    ):
        if (
            metrics[
                "total_trades"
            ]
            <
            config.RANKING_MIN_WF_TRADES
        ):
            return (
                False,
                "RANKING_MIN_WF_TRADES"
            )

        if (
            metrics[
                "positive_wf_windows"
            ]
            <
            config.RANKING_MIN_POSITIVE_WF_WINDOWS
        ):
            return (
                False,
                "RANKING_MIN_POSITIVE_WF_WINDOWS"
            )

        return True, ""

    def _hard_filters(
        self,
        metrics
    ):
        if (
            metrics[
                "total_trades"
            ]
            <
            config.MIN_WF_TRADES
        ):
            return False, "MIN_WF_TRADES"

        if (
            metrics[
                "max_drawdown"
            ]
            >
            config.MAX_DRAWDOWN
        ):
            return False, "MAX_DRAWDOWN"

        if (
            metrics[
                "profit_factor"
            ]
            <
            config.MIN_PROFIT_FACTOR
        ):
            return False, "MIN_PROFIT_FACTOR"

        if (
            metrics[
                "sharpe_ratio"
            ]
            <
            config.MIN_SHARPE
        ):
            return False, "MIN_SHARPE"

        if (
            metrics[
                "expectancy_r"
            ]
            <
            config.MIN_EXPECTANCY_R
        ):
            return False, "MIN_EXPECTANCY_R"

        if (
            metrics[
                "wf_positive_window_ratio"
            ]
            <
            config.MIN_WF_POSITIVE_WINDOW_RATIO
        ):
            return (
                False,
                "MIN_WF_POSITIVE_WINDOW_RATIO"
            )

        return True, ""

    def _validation_filters(
        self,
        metrics
    ):
        if (
            metrics[
                "total_trades"
            ]
            <
            config.MIN_VALIDATION_TRADES
        ):
            return (
                False,
                "MIN_VALIDATION_TRADES"
            )

        if (
            metrics[
                "max_drawdown"
            ]
            >
            config.VALIDATION_MAX_DRAWDOWN
        ):
            return (
                False,
                "VALIDATION_MAX_DRAWDOWN"
            )

        if (
            metrics[
                "profit_factor"
            ]
            <
            config.VALIDATION_MIN_PROFIT_FACTOR
        ):
            return (
                False,
                "VALIDATION_MIN_PROFIT_FACTOR"
            )

        if (
            metrics[
                "sharpe_ratio"
            ]
            <
            config.VALIDATION_MIN_SHARPE
        ):
            return (
                False,
                "VALIDATION_MIN_SHARPE"
            )

        if (
            metrics[
                "expectancy_r"
            ]
            <
            config.VALIDATION_MIN_EXPECTANCY_R
        ):
            return (
                False,
                "VALIDATION_MIN_EXPECTANCY_R"
            )

        return True, ""

    def _result_row(
        self,
        phase,
        model_params,
        thresholds,
        metrics,
        status,
        rejection_reason
    ):
        eligible = False
        ranking_reason = ""

        if (
            "wf_total_windows"
            in metrics
        ):
            (
                eligible,
                ranking_reason
            ) = self._ranking_eligibility(
                metrics
            )

        row = {
            "run_id": (
                self.run_id
            ),
            "experiment_id": str(
                uuid.uuid4()
            ),
            "phase": phase,
            "learning_rate": (
                model_params[
                    "learning_rate"
                ]
            ),
            "max_depth": (
                model_params[
                    "max_depth"
                ]
            ),
            "n_estimators": (
                model_params[
                    "n_estimators"
                ]
            ),
            "subsample": (
                model_params[
                    "subsample"
                ]
            ),
            "THRESHOLD_LONG": (
                thresholds[
                    "THRESHOLD_LONG"
                ]
            ),
            "THRESHOLD_SHORT": (
                thresholds[
                    "THRESHOLD_SHORT"
                ]
            ),
            "SL_ATR_MULTIPLIER": (
                config.SL_ATR_MULTIPLIER
            ),
            "TP_ATR_MULTIPLIER": (
                config.TP_ATR_MULTIPLIER
            ),
            "HORIZON_BARS": (
                config.HORIZON_BARS
            ),
            "status": status,
            "rejection_reason": (
                rejection_reason
            ),
            "ranking_eligible": (
                eligible
            ),
            "ranking_rejection_reason": (
                ranking_reason
            ),
            "selection_score": 0.0
        }

        row.update(
            {
                key: value
                for key, value
                in metrics.items()
                if key != "daily_returns"
            }
        )

        return row

    def evaluate_wf_bundle(
        self,
        phase,
        model_params,
        thresholds,
        bundle
    ):
        self._reserve_experiment()

        window_metrics = []

        for item in bundle:
            metrics = self.simulate(
                item[
                    "df"
                ],
                item[
                    "prob_long"
                ],
                item[
                    "prob_short"
                ],
                thresholds
            )

            window_metrics.append(
                metrics
            )

            wf_row = {
                "run_id": self.run_id,
                "phase": phase,
                "window_id": (
                    item[
                        "window_id"
                    ]
                ),
                "learning_rate": (
                    model_params[
                        "learning_rate"
                    ]
                ),
                "max_depth": (
                    model_params[
                        "max_depth"
                    ]
                ),
                "n_estimators": (
                    model_params[
                        "n_estimators"
                    ]
                ),
                "subsample": (
                    model_params[
                        "subsample"
                    ]
                ),
                "THRESHOLD_LONG": (
                    thresholds[
                        "THRESHOLD_LONG"
                    ]
                ),
                "THRESHOLD_SHORT": (
                    thresholds[
                        "THRESHOLD_SHORT"
                    ]
                ),
                "train_start": (
                    item[
                        "train_start"
                    ]
                ),
                "train_end": (
                    item[
                        "train_end"
                    ]
                ),
                "validation_start": (
                    item[
                        "validation_start"
                    ]
                ),
                "validation_end": (
                    item[
                        "validation_end"
                    ]
                )
            }

            wf_row.update(
                {
                    key: value
                    for key, value
                    in metrics.items()
                    if key != "daily_returns"
                }
            )

            self.wf_metrics_log.append(
                wf_row
            )

        aggregated = (
            self._aggregate_wf_metrics(
                window_metrics
            )
        )

        row = self._result_row(
            phase=phase,
            model_params=model_params,
            thresholds=thresholds,
            metrics=aggregated,
            status="ACCEPTED",
            rejection_reason=""
        )

        self.experiments_log.append(
            row
        )

        return row

    def _normalize_metric(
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

        minimum_finite = float(
            np.min(
                finite_values
            )
        )

        maximum_finite = float(
            np.max(
                finite_values
            )
        )

        clean = values.copy()

        clean[
            np.isnan(
                clean
            )
        ] = minimum_finite

        clean[
            np.isposinf(
                clean
            )
        ] = (
            maximum_finite
            +
            max(
                1.0,
                abs(
                    maximum_finite
                )
                *
                0.10
            )
        )

        clean[
            np.isneginf(
                clean
            )
        ] = (
            minimum_finite
            -
            max(
                1.0,
                abs(
                    minimum_finite
                )
                *
                0.10
            )
        )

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

        if (
            maximum
            -
            minimum
            <=
            1e-12
        ):
            return np.full(
                len(clean),
                0.5
            )

        if direction >= 0:
            return (
                clean
                -
                minimum
            ) / (
                maximum
                -
                minimum
            )

        return (
            maximum
            -
            clean
        ) / (
            maximum
            -
            minimum
        )

    def rank_candidates(
        self,
        results
    ):
        candidates = [
            row
            for row in results
            if (
                row[
                    "status"
                ]
                ==
                "ACCEPTED"
                and
                row.get(
                    "ranking_eligible",
                    False
                )
            )
        ]

        if not candidates:
            return []

        normalized = {}

        for metric in (
            config.MODEL_SELECTION_SCORE_WEIGHTS
        ):
            values = [
                row.get(
                    metric,
                    0.0
                )
                for row in candidates
            ]

            normalized[
                metric
            ] = self._normalize_metric(
                values,
                config.METRIC_DIRECTIONS.get(
                    metric,
                    1
                )
            )

        for index, row in enumerate(
            candidates
        ):
            score = 0.0

            for (
                metric,
                weight
            ) in (
                config.MODEL_SELECTION_SCORE_WEIGHTS.items()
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

            row[
                "selection_score"
            ] = float(
                score
            )

        candidates.sort(
            key=lambda row: (
                row[
                    "selection_score"
                ],
                row[
                    "profit_factor"
                ],
                row[
                    "sharpe_ratio"
                ],
                row[
                    "expectancy_r"
                ],
                -row[
                    "max_drawdown"
                ]
            ),
            reverse=True
        )

        return candidates

    def _params_from_row(
        self,
        row
    ):
        return {
            "learning_rate": float(
                row[
                    "learning_rate"
                ]
            ),
            "max_depth": int(
                row[
                    "max_depth"
                ]
            ),
            "n_estimators": int(
                row[
                    "n_estimators"
                ]
            ),
            "subsample": float(
                row[
                    "subsample"
                ]
            )
        }

    def _thresholds_from_row(
        self,
        row
    ):
        return {
            "THRESHOLD_LONG": float(
                row[
                    "THRESHOLD_LONG"
                ]
            ),
            "THRESHOLD_SHORT": float(
                row[
                    "THRESHOLD_SHORT"
                ]
            )
        }

    def phase_1(self):
        self.logger.info(
            "PHASE 1 BASELINE START"
        )

        bundle = self.generate_wf_bundle(
            config.BASE_MODEL_PARAMS
        )

        baseline = self.evaluate_wf_bundle(
            phase="PHASE_1_BASELINE",
            model_params=dict(
                config.BASE_MODEL_PARAMS
            ),
            thresholds=dict(
                config.BASE_THRESHOLDS
            ),
            bundle=bundle
        )

        self.logger.info(
            f"PHASE 1 END | "
            f"Trades={baseline['total_trades']} | "
            f"PF={baseline['profit_factor']:.4f} | "
            f"Sharpe={baseline['sharpe_ratio']:.4f}"
        )

        return baseline

    def phase_2(self):
        self.logger.info(
            "PHASE 2 HYPERPARAMETERS START"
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

        results = []

        for values_set in product(
            *values
        ):
            model_params = dict(
                zip(
                    keys,
                    values_set
                )
            )

            bundle = (
                self.generate_wf_bundle(
                    model_params
                )
            )

            row = self.evaluate_wf_bundle(
                phase="PHASE_2_HYPERPARAMETERS",
                model_params=model_params,
                thresholds=dict(
                    config.BASE_THRESHOLDS
                ),
                bundle=bundle
            )

            results.append(
                row
            )

        ranked = self.rank_candidates(
            results
        )

        selected = ranked[
            :
            int(
                config.PHASE_2_TOP_MODELS
            )
        ]

        self.logger.info(
            f"PHASE 2 END | "
            f"elegibles={len(ranked)} | "
            f"seleccionados={len(selected)}"
        )

        return selected

    def phase_3(
        self,
        candidates
    ):
        self.logger.info(
            "PHASE 3 THRESHOLDS START"
        )

        best_per_model = []

        for index, candidate in enumerate(
            candidates
        ):
            model_params = (
                self._params_from_row(
                    candidate
                )
            )

            bundle = (
                self.generate_wf_bundle(
                    model_params
                )
            )

            family_results = []

            for (
                threshold_long,
                threshold_short
            ) in product(
                config.THRESHOLD_SEARCH_SPACE[
                    "THRESHOLD_LONG"
                ],
                config.THRESHOLD_SEARCH_SPACE[
                    "THRESHOLD_SHORT"
                ]
            ):
                thresholds = {
                    "THRESHOLD_LONG": float(
                        threshold_long
                    ),
                    "THRESHOLD_SHORT": float(
                        threshold_short
                    )
                }

                row = self.evaluate_wf_bundle(
                    phase="PHASE_3_THRESHOLDS",
                    model_params=model_params,
                    thresholds=thresholds,
                    bundle=bundle
                )

                family_results.append(
                    row
                )

            ranked_family = (
                self.rank_candidates(
                    family_results
                )
            )

            if ranked_family:
                best = ranked_family[0]

                best_per_model.append(
                    best
                )

                self.logger.info(
                    f"PHASE 3 | modelo {index + 1}/"
                    f"{len(candidates)} | "
                    f"LONG={best['THRESHOLD_LONG']} | "
                    f"SHORT={best['THRESHOLD_SHORT']} | "
                    f"Trades={best['total_trades']} | "
                    f"PF={best['profit_factor']:.4f} | "
                    f"Sharpe={best['sharpe_ratio']:.4f}"
                )

        ranked = self.rank_candidates(
            best_per_model
        )

        selected = ranked[
            :
            int(
                config.PHASE_3_TOP_MODELS
            )
        ]

        self.logger.info(
            f"PHASE 3 END | "
            f"seleccionados={len(selected)}"
        )

        return selected

    def phase_4(
        self,
        candidates
    ):
        self.logger.info(
            "PHASE 4 ROBUSTNESS START"
        )

        survivors = []

        for candidate in candidates:
            self._reserve_experiment()

            accepted, reason = (
                self._hard_filters(
                    candidate
                )
            )

            row = dict(
                candidate
            )

            row[
                "experiment_id"
            ] = str(
                uuid.uuid4()
            )

            row[
                "phase"
            ] = "PHASE_4_ROBUSTNESS"

            row[
                "status"
            ] = (
                "ACCEPTED"
                if accepted
                else
                "REJECTED"
            )

            row[
                "rejection_reason"
            ] = reason

            self.experiments_log.append(
                row
            )

            if accepted:
                survivors.append(
                    row
                )

        ranked = self.rank_candidates(
            survivors
        )

        self.logger.info(
            f"PHASE 4 END | "
            f"supervivientes={len(ranked)}"
        )

        return ranked

    def phase_5_validation(
        self,
        candidate
    ):
        self.logger.info(
            "PHASE 5 VALIDATION START"
        )

        model_params = (
            self._params_from_row(
                candidate
            )
        )

        thresholds = (
            self._thresholds_from_row(
                candidate
            )
        )

        (
            prob_long,
            prob_short,
            _,
            _
        ) = self.train_two_models(
            self.development,
            self.validation,
            model_params
        )

        metrics = self.simulate(
            self.validation,
            prob_long,
            prob_short,
            thresholds
        )

        accepted, reason = (
            self._validation_filters(
                metrics
            )
        )

        row = self._result_row(
            phase="PHASE_5_VALIDATION",
            model_params=model_params,
            thresholds=thresholds,
            metrics=metrics,
            status=(
                "ACCEPTED"
                if accepted
                else
                "REJECTED"
            ),
            rejection_reason=reason
        )

        self.experiments_log.append(
            row
        )

        self.validation_result = (
            row
        )

        pd.DataFrame(
            [
                self._serializable_row(
                    row
                )
            ]
        ).to_csv(
            os.path.join(
                self.run_dir,
                config.VALIDATION_RESULTS_FILE
            ),
            index=False
        )

        if not accepted:
            self.logger.warning(
                f"VALIDATION RECHAZADA | "
                f"reason={reason} | "
                f"Trades={metrics['total_trades']} | "
                f"PF={metrics['profit_factor']:.4f} | "
                f"Sharpe={metrics['sharpe_ratio']:.4f} | "
                f"ExpectancyR={metrics['expectancy_r']:.4f} | "
                f"DD={metrics['max_drawdown']:.4f}"
            )

            return False

        self.logger.info(
            f"VALIDATION ACEPTADA | "
            f"Trades={metrics['total_trades']} | "
            f"PF={metrics['profit_factor']:.4f} | "
            f"Sharpe={metrics['sharpe_ratio']:.4f} | "
            f"ExpectancyR={metrics['expectancy_r']:.4f} | "
            f"DD={metrics['max_drawdown']:.4f}"
        )

        return True

    def _save_feature_importance(
        self,
        model,
        filename
    ):
        importance = model.get_score(
            importance_type="gain"
        )

        rows = [
            {
                "feature": feature,
                "gain": gain
            }
            for feature, gain
            in importance.items()
        ]

        frame = pd.DataFrame(
            rows
        )

        if not frame.empty:
            frame.sort_values(
                "gain",
                ascending=False,
                inplace=True
            )

        frame.to_csv(
            os.path.join(
                self.run_dir,
                filename
            ),
            index=False
        )

    def _save_final_config(
        self,
        candidate
    ):
        data = {
            "run_id": self.run_id,
            "features": list(
                self.features
            ),
            "constant_features_removed": list(
                self.constant_features
            ),
            "targets": {
                "long": (
                    config.TARGET_LONG
                ),
                "short": (
                    config.TARGET_SHORT
                )
            },
            "model_params": (
                self._params_from_row(
                    candidate
                )
            ),
            "thresholds": (
                self._thresholds_from_row(
                    candidate
                )
            ),
            "execution": {
                "horizon_bars": (
                    config.HORIZON_BARS
                ),
                "sl_atr_multiplier": (
                    config.SL_ATR_MULTIPLIER
                ),
                "tp_atr_multiplier": (
                    config.TP_ATR_MULTIPLIER
                ),
                "conflict_policy": (
                    config.CONFLICT_POLICY
                ),
                "spread_pips": (
                    config.SPREAD_PIPS
                ),
                "slippage_pips": (
                    config.SLIPPAGE_PIPS
                ),
                "commission_mode": (
                    config.COMMISSION_MODE
                ),
                "commission_rate_per_side": (
                    config.COMMISSION_RATE_PER_SIDE
                )
            }
        }

        with open(
            os.path.join(
                self.run_dir,
                config.FINAL_MODEL_CONFIGURATION_FILE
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

    def phase_6_test(
        self,
        candidate
    ):
        if self.test_execution_count >= 1:
            raise LeakageError(
                "TEST ya fue ejecutado"
            )

        self.test_execution_count += 1

        self.logger.info(
            "PHASE 6 TEST START"
        )

        combined_training = pd.concat(
            [
                self.development,
                self.validation
            ],
            ignore_index=True
        )

        model_params = (
            self._params_from_row(
                candidate
            )
        )

        thresholds = (
            self._thresholds_from_row(
                candidate
            )
        )

        (
            prob_long,
            prob_short,
            model_long,
            model_short
        ) = self.train_two_models(
            combined_training,
            self.test,
            model_params
        )

        metrics, trades = self.simulate(
            self.test,
            prob_long,
            prob_short,
            thresholds,
            return_trades=True
        )

        row = self._result_row(
            phase="PHASE_6_TEST",
            model_params=model_params,
            thresholds=thresholds,
            metrics=metrics,
            status="TEST_COMPLETE",
            rejection_reason=""
        )

        self.experiments_log.append(
            row
        )

        self.test_result = (
            row
        )

        pd.DataFrame(
            [
                self._serializable_row(
                    row
                )
            ]
        ).to_csv(
            os.path.join(
                self.run_dir,
                config.TEST_RESULTS_FILE
            ),
            index=False
        )

        pd.DataFrame(
            [
                self._serializable_row(
                    trade
                )
                for trade in trades
            ]
        ).to_csv(
            os.path.join(
                self.run_dir,
                config.TEST_TRADES_FILE
            ),
            index=False
        )

        self._save_feature_importance(
            model_long,
            config.FEATURE_IMPORTANCE_LONG_FILE
        )

        self._save_feature_importance(
            model_short,
            config.FEATURE_IMPORTANCE_SHORT_FILE
        )

        self._save_final_config(
            candidate
        )

        self.logger.info(
            f"TEST COMPLETE | "
            f"Trades={metrics['total_trades']} | "
            f"PF={metrics['profit_factor']:.4f} | "
            f"Sharpe={metrics['sharpe_ratio']:.4f} | "
            f"ExpectancyR={metrics['expectancy_r']:.4f} | "
            f"DD={metrics['max_drawdown']:.4f} | "
            f"NetProfit={metrics['net_profit']:.2f}"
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

    def save_results(self):
        if self.experiments_log:
            pd.DataFrame(
                [
                    self._serializable_row(
                        row
                    )
                    for row in (
                        self.experiments_log
                    )
                ]
            ).to_csv(
                os.path.join(
                    self.run_dir,
                    config.EXPERIMENTS_FILE
                ),
                index=False
            )

        if self.wf_metrics_log:
            pd.DataFrame(
                [
                    self._serializable_row(
                        row
                    )
                    for row in (
                        self.wf_metrics_log
                    )
                ]
            ).to_csv(
                os.path.join(
                    self.run_dir,
                    config.WALK_FORWARD_FILE
                ),
                index=False
            )

        metadata = {
            "run_id": (
                self.run_id
            ),
            "started_at": (
                self.started_at.isoformat()
            ),
            "finished_at": (
                datetime.now(
                    timezone.utc
                ).isoformat()
            ),
            "experiments_executed": (
                self.experiment_count
            ),
            "model_fits_executed": (
                self.model_fit_count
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
            )
        }

        with open(
            os.path.join(
                self.run_dir,
                config.EXECUTION_METADATA_FILE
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

    def execute(self):
        self.logger.info(
            f"RUN V2 START | {self.run_id}"
        )

        try:
            self.load_data()

            wf_windows = self.build_wf_windows()
            wf_sizes = [
                int(
                    window["validation_end"]
                    -
                    window["validation_start"]
                )
                for window in wf_windows
            ]

            self.logger.info(
                f"WALK FORWARD | "
                f"min_train={int(config.WF_MIN_TRAIN_SIZE)} | "
                f"validation_size={int(config.WF_VALIDATION_SIZE)} | "
                f"step={int(config.WF_STEP_SIZE)} | "
                f"min_partial="
                f"{int(getattr(config, 'WF_MIN_PARTIAL_VALIDATION_SIZE', 3000))} | "
                f"windows={len(wf_windows)} | "
                f"sizes={wf_sizes}"
            )

            self.phase_1()
            self.save_results()

            phase_2 = self.phase_2()
            self.save_results()

            if not phase_2:
                self.logger.warning(
                    "Sin candidatos elegibles en PHASE 2"
                )
                return

            phase_3 = self.phase_3(
                phase_2
            )
            self.save_results()

            if not phase_3:
                self.logger.warning(
                    "Sin candidatos elegibles en PHASE 3"
                )
                return

            phase_4 = self.phase_4(
                phase_3
            )
            self.save_results()

            if not phase_4:
                self.logger.warning(
                    "Ningun candidato supera PHASE 4"
                )
                return

            self.final_candidate = (
                phase_4[0]
            )

            self.logger.info(
                f"CANDIDATO FINAL DEVELOPMENT/WF | "
                f"PF="
                f"{self.final_candidate['profit_factor']:.4f} | "
                f"Sharpe="
                f"{self.final_candidate['sharpe_ratio']:.4f} | "
                f"ExpectancyR="
                f"{self.final_candidate['expectancy_r']:.4f} | "
                f"DD="
                f"{self.final_candidate['max_drawdown']:.4f} | "
                f"Trades="
                f"{self.final_candidate['total_trades']}"
            )

            validation_passed = (
                self.phase_5_validation(
                    self.final_candidate
                )
            )

            self.save_results()

            if not validation_passed:
                self.logger.warning(
                    "V2 fallo VALIDATION 2024. "
                    "TEST 2025-2026 NO sera ejecutado."
                )
                return

            self.phase_6_test(
                self.final_candidate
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
                f"RUN V2 END | "
                f"resultados={self.run_dir}"
            )


if __name__ == "__main__":
    np.random.seed(
        config.RANDOM_SEED
    )

    pipeline = V2Pipeline()
    pipeline.execute()
