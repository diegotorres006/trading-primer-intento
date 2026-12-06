import json
import logging
import math
import platform
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xgboost as xgb

import config_v3b as config
from trading_logic_v3b import (
    LONG,
    SHORT,
    NO_TRADE,
    build_position,
    pnl_per_unit,
    resolve_bar_exit,
    risk_per_unit_at_stop,
)


class ConfigError(Exception):
    pass


class DataIntegrityError(Exception):
    pass


class ExecutionError(Exception):
    pass


class BacktestV3B:
    def __init__(self):
        self.run_id = str(uuid.uuid4())
        self.started_at = datetime.now(timezone.utc)
        run_name = f"run_v3b_{self.started_at.strftime('%Y%m%d_%H%M%S')}_{self.run_id[:8]}"
        self.run_dir = config.RESULTS_DIR / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.logger = self._setup_logging()
        self.df = None
        self.dev = None
        self.windows = []
        self.fit_count = 0
        self.trades = []
        self.wf_rows = []
        self.threshold_rows = []
        self._validate_config()

    def _setup_logging(self):
        logger = logging.getLogger(f"BacktestV3B_{self.run_id}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.handlers.clear()
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        fh = logging.FileHandler(self.run_dir / "analysis_system_v3b.log", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
        return logger

    def _validate_config(self):
        if config.WF_SHUFFLE:
            raise ConfigError("WF_SHUFFLE debe ser False")
        if config.MAX_OPEN_POSITIONS != 1:
            raise ConfigError("V3B requiere MAX_OPEN_POSITIONS = 1")
        if not 0.0 < config.SELECTION_QUANTILE < 1.0:
            raise ConfigError("SELECTION_QUANTILE invalido")
        if config.CONFLICT_POLICY != "HIGHER_TRAIN_PERCENTILE":
            raise ConfigError("CONFLICT_POLICY debe ser HIGHER_TRAIN_PERCENTILE")
        if config.RISK_PER_TRADE_PERCENT <= 0:
            raise ConfigError("RISK_PER_TRADE_PERCENT debe ser > 0")
        if config.INITIAL_CAPITAL <= 0:
            raise ConfigError("INITIAL_CAPITAL debe ser > 0")
        self.logger.info("Configuracion V3B validada")

    @staticmethod
    def _ts(value):
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")

    def load_data(self):
        if not config.DATASET_PATH.exists():
            raise DataIntegrityError("No existe dataset_v3.csv en la carpeta V3B")

        df = pd.read_csv(config.DATASET_PATH)
        if len(df) != config.EXPECTED_DATASET_ROWS:
            raise DataIntegrityError(f"Filas inesperadas: {len(df)}")

        df[config.TIMESTAMP_COLUMN] = pd.to_datetime(
            df[config.TIMESTAMP_COLUMN], utc=True, errors="coerce"
        )
        if df[config.TIMESTAMP_COLUMN].isna().any():
            raise DataIntegrityError("Hay timestamps invalidos")
        if df[config.TIMESTAMP_COLUMN].duplicated().any():
            raise DataIntegrityError("Hay timestamps duplicados")
        if not df[config.TIMESTAMP_COLUMN].is_monotonic_increasing:
            raise DataIntegrityError("Los timestamps no estan ordenados")

        required = set(
            config.FEATURES
            + [
                config.TIMESTAMP_COLUMN,
                "open",
                "high",
                "low",
                "close",
                config.ATR_COLUMN,
                config.PIP_SIZE_COLUMN,
                config.TARGET_LONG,
                config.TARGET_SHORT,
            ]
        )
        missing = sorted(required - set(df.columns))
        if missing:
            raise DataIntegrityError(f"Faltan columnas: {missing}")

        numeric_required = config.FEATURES + [
            "open", "high", "low", "close", config.ATR_COLUMN, config.PIP_SIZE_COLUMN
        ]
        numeric = df[numeric_required].apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any():
            bad = numeric.columns[numeric.isna().any()].tolist()
            raise DataIntegrityError(f"NaN/no numerico en columnas requeridas: {bad}")
        if np.isinf(numeric.to_numpy(dtype=float)).any():
            raise DataIntegrityError("Hay infinitos en columnas requeridas")
        if (df[config.ATR_COLUMN].astype(float) <= 0).any():
            raise DataIntegrityError("ATR no positivo")
        if (df[config.PIP_SIZE_COLUMN].astype(float) <= 0).any():
            raise DataIntegrityError("pip_size no positivo")

        dev_mask = (
            (df[config.TIMESTAMP_COLUMN] >= self._ts(config.DEVELOPMENT_START))
            & (df[config.TIMESTAMP_COLUMN] <= self._ts(config.DEVELOPMENT_END))
        )
        self.dev = df.loc[dev_mask].reset_index(drop=True)
        self.df = df

        if len(self.dev) != config.EXPECTED_DEVELOPMENT_ROWS:
            raise DataIntegrityError(f"DEVELOPMENT inesperado: {len(self.dev)} filas")

        purge = int(config.HORIZON_BARS)
        audited = self.dev.iloc[:-purge]
        if len(audited) != config.EXPECTED_PURGED_DEVELOPMENT_ROWS:
            raise DataIntegrityError("Purge DEVELOPMENT inesperado")

        long_valid = audited[config.TARGET_LONG].dropna().astype(int)
        short_valid = audited[config.TARGET_SHORT].dropna().astype(int)
        if len(long_valid) != config.EXPECTED_PURGED_DEVELOPMENT_ROWS:
            raise DataIntegrityError("Target LONG incompleto en DEVELOPMENT purgado")
        if len(short_valid) != config.EXPECTED_PURGED_DEVELOPMENT_ROWS:
            raise DataIntegrityError("Target SHORT incompleto en DEVELOPMENT purgado")
        if int(long_valid.sum()) != config.EXPECTED_DEV_LONG_POSITIVES:
            raise DataIntegrityError(
                f"dataset_v3 incorrecto/antiguo: LONG positivos={int(long_valid.sum())}, "
                f"esperados={config.EXPECTED_DEV_LONG_POSITIVES}"
            )
        if int(short_valid.sum()) != config.EXPECTED_DEV_SHORT_POSITIVES:
            raise DataIntegrityError(
                f"dataset_v3 incorrecto/antiguo: SHORT positivos={int(short_valid.sum())}, "
                f"esperados={config.EXPECTED_DEV_SHORT_POSITIVES}"
            )

        self.logger.info("Dataset V3B: %s filas", len(df))
        self.logger.info("DEVELOPMENT: %s filas", len(self.dev))
        self.logger.info("Features: %s", len(config.FEATURES))
        self.logger.info(
            "Dataset fingerprint OK | LONG=%s | SHORT=%s",
            int(long_valid.sum()), int(short_valid.sum())
        )

    def build_windows(self):
        n = len(self.dev)
        train_end = int(config.WF_MIN_TRAIN_SIZE)
        windows = []

        while train_end < n:
            val_start = train_end
            remaining = n - val_start
            if remaining <= 0:
                break
            if remaining >= config.WF_VALIDATION_SIZE:
                val_end = val_start + config.WF_VALIDATION_SIZE
            else:
                if remaining < config.WF_MIN_PARTIAL_VALIDATION_SIZE:
                    break
                val_end = n

            train_start = 0 if config.WF_EXPANDING else max(0, train_end - config.WF_MIN_TRAIN_SIZE)
            windows.append({
                "train_start": train_start,
                "train_end": train_end,
                "val_start": val_start,
                "val_end": val_end,
            })
            if val_end == n:
                break
            train_end += int(config.WF_STEP_SIZE)

        if len(windows) != 7:
            raise DataIntegrityError(f"Se esperaban 7 ventanas WF y se obtuvieron {len(windows)}")
        self.windows = windows
        self.logger.info(
            "WALK FORWARD | windows=%s | sizes=%s",
            len(windows), [w["val_end"] - w["val_start"] for w in windows]
        )

    @staticmethod
    def _model(params):
        return xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=config.RANDOM_STATE,
            n_jobs=config.N_JOBS,
            tree_method=config.TREE_METHOD,
            **params,
        )

    @staticmethod
    def _empirical_percentiles(train_scores, scores):
        sorted_scores = np.sort(np.asarray(train_scores, dtype=float))
        values = np.asarray(scores, dtype=float)
        if len(sorted_scores) == 0:
            raise ExecutionError("Sin scores TRAIN")
        ranks = np.searchsorted(sorted_scores, values, side="right")
        return ranks.astype(float) / float(len(sorted_scores))

    @staticmethod
    def _choose_signal(p_long, p_short, pct_long, pct_short, q_long, q_short):
        long_ready = float(p_long) >= float(q_long)
        short_ready = float(p_short) >= float(q_short)

        if long_ready and short_ready:
            if pct_long > pct_short:
                return LONG, True
            if pct_short > pct_long:
                return SHORT, True
            return NO_TRADE, True
        if long_ready:
            return LONG, False
        if short_ready:
            return SHORT, False
        return NO_TRADE, False

    def _fit_window_models(self, window_index, w):
        purge = int(config.HORIZON_BARS)
        train_end_purged = w["train_end"] - purge
        if train_end_purged <= w["train_start"]:
            raise DataIntegrityError("TRAIN purgado invalido")

        train = self.dev.iloc[w["train_start"]:train_end_purged].copy()
        val = self.dev.iloc[w["val_start"]:w["val_end"]].copy()

        X_train = train[config.FEATURES].astype(float)
        X_val = val[config.FEATURES].astype(float)
        y_long = train[config.TARGET_LONG].astype(int)
        y_short = train[config.TARGET_SHORT].astype(int)

        long_model = self._model(config.LONG_MODEL)
        short_model = self._model(config.SHORT_MODEL)
        long_model.fit(X_train, y_long, verbose=False)
        short_model.fit(X_train, y_short, verbose=False)
        self.fit_count += 2

        train_long = long_model.predict_proba(X_train)[:, 1]
        train_short = short_model.predict_proba(X_train)[:, 1]
        val_long = long_model.predict_proba(X_val)[:, 1]
        val_short = short_model.predict_proba(X_val)[:, 1]

        q_long = float(np.quantile(train_long, config.SELECTION_QUANTILE))
        q_short = float(np.quantile(train_short, config.SELECTION_QUANTILE))
        pct_long = self._empirical_percentiles(train_long, val_long)
        pct_short = self._empirical_percentiles(train_short, val_short)

        signal_rows = max(0, len(val) - config.HORIZON_BARS)
        long_ready = int(np.sum(val_long[:signal_rows] >= q_long))
        short_ready = int(np.sum(val_short[:signal_rows] >= q_short))
        both_ready = int(np.sum(
            (val_long[:signal_rows] >= q_long) & (val_short[:signal_rows] >= q_short)
        ))

        self.threshold_rows.append({
            "run_id": self.run_id,
            "window": window_index,
            "train_start": str(train[config.TIMESTAMP_COLUMN].iloc[0]),
            "train_end": str(train[config.TIMESTAMP_COLUMN].iloc[-1]),
            "oos_start": str(val[config.TIMESTAMP_COLUMN].iloc[0]),
            "oos_end": str(val[config.TIMESTAMP_COLUMN].iloc[-1]),
            "train_rows": int(len(train)),
            "oos_rows": int(len(val)),
            "signal_rows": int(signal_rows),
            "long_q90_probability": q_long,
            "short_q90_probability": q_short,
            "long_ready_rows": long_ready,
            "short_ready_rows": short_ready,
            "both_ready_rows": both_ready,
        })

        return val, val_long, val_short, pct_long, pct_short, q_long, q_short

    def _close_trade(self, position, raw_exit, exit_timestamp, exit_reason, pip_size, equity, window_index):
        per_unit = pnl_per_unit(position, raw_exit, pip_size)
        size = float(position["position_size"])
        gross_pnl = per_unit["gross_pnl_per_unit"] * size
        commission = per_unit["commission_per_unit"] * size
        net_pnl = per_unit["net_pnl_per_unit"] * size
        equity_before = float(equity)
        equity_after = equity_before + net_pnl
        risk_amount = float(position["risk_amount"])
        realized_r = net_pnl / risk_amount if risk_amount > 0 else 0.0
        return_pct = net_pnl / equity_before if equity_before > 0 else 0.0

        trade = {
            "run_id": self.run_id,
            "window": window_index,
            "signal_timestamp": position["signal_timestamp"],
            "entry_timestamp": position["entry_timestamp"],
            "exit_timestamp": exit_timestamp,
            "direction": "LONG" if position["direction"] == LONG else "SHORT",
            "model_probability": position["model_probability"],
            "train_percentile": position["train_percentile"],
            "other_probability": position["other_probability"],
            "other_train_percentile": position["other_train_percentile"],
            "conflict_signal": position["conflict_signal"],
            "entry_execution_price": position["entry_execution_price"],
            "exit_execution_price": per_unit["exit_execution_price"],
            "raw_sl_trigger": position["raw_sl_trigger"],
            "raw_tp_trigger": position["raw_tp_trigger"],
            "position_size": size,
            "risk_amount": risk_amount,
            "gross_pnl": gross_pnl,
            "commission": commission,
            "pnl": net_pnl,
            "realized_r": realized_r,
            "return_pct": return_pct,
            "equity_before": equity_before,
            "equity_after": equity_after,
            "exit_reason": exit_reason,
        }
        return trade, equity_after

    def simulate_window(
        self,
        window_index,
        df,
        prob_long,
        prob_short,
        pct_long,
        pct_short,
        q_long,
        q_short,
        starting_equity,
    ):
        n = len(df)
        arrays = [prob_long, prob_short, pct_long, pct_short]
        if any(len(a) != n for a in arrays):
            raise ExecutionError("Predicciones desalineadas")

        equity = float(starting_equity)
        peak_equity = equity
        max_drawdown = 0.0
        position = None
        trades = []
        conflict_rows = 0
        selected_signals = 0
        long_signals = 0
        short_signals = 0

        horizon = int(config.HORIZON_BARS)
        last_signal_index = n - 1 - horizon
        risk_fraction = float(config.RISK_PER_TRADE_PERCENT) / 100.0

        opens = df["open"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        closes = df["close"].to_numpy(dtype=float)
        atrs = df[config.ATR_COLUMN].to_numpy(dtype=float)
        pip_sizes = df[config.PIP_SIZE_COLUMN].to_numpy(dtype=float)
        timestamps = df[config.TIMESTAMP_COLUMN].to_numpy()

        for i in range(1, n):
            was_flat_at_open = position is None

            if position is not None:
                raw_exit, exit_reason = resolve_bar_exit(opens[i], highs[i], lows[i], position)
                held_bars = i - int(position["entry_index"]) + 1
                if raw_exit is None and held_bars >= horizon:
                    raw_exit = closes[i]
                    exit_reason = "TIME_EXIT"

                if raw_exit is not None:
                    trade, equity = self._close_trade(
                        position, raw_exit, timestamps[i], exit_reason, pip_sizes[i], equity, window_index
                    )
                    trades.append(trade)
                    peak_equity = max(peak_equity, equity)
                    if peak_equity > 0:
                        max_drawdown = max(max_drawdown, (peak_equity - equity) / peak_equity)
                    position = None
                    if equity <= 0:
                        break

            if not was_flat_at_open:
                continue

            signal_index = i - 1
            if signal_index > last_signal_index:
                continue

            signal, conflict = self._choose_signal(
                prob_long[signal_index], prob_short[signal_index],
                pct_long[signal_index], pct_short[signal_index],
                q_long, q_short,
            )
            conflict_rows += int(conflict)
            if signal == NO_TRADE:
                continue

            selected_signals += 1
            long_signals += int(signal == LONG)
            short_signals += int(signal == SHORT)

            atr = atrs[signal_index]
            pip_size = pip_sizes[i]
            if not np.isfinite(atr) or atr <= 0 or not np.isfinite(pip_size) or pip_size <= 0:
                continue

            blueprint = build_position(
                raw_entry=opens[i], atr=atr, pip_size=pip_size, direction=signal,
                entry_index=i, entry_timestamp=timestamps[i]
            )
            risk_amount = equity * risk_fraction
            risk_per_unit = risk_per_unit_at_stop(blueprint, pip_size)
            position_size = risk_amount / risk_per_unit
            if not np.isfinite(position_size) or position_size <= 0:
                continue

            if signal == LONG:
                model_probability = float(prob_long[signal_index])
                train_percentile = float(pct_long[signal_index])
                other_probability = float(prob_short[signal_index])
                other_percentile = float(pct_short[signal_index])
            else:
                model_probability = float(prob_short[signal_index])
                train_percentile = float(pct_short[signal_index])
                other_probability = float(prob_long[signal_index])
                other_percentile = float(pct_long[signal_index])

            blueprint.update({
                "risk_amount": risk_amount,
                "position_size": position_size,
                "signal_timestamp": timestamps[signal_index],
                "model_probability": model_probability,
                "train_percentile": train_percentile,
                "other_probability": other_probability,
                "other_train_percentile": other_percentile,
                "conflict_signal": bool(conflict),
            })
            position = blueprint

            raw_exit, exit_reason = resolve_bar_exit(opens[i], highs[i], lows[i], position)
            if raw_exit is not None:
                trade, equity = self._close_trade(
                    position, raw_exit, timestamps[i], exit_reason, pip_sizes[i], equity, window_index
                )
                trades.append(trade)
                peak_equity = max(peak_equity, equity)
                if peak_equity > 0:
                    max_drawdown = max(max_drawdown, (peak_equity - equity) / peak_equity)
                position = None
                if equity <= 0:
                    break

        if position is not None:
            raise ExecutionError("Quedo una posicion abierta al final de una ventana")

        return {
            "trades": trades,
            "final_equity": equity,
            "max_drawdown": max_drawdown,
            "selected_signals": selected_signals,
            "long_signals": long_signals,
            "short_signals": short_signals,
            "conflict_rows": conflict_rows,
        }

    @staticmethod
    def _daily_sharpe(trades):
        if not trades:
            return 0.0
        daily = {}
        for t in trades:
            day = pd.Timestamp(t["exit_timestamp"]).date()
            daily.setdefault(day, []).append(float(t["return_pct"]))
        returns = []
        for day in sorted(daily):
            v = 1.0
            for r in daily[day]:
                v *= 1.0 + r
            returns.append(v - 1.0)
        if len(returns) < 2:
            return 0.0
        std = float(np.std(returns, ddof=1))
        if not np.isfinite(std) or std <= 0:
            return 0.0
        value = float(np.mean(returns)) / std * math.sqrt(252.0)
        return float(value) if np.isfinite(value) else 0.0

    @staticmethod
    def _metrics(trades, max_drawdown, initial_equity, final_equity):
        if not trades:
            return {
                "total_trades": 0, "long_trades": 0, "short_trades": 0,
                "winning_trades": 0, "losing_trades": 0, "win_rate": 0.0,
                "gross_profit": 0.0, "gross_loss": 0.0, "profit_factor": 0.0,
                "expectancy": 0.0, "expectancy_r": 0.0, "sum_realized_r": 0.0,
                "net_profit": 0.0, "max_drawdown": float(max_drawdown),
                "sharpe_ratio": 0.0, "average_trade": 0.0,
                "initial_equity": float(initial_equity), "final_equity": float(final_equity),
            }

        pnl = np.asarray([t["pnl"] for t in trades], dtype=float)
        rs = np.asarray([t["realized_r"] for t in trades], dtype=float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]
        gp = float(wins.sum()) if len(wins) else 0.0
        gl = float(losses.sum()) if len(losses) else 0.0
        pf = gp / abs(gl) if gl < 0 else (float("inf") if gp > 0 else 0.0)
        net = float(pnl.sum())
        return {
            "total_trades": int(len(trades)),
            "long_trades": int(sum(t["direction"] == "LONG" for t in trades)),
            "short_trades": int(sum(t["direction"] == "SHORT" for t in trades)),
            "winning_trades": int(len(wins)),
            "losing_trades": int(len(losses)),
            "win_rate": float(len(wins) / len(trades)),
            "gross_profit": gp,
            "gross_loss": gl,
            "profit_factor": float(pf),
            "expectancy": float(net / len(trades)),
            "expectancy_r": float(rs.mean()),
            "sum_realized_r": float(rs.sum()),
            "net_profit": net,
            "max_drawdown": float(max_drawdown),
            "sharpe_ratio": BacktestV3B._daily_sharpe(trades),
            "average_trade": float(net / len(trades)),
            "initial_equity": float(initial_equity),
            "final_equity": float(final_equity),
        }

    @staticmethod
    def _subset_metrics(trades, direction):
        sub = [t for t in trades if t["direction"] == direction]
        if not sub:
            return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "expectancy_r": 0.0, "net_profit": 0.0}
        pnl = np.asarray([t["pnl"] for t in sub], dtype=float)
        rs = np.asarray([t["realized_r"] for t in sub], dtype=float)
        gp = float(pnl[pnl > 0].sum()) if np.any(pnl > 0) else 0.0
        gl = float(pnl[pnl <= 0].sum()) if np.any(pnl <= 0) else 0.0
        pf = gp / abs(gl) if gl < 0 else (float("inf") if gp > 0 else 0.0)
        return {
            "trades": int(len(sub)),
            "win_rate": float(np.mean(pnl > 0)),
            "profit_factor": float(pf),
            "expectancy_r": float(rs.mean()),
            "net_profit": float(pnl.sum()),
        }

    def _monthly_returns(self, trades, start_ts, end_ts):
        start_month = pd.Timestamp(start_ts).tz_localize(None).to_period("M")
        end_month = pd.Timestamp(end_ts).tz_localize(None).to_period("M")
        months = pd.period_range(start_month, end_month, freq="M")
        by_month = {m: [] for m in months}
        for t in trades:
            month = pd.Timestamp(t["exit_timestamp"]).tz_localize(None).to_period("M")
            if month in by_month:
                by_month[month].append(float(t["return_pct"]))

        rows = []
        for month in months:
            compounded = 1.0
            for r in by_month[month]:
                compounded *= 1.0 + r
            rows.append({
                "run_id": self.run_id,
                "month": str(month),
                "trades": len(by_month[month]),
                "return": compounded - 1.0,
            })
        return rows

    @staticmethod
    def _cagr(initial_equity, final_equity, start_ts, end_ts):
        start = pd.Timestamp(start_ts)
        end = pd.Timestamp(end_ts)
        years = (end - start).total_seconds() / (365.25 * 24 * 3600)
        if years <= 0 or initial_equity <= 0 or final_equity <= 0:
            return 0.0
        return float((final_equity / initial_equity) ** (1.0 / years) - 1.0)

    def _passes_hard_filters(self, metrics, positive_windows, total_windows):
        ratio = positive_windows / total_windows if total_windows else 0.0
        reasons = []
        if metrics["total_trades"] < config.MIN_TRADES:
            reasons.append("MIN_TRADES")
        if metrics["profit_factor"] < config.MIN_PROFIT_FACTOR:
            reasons.append("MIN_PROFIT_FACTOR")
        if metrics["sharpe_ratio"] < config.MIN_SHARPE:
            reasons.append("MIN_SHARPE")
        if metrics["expectancy_r"] < config.MIN_EXPECTANCY_R:
            reasons.append("MIN_EXPECTANCY_R")
        if metrics["max_drawdown"] > config.MAX_DRAWDOWN:
            reasons.append("MAX_DRAWDOWN")
        if ratio < config.MIN_POSITIVE_WF_WINDOW_RATIO:
            reasons.append("MIN_POSITIVE_WF_WINDOW_RATIO")
        return len(reasons) == 0, reasons, ratio

    def run(self):
        self.logger.info("RUN V3B START | %s", self.run_id)
        self.load_data()
        self.build_windows()

        equity = float(config.INITIAL_CAPITAL)
        global_peak = equity
        global_max_dd = 0.0
        all_trades = []

        for i, w in enumerate(self.windows):
            val, p_long, p_short, pct_long, pct_short, q_long, q_short = self._fit_window_models(i, w)
            start_equity = equity
            result = self.simulate_window(
                i, val, p_long, p_short, pct_long, pct_short,
                q_long, q_short, start_equity
            )
            equity = float(result["final_equity"])
            window_trades = result["trades"]
            all_trades.extend(window_trades)

            for t in window_trades:
                global_peak = max(global_peak, float(t["equity_after"]))
                if global_peak > 0:
                    global_max_dd = max(
                        global_max_dd,
                        (global_peak - float(t["equity_after"])) / global_peak
                    )

            wm = self._metrics(window_trades, result["max_drawdown"], start_equity, equity)
            self.wf_rows.append({
                "run_id": self.run_id,
                "window": i,
                "oos_start": str(val[config.TIMESTAMP_COLUMN].iloc[0]),
                "oos_end": str(val[config.TIMESTAMP_COLUMN].iloc[-1]),
                "long_q90_probability": q_long,
                "short_q90_probability": q_short,
                "selected_signals": result["selected_signals"],
                "long_signals": result["long_signals"],
                "short_signals": result["short_signals"],
                "conflict_rows": result["conflict_rows"],
                **wm,
                "positive_window": bool(wm["net_profit"] > 0),
            })
            self.logger.info(
                "WF %s | Trades=%s L=%s S=%s | PF=%.4f | ExpR=%.4f | Sharpe=%.4f | Net=%.2f | DD=%.4f | Equity=%.2f",
                i, wm["total_trades"], wm["long_trades"], wm["short_trades"],
                wm["profit_factor"], wm["expectancy_r"], wm["sharpe_ratio"],
                wm["net_profit"], wm["max_drawdown"], equity
            )

        self.trades = all_trades
        positive_windows = int(sum(r["positive_window"] for r in self.wf_rows))
        metrics = self._metrics(all_trades, global_max_dd, config.INITIAL_CAPITAL, equity)
        passed, reasons, positive_ratio = self._passes_hard_filters(metrics, positive_windows, len(self.windows))

        first_oos = self.dev.iloc[self.windows[0]["val_start"]][config.TIMESTAMP_COLUMN]
        last_oos = self.dev.iloc[self.windows[-1]["val_end"] - 1][config.TIMESTAMP_COLUMN]
        cagr = self._cagr(config.INITIAL_CAPITAL, equity, first_oos, last_oos)
        monthly_rows = self._monthly_returns(all_trades, first_oos, last_oos)
        monthly_values = np.asarray([r["return"] for r in monthly_rows], dtype=float)

        long_metrics = self._subset_metrics(all_trades, "LONG")
        short_metrics = self._subset_metrics(all_trades, "SHORT")

        summary = {
            "run_id": self.run_id,
            "stage": "V3B_DEVELOPMENT_ECONOMIC_BACKTEST",
            "development_only": True,
            "validation_2024_executed": False,
            "test_2025_2026_executed": False,
            "selection_rule": "score >= TRAIN q90; conflict -> higher empirical TRAIN percentile",
            "selection_quantile": config.SELECTION_QUANTILE,
            "long_model": config.LONG_MODEL,
            "short_model": config.SHORT_MODEL,
            "risk_per_trade_percent": config.RISK_PER_TRADE_PERCENT,
            "metrics": metrics,
            "cagr": cagr,
            "positive_wf_windows": positive_windows,
            "total_wf_windows": len(self.windows),
            "positive_wf_window_ratio": positive_ratio,
            "long_only_metrics": long_metrics,
            "short_only_metrics": short_metrics,
            "monthly": {
                "months": int(len(monthly_values)),
                "mean_return": float(monthly_values.mean()) if len(monthly_values) else 0.0,
                "median_return": float(np.median(monthly_values)) if len(monthly_values) else 0.0,
                "positive_month_ratio": float(np.mean(monthly_values > 0)) if len(monthly_values) else 0.0,
                "months_ge_2pct_ratio": float(np.mean(monthly_values >= 0.02)) if len(monthly_values) else 0.0,
                "best_month": float(monthly_values.max()) if len(monthly_values) else 0.0,
                "worst_month": float(monthly_values.min()) if len(monthly_values) else 0.0,
            },
            "hard_filters": {
                "min_trades": config.MIN_TRADES,
                "min_profit_factor": config.MIN_PROFIT_FACTOR,
                "min_sharpe": config.MIN_SHARPE,
                "min_expectancy_r": config.MIN_EXPECTANCY_R,
                "max_drawdown": config.MAX_DRAWDOWN,
                "min_positive_wf_window_ratio": config.MIN_POSITIVE_WF_WINDOW_RATIO,
            },
            "passed_stage_b": passed,
            "rejection_reasons": reasons,
        }

        pd.DataFrame(self.wf_rows).to_csv(self.run_dir / "walk_forward_metrics_v3b.csv", index=False)
        pd.DataFrame(self.threshold_rows).to_csv(self.run_dir / "thresholds_v3b.csv", index=False)
        pd.DataFrame(all_trades).to_csv(self.run_dir / "trades_v3b.csv", index=False)
        pd.DataFrame(monthly_rows).to_csv(self.run_dir / "monthly_returns_v3b.csv", index=False)
        with open(self.run_dir / "summary_v3b.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

        finished = datetime.now(timezone.utc)
        metadata = {
            "run_id": self.run_id,
            "started_at": self.started_at.isoformat(),
            "finished_at": finished.isoformat(),
            "model_fits_executed": self.fit_count,
            "development_only": True,
            "validation_executions": 0,
            "test_executions": 0,
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "xgboost_version": xgb.__version__,
            "results_directory": str(self.run_dir),
        }
        with open(self.run_dir / "execution_metadata_v3b.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        self.logger.info(
            "V3B FINAL | Trades=%s | PF=%.4f | ExpR=%.4f | Sharpe=%.4f | DD=%.4f | Net=%.2f | CAGR=%.4f | WF+=%s/%s | PASS=%s",
            metrics["total_trades"], metrics["profit_factor"], metrics["expectancy_r"],
            metrics["sharpe_ratio"], metrics["max_drawdown"], metrics["net_profit"],
            cagr, positive_windows, len(self.windows), passed
        )
        if not passed:
            self.logger.warning("V3B REJECTED | reasons=%s", reasons)
        else:
            self.logger.info("V3B PASSED DEVELOPMENT | VALIDATION 2024 AUN NO EJECUTADA")
        self.logger.info("VALIDATION 2024 NO EJECUTADA")
        self.logger.info("TEST 2025-2026 NO EJECUTADO")
        self.logger.info("RUN V3B END | resultados=%s", self.run_dir)
        return summary


if __name__ == "__main__":
    BacktestV3B().run()