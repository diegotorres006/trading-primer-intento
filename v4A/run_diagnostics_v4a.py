import json
import logging
import math
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import config_v4a as config


class DataIntegrityError(Exception):
    pass


class V4ADiagnostics:
    def __init__(self):
        self.run_id = str(uuid.uuid4())
        self.started_at = datetime.now(timezone.utc)
        stamp = self.started_at.strftime("%Y%m%d_%H%M%S")
        self.run_dir = config.RESULTS_DIR / f"diag_v4a_{stamp}_{self.run_id[:8]}"
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.logger = self._logger()
        self.fit_count = 0
        self.wf_rows = []
        self.prediction_rows = []
        self.bin_rows = []
        self.selected = {}
        self.bias_rows = []

        self.df = self._load_dataset()
        self.dev = self._development()
        self.windows = self._walk_forward_windows()

    def _logger(self):
        logger = logging.getLogger(f"v4a_{self.run_id}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        fh = logging.FileHandler(self.run_dir / "analysis_system_v4a.log", encoding="utf-8")
        fh.setFormatter(formatter)
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        logger.addHandler(fh)
        logger.addHandler(sh)
        return logger

    @staticmethod
    def _ts(value):
        return pd.Timestamp(value, tz="UTC")

    def _load_dataset(self):
        if not config.OUTPUT_DATASET_PATH.exists():
            raise DataIntegrityError(f"No existe {config.OUTPUT_DATASET_PATH.name}; ejecuta prepare_dataset_v4a.py")
        df = pd.read_csv(config.OUTPUT_DATASET_PATH, low_memory=False)
        required = [
            config.TIMESTAMP_COLUMN,
            config.TARGET_UP, config.TARGET_DOWN,
            config.TARGET_MFE_LONG, config.TARGET_MAE_LONG,
            config.TARGET_MFE_SHORT, config.TARGET_MAE_SHORT,
            config.V3_TARGET_LONG, config.V3_TARGET_SHORT,
            *config.FEATURES,
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise DataIntegrityError(f"Faltan columnas: {missing}")
        if len(df) != config.EXPECTED_DATASET_ROWS:
            raise DataIntegrityError(f"Filas inesperadas: {len(df)}")
        df[config.TIMESTAMP_COLUMN] = pd.to_datetime(df[config.TIMESTAMP_COLUMN], utc=True, errors="coerce")
        if df[config.TIMESTAMP_COLUMN].isna().any():
            raise DataIntegrityError("Timestamp invalido")
        if df[config.TIMESTAMP_COLUMN].duplicated().any():
            raise DataIntegrityError("Timestamp duplicado")
        if not df[config.TIMESTAMP_COLUMN].is_monotonic_increasing:
            raise DataIntegrityError("Timestamp desordenado")
        return df

    def _development(self):
        dev = self.df.loc[
            (self.df[config.TIMESTAMP_COLUMN] >= self._ts(config.DEVELOPMENT_START))
            & (self.df[config.TIMESTAMP_COLUMN] <= self._ts(config.DEVELOPMENT_END))
        ].reset_index(drop=True)
        if len(dev) != config.EXPECTED_DEVELOPMENT_ROWS:
            raise DataIntegrityError(f"DEVELOPMENT inesperado: {len(dev)}")

        audited = dev.iloc[:-config.HORIZON_BARS]
        long_pos = int(audited[config.V3_TARGET_LONG].astype(int).sum())
        short_pos = int(audited[config.V3_TARGET_SHORT].astype(int).sum())
        if long_pos != config.EXPECTED_DEV_LONG_POSITIVES_V3 or short_pos != config.EXPECTED_DEV_SHORT_POSITIVES_V3:
            raise DataIntegrityError(
                f"Fingerprint incorrecto: LONG={long_pos}, SHORT={short_pos}"
            )

        numeric_cols = [*config.FEATURES, config.TARGET_UP, config.TARGET_DOWN]
        numeric = dev[numeric_cols].apply(pd.to_numeric, errors="coerce")
        # Los ultimos HORIZON targets pueden ser NaN; las features no.
        if numeric[config.FEATURES].isna().any().any():
            raise DataIntegrityError("NaN en features")
        if np.isinf(numeric[config.FEATURES].to_numpy(dtype=float)).any():
            raise DataIntegrityError("Inf en features")
        if audited[[config.TARGET_UP, config.TARGET_DOWN]].isna().any().any():
            raise DataIntegrityError("NaN en targets DEVELOPMENT purgado")
        if np.isinf(audited[[config.TARGET_UP, config.TARGET_DOWN]].to_numpy(dtype=float)).any():
            raise DataIntegrityError("Inf en targets")
        return dev

    def _walk_forward_windows(self):
        n = len(self.dev)
        windows = []
        train_start = 0
        train_end = int(config.WF_MIN_TRAIN_SIZE)
        val_start = train_end

        while val_start < n:
            remaining = n - val_start
            if remaining >= config.WF_VALIDATION_SIZE:
                val_size = int(config.WF_VALIDATION_SIZE)
            elif remaining >= config.WF_MIN_PARTIAL_VALIDATION_SIZE:
                val_size = int(remaining)
            else:
                break
            val_end = val_start + val_size
            windows.append({
                "train_start": train_start,
                "train_end": train_end,
                "val_start": val_start,
                "val_end": val_end,
            })
            if val_end >= n:
                break
            train_end = min(train_end + int(config.WF_STEP_SIZE), n)
            val_start += int(config.WF_STEP_SIZE)

        raw_sizes = [w["val_end"] - w["val_start"] for w in windows]
        expected = [6000, 6000, 6000, 6000, 6000, 6000, 3404]
        if raw_sizes != expected:
            raise DataIntegrityError(f"Ventanas inesperadas: {raw_sizes}")
        return windows

    @staticmethod
    def _model():
        p = config.EXCURSION_MODEL
        return XGBRegressor(
            objective=config.REGRESSION_OBJECTIVE,
            eval_metric=config.REGRESSION_EVAL_METRIC,
            learning_rate=p["learning_rate"],
            max_depth=p["max_depth"],
            n_estimators=p["n_estimators"],
            subsample=p["subsample"],
            colsample_bytree=1.0,
            random_state=config.RANDOM_STATE,
            n_jobs=config.N_JOBS,
            tree_method=config.TREE_METHOD,
        )

    @staticmethod
    def _spearman(x, y):
        x = pd.Series(np.asarray(x, dtype=float)).rank(method="average")
        y = pd.Series(np.asarray(y, dtype=float)).rank(method="average")
        if x.nunique() <= 1 or y.nunique() <= 1:
            return float("nan")
        return float(x.corr(y, method="pearson"))

    @staticmethod
    def _pearson(x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])

    @staticmethod
    def _empirical_percentiles(train_pred, values):
        train_sorted = np.sort(np.asarray(train_pred, dtype=float))
        values = np.asarray(values, dtype=float)
        return np.searchsorted(train_sorted, values, side="right") / float(len(train_sorted))

    @classmethod
    def _metrics(cls, y, pred, train_pct):
        y = np.asarray(y, dtype=float)
        pred = np.asarray(pred, dtype=float)
        train_pct = np.asarray(train_pct, dtype=float)
        n = len(y)
        if n == 0:
            return {"rows": 0}
        err = pred - y
        base_mean = float(np.mean(y))

        top = train_pct >= config.TOP_PERCENTILE_THRESHOLD
        bottom = train_pct <= config.BOTTOM_PERCENTILE_THRESHOLD
        top_n = int(top.sum())
        bottom_n = int(bottom.sum())
        top_mean = float(np.mean(y[top])) if top_n else np.nan
        bottom_mean = float(np.mean(y[bottom])) if bottom_n else np.nan
        top_lift = float(top_mean / base_mean) if top_n and base_mean > 0 else np.nan

        bin_means = []
        for bin_id in range(config.PERCENTILE_BINS):
            lo = bin_id / config.PERCENTILE_BINS
            hi = (bin_id + 1) / config.PERCENTILE_BINS
            if bin_id == config.PERCENTILE_BINS - 1:
                mask = (train_pct >= lo) & (train_pct <= hi)
            else:
                mask = (train_pct >= lo) & (train_pct < hi)
            if mask.any():
                bin_means.append((bin_id, float(np.mean(y[mask]))))
        monotonicity = cls._spearman(
            [v[0] for v in bin_means], [v[1] for v in bin_means]
        ) if len(bin_means) >= 3 else np.nan

        return {
            "rows": int(n),
            "mean_excursion_atr": base_mean,
            "median_excursion_atr": float(np.median(y)),
            "predicted_mean_atr": float(np.mean(pred)),
            "spearman": cls._spearman(pred, y),
            "pearson": cls._pearson(pred, y),
            "mae_atr": float(np.mean(np.abs(err))),
            "rmse_atr": float(math.sqrt(np.mean(err ** 2))),
            "train_q90_rows": top_n,
            "train_q90_mean_atr": top_mean,
            "train_q90_lift": top_lift,
            "train_q10_rows": bottom_n,
            "train_q10_mean_atr": bottom_mean,
            "top_bottom_spread_atr": float(top_mean - bottom_mean) if top_n and bottom_n else np.nan,
            "bin_monotonicity": monotonicity,
        }

    def _append_bins(self, target_name, window, y, pred, pct):
        y = np.asarray(y, dtype=float)
        pred = np.asarray(pred, dtype=float)
        pct = np.asarray(pct, dtype=float)
        for bin_id in range(config.PERCENTILE_BINS):
            lo = bin_id / config.PERCENTILE_BINS
            hi = (bin_id + 1) / config.PERCENTILE_BINS
            if bin_id == config.PERCENTILE_BINS - 1:
                mask = (pct >= lo) & (pct <= hi)
            else:
                mask = (pct >= lo) & (pct < hi)
            if not mask.any():
                continue
            self.bin_rows.append({
                "run_id": self.run_id,
                "target": target_name,
                "window": window,
                "train_percentile_bin": bin_id,
                "percentile_min": lo,
                "percentile_max": hi,
                "rows": int(mask.sum()),
                "mean_predicted_atr": float(np.mean(pred[mask])),
                "mean_realized_atr": float(np.mean(y[mask])),
                "median_realized_atr": float(np.median(y[mask])),
            })

    def _fit_window(self, target_name, target_col, window_index, w):
        purge = int(config.HORIZON_BARS)
        train_end_purged = w["train_end"] - purge
        val_end_purged = w["val_end"] - purge
        if train_end_purged <= w["train_start"] or val_end_purged <= w["val_start"]:
            raise DataIntegrityError("Ventana purgada invalida")

        train = self.dev.iloc[w["train_start"]:train_end_purged].copy()
        val = self.dev.iloc[w["val_start"]:val_end_purged].copy()

        X_train = train[config.FEATURES].astype(float)
        y_train = train[target_col].astype(float)
        X_val = val[config.FEATURES].astype(float)
        y_val = val[target_col].astype(float).to_numpy()

        model = self._model()
        model.fit(X_train, y_train, verbose=False)
        self.fit_count += 1

        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        train_pct = self._empirical_percentiles(train_pred, val_pred)
        metrics = self._metrics(y_val, val_pred, train_pct)

        positive_spearman = bool(np.isfinite(metrics["spearman"]) and metrics["spearman"] > 0)
        top_above_base = bool(
            metrics["train_q90_rows"] > 0
            and np.isfinite(metrics["train_q90_mean_atr"])
            and metrics["train_q90_mean_atr"] > metrics["mean_excursion_atr"]
        )

        row = {
            "run_id": self.run_id,
            "target": target_name,
            "window": window_index,
            "train_start": str(train[config.TIMESTAMP_COLUMN].iloc[0]),
            "train_end": str(train[config.TIMESTAMP_COLUMN].iloc[-1]),
            "oos_start": str(val[config.TIMESTAMP_COLUMN].iloc[0]),
            "oos_end": str(val[config.TIMESTAMP_COLUMN].iloc[-1]),
            "train_rows": int(len(train)),
            "oos_rows": int(len(val)),
            **metrics,
            "positive_spearman_window": positive_spearman,
            "top_above_base_window": top_above_base,
        }
        self.wf_rows.append(row)

        pred_df = pd.DataFrame({
            "run_id": self.run_id,
            "target": target_name,
            "window": window_index,
            "timestamp_utc": val[config.TIMESTAMP_COLUMN].astype(str).to_numpy(),
            "predicted_excursion_atr": val_pred,
            "realized_excursion_atr": y_val,
            "train_percentile": train_pct,
        })
        self.prediction_rows.extend(pred_df.to_dict("records"))
        self._append_bins(target_name, window_index, y_val, val_pred, train_pct)
        return pred_df, row

    def run_target(self, target_name, target_col):
        self.logger.info("TARGET %s START | params=%s", target_name, config.EXCURSION_MODEL)
        preds = []
        spear_positive = 0
        top_positive = 0

        for i, w in enumerate(self.windows):
            pred, row = self._fit_window(target_name, target_col, i, w)
            preds.append(pred)
            spear_positive += int(row["positive_spearman_window"])
            top_positive += int(row["top_above_base_window"])
            self.logger.info(
                "%s WF %s | rows=%s | Spearman=%.4f | q90_n=%s | q90=%.4f ATR | lift=%.4f | spread=%.4f | mono=%.4f",
                target_name, i, row["rows"], row["spearman"], row["train_q90_rows"],
                row["train_q90_mean_atr"], row["train_q90_lift"],
                row["top_bottom_spread_atr"], row["bin_monotonicity"],
            )

        all_pred = pd.concat(preds, ignore_index=True)
        metrics = self._metrics(
            all_pred["realized_excursion_atr"].to_numpy(dtype=float),
            all_pred["predicted_excursion_atr"].to_numpy(dtype=float),
            all_pred["train_percentile"].to_numpy(dtype=float),
        )

        eligible = bool(
            metrics["rows"] >= config.MIN_OOS_ROWS
            and np.isfinite(metrics["spearman"]) and metrics["spearman"] >= config.MIN_SPEARMAN
            and np.isfinite(metrics["train_q90_lift"]) and metrics["train_q90_lift"] >= config.MIN_TOP_DECILE_LIFT
            and np.isfinite(metrics["top_bottom_spread_atr"]) and metrics["top_bottom_spread_atr"] >= config.MIN_TOP_BOTTOM_SPREAD_ATR
            and np.isfinite(metrics["bin_monotonicity"]) and metrics["bin_monotonicity"] >= config.MIN_BIN_MONOTONICITY
            and spear_positive >= config.MIN_POSITIVE_SPEARMAN_WINDOWS
            and top_positive >= config.MIN_TOP_ABOVE_BASE_WINDOWS
        )

        reasons = []
        if metrics["rows"] < config.MIN_OOS_ROWS:
            reasons.append("MIN_OOS_ROWS")
        if not np.isfinite(metrics["spearman"]) or metrics["spearman"] < config.MIN_SPEARMAN:
            reasons.append("MIN_SPEARMAN")
        if not np.isfinite(metrics["train_q90_lift"]) or metrics["train_q90_lift"] < config.MIN_TOP_DECILE_LIFT:
            reasons.append("MIN_TOP_DECILE_LIFT")
        if not np.isfinite(metrics["top_bottom_spread_atr"]) or metrics["top_bottom_spread_atr"] < config.MIN_TOP_BOTTOM_SPREAD_ATR:
            reasons.append("MIN_TOP_BOTTOM_SPREAD_ATR")
        if not np.isfinite(metrics["bin_monotonicity"]) or metrics["bin_monotonicity"] < config.MIN_BIN_MONOTONICITY:
            reasons.append("MIN_BIN_MONOTONICITY")
        if spear_positive < config.MIN_POSITIVE_SPEARMAN_WINDOWS:
            reasons.append("MIN_POSITIVE_SPEARMAN_WINDOWS")
        if top_positive < config.MIN_TOP_ABOVE_BASE_WINDOWS:
            reasons.append("MIN_TOP_ABOVE_BASE_WINDOWS")

        result = {
            "eligible": eligible,
            "params": config.EXCURSION_MODEL,
            "metrics": metrics,
            "positive_spearman_windows": spear_positive,
            "top_above_base_windows": top_positive,
            "total_wf_windows": len(self.windows),
            "rejection_reasons": reasons,
        }
        self.selected[target_name] = result
        self.logger.info(
            "TARGET %s END | eligible=%s | Spearman=%.4f | q90lift=%.4f | spread=%.4f | mono=%.4f | spearWF=%s/%s | topWF=%s/%s",
            target_name, eligible, metrics["spearman"], metrics["train_q90_lift"],
            metrics["top_bottom_spread_atr"], metrics["bin_monotonicity"],
            spear_positive, len(self.windows), top_positive, len(self.windows),
        )

    def compute_directional_bias(self):
        pred = pd.DataFrame(self.prediction_rows)
        if pred.empty:
            return
        up = pred.loc[pred["target"] == "UP_EXCURSION"].copy()
        down = pred.loc[pred["target"] == "DOWN_EXCURSION"].copy()
        merged = up.merge(
            down,
            on=["run_id", "window", "timestamp_utc"],
            suffixes=("_up", "_down"),
            how="inner",
        )
        if merged.empty:
            return

        merged["predicted_bias_atr"] = (
            merged["predicted_excursion_atr_up"] - merged["predicted_excursion_atr_down"]
        )
        merged["realized_bias_atr"] = (
            merged["realized_excursion_atr_up"] - merged["realized_excursion_atr_down"]
        )

        for window, g in merged.groupby("window", sort=True):
            self.bias_rows.append({
                "run_id": self.run_id,
                "scope": f"WF_{int(window)}",
                "rows": int(len(g)),
                "spearman_predicted_vs_realized_bias": self._spearman(
                    g["predicted_bias_atr"], g["realized_bias_atr"]
                ),
                "pearson_predicted_vs_realized_bias": self._pearson(
                    g["predicted_bias_atr"], g["realized_bias_atr"]
                ),
                "mean_actual_bias_atr": float(g["realized_bias_atr"].mean()),
            })
        self.bias_rows.append({
            "run_id": self.run_id,
            "scope": "ALL_OOS",
            "rows": int(len(merged)),
            "spearman_predicted_vs_realized_bias": self._spearman(
                merged["predicted_bias_atr"], merged["realized_bias_atr"]
            ),
            "pearson_predicted_vs_realized_bias": self._pearson(
                merged["predicted_bias_atr"], merged["realized_bias_atr"]
            ),
            "mean_actual_bias_atr": float(merged["realized_bias_atr"].mean()),
        })

    def write_outputs(self):
        pd.DataFrame(self.wf_rows).to_csv(
            self.run_dir / "walk_forward_diagnostics_v4a.csv", index=False
        )
        pd.DataFrame(self.prediction_rows).to_csv(
            self.run_dir / "oos_predictions_v4a.csv", index=False
        )
        pd.DataFrame(self.bin_rows).to_csv(
            self.run_dir / "train_percentile_bins_v4a.csv", index=False
        )
        pd.DataFrame(self.bias_rows).to_csv(
            self.run_dir / "directional_bias_diagnostics_v4a.csv", index=False
        )

        directional_interpretation = {
            "UP_EXCURSION": {
                "equivalent_targets": [config.TARGET_MFE_LONG, config.TARGET_MAE_SHORT],
                "model_result": self.selected.get("UP_EXCURSION"),
            },
            "DOWN_EXCURSION": {
                "equivalent_targets": [config.TARGET_MFE_SHORT, config.TARGET_MAE_LONG],
                "model_result": self.selected.get("DOWN_EXCURSION"),
            },
            "note": "Sin costes/SL/TP, MFE_LONG=MAE_SHORT=UP y MFE_SHORT=MAE_LONG=DOWN por identidad algebraica.",
        }
        (self.run_dir / "selected_excursion_models_v4a.json").write_text(
            json.dumps(directional_interpretation, indent=2), encoding="utf-8"
        )

        finished = datetime.now(timezone.utc)
        metadata = {
            "run_id": self.run_id,
            "started_at": self.started_at.isoformat(),
            "finished_at": finished.isoformat(),
            "stage": "V4A_EXCURSION_DIAGNOSTICS",
            "model_fits_executed": int(self.fit_count),
            "development_only": True,
            "validation_executions": 0,
            "test_executions": 0,
            "underlying_models": 2,
            "targets": ["UP_EXCURSION", "DOWN_EXCURSION"],
            "horizon_bars": int(config.HORIZON_BARS),
            "entry_reference": "open[t+1]",
            "normalization": "ATR[t]",
            "costs_applied": False,
            "stops_or_targets_applied": False,
            "results_directory": str(self.run_dir),
        }
        (self.run_dir / "execution_metadata_v4a.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    def run(self):
        self.logger.info("Configuracion V4A validada")
        self.logger.info("RUN V4A DIAGNOSTICS START | %s", self.run_id)
        self.logger.info("Dataset V4A: %s filas", len(self.df))
        self.logger.info("DEVELOPMENT: %s filas", len(self.dev))
        self.logger.info("Features: %s", len(config.FEATURES))
        audited = self.dev.iloc[:-config.HORIZON_BARS]
        self.logger.info(
            "Dataset fingerprint OK | LONG=%s | SHORT=%s",
            int(audited[config.V3_TARGET_LONG].astype(int).sum()),
            int(audited[config.V3_TARGET_SHORT].astype(int).sum()),
        )
        raw_sizes = [w["val_end"] - w["val_start"] for w in self.windows]
        evaluated_sizes = [size - config.HORIZON_BARS for size in raw_sizes]
        self.logger.info(
            "WALK FORWARD | windows=%s | raw_sizes=%s | evaluated_sizes=%s",
            len(self.windows), raw_sizes, evaluated_sizes,
        )

        self.run_target("UP_EXCURSION", config.TARGET_UP)
        self.run_target("DOWN_EXCURSION", config.TARGET_DOWN)
        self.compute_directional_bias()
        self.write_outputs()

        self.logger.info("VALIDATION 2024 NO EJECUTADA")
        self.logger.info("TEST 2025-2026 NO EJECUTADO")
        self.logger.info("RUN V4A DIAGNOSTICS END | resultados=%s", self.run_dir)


if __name__ == "__main__":
    V4ADiagnostics().run()
