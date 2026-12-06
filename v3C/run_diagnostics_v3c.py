import json
import logging
import math
import platform
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xgboost as xgb

import config_v3c as config


class ConfigError(Exception):
    pass


class DataIntegrityError(Exception):
    pass


class DiagnosticsV3C:
    def __init__(self):
        self.run_id = str(uuid.uuid4())
        self.started_at = datetime.now(timezone.utc)
        run_name = f"diag_v3c_{self.started_at.strftime('%Y%m%d_%H%M%S')}_{self.run_id[:8]}"
        self.run_dir = config.RESULTS_DIR / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.logger = self._setup_logging()
        self.df = None
        self.dev = None
        self.windows = []
        self.fit_count = 0
        self.wf_rows = []
        self.prediction_rows = []
        self.bin_rows = []
        self.selected = {}
        self._validate_config()

    def _setup_logging(self):
        logger = logging.getLogger(f"DiagnosticsV3C_{self.run_id}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.handlers.clear()
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        fh = logging.FileHandler(self.run_dir / "analysis_system_v3c.log", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
        return logger

    @staticmethod
    def _ts(value):
        return pd.Timestamp(value, tz="UTC")

    def _validate_config(self):
        if config.HORIZON_BARS != 10:
            raise ConfigError("V3C requiere HORIZON_BARS=10")
        if config.SL_ATR_MULTIPLIER != 1.5 or config.TP_ATR_MULTIPLIER != 4.0:
            raise ConfigError("V3C requiere SL=1.5 ATR y TP=4 ATR")
        if config.WF_SHUFFLE:
            raise ConfigError("WF_SHUFFLE debe ser False")
        if len(config.FEATURES) != 57:
            raise ConfigError(f"Se esperaban 57 features y hay {len(config.FEATURES)}")
        self.logger.info("Configuracion V3C validada")

    def load_data(self):
        df = pd.read_csv(config.OUTPUT_DATASET_PATH, low_memory=False)
        required = [
            config.TIMESTAMP_COLUMN,
            config.TARGET_R_LONG,
            config.TARGET_R_SHORT,
            config.V3_TARGET_LONG,
            config.V3_TARGET_SHORT,
            *config.FEATURES,
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise DataIntegrityError(f"Faltan columnas: {missing}")
        if len(df) != config.EXPECTED_DATASET_ROWS:
            raise DataIntegrityError(f"Filas inesperadas: {len(df)}")

        df[config.TIMESTAMP_COLUMN] = pd.to_datetime(df[config.TIMESTAMP_COLUMN], utc=True, errors="coerce")
        if df[config.TIMESTAMP_COLUMN].isna().any():
            raise DataIntegrityError("Timestamps invalidos")
        if df[config.TIMESTAMP_COLUMN].duplicated().any():
            raise DataIntegrityError("Timestamps duplicados")
        if not df[config.TIMESTAMP_COLUMN].is_monotonic_increasing:
            raise DataIntegrityError("Timestamps fuera de orden")

        dev_mask = (
            (df[config.TIMESTAMP_COLUMN] >= self._ts(config.DEVELOPMENT_START))
            & (df[config.TIMESTAMP_COLUMN] <= self._ts(config.DEVELOPMENT_END))
        )
        self.dev = df.loc[dev_mask].reset_index(drop=True)
        self.df = df
        if len(self.dev) != config.EXPECTED_DEVELOPMENT_ROWS:
            raise DataIntegrityError(f"DEVELOPMENT inesperado: {len(self.dev)}")

        X = self.dev[config.FEATURES].apply(pd.to_numeric, errors="coerce")
        if X.isna().any().any():
            raise DataIntegrityError("Hay NaN en features DEVELOPMENT")
        if np.isinf(X.to_numpy(dtype=float)).any():
            raise DataIntegrityError("Hay infinitos en features DEVELOPMENT")

        audited = self.dev.iloc[:-config.HORIZON_BARS]
        targets = audited[[config.TARGET_R_LONG, config.TARGET_R_SHORT]].apply(pd.to_numeric, errors="coerce")
        if targets.isna().any().any():
            raise DataIntegrityError("NaN en targets R DEVELOPMENT purgado")
        if np.isinf(targets.to_numpy(dtype=float)).any():
            raise DataIntegrityError("Inf en targets R DEVELOPMENT")

        long_pos = int(audited[config.V3_TARGET_LONG].astype(int).sum())
        short_pos = int(audited[config.V3_TARGET_SHORT].astype(int).sum())
        if long_pos != config.EXPECTED_DEV_LONG_POSITIVES_V3 or short_pos != config.EXPECTED_DEV_SHORT_POSITIVES_V3:
            raise DataIntegrityError(
                f"Fingerprint dataset_v3 incorrecto: LONG={long_pos}, SHORT={short_pos}"
            )

        self.logger.info("Dataset V3C: %s filas", len(df))
        self.logger.info("DEVELOPMENT: %s filas", len(self.dev))
        self.logger.info("Features: %s", len(config.FEATURES))
        self.logger.info("Dataset fingerprint OK | LONG=%s | SHORT=%s", long_pos, short_pos)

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
            "WALK FORWARD | windows=%s | raw_sizes=%s | evaluated_sizes=%s",
            len(windows),
            [w["val_end"] - w["val_start"] for w in windows],
            [w["val_end"] - config.HORIZON_BARS - w["val_start"] for w in windows],
        )

    @staticmethod
    def _model(params):
        return xgb.XGBRegressor(
            objective=config.REGRESSION_OBJECTIVE,
            eval_metric=config.REGRESSION_EVAL_METRIC,
            random_state=config.RANDOM_STATE,
            n_jobs=config.N_JOBS,
            tree_method=config.TREE_METHOD,
            **params,
        )

    @staticmethod
    def _spearman(a, b):
        a = pd.Series(np.asarray(a, dtype=float))
        b = pd.Series(np.asarray(b, dtype=float))
        if len(a) < 3 or a.nunique() < 2 or b.nunique() < 2:
            return np.nan
        return float(a.rank(method="average").corr(b.rank(method="average"), method="pearson"))

    @staticmethod
    def _pearson(a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        if len(a) < 3 or np.std(a) <= 0 or np.std(b) <= 0:
            return np.nan
        return float(np.corrcoef(a, b)[0, 1])

    @staticmethod
    def _empirical_percentiles(train_scores, scores):
        sorted_scores = np.sort(np.asarray(train_scores, dtype=float))
        values = np.asarray(scores, dtype=float)
        if len(sorted_scores) == 0:
            raise DataIntegrityError("Sin scores TRAIN")
        ranks = np.searchsorted(sorted_scores, values, side="right")
        return ranks.astype(float) / float(len(sorted_scores))

    @classmethod
    def _metrics(cls, y, pred, train_pct):
        y = np.asarray(y, dtype=float)
        pred = np.asarray(pred, dtype=float)
        train_pct = np.asarray(train_pct, dtype=float)
        n = len(y)
        if n == 0:
            return {"rows": 0}

        err = pred - y
        top = train_pct >= config.TOP_PERCENTILE_THRESHOLD
        bottom = train_pct <= config.BOTTOM_PERCENTILE_THRESHOLD
        top_n = int(top.sum())
        bottom_n = int(bottom.sum())
        top_mean = float(np.mean(y[top])) if top_n else np.nan
        bottom_mean = float(np.mean(y[bottom])) if bottom_n else np.nan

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
            "mean_realized_r": float(np.mean(y)),
            "median_realized_r": float(np.median(y)),
            "positive_r_rate": float(np.mean(y > 0)),
            "predicted_r_mean": float(np.mean(pred)),
            "spearman": cls._spearman(pred, y),
            "pearson": cls._pearson(pred, y),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(math.sqrt(np.mean(err ** 2))),
            "train_q90_rows": top_n,
            "train_q90_mean_r": top_mean,
            "train_q10_rows": bottom_n,
            "train_q10_mean_r": bottom_mean,
            "top_bottom_spread_r": float(top_mean - bottom_mean) if top_n and bottom_n else np.nan,
            "bin_monotonicity": monotonicity,
        }

    def _append_bins(self, direction, window, y, pred, pct):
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
                "direction": direction,
                "window": window,
                "train_percentile_bin": bin_id,
                "percentile_min": lo,
                "percentile_max": hi,
                "rows": int(mask.sum()),
                "mean_predicted_r": float(np.mean(pred[mask])),
                "mean_realized_r": float(np.mean(y[mask])),
                "median_realized_r": float(np.median(y[mask])),
                "positive_r_rate": float(np.mean(y[mask] > 0)),
            })

    def _fit_window(self, direction, target, params, window_index, w):
        purge = int(config.HORIZON_BARS)
        train_end_purged = w["train_end"] - purge
        val_end_purged = w["val_end"] - purge
        if train_end_purged <= w["train_start"]:
            raise DataIntegrityError("TRAIN purgado invalido")
        if val_end_purged <= w["val_start"]:
            raise DataIntegrityError("OOS purgado invalido")

        train = self.dev.iloc[w["train_start"]:train_end_purged].copy()
        val = self.dev.iloc[w["val_start"]:val_end_purged].copy()

        X_train = train[config.FEATURES].astype(float)
        y_train = train[target].astype(float)
        X_val = val[config.FEATURES].astype(float)
        y_val = val[target].astype(float).to_numpy()

        model = self._model(params)
        model.fit(X_train, y_train, verbose=False)
        self.fit_count += 1

        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        train_pct = self._empirical_percentiles(train_pred, val_pred)
        metrics = self._metrics(y_val, val_pred, train_pct)

        positive_q90 = bool(
            metrics["train_q90_rows"] > 0
            and np.isfinite(metrics["train_q90_mean_r"])
            and metrics["train_q90_mean_r"] > 0
        )
        positive_spearman = bool(np.isfinite(metrics["spearman"]) and metrics["spearman"] > 0)

        row = {
            "run_id": self.run_id,
            "direction": direction,
            "window": window_index,
            "train_start": str(train[config.TIMESTAMP_COLUMN].iloc[0]),
            "train_end": str(train[config.TIMESTAMP_COLUMN].iloc[-1]),
            "oos_start": str(val[config.TIMESTAMP_COLUMN].iloc[0]),
            "oos_end": str(val[config.TIMESTAMP_COLUMN].iloc[-1]),
            "train_rows": int(len(train)),
            "oos_rows": int(len(val)),
            **metrics,
            "positive_q90_window": positive_q90,
            "positive_spearman_window": positive_spearman,
        }
        self.wf_rows.append(row)

        pred_df = pd.DataFrame({
            "run_id": self.run_id,
            "direction": direction,
            "window": window_index,
            "timestamp_utc": val[config.TIMESTAMP_COLUMN].astype(str).to_numpy(),
            "predicted_r": val_pred,
            "realized_r": y_val,
            "train_percentile": train_pct,
        })
        self.prediction_rows.extend(pred_df.to_dict("records"))
        self._append_bins(direction, window_index, y_val, val_pred, train_pct)
        return pred_df, row

    def run_direction(self, direction, target, params):
        self.logger.info("DIRECTION %s START | params=%s", direction, params)
        preds = []
        q90_positive = 0
        spearman_positive = 0

        for i, w in enumerate(self.windows):
            pred, row = self._fit_window(direction, target, params, i, w)
            preds.append(pred)
            q90_positive += int(row["positive_q90_window"])
            spearman_positive += int(row["positive_spearman_window"])
            self.logger.info(
                "%s WF %s | rows=%s | Spearman=%.4f | q90_n=%s | q90_meanR=%.4f | spread=%.4f | mono=%.4f",
                direction, i, row["rows"], row["spearman"], row["train_q90_rows"],
                row["train_q90_mean_r"], row["top_bottom_spread_r"], row["bin_monotonicity"],
            )

        all_pred = pd.concat(preds, ignore_index=True)
        metrics = self._metrics(
            all_pred["realized_r"].to_numpy(dtype=float),
            all_pred["predicted_r"].to_numpy(dtype=float),
            all_pred["train_percentile"].to_numpy(dtype=float),
        )

        eligible = bool(
            metrics["rows"] >= config.MIN_OOS_ROWS
            and np.isfinite(metrics["spearman"]) and metrics["spearman"] >= config.MIN_SPEARMAN
            and metrics["train_q90_rows"] >= config.MIN_TRAIN_Q90_ROWS
            and np.isfinite(metrics["train_q90_mean_r"]) and metrics["train_q90_mean_r"] >= config.MIN_TRAIN_Q90_MEAN_R
            and np.isfinite(metrics["top_bottom_spread_r"]) and metrics["top_bottom_spread_r"] >= config.MIN_TOP_BOTTOM_SPREAD_R
            and np.isfinite(metrics["bin_monotonicity"]) and metrics["bin_monotonicity"] >= config.MIN_BIN_MONOTONICITY
            and q90_positive >= config.MIN_POSITIVE_Q90_WINDOWS
            and spearman_positive >= config.MIN_POSITIVE_SPEARMAN_WINDOWS
        )

        reasons = []
        if metrics["rows"] < config.MIN_OOS_ROWS:
            reasons.append("MIN_OOS_ROWS")
        if not np.isfinite(metrics["spearman"]) or metrics["spearman"] < config.MIN_SPEARMAN:
            reasons.append("MIN_SPEARMAN")
        if metrics["train_q90_rows"] < config.MIN_TRAIN_Q90_ROWS:
            reasons.append("MIN_TRAIN_Q90_ROWS")
        if not np.isfinite(metrics["train_q90_mean_r"]) or metrics["train_q90_mean_r"] < config.MIN_TRAIN_Q90_MEAN_R:
            reasons.append("MIN_TRAIN_Q90_MEAN_R")
        if not np.isfinite(metrics["top_bottom_spread_r"]) or metrics["top_bottom_spread_r"] < config.MIN_TOP_BOTTOM_SPREAD_R:
            reasons.append("MIN_TOP_BOTTOM_SPREAD_R")
        if not np.isfinite(metrics["bin_monotonicity"]) or metrics["bin_monotonicity"] < config.MIN_BIN_MONOTONICITY:
            reasons.append("MIN_BIN_MONOTONICITY")
        if q90_positive < config.MIN_POSITIVE_Q90_WINDOWS:
            reasons.append("MIN_POSITIVE_Q90_WINDOWS")
        if spearman_positive < config.MIN_POSITIVE_SPEARMAN_WINDOWS:
            reasons.append("MIN_POSITIVE_SPEARMAN_WINDOWS")

        result = {
            "eligible": eligible,
            "params": params,
            "metrics": metrics,
            "positive_q90_windows": q90_positive,
            "positive_spearman_windows": spearman_positive,
            "total_wf_windows": len(self.windows),
            "rejection_reasons": reasons,
        }
        self.selected[direction] = result
        self.logger.info(
            "DIRECTION %s END | eligible=%s | Spearman=%.4f | q90_meanR=%.4f | spread=%.4f | mono=%.4f | q90WF=%s/%s | spearWF=%s/%s",
            direction, eligible, metrics["spearman"], metrics["train_q90_mean_r"],
            metrics["top_bottom_spread_r"], metrics["bin_monotonicity"],
            q90_positive, len(self.windows), spearman_positive, len(self.windows),
        )

    def write_outputs(self):
        pd.DataFrame(self.wf_rows).to_csv(self.run_dir / "walk_forward_diagnostics_v3c.csv", index=False)
        pd.DataFrame(self.prediction_rows).to_csv(self.run_dir / "oos_predictions_v3c.csv", index=False)
        pd.DataFrame(self.bin_rows).to_csv(self.run_dir / "train_percentile_bins_v3c.csv", index=False)
        (self.run_dir / "selected_directions_v3c.json").write_text(
            json.dumps(self.selected, indent=2), encoding="utf-8"
        )

        finished = datetime.now(timezone.utc)
        metadata = {
            "run_id": self.run_id,
            "started_at": self.started_at.isoformat(),
            "finished_at": finished.isoformat(),
            "stage": "V3C_EXPECTED_R_DIAGNOSTICS",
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
        (self.run_dir / "execution_metadata_v3c.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    def run(self):
        self.logger.info("RUN V3C DIAGNOSTICS START | %s", self.run_id)
        self.load_data()
        self.build_windows()
        self.run_direction("LONG", config.TARGET_R_LONG, config.LONG_MODEL)
        self.run_direction("SHORT", config.TARGET_R_SHORT, config.SHORT_MODEL)
        self.write_outputs()
        self.logger.info("VALIDATION 2024 NO EJECUTADA")
        self.logger.info("TEST 2025-2026 NO EJECUTADO")
        self.logger.info("RUN V3C DIAGNOSTICS END | resultados=%s", self.run_dir)


if __name__ == "__main__":
    DiagnosticsV3C().run()
