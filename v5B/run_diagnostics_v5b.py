import json
import logging
import math
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import config_v5b as config


class DataIntegrityError(Exception):
    pass


class V5BDiagnostics:
    def __init__(self):
        self.run_id = str(uuid.uuid4())
        self.started_at = datetime.now(timezone.utc)
        stamp = self.started_at.strftime("%Y%m%d_%H%M%S")
        self.run_dir = config.RESULTS_DIR / f"diag_v5b_{stamp}_{self.run_id[:8]}"
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.logger = self._logger()
        self.fit_count = 0
        self.wf_rows = []
        self.prediction_rows = []
        self.bin_rows = []
        self.selected = None
        self.importance_rows = []

        self.df = self._load_dataset()
        self.dev = self._development()
        self.windows = self._walk_forward_windows()

    def _logger(self):
        logger = logging.getLogger(f"v5b_{self.run_id}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        fh = logging.FileHandler(self.run_dir / "analysis_system_v5b.log", encoding="utf-8")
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
            raise DataIntegrityError(
                f"No existe {config.OUTPUT_DATASET_PATH.name}; ejecuta prepare_dataset_v5b.py"
            )
        df = pd.read_csv(config.OUTPUT_DATASET_PATH, low_memory=False)
        required = [
            config.TIMESTAMP_COLUMN,
            config.TARGET_DIRECTIONAL_BIAS,
            config.TARGET_UP,
            config.TARGET_DOWN,
            config.V3_TARGET_LONG,
            config.V3_TARGET_SHORT,
            *config.FEATURES,
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise DataIntegrityError(f"Faltan columnas: {missing}")
        if len(df) != config.EXPECTED_DATASET_ROWS:
            raise DataIntegrityError(f"Filas inesperadas: {len(df)}")
        df[config.TIMESTAMP_COLUMN] = pd.to_datetime(
            df[config.TIMESTAMP_COLUMN], utc=True, errors="coerce"
        )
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

        base_features = dev[config.V5A_FEATURES].apply(pd.to_numeric, errors="coerce")
        if base_features.isna().any().any():
            bad = base_features.columns[base_features.isna().any()].tolist()
            raise DataIntegrityError(f"NaN en features V5A congeladas: {bad[:10]}")
        if np.isinf(base_features.to_numpy(dtype=float)).any():
            raise DataIntegrityError("Inf en features V5A congeladas")

        micro = dev[config.M1_FEATURES].apply(pd.to_numeric, errors="coerce")
        if np.isinf(micro.to_numpy(dtype=float)).any():
            raise DataIntegrityError("Inf en features M1")
        match_rate = float((pd.to_numeric(dev["m1_count"], errors="coerce").fillna(0) > 0).mean())
        if match_rate < config.MIN_DEV_M1_MATCH_RATE:
            raise DataIntegrityError(f"Cobertura M1 DEVELOPMENT insuficiente: {match_rate:.4%}")

        bias = pd.to_numeric(
            audited[config.TARGET_DIRECTIONAL_BIAS], errors="coerce"
        )
        if bias.isna().any():
            raise DataIntegrityError("NaN en target DEVELOPMENT purgado")
        if np.isinf(bias.to_numpy(dtype=float)).any():
            raise DataIntegrityError("Inf en target")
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
        p = config.DIRECTIONAL_MODEL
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
        if len(y) == 0:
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
            [x[0] for x in bin_means], [x[1] for x in bin_means]
        ) if len(bin_means) >= 3 else np.nan

        nonzero = y != 0
        sign_accuracy = float(np.mean(np.sign(pred[nonzero]) == np.sign(y[nonzero]))) if nonzero.any() else np.nan
        top_positive_rate = float(np.mean(y[top] > 0)) if top_n else np.nan
        bottom_negative_rate = float(np.mean(y[bottom] < 0)) if bottom_n else np.nan

        return {
            "rows": int(len(y)),
            "mean_actual_bias_atr": float(np.mean(y)),
            "median_actual_bias_atr": float(np.median(y)),
            "mean_predicted_bias_atr": float(np.mean(pred)),
            "spearman": cls._spearman(pred, y),
            "pearson": cls._pearson(pred, y),
            "mae_atr": float(np.mean(np.abs(err))),
            "rmse_atr": float(math.sqrt(np.mean(err ** 2))),
            "sign_accuracy": sign_accuracy,
            "train_q90_rows": top_n,
            "train_q90_mean_actual_bias_atr": top_mean,
            "train_q90_positive_rate": top_positive_rate,
            "train_q10_rows": bottom_n,
            "train_q10_mean_actual_bias_atr": bottom_mean,
            "train_q10_negative_rate": bottom_negative_rate,
            "top_bottom_spread_atr": float(top_mean - bottom_mean) if top_n and bottom_n else np.nan,
            "bin_monotonicity": monotonicity,
        }

    def _append_bins(self, window, y, pred, pct):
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
            actual = y[mask]
            self.bin_rows.append({
                "run_id": self.run_id,
                "window": window,
                "train_percentile_bin": bin_id,
                "percentile_min": lo,
                "percentile_max": hi,
                "rows": int(mask.sum()),
                "mean_predicted_bias_atr": float(np.mean(pred[mask])),
                "mean_actual_bias_atr": float(np.mean(actual)),
                "median_actual_bias_atr": float(np.median(actual)),
                "actual_positive_rate": float(np.mean(actual > 0)),
                "actual_negative_rate": float(np.mean(actual < 0)),
            })

    def _fit_window(self, window_index, w):
        purge = int(config.HORIZON_BARS)
        train_end_purged = w["train_end"] - purge
        val_end_purged = w["val_end"] - purge
        if train_end_purged <= w["train_start"] or val_end_purged <= w["val_start"]:
            raise DataIntegrityError("Ventana purgada invalida")

        train = self.dev.iloc[w["train_start"]:train_end_purged].copy()
        val = self.dev.iloc[w["val_start"]:val_end_purged].copy()

        X_train = train[config.FEATURES].astype(float)
        y_train = train[config.TARGET_DIRECTIONAL_BIAS].astype(float)
        X_val = val[config.FEATURES].astype(float)
        y_val = val[config.TARGET_DIRECTIONAL_BIAS].astype(float).to_numpy()

        model = self._model()
        model.fit(X_train, y_train, verbose=False)
        self.fit_count += 1

        for feature, importance in zip(config.FEATURES, model.feature_importances_):
            if feature in config.BASE_FEATURES:
                group = "H1_BASE"
            elif feature in config.H4_FEATURES:
                group = "H4"
            elif feature in config.D1_FEATURES:
                group = "D1"
            elif feature in config.SESSION_FEATURES:
                group = "SESSION"
            else:
                group = "M1_MICRO"
            self.importance_rows.append({
                "run_id": self.run_id,
                "window": window_index,
                "feature": feature,
                "feature_group": group,
                "importance": float(importance),
            })

        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        train_pct = self._empirical_percentiles(train_pred, val_pred)
        metrics = self._metrics(y_val, val_pred, train_pct)

        positive_spearman = bool(
            np.isfinite(metrics["spearman"]) and metrics["spearman"] > 0
        )
        extreme_separation = bool(
            metrics["train_q90_rows"] > 0
            and metrics["train_q10_rows"] > 0
            and np.isfinite(metrics["train_q90_mean_actual_bias_atr"])
            and np.isfinite(metrics["train_q10_mean_actual_bias_atr"])
            and metrics["train_q90_mean_actual_bias_atr"] > 0
            and metrics["train_q10_mean_actual_bias_atr"] < 0
        )

        row = {
            "run_id": self.run_id,
            "window": window_index,
            "train_start": str(train[config.TIMESTAMP_COLUMN].iloc[0]),
            "train_end": str(train[config.TIMESTAMP_COLUMN].iloc[-1]),
            "oos_start": str(val[config.TIMESTAMP_COLUMN].iloc[0]),
            "oos_end": str(val[config.TIMESTAMP_COLUMN].iloc[-1]),
            "train_rows": int(len(train)),
            "oos_rows": int(len(val)),
            **metrics,
            "positive_spearman_window": positive_spearman,
            "extreme_separation_window": extreme_separation,
        }
        self.wf_rows.append(row)

        pred_df = pd.DataFrame({
            "run_id": self.run_id,
            "window": window_index,
            "timestamp_utc": val[config.TIMESTAMP_COLUMN].astype(str).to_numpy(),
            "predicted_directional_bias_atr": val_pred,
            "realized_directional_bias_atr": y_val,
            "train_percentile": train_pct,
        })
        self.prediction_rows.extend(pred_df.to_dict("records"))
        self._append_bins(window_index, y_val, val_pred, train_pct)
        return pred_df, row

    def run_model(self):
        self.logger.info("TARGET DIRECTIONAL_BIAS START | params=%s", config.DIRECTIONAL_MODEL)
        preds = []
        positive_spearman_windows = 0

        for i, w in enumerate(self.windows):
            pred, row = self._fit_window(i, w)
            preds.append(pred)
            positive_spearman_windows += int(row["positive_spearman_window"])
            self.logger.info(
                "DIRECTIONAL_BIAS WF %s | rows=%s | Spearman=%.4f | Pearson=%.4f | q10=%.4f ATR | q90=%.4f ATR | spread=%.4f | mono=%.4f | sign=%.4f",
                i,
                row["rows"],
                row["spearman"],
                row["pearson"],
                row["train_q10_mean_actual_bias_atr"],
                row["train_q90_mean_actual_bias_atr"],
                row["top_bottom_spread_atr"],
                row["bin_monotonicity"],
                row["sign_accuracy"],
            )

        all_pred = pd.concat(preds, ignore_index=True)
        metrics = self._metrics(
            all_pred["realized_directional_bias_atr"].to_numpy(dtype=float),
            all_pred["predicted_directional_bias_atr"].to_numpy(dtype=float),
            all_pred["train_percentile"].to_numpy(dtype=float),
        )

        reasons = []
        if metrics["rows"] < config.MIN_OOS_ROWS:
            reasons.append("MIN_OOS_ROWS")
        if not np.isfinite(metrics["spearman"]) or metrics["spearman"] < config.MIN_SPEARMAN:
            reasons.append("MIN_SPEARMAN")
        if not np.isfinite(metrics["pearson"]) or metrics["pearson"] < config.MIN_PEARSON:
            reasons.append("MIN_PEARSON")
        if positive_spearman_windows < config.MIN_POSITIVE_SPEARMAN_WINDOWS:
            reasons.append("MIN_POSITIVE_SPEARMAN_WINDOWS")
        if (
            not np.isfinite(metrics["train_q90_mean_actual_bias_atr"])
            or metrics["train_q90_mean_actual_bias_atr"] < config.MIN_TOP_DECILE_ACTUAL_BIAS_ATR
        ):
            reasons.append("MIN_TOP_DECILE_ACTUAL_BIAS_ATR")
        if (
            not np.isfinite(metrics["train_q10_mean_actual_bias_atr"])
            or metrics["train_q10_mean_actual_bias_atr"] > config.MAX_BOTTOM_DECILE_ACTUAL_BIAS_ATR
        ):
            reasons.append("MAX_BOTTOM_DECILE_ACTUAL_BIAS_ATR")
        if (
            not np.isfinite(metrics["top_bottom_spread_atr"])
            or metrics["top_bottom_spread_atr"] < config.MIN_TOP_BOTTOM_SPREAD_ATR
        ):
            reasons.append("MIN_TOP_BOTTOM_SPREAD_ATR")
        if (
            not np.isfinite(metrics["bin_monotonicity"])
            or metrics["bin_monotonicity"] < config.MIN_BIN_MONOTONICITY
        ):
            reasons.append("MIN_BIN_MONOTONICITY")

        eligible = len(reasons) == 0
        self.selected = {
            "eligible": eligible,
            "params": config.DIRECTIONAL_MODEL,
            "metrics": metrics,
            "positive_spearman_windows": int(positive_spearman_windows),
            "total_wf_windows": int(len(self.windows)),
            "hard_filters": {
                "min_oos_rows": config.MIN_OOS_ROWS,
                "min_spearman": config.MIN_SPEARMAN,
                "min_pearson": config.MIN_PEARSON,
                "min_positive_spearman_windows": config.MIN_POSITIVE_SPEARMAN_WINDOWS,
                "min_top_decile_actual_bias_atr": config.MIN_TOP_DECILE_ACTUAL_BIAS_ATR,
                "max_bottom_decile_actual_bias_atr": config.MAX_BOTTOM_DECILE_ACTUAL_BIAS_ATR,
                "min_top_bottom_spread_atr": config.MIN_TOP_BOTTOM_SPREAD_ATR,
                "min_bin_monotonicity": config.MIN_BIN_MONOTONICITY,
            },
            "rejection_reasons": reasons,
        }

        self.selected["v5a_benchmark"] = config.V5A_BENCHMARK
        self.selected["delta_vs_v5a"] = {
            "spearman": float(metrics["spearman"] - config.V5A_BENCHMARK["spearman"]),
            "pearson": float(metrics["pearson"] - config.V5A_BENCHMARK["pearson"]),
            "top_bottom_spread_atr": float(metrics["top_bottom_spread_atr"] - config.V5A_BENCHMARK["top_bottom_spread_atr"]),
            "bin_monotonicity": float(metrics["bin_monotonicity"] - config.V5A_BENCHMARK["bin_monotonicity"]),
            "positive_spearman_windows": int(positive_spearman_windows - config.V5A_BENCHMARK["positive_spearman_windows"]),
        }

        self.logger.info(
            "TARGET DIRECTIONAL_BIAS END | eligible=%s | Spearman=%.4f | Pearson=%.4f | q10=%.4f ATR | q90=%.4f ATR | spread=%.4f | mono=%.4f | spearWF=%s/%s",
            eligible,
            metrics["spearman"],
            metrics["pearson"],
            metrics["train_q10_mean_actual_bias_atr"],
            metrics["train_q90_mean_actual_bias_atr"],
            metrics["top_bottom_spread_atr"],
            metrics["bin_monotonicity"],
            positive_spearman_windows,
            len(self.windows),
        )

    def write_outputs(self):
        pd.DataFrame(self.wf_rows).to_csv(
            self.run_dir / "walk_forward_diagnostics_v5b.csv", index=False
        )
        pd.DataFrame(self.prediction_rows).to_csv(
            self.run_dir / "oos_predictions_v5b.csv", index=False
        )
        pd.DataFrame(self.bin_rows).to_csv(
            self.run_dir / "train_percentile_bins_v5b.csv", index=False
        )
        imp = pd.DataFrame(self.importance_rows)
        if not imp.empty:
            mean_imp = (imp.groupby(["feature", "feature_group"], as_index=False)["importance"].mean())
            mean_imp["run_id"] = self.run_id
            mean_imp["window"] = "ALL_MEAN"
            imp_out = pd.concat([imp, mean_imp[imp.columns]], ignore_index=True)
            imp_out.to_csv(self.run_dir / "feature_importance_v5b.csv", index=False)

            group_window = (
                imp.groupby(["run_id", "window", "feature_group"], as_index=False)["importance"].sum()
            )
            group_mean = (
                group_window.groupby("feature_group", as_index=False)["importance"].mean()
            )
            group_mean["run_id"] = self.run_id
            group_mean["window"] = "ALL_MEAN"
            group_out = pd.concat([group_window, group_mean[group_window.columns]], ignore_index=True)
            group_out.to_csv(self.run_dir / "feature_group_importance_v5b.csv", index=False)
        (self.run_dir / "selected_directional_model_v5b.json").write_text(
            json.dumps(self.selected, indent=2), encoding="utf-8"
        )

        finished = datetime.now(timezone.utc)
        metadata = {
            "run_id": self.run_id,
            "started_at": self.started_at.isoformat(),
            "finished_at": finished.isoformat(),
            "stage": "V5B_M1_INTRABAR_MICROSTRUCTURE",
            "model_fits_executed": int(self.fit_count),
            "development_only": True,
            "validation_executions": 0,
            "test_executions": 0,
            "underlying_models": 1,
            "feature_count": len(config.FEATURES),
            "feature_groups": {
                "h1_base": len(config.BASE_FEATURES),
                "h4": len(config.H4_FEATURES),
                "d1": len(config.D1_FEATURES),
                "session": len(config.SESSION_FEATURES),
                "m1_micro": len(config.M1_FEATURES),
            },
            "only_methodological_change_vs_v5a": "features: V5A 108 features -> V5A + 50 causal M1 intrabar microstructure features",
            "target": config.TARGET_DIRECTIONAL_BIAS,
            "target_definition": f"{config.TARGET_UP} - {config.TARGET_DOWN}",
            "horizon_bars": int(config.HORIZON_BARS),
            "entry_reference": "open[t+1] inherited from V4A",
            "m1_feature_window": "M1 bars inside current H1 signal bar t only: [timestamp[t], timestamp[t]+1h)",
            "normalization": "ATR[t] where price-scale normalization is needed",
            "hyperparameter_search": False,
            "threshold_search": False,
            "costs_applied": False,
            "stops_or_targets_applied": False,
            "results_directory": str(self.run_dir),
        }
        (self.run_dir / "execution_metadata_v5b.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    def run(self):
        self.logger.info("Configuracion V5B validada")
        self.logger.info("RUN V5B DIAGNOSTICS START | %s", self.run_id)
        self.logger.info("Dataset V5B: %s filas", len(self.df))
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

        self.run_model()
        self.write_outputs()

        self.logger.info("VALIDATION 2024 NO EJECUTADA")
        self.logger.info("TEST 2025-2026 NO EJECUTADO")
        self.logger.info("RUN V5B DIAGNOSTICS END | resultados=%s", self.run_dir)


if __name__ == "__main__":
    V5BDiagnostics().run()
