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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import config_v3 as config


class ConfigError(Exception):
    pass


class DataIntegrityError(Exception):
    pass


class DiagnosticsV3:
    def __init__(self):
        self.run_id = str(uuid.uuid4())
        self.started_at = datetime.now(timezone.utc)
        run_name = f"diag_v3_{self.started_at.strftime('%Y%m%d_%H%M%S')}_{self.run_id[:8]}"
        self.run_dir = config.RESULTS_DIR / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.logger = self._setup_logging()
        self.df = None
        self.dev = None
        self.windows = []
        self.model_rows = []
        self.wf_rows = []
        self.bin_rows = []
        self.regime_rows = []
        self.fit_count = 0
        self.selected = {}
        self._validate_config()

    def _setup_logging(self):
        logger = logging.getLogger(f"DiagnosticsV3_{self.run_id}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.handlers.clear()
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        fh = logging.FileHandler(self.run_dir / "analysis_system_v3.log", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
        return logger

    def _validate_config(self):
        if config.WF_SHUFFLE:
            raise ConfigError("WF_SHUFFLE debe ser False")
        if config.WF_STEP_SIZE < config.WF_VALIDATION_SIZE:
            raise ConfigError("WF_STEP_SIZE debe ser >= WF_VALIDATION_SIZE")
        self.logger.info("Configuracion V3 validada")

    @staticmethod
    def _timestamp(value):
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")

    def load_data(self):
        if not config.V3_DATASET_PATH.exists():
            raise DataIntegrityError("No existe dataset_v3.csv. Ejecuta prepare_dataset_v3.py primero.")

        self.df = pd.read_csv(config.V3_DATASET_PATH)
        self.df["timestamp_utc"] = pd.to_datetime(self.df["timestamp_utc"], utc=True, errors="coerce")

        required = set(config.FEATURES + [config.TARGET_LONG, config.TARGET_SHORT, "timestamp_utc"])
        missing = sorted(required - set(self.df.columns))
        if missing:
            raise DataIntegrityError(f"Faltan columnas: {missing}")

        dev_start = self._timestamp(config.DEVELOPMENT_START)
        dev_end = self._timestamp(config.DEVELOPMENT_END)
        mask = (self.df["timestamp_utc"] >= dev_start) & (self.df["timestamp_utc"] <= dev_end)
        self.dev = self.df.loc[mask].reset_index(drop=True).copy()

        X = self.dev[config.FEATURES].apply(pd.to_numeric, errors="coerce")
        if X.isna().any().any():
            raise DataIntegrityError("Hay NaN en features DEVELOPMENT")
        if np.isinf(X.to_numpy(dtype=float)).any():
            raise DataIntegrityError("Hay infinitos en features DEVELOPMENT")

        self.logger.info("Dataset V3: %s filas", len(self.df))
        self.logger.info("DEVELOPMENT: %s filas", len(self.dev))
        self.logger.info("Features: %s", len(config.FEATURES))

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
            train_end += config.WF_STEP_SIZE

        if len(windows) < 3:
            raise DataIntegrityError(f"Solo hay {len(windows)} ventanas WF")

        self.windows = windows
        self.logger.info(
            "WALK FORWARD | windows=%s | sizes=%s",
            len(windows),
            [w["val_end"] - w["val_start"] for w in windows],
        )

    @staticmethod
    def _safe_auc(y, p):
        y = np.asarray(y, dtype=int)
        p = np.asarray(p, dtype=float)
        if len(np.unique(y)) < 2:
            return np.nan
        return float(roc_auc_score(y, p))

    @staticmethod
    def _metrics(y, p):
        y = np.asarray(y, dtype=int)
        p = np.asarray(p, dtype=float)
        n = len(y)
        if n == 0:
            return {
                "rows": 0, "positive_rate": np.nan, "roc_auc": np.nan,
                "pr_auc": np.nan, "pr_auc_lift": np.nan, "brier": np.nan,
                "brier_skill": np.nan, "top_decile_lift": np.nan,
            }

        base = float(np.mean(y))
        roc = DiagnosticsV3._safe_auc(y, p)
        pr = float(average_precision_score(y, p)) if np.any(y == 1) else 0.0
        brier = float(brier_score_loss(y, p))
        baseline_brier = base * (1.0 - base)
        brier_skill = 1.0 - (brier / baseline_brier) if baseline_brier > 0 else np.nan

        k = max(1, int(math.ceil(n * 0.10)))
        top_idx = np.argsort(p)[-k:]
        top_rate = float(np.mean(y[top_idx])) if k else np.nan
        top_lift = top_rate / base if base > 0 else np.nan

        return {
            "rows": n,
            "positive_rate": base,
            "roc_auc": roc,
            "pr_auc": pr,
            "pr_auc_lift": pr / base if base > 0 else np.nan,
            "brier": brier,
            "brier_skill": brier_skill,
            "top_decile_lift": top_lift,
        }

    @staticmethod
    def _score(metrics):
        roc_component = max(0.0, (metrics["roc_auc"] - 0.5) / 0.1) if np.isfinite(metrics["roc_auc"]) else 0.0
        pr_component = max(0.0, min(3.0, metrics["pr_auc_lift"] - 1.0)) if np.isfinite(metrics["pr_auc_lift"]) else 0.0
        lift_component = max(0.0, min(3.0, metrics["top_decile_lift"] - 1.0)) if np.isfinite(metrics["top_decile_lift"]) else 0.0
        brier_component = max(0.0, metrics["brier_skill"]) if np.isfinite(metrics["brier_skill"]) else 0.0
        w = config.DIAGNOSTIC_SCORE_WEIGHTS
        return (
            w["roc_auc"] * roc_component
            + w["pr_auc_lift"] * pr_component
            + w["top_decile_lift"] * lift_component
            + w["brier_skill"] * brier_component
        )

    def _fit_predict_window(self, direction, target, params, window_index, w):
        purge = int(config.HORIZON_BARS)
        train_end_purged = w["train_end"] - purge
        val_end_purged = w["val_end"] - purge

        if train_end_purged <= w["train_start"]:
            raise DataIntegrityError("TRAIN purgado invalido")
        if val_end_purged <= w["val_start"]:
            raise DataIntegrityError("VALIDATION WF purgada invalida")

        train = self.dev.iloc[w["train_start"]:train_end_purged]
        val = self.dev.iloc[w["val_start"]:val_end_purged]

        X_train = train[config.FEATURES].astype(float)
        y_train = train[target].astype(int)
        X_val = val[config.FEATURES].astype(float)
        y_val = val[target].astype(int)

        model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=config.RANDOM_STATE,
            n_jobs=config.N_JOBS,
            tree_method=config.TREE_METHOD,
            **params,
        )
        model.fit(X_train, y_train, verbose=False)
        self.fit_count += 1
        p = model.predict_proba(X_val)[:, 1]

        m = self._metrics(y_val, p)
        positive_predictive = bool(
            np.isfinite(m["pr_auc_lift"])
            and m["pr_auc_lift"] > 1.0
            and np.isfinite(m["top_decile_lift"])
            and m["top_decile_lift"] > 1.0
        )

        self.wf_rows.append({
            "run_id": self.run_id,
            "direction": direction,
            "window": window_index,
            **params,
            "train_start": str(train["timestamp_utc"].iloc[0]),
            "train_end": str(train["timestamp_utc"].iloc[-1]),
            "oos_start": str(val["timestamp_utc"].iloc[0]),
            "oos_end": str(val["timestamp_utc"].iloc[-1]),
            **m,
            "positive_predictive_window": positive_predictive,
        })

        pred = val[[
            "timestamp_utc", "regime_uptrend", "regime_downtrend", "regime_range",
            "regime_high_vol", "regime_low_vol", "regime_normal_vol",
            "london_session", "new_york_session"
        ]].copy()
        pred["y"] = y_val.to_numpy()
        pred["p"] = p
        pred["window"] = window_index
        return pred, positive_predictive

    def evaluate_model(self, direction, target, params):
        predictions = []
        positive_windows = 0

        for i, w in enumerate(self.windows):
            pred, positive = self._fit_predict_window(direction, target, params, i, w)
            predictions.append(pred)
            positive_windows += int(positive)

        pred_all = pd.concat(predictions, ignore_index=True)
        m = self._metrics(pred_all["y"], pred_all["p"])
        eligible = bool(
            m["rows"] >= config.MIN_OOS_ROWS
            and np.isfinite(m["roc_auc"]) and m["roc_auc"] >= config.MIN_ROC_AUC
            and np.isfinite(m["pr_auc_lift"]) and m["pr_auc_lift"] >= config.MIN_PR_AUC_LIFT
            and np.isfinite(m["top_decile_lift"]) and m["top_decile_lift"] >= config.MIN_TOP_DECILE_LIFT
            and positive_windows >= config.MIN_POSITIVE_PREDICTIVE_WINDOWS
        )
        score = self._score(m)

        row = {
            "run_id": self.run_id,
            "direction": direction,
            **params,
            **m,
            "positive_predictive_windows": positive_windows,
            "total_wf_windows": len(self.windows),
            "eligible": eligible,
            "diagnostic_score": score,
        }
        self.model_rows.append(row)
        return row, pred_all

    @staticmethod
    def _param_grid():
        keys = list(config.MODEL_SEARCH_SPACE.keys())
        for values in product(*(config.MODEL_SEARCH_SPACE[k] for k in keys)):
            yield dict(zip(keys, values))

    def _probability_bins(self, direction, pred):
        temp = pred[["y", "p"]].copy()
        try:
            temp["bin"] = pd.qcut(temp["p"], q=10, labels=False, duplicates="drop")
        except ValueError:
            return

        for bin_id, g in temp.groupby("bin", observed=True):
            self.bin_rows.append({
                "run_id": self.run_id,
                "direction": direction,
                "probability_bin": int(bin_id),
                "rows": int(len(g)),
                "mean_probability": float(g["p"].mean()),
                "actual_positive_rate": float(g["y"].mean()),
                "min_probability": float(g["p"].min()),
                "max_probability": float(g["p"].max()),
            })

    @staticmethod
    def _regime_mask(pred, direction, regime):
        if regime == "ALL":
            return pd.Series(True, index=pred.index)
        if regime == "TREND_ALIGNED":
            return pred["regime_uptrend"].astype(bool) if direction == "LONG" else pred["regime_downtrend"].astype(bool)
        if regime == "RANGE":
            return pred["regime_range"].astype(bool)
        if regime == "HIGH_VOL":
            return pred["regime_high_vol"].astype(bool)
        if regime == "LIQUID_SESSION":
            return (pred["london_session"].astype(bool) | pred["new_york_session"].astype(bool))
        if regime == "TREND_ALIGNED_HIGH_VOL":
            trend = pred["regime_uptrend"].astype(bool) if direction == "LONG" else pred["regime_downtrend"].astype(bool)
            return trend & pred["regime_high_vol"].astype(bool)
        raise ValueError(f"Regimen desconocido: {regime}")

    def _regime_diagnostics(self, direction, pred):
        for regime in config.REGIME_NAMES:
            mask = self._regime_mask(pred, direction, regime)
            sub = pred.loc[mask]
            m = self._metrics(sub["y"], sub["p"])
            self.regime_rows.append({
                "run_id": self.run_id,
                "direction": direction,
                "regime": regime,
                **m,
            })

    def run_direction(self, direction, target):
        self.logger.info("DIRECTION %s START", direction)
        evaluated = []
        prediction_cache = {}

        for params in self._param_grid():
            row, pred = self.evaluate_model(direction, target, params)
            evaluated.append(row)
            key = tuple(params[k] for k in sorted(params))
            prediction_cache[key] = pred
            self.logger.info(
                "%s | lr=%s depth=%s n=%s sub=%s | ROC=%.4f | PRlift=%.4f | Top10lift=%.4f | windows=%s/%s | eligible=%s",
                direction,
                params["learning_rate"], params["max_depth"], params["n_estimators"], params["subsample"],
                row["roc_auc"], row["pr_auc_lift"], row["top_decile_lift"],
                row["positive_predictive_windows"], row["total_wf_windows"], row["eligible"],
            )

        eligible = [r for r in evaluated if r["eligible"]]
        pool = eligible if eligible else evaluated
        best = max(pool, key=lambda r: r["diagnostic_score"])
        best_params = {
            "learning_rate": best["learning_rate"],
            "max_depth": int(best["max_depth"]),
            "n_estimators": int(best["n_estimators"]),
            "subsample": best["subsample"],
        }
        key = tuple(best_params[k] for k in sorted(best_params))
        best_pred = prediction_cache[key]

        self.selected[direction] = {
            "eligible": bool(best["eligible"]),
            "params": best_params,
            "metrics": {
                "rows": int(best["rows"]),
                "positive_rate": float(best["positive_rate"]),
                "roc_auc": float(best["roc_auc"]),
                "pr_auc": float(best["pr_auc"]),
                "pr_auc_lift": float(best["pr_auc_lift"]),
                "brier": float(best["brier"]),
                "brier_skill": float(best["brier_skill"]),
                "top_decile_lift": float(best["top_decile_lift"]),
                "positive_predictive_windows": int(best["positive_predictive_windows"]),
                "total_wf_windows": int(best["total_wf_windows"]),
                "diagnostic_score": float(best["diagnostic_score"]),
            },
        }

        self._probability_bins(direction, best_pred)
        self._regime_diagnostics(direction, best_pred)
        self.logger.info("DIRECTION %s BEST | eligible=%s | params=%s", direction, best["eligible"], best_params)

    def save(self):
        pd.DataFrame(self.model_rows).to_csv(self.run_dir / "model_diagnostics_v3.csv", index=False)
        pd.DataFrame(self.wf_rows).to_csv(self.run_dir / "walk_forward_diagnostics_v3.csv", index=False)
        pd.DataFrame(self.bin_rows).to_csv(self.run_dir / "probability_bins_v3.csv", index=False)
        pd.DataFrame(self.regime_rows).to_csv(self.run_dir / "regime_diagnostics_v3.csv", index=False)

        with open(self.run_dir / "selected_models_v3.json", "w", encoding="utf-8") as f:
            json.dump(self.selected, f, indent=4, ensure_ascii=False)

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
        with open(self.run_dir / "execution_metadata_v3.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4, ensure_ascii=False)

        self.logger.info("VALIDATION 2024 NO EJECUTADA")
        self.logger.info("TEST 2025-2026 NO EJECUTADO")
        self.logger.info("RUN V3 DIAGNOSTICS END | resultados=%s", self.run_dir)

    def run(self):
        self.load_data()
        self.build_windows()
        self.run_direction("LONG", config.TARGET_LONG)
        self.run_direction("SHORT", config.TARGET_SHORT)
        self.save()


if __name__ == "__main__":
    DiagnosticsV3().run()
