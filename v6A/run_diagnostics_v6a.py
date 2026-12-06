from __future__ import annotations

import json
import logging
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config_v6a import (
    DATASET_V4A_CANDIDATES,
    V4A_OOS_PREDICTIONS_CANDIDATES,
    M1_CANDIDATES,
    RESULTS_ROOT,
    EXPECTED_V4A_ROWS,
    EXPECTED_DEVELOPMENT_ROWS,
    EXPECTED_OOS_ROWS_PER_TARGET,
    EXPECTED_WINDOWS,
    EXPECTED_V3_LONG_POSITIVES,
    EXPECTED_V3_SHORT_POSITIVES,
    EXPANSION_TRAIN_PERCENTILE_THRESHOLD,
    CONFIRMATION_MINUTES,
    HORIZON_MINUTES,
    FIRST_PASSAGE_ATR,
    MIN_SELECTED_CONFIRMED_ROWS,
    MIN_SELECTED_MEAN_EDGE_ATR,
    MIN_SELECTED_DOMINANCE_RATE,
    MIN_POSITIVE_EDGE_WINDOWS,
    MIN_SELECTED_MFE_LIFT_VS_ALL,
    MAX_ALLOWED_OOS_YEAR,
    M1_REQUIRED_COLUMNS,
    resolve_existing,
)
from breakout_engine_v6a import M1Store, evaluate_signal


def setup_logger(path: Path):
    logger = logging.getLogger("v6a")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(formatter)
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _norm_col_map(columns):
    return {str(c).strip().lower(): c for c in columns}


def load_m1(path: Path, logger) -> M1Store:
    header = pd.read_csv(path, nrows=0)
    cmap = _norm_col_map(header.columns)
    required_lower = [x.lower() for x in M1_REQUIRED_COLUMNS]
    missing = [x for x in required_lower if x not in cmap]
    if missing:
        raise ValueError(f"M1 columnas faltantes: {missing}")

    usecols = [cmap[x] for x in required_lower]
    logger.info("Leyendo M1 completo (solo Timestamp/OHLC): %s", path.name)
    df = pd.read_csv(path, usecols=usecols)
    df = df.rename(columns={cmap[x]: x for x in required_lower})
    # pandas 3 may infer microseconds; the engine uses Timestamp.value (ns).
    df["timestamputc"] = pd.to_datetime(
        df["timestamputc"], utc=True, errors="coerce"
    ).astype("datetime64[ns, UTC]")
    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["timestamputc", "open", "high", "low", "close"])
    df = df.sort_values("timestamputc").drop_duplicates("timestamputc", keep="last")

    ts_ns = df["timestamputc"].astype("int64").to_numpy()
    if len(ts_ns) == 0:
        raise ValueError("M1 vacio despues de limpiar.")
    if np.any(np.diff(ts_ns) <= 0):
        raise ValueError("M1 timestamps no son estrictamente crecientes.")
    if ts_ns[0] < pd.Timestamp("2016-01-01", tz="UTC").value or ts_ns[-1] >= pd.Timestamp("2024-01-01", tz="UTC").value:
        raise ValueError("M1 fuera de DEVELOPMENT 2016-2023. Abortando.")
    if int(ts_ns[0]) != df["timestamputc"].iloc[0].value:
        raise ValueError("M1 integer timestamps no coinciden con nanosegundos.")
    logger.info("Timestamp unit audit OK | M1=%s | engine=ns", df["timestamputc"].dtype)

    logger.info(
        "M1 cargado | rows=%d | first=%s | last=%s",
        len(df),
        df["timestamputc"].iloc[0],
        df["timestamputc"].iloc[-1],
    )
    return M1Store(
        ts_ns=ts_ns,
        open_=df["open"].to_numpy(dtype=float),
        high=df["high"].to_numpy(dtype=float),
        low=df["low"].to_numpy(dtype=float),
        close=df["close"].to_numpy(dtype=float),
    )


def load_and_validate_inputs(dataset_path: Path, preds_path: Path, logger):
    h1 = pd.read_csv(dataset_path)
    if len(h1) != EXPECTED_V4A_ROWS:
        raise ValueError(f"dataset_v4a filas inesperadas: {len(h1)} != {EXPECTED_V4A_ROWS}")

    required_h1 = [
        "timestamp_utc", "high", "low", "atr_14",
        "target_up_excursion_10_atr", "target_down_excursion_10_atr",
        "target_tp_before_sl_long_10", "target_tp_before_sl_short_10",
    ]
    missing_h1 = [c for c in required_h1 if c not in h1.columns]
    if missing_h1:
        raise ValueError(f"dataset_v4a columnas faltantes: {missing_h1}")

    h1["timestamp_utc"] = pd.to_datetime(
        h1["timestamp_utc"], utc=True, errors="coerce"
    ).astype("datetime64[ns, UTC]")
    development_mask = (
        (h1["timestamp_utc"] >= pd.Timestamp("2016-01-01", tz="UTC"))
        & (h1["timestamp_utc"] < pd.Timestamp("2024-01-01", tz="UTC"))
    )
    development = h1.loc[development_mask]
    if len(development) != EXPECTED_DEVELOPMENT_ROWS:
        raise ValueError(f"DEVELOPMENT filas inesperadas: {len(development)} != {EXPECTED_DEVELOPMENT_ROWS}")
    long_pos = int(pd.to_numeric(development["target_tp_before_sl_long_10"], errors="coerce").fillna(0).sum())
    short_pos = int(pd.to_numeric(development["target_tp_before_sl_short_10"], errors="coerce").fillna(0).sum())
    if long_pos != EXPECTED_V3_LONG_POSITIVES or short_pos != EXPECTED_V3_SHORT_POSITIVES:
        raise ValueError(
            f"Fingerprint V3/V4A incorrecto LONG={long_pos} SHORT={short_pos}; "
            f"esperado {EXPECTED_V3_LONG_POSITIVES}/{EXPECTED_V3_SHORT_POSITIVES}"
        )

    preds = pd.read_csv(preds_path)
    required_pred = [
        "target", "window", "timestamp_utc", "predicted_excursion_atr",
        "realized_excursion_atr", "train_percentile",
    ]
    missing_pred = [c for c in required_pred if c not in preds.columns]
    if missing_pred:
        raise ValueError(f"oos_predictions_v4a columnas faltantes: {missing_pred}")

    preds["timestamp_utc"] = pd.to_datetime(
        preds["timestamp_utc"], utc=True, errors="coerce"
    ).astype("datetime64[ns, UTC]")
    if preds["timestamp_utc"].isna().any() or (preds["timestamp_utc"] < pd.Timestamp("2016-01-01", tz="UTC")).any():
        raise ValueError("Predicciones con timestamps invalidos o anteriores a DEVELOPMENT.")
    preds["window"] = pd.to_numeric(preds["window"], errors="raise").astype(int)
    for c in ["predicted_excursion_atr", "realized_excursion_atr", "train_percentile"]:
        preds[c] = pd.to_numeric(preds[c], errors="coerce")

    targets = set(preds["target"].dropna().unique())
    if targets != {"UP_EXCURSION", "DOWN_EXCURSION"}:
        raise ValueError(f"Targets V4A inesperados: {targets}")
    if sorted(preds["window"].unique().tolist()) != EXPECTED_WINDOWS:
        raise ValueError(f"Ventanas V4A inesperadas: {sorted(preds['window'].unique().tolist())}")
    for target in ["UP_EXCURSION", "DOWN_EXCURSION"]:
        n = int((preds["target"] == target).sum())
        if n != EXPECTED_OOS_ROWS_PER_TARGET:
            raise ValueError(f"{target} OOS rows={n}; esperado {EXPECTED_OOS_ROWS_PER_TARGET}")

    if int(preds["timestamp_utc"].dt.year.max()) > MAX_ALLOWED_OOS_YEAR:
        raise ValueError("V6A detecto predicciones V4A posteriores a 2023. Abortando para proteger VALIDATION/TEST.")
    if ((preds["train_percentile"] < 0) | (preds["train_percentile"] > 1)).any():
        raise ValueError("train_percentile fuera de [0,1].")

    key = ["window", "timestamp_utc"]
    up = preds[preds["target"] == "UP_EXCURSION"][key + ["predicted_excursion_atr", "realized_excursion_atr", "train_percentile"]].copy()
    down = preds[preds["target"] == "DOWN_EXCURSION"][key + ["predicted_excursion_atr", "realized_excursion_atr", "train_percentile"]].copy()
    up = up.rename(columns={
        "predicted_excursion_atr": "predicted_up_atr",
        "realized_excursion_atr": "realized_up_atr",
        "train_percentile": "train_percentile_up",
    })
    down = down.rename(columns={
        "predicted_excursion_atr": "predicted_down_atr",
        "realized_excursion_atr": "realized_down_atr",
        "train_percentile": "train_percentile_down",
    })
    base = up.merge(down, on=key, how="inner", validate="one_to_one")
    if len(base) != EXPECTED_OOS_ROWS_PER_TARGET:
        raise ValueError(f"Merge UP/DOWN produjo {len(base)} filas; esperado {EXPECTED_OOS_ROWS_PER_TARGET}")

    h1_small = development[[
        "timestamp_utc", "high", "low", "atr_14",
        "target_up_excursion_10_atr", "target_down_excursion_10_atr",
    ]].copy()
    base = base.merge(h1_small, on="timestamp_utc", how="left", validate="many_to_one")
    if base[["high", "low", "atr_14"]].isna().any().any():
        raise ValueError("No se pudo alinear completamente V4A OOS con dataset_v4a.")

    # Cross-audit V4A realized labels against dataset labels.
    err_up = float(np.nanmax(np.abs(base["realized_up_atr"] - base["target_up_excursion_10_atr"])))
    err_down = float(np.nanmax(np.abs(base["realized_down_atr"] - base["target_down_excursion_10_atr"])))
    if err_up > 1e-10 or err_down > 1e-10:
        raise ValueError(f"Mismatch V4A labels: UP={err_up} DOWN={err_down}")

    base["predicted_total_excursion_atr"] = base["predicted_up_atr"] + base["predicted_down_atr"]
    base["expansion_train_percentile"] = base[["train_percentile_up", "train_percentile_down"]].max(axis=1)
    base["high_expansion"] = base["expansion_train_percentile"] >= EXPANSION_TRAIN_PERCENTILE_THRESHOLD
    base["realized_original_bias_atr"] = base["realized_up_atr"] - base["realized_down_atr"]

    logger.info(
        "DEVELOPMENT audit OK | H1 rows=%d | OOS first=%s | OOS last=%s | H1=%s | predictions=%s",
        len(development), base["timestamp_utc"].min(), base["timestamp_utc"].max(),
        h1["timestamp_utc"].dtype, preds["timestamp_utc"].dtype,
    )
    logger.info(
        "V4A audit OK | rows=%d | LONG=%d | SHORT=%d | label_err_up=%.3g | label_err_down=%.3g",
        len(base), long_pos, short_pos, err_up, err_down,
    )
    logger.info(
        "Expansion rule frozen | max(TRAIN percentile UP,DOWN) >= %.2f | selected=%d/%d (%.2f%%)",
        EXPANSION_TRAIN_PERCENTILE_THRESHOLD,
        int(base["high_expansion"].sum()), len(base), 100.0 * base["high_expansion"].mean(),
    )
    return base


def summarize_scope(df: pd.DataFrame, scope: str):
    confirmed = df[df["breakout_status"] == "CONFIRMED"].copy()
    resolved = confirmed[confirmed["first_1atr_outcome"].isin(["FAVORABLE", "ADVERSE"])]
    return {
        "scope": scope,
        "signal_rows": int(len(df)),
        "confirmed_rows": int(len(confirmed)),
        "confirmation_rate": float(len(confirmed) / len(df)) if len(df) else np.nan,
        "ambiguous_same_m1_rows": int((df["breakout_status"] == "AMBIGUOUS_SAME_M1").sum()),
        "mean_breakout_delay_minutes": float(confirmed["breakout_delay_minutes"].mean()) if len(confirmed) else np.nan,
        "mean_post_mfe_atr": float(confirmed["post_mfe_atr"].mean()) if len(confirmed) else np.nan,
        "median_post_mfe_atr": float(confirmed["post_mfe_atr"].median()) if len(confirmed) else np.nan,
        "mean_post_mae_atr": float(confirmed["post_mae_atr"].mean()) if len(confirmed) else np.nan,
        "median_post_mae_atr": float(confirmed["post_mae_atr"].median()) if len(confirmed) else np.nan,
        "mean_post_edge_atr": float(confirmed["post_edge_atr"].mean()) if len(confirmed) else np.nan,
        "median_post_edge_atr": float(confirmed["post_edge_atr"].median()) if len(confirmed) else np.nan,
        "dominance_rate": float(confirmed["dominance_correct"].mean()) if len(confirmed) else np.nan,
        "mean_final_return_atr": float(confirmed["final_return_atr"].mean()) if len(confirmed) else np.nan,
        "first_1atr_resolved_rows": int(len(resolved)),
        "first_1atr_success_rate": float((resolved["first_1atr_outcome"] == "FAVORABLE").mean()) if len(resolved) else np.nan,
    }


def clean_json_value(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, float):
        return None if not np.isfinite(v) else v
    if isinstance(v, dict):
        return {k: clean_json_value(x) for k, x in v.items()}
    if isinstance(v, list):
        return [clean_json_value(x) for x in v]
    return v


def main():
    started = datetime.now(timezone.utc)
    run_id = str(uuid.uuid4())
    stamp = started.strftime("%Y%m%d_%H%M%S")
    out_dir = RESULTS_ROOT / f"diag_v6a_{stamp}_{run_id[:8]}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logger = setup_logger(out_dir / "analysis_system_v6a.log")

    logger.info("Configuracion V6A validada")
    logger.info("RUN V6A DIAGNOSTICS START | %s", run_id)
    logger.info("V6A usa predicciones OOS V4A congeladas | model_fits=0")
    logger.info(
        "Protocol | expansion=q%.0f TRAIN either side | confirmation=%d min | horizon=%d min | entry=next M1 open",
        EXPANSION_TRAIN_PERCENTILE_THRESHOLD * 100,
        CONFIRMATION_MINUTES,
        HORIZON_MINUTES,
    )

    dataset_path = resolve_existing(DATASET_V4A_CANDIDATES, "dataset_v4a.csv")
    preds_path = resolve_existing(V4A_OOS_PREDICTIONS_CANDIDATES, "oos_predictions_v4a.csv")
    m1_path = resolve_existing(M1_CANDIDATES, "EURUSD_M1_2016_2023.csv")

    base = load_and_validate_inputs(dataset_path, preds_path, logger)
    m1 = load_m1(m1_path, logger)

    rows = []
    n = len(base)
    for j, row in enumerate(base.itertuples(index=False), start=1):
        result = evaluate_signal(
            signal_timestamp=row.timestamp_utc,
            signal_high=float(row.high),
            signal_low=float(row.low),
            atr=float(row.atr_14),
            m1=m1,
            confirmation_minutes=CONFIRMATION_MINUTES,
            horizon_minutes=HORIZON_MINUTES,
            first_passage_atr=FIRST_PASSAGE_ATR,
        )
        rec = {
            "run_id": run_id,
            "window": int(row.window),
            "timestamp_utc": row.timestamp_utc,
            "predicted_up_atr": float(row.predicted_up_atr),
            "predicted_down_atr": float(row.predicted_down_atr),
            "predicted_total_excursion_atr": float(row.predicted_total_excursion_atr),
            "train_percentile_up": float(row.train_percentile_up),
            "train_percentile_down": float(row.train_percentile_down),
            "expansion_train_percentile": float(row.expansion_train_percentile),
            "high_expansion": bool(row.high_expansion),
            "signal_high": float(row.high),
            "signal_low": float(row.low),
            "atr_14": float(row.atr_14),
            "realized_original_bias_atr": float(row.realized_original_bias_atr),
        }
        rec.update(result)
        rows.append(rec)
        if j % 5000 == 0 or j == n:
            logger.info("Breakout scan | %d/%d", j, n)

    events = pd.DataFrame(rows)
    events.to_csv(out_dir / "breakout_events_v6a.csv", index=False)

    selected = events[events["high_expansion"]].copy()
    nonselected = events[~events["high_expansion"]].copy()
    scopes = [
        summarize_scope(events, "ALL_OOS"),
        summarize_scope(selected, "HIGH_EXPANSION_Q90"),
        summarize_scope(nonselected, "NON_SELECTED"),
    ]
    scope_df = pd.DataFrame(scopes)
    scope_df.insert(0, "run_id", run_id)
    scope_df.to_csv(out_dir / "expansion_selection_diagnostics_v6a.csv", index=False)

    wf_rows = []
    positive_edge_windows = 0
    for w in EXPECTED_WINDOWS:
        w_all = events[events["window"] == w]
        w_sel = w_all[w_all["high_expansion"]]
        stats = summarize_scope(w_sel, f"WF_{w}_HIGH_EXPANSION")
        stats.update({"run_id": run_id, "window": w})
        edge_positive = bool(np.isfinite(stats["mean_post_edge_atr"]) and stats["mean_post_edge_atr"] > 0)
        stats["positive_mean_edge_window"] = edge_positive
        positive_edge_windows += int(edge_positive)
        wf_rows.append(stats)
        logger.info(
            "WF %d | selected=%d | confirmed=%d | rate=%.3f | MFE=%.3f | MAE=%.3f | edge=%.3f | dominance=%.3f | 1ATR=%.3f",
            w,
            stats["signal_rows"],
            stats["confirmed_rows"],
            stats["confirmation_rate"] if np.isfinite(stats["confirmation_rate"]) else np.nan,
            stats["mean_post_mfe_atr"] if np.isfinite(stats["mean_post_mfe_atr"]) else np.nan,
            stats["mean_post_mae_atr"] if np.isfinite(stats["mean_post_mae_atr"]) else np.nan,
            stats["mean_post_edge_atr"] if np.isfinite(stats["mean_post_edge_atr"]) else np.nan,
            stats["dominance_rate"] if np.isfinite(stats["dominance_rate"]) else np.nan,
            stats["first_1atr_success_rate"] if np.isfinite(stats["first_1atr_success_rate"]) else np.nan,
        )
    wf_df = pd.DataFrame(wf_rows)
    wf_df.to_csv(out_dir / "walk_forward_diagnostics_v6a.csv", index=False)

    all_stats = scopes[0]
    sel_stats = scopes[1]
    all_mfe = all_stats["mean_post_mfe_atr"]
    sel_mfe = sel_stats["mean_post_mfe_atr"]
    mfe_lift = float(sel_mfe / all_mfe) if np.isfinite(sel_mfe) and np.isfinite(all_mfe) and all_mfe != 0 else np.nan

    rejections = []
    if sel_stats["confirmed_rows"] < MIN_SELECTED_CONFIRMED_ROWS:
        rejections.append("MIN_SELECTED_CONFIRMED_ROWS")
    if not np.isfinite(sel_stats["mean_post_edge_atr"]) or sel_stats["mean_post_edge_atr"] < MIN_SELECTED_MEAN_EDGE_ATR:
        rejections.append("MIN_SELECTED_MEAN_EDGE_ATR")
    if not np.isfinite(sel_stats["dominance_rate"]) or sel_stats["dominance_rate"] < MIN_SELECTED_DOMINANCE_RATE:
        rejections.append("MIN_SELECTED_DOMINANCE_RATE")
    if positive_edge_windows < MIN_POSITIVE_EDGE_WINDOWS:
        rejections.append("MIN_POSITIVE_EDGE_WINDOWS")
    if not np.isfinite(mfe_lift) or mfe_lift < MIN_SELECTED_MFE_LIFT_VS_ALL:
        rejections.append("MIN_SELECTED_MFE_LIFT_VS_ALL")

    summary = {
        "run_id": run_id,
        "stage": "V6A_EXPANSION_BREAKOUT_CONFIRMATION_DIAGNOSTICS",
        "eligible_for_v6b": len(rejections) == 0,
        "protocol": {
            "expansion_selection": f"max(V4A TRAIN percentile UP, DOWN) >= {EXPANSION_TRAIN_PERCENTILE_THRESHOLD}",
            "breakout_levels": "signal H1 high/low",
            "confirmation_minutes": CONFIRMATION_MINUTES,
            "horizon_minutes_from_signal_close": HORIZON_MINUTES,
            "entry": "next available M1 open after breakout minute",
            "same_m1_upper_lower_break": "AMBIGUOUS / excluded",
            "first_passage_diagnostic_atr": FIRST_PASSAGE_ATR,
            "model_fits_v6a": 0,
            "economic_backtest": False,
        },
        "metrics": {
            "all_oos": all_stats,
            "high_expansion": sel_stats,
            "mfe_lift_high_expansion_vs_all": mfe_lift,
            "positive_mean_edge_windows": positive_edge_windows,
            "total_wf_windows": len(EXPECTED_WINDOWS),
        },
        "hard_filters": {
            "min_selected_confirmed_rows": MIN_SELECTED_CONFIRMED_ROWS,
            "min_selected_mean_edge_atr": MIN_SELECTED_MEAN_EDGE_ATR,
            "min_selected_dominance_rate": MIN_SELECTED_DOMINANCE_RATE,
            "min_positive_edge_windows": MIN_POSITIVE_EDGE_WINDOWS,
            "min_selected_mfe_lift_vs_all": MIN_SELECTED_MFE_LIFT_VS_ALL,
        },
        "rejection_reasons": rejections,
        "validation_2024_executed": False,
        "test_2025_2026_executed": False,
    }
    summary = clean_json_value(summary)
    with open(out_dir / "summary_v6a.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    finished = datetime.now(timezone.utc)
    metadata = {
        "run_id": run_id,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "stage": "V6A_EXPANSION_BREAKOUT_CONFIRMATION_DIAGNOSTICS",
        "model_fits_executed": 0,
        "uses_frozen_v4a_oos_predictions": True,
        "development_only": True,
        "validation_executions": 0,
        "test_executions": 0,
        "oos_rows": int(len(events)),
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "dataset_v4a": dataset_path.name,
        "v4a_predictions": preds_path.name,
        "m1_file": m1_path.name,
        "results_directory": str(out_dir),
    }
    with open(out_dir / "execution_metadata_v6a.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(
        "V6A END | eligible_for_v6b=%s | selected_confirmed=%d | edge=%.4f ATR | dominance=%.4f | MFE_lift=%.4f | positiveWF=%d/7",
        summary["eligible_for_v6b"],
        sel_stats["confirmed_rows"],
        sel_stats["mean_post_edge_atr"] if np.isfinite(sel_stats["mean_post_edge_atr"]) else np.nan,
        sel_stats["dominance_rate"] if np.isfinite(sel_stats["dominance_rate"]) else np.nan,
        mfe_lift if np.isfinite(mfe_lift) else np.nan,
        positive_edge_windows,
    )
    if rejections:
        logger.info("REJECTION REASONS | %s", ", ".join(rejections))
    logger.info("VALIDATION 2024 NO EJECUTADA")
    logger.info("TEST 2025-2026 NO EJECUTADO")
    logger.info("RUN V6A DIAGNOSTICS END | resultados=%s", out_dir)


if __name__ == "__main__":
    main()
