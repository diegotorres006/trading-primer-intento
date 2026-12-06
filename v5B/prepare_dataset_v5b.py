import json
from pathlib import Path

import numpy as np
import pandas as pd

import config_v5b as config
from microstructure_features_v5b import build_hourly_microstructure


class DataIntegrityError(RuntimeError):
    pass


def _resolve_m1_path():
    if config.M1_PRIMARY_PATH.exists():
        return config.M1_PRIMARY_PATH
    if config.M1_FALLBACK_PATH.exists():
        return config.M1_FALLBACK_PATH
    raise FileNotFoundError(
        f"No se encontro {config.M1_PRIMARY_PATH.name} ni {config.M1_FALLBACK_PATH.name} en {config.BASE_DIR}"
    )


def _dev_mask(df):
    start = pd.Timestamp(config.DEVELOPMENT_START, tz="UTC")
    end = pd.Timestamp(config.DEVELOPMENT_END, tz="UTC")
    return (df[config.TIMESTAMP_COLUMN] >= start) & (df[config.TIMESTAMP_COLUMN] <= end)


def _progress(chunk, source_rows, kept_rows, hours):
    print(
        f"M1 chunk {chunk:02d} | source_rows={source_rows:,} | processed_rows={kept_rows:,} | hours={hours:,}",
        flush=True,
    )


def main():
    if not config.SOURCE_V5A_PATH.exists():
        raise FileNotFoundError(
            f"Falta {config.SOURCE_V5A_PATH.name}. Copialo desde C:\\cTraderLogs\\v5A\\"
        )

    m1_path = _resolve_m1_path()
    print(f"Leyendo base V5A: {config.SOURCE_V5A_PATH.name}")
    df = pd.read_csv(config.SOURCE_V5A_PATH, low_memory=False)
    if len(df) != config.EXPECTED_DATASET_ROWS:
        raise DataIntegrityError(f"Filas V5A inesperadas: {len(df)}")

    df[config.TIMESTAMP_COLUMN] = pd.to_datetime(df[config.TIMESTAMP_COLUMN], utc=True, errors="raise")
    df = df.sort_values(config.TIMESTAMP_COLUMN).reset_index(drop=True)

    required_base = list(dict.fromkeys(
        config.V5A_FEATURES
        + [
            config.ATR_COLUMN,
            config.PIP_SIZE_COLUMN,
            "open", "high", "low", "close",
            config.V3_TARGET_LONG,
            config.V3_TARGET_SHORT,
            config.TARGET_UP,
            config.TARGET_DOWN,
            config.TARGET_DIRECTIONAL_BIAS,
        ]
    ))
    missing = [c for c in required_base if c not in df.columns]
    if missing:
        raise DataIntegrityError(f"Columnas V5A faltantes: {missing}")

    dev = df.loc[_dev_mask(df)].copy()
    if len(dev) != config.EXPECTED_DEVELOPMENT_ROWS:
        raise DataIntegrityError(f"DEVELOPMENT inesperado: {len(dev)}")
    long_pos = int(pd.to_numeric(dev[config.V3_TARGET_LONG], errors="coerce").fillna(0).sum())
    short_pos = int(pd.to_numeric(dev[config.V3_TARGET_SHORT], errors="coerce").fillna(0).sum())
    if long_pos != config.EXPECTED_DEV_LONG_POSITIVES_V3 or short_pos != config.EXPECTED_DEV_SHORT_POSITIVES_V3:
        raise DataIntegrityError(
            f"Fingerprint incorrecto: LONG={long_pos}, SHORT={short_pos}; esperado 3672/3739"
        )

    bias_expected = pd.to_numeric(df[config.TARGET_UP], errors="coerce") - pd.to_numeric(df[config.TARGET_DOWN], errors="coerce")
    bias_saved = pd.to_numeric(df[config.TARGET_DIRECTIONAL_BIAS], errors="coerce")
    bias_error = float(np.nanmax(np.abs(bias_saved.to_numpy() - bias_expected.to_numpy())))
    if bias_error > 1e-12:
        raise DataIntegrityError(f"Target directional bias inconsistente: max_error={bias_error}")

    print(f"Procesando M1 por chunks: {m1_path.name}")
    hourly, m1_meta = build_hourly_microstructure(
        m1_path,
        config.M1_SOURCE_START,
        config.M1_SOURCE_END_EXCLUSIVE,
        chunksize=config.M1_CHUNK_SIZE,
        progress=_progress,
    )
    if len(hourly) == 0:
        raise DataIntegrityError("No se generaron agregados M1")

    merged = df.merge(hourly, on=config.TIMESTAMP_COLUMN, how="left", validate="one_to_one")

    atr = pd.to_numeric(merged[config.ATR_COLUMN], errors="coerce").replace(0.0, np.nan)
    merged["m1_total_path_atr"] = pd.to_numeric(merged["m1_raw_total_path"], errors="coerce") / atr
    merged["m1_hour_range_atr"] = pd.to_numeric(merged["m1_raw_hour_range"], errors="coerce") / atr
    merged["m1_close_vs_vwap_proxy_atr"] = (
        pd.to_numeric(merged["close"], errors="coerce") - pd.to_numeric(merged["m1_raw_vwap_proxy"], errors="coerce")
    ) / atr

    # XGBoost puede tratar NaN; solo evitamos infinitos.
    for c in config.M1_FEATURES:
        merged[c] = pd.to_numeric(merged[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    merged["m1_count"] = merged["m1_count"].fillna(0.0)
    merged["m1_coverage_ratio"] = merged["m1_coverage_ratio"].fillna(0.0)

    dev_m = merged.loc[_dev_mask(merged)].copy()
    matched = dev_m["m1_count"] > 0
    match_rate = float(matched.mean())
    if match_rate < config.MIN_DEV_M1_MATCH_RATE:
        raise DataIntegrityError(
            f"Cobertura M1 DEVELOPMENT demasiado baja: {match_rate:.4%} < {config.MIN_DEV_M1_MATCH_RATE:.2%}"
        )

    signal_close = dev_m[config.TIMESTAMP_COLUMN] + pd.Timedelta(hours=1)
    last_m1 = pd.to_datetime(dev_m["m1_last_timestamp"], utc=True, errors="coerce")
    lookahead_seconds = (last_m1 - signal_close).dt.total_seconds()
    max_lookahead = float(lookahead_seconds[matched].max()) if matched.any() else np.nan
    if np.isfinite(max_lookahead) and max_lookahead > config.MAX_ALLOWED_MICRO_LOOKAHEAD_SECONDS:
        raise DataIntegrityError(f"LOOKAHEAD M1 detectado: {max_lookahead} segundos")

    # Auditoria OHLC: compara la H1 original con la reconstruccion M1 del mismo intervalo.
    aligned = matched & (dev_m["m1_count"] >= 45)
    pip = pd.to_numeric(dev_m[config.PIP_SIZE_COLUMN], errors="coerce").replace(0.0, np.nan)
    diffs = pd.DataFrame(index=dev_m.index)
    for field in ["open", "high", "low", "close"]:
        diffs[field] = (
            pd.to_numeric(dev_m[field], errors="coerce") - pd.to_numeric(dev_m[f"m1_raw_{field}"], errors="coerce")
        ).abs() / pip
    max_ohlc_diff_pips = diffs.max(axis=1)
    within_1pip = max_ohlc_diff_pips[aligned] <= 1.0
    within_1pip_rate = float(within_1pip.mean()) if len(within_1pip) else 0.0
    if within_1pip_rate < config.MIN_OHLC_WITHIN_1PIP_RATE:
        raise DataIntegrityError(
            f"Alineacion H1/M1 insuficiente: {within_1pip_rate:.4%} dentro de 1 pip < {config.MIN_OHLC_WITHIN_1PIP_RATE:.2%}"
        )

    count_stats = pd.to_numeric(dev_m.loc[matched, "m1_count"], errors="coerce").describe(percentiles=[0.01, 0.10, 0.50, 0.90, 0.99]).to_dict()
    count_stats = {k: float(v) for k, v in count_stats.items() if np.isfinite(v)}

    m1_feature_missing = {
        c: float(dev_m.loc[matched, c].isna().mean())
        for c in config.M1_FEATURES
    }

    audit = {
        "stage": "V5B_M1_INTRABAR_MICROSTRUCTURE",
        "source_v5a": str(config.SOURCE_V5A_PATH),
        "output_dataset": str(config.OUTPUT_DATASET_PATH),
        "rows": int(len(merged)),
        "development_rows": int(len(dev_m)),
        "feature_count_v5a": int(len(config.V5A_FEATURES)),
        "feature_count_m1": int(len(config.M1_FEATURES)),
        "feature_count_total": int(len(config.FEATURES)),
        "fingerprint": {"long": long_pos, "short": short_pos},
        "target_bias_max_abs_error": bias_error,
        "m1_source": m1_meta,
        "m1_dev_match_rows": int(matched.sum()),
        "m1_dev_match_rate": match_rate,
        "m1_dev_count_stats": count_stats,
        "m1_dev_rows_ge_55": int((dev_m["m1_count"] >= 55).sum()),
        "m1_dev_rows_eq_60": int((dev_m["m1_count"] == 60).sum()),
        "max_micro_lookahead_seconds": max_lookahead,
        "h1_m1_ohlc_rows_audited": int(aligned.sum()),
        "h1_m1_ohlc_within_1pip_rate": within_1pip_rate,
        "h1_m1_max_ohlc_diff_pips_median": float(max_ohlc_diff_pips[aligned].median()),
        "h1_m1_max_ohlc_diff_pips_p99": float(max_ohlc_diff_pips[aligned].quantile(0.99)),
        "m1_feature_missing_rate_on_matched_dev": m1_feature_missing,
        "causal_definition": "For H1 bar t, M1 features use only M1 timestamps in [timestamp[t], timestamp[t]+1h), known at H1 close / entry open[t+1].",
    }

    helper_cols = [
        "m1_first_timestamp", "m1_last_timestamp", "m1_raw_open", "m1_raw_high",
        "m1_raw_low", "m1_raw_close", "m1_raw_total_path", "m1_raw_hour_range",
        "m1_raw_vwap_proxy",
    ]
    output = merged.drop(columns=[c for c in helper_cols if c in merged.columns])
    output.to_csv(config.OUTPUT_DATASET_PATH, index=False)
    config.OUTPUT_AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nDataset V5B creado:", config.OUTPUT_DATASET_PATH.name)
    print("Filas:", len(output))
    print("Features V5A:", len(config.V5A_FEATURES))
    print("Features M1:", len(config.M1_FEATURES))
    print("Features TOTAL:", len(config.FEATURES))
    print(f"Fingerprint: LONG={long_pos} | SHORT={short_pos}")
    print("Target bias max abs error:", bias_error)
    print(f"M1 DEVELOPMENT match: {int(matched.sum())}/{len(dev_m)} = {match_rate:.4%}")
    print(f"M1 rows >=55 por H1: {int((dev_m['m1_count'] >= 55).sum())}")
    print(f"M1 rows =60 por H1: {int((dev_m['m1_count'] == 60).sum())}")
    print("Max M1 lookahead seconds:", max_lookahead)
    print(f"H1/M1 OHLC within 1 pip: {within_1pip_rate:.4%}")
    print("Auditoria:", config.OUTPUT_AUDIT_PATH.name)


if __name__ == "__main__":
    main()
