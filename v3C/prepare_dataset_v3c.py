import json
from collections import Counter

import numpy as np
import pandas as pd

import config_v3c as config
from trading_logic_v3c import LONG, SHORT, realized_r_for_signal


class DataIntegrityError(Exception):
    pass


def _ts(value):
    return pd.Timestamp(value, tz="UTC")


def _stats(series):
    s = pd.Series(series, dtype="float64").dropna()
    if len(s) == 0:
        return {"rows": 0}
    return {
        "rows": int(len(s)),
        "mean_r": float(s.mean()),
        "median_r": float(s.median()),
        "std_r": float(s.std(ddof=1)),
        "min_r": float(s.min()),
        "max_r": float(s.max()),
        "positive_rows": int((s > 0).sum()),
        "positive_rate": float((s > 0).mean()),
        "negative_rows": int((s < 0).sum()),
        "negative_rate": float((s < 0).mean()),
        "zero_rows": int((s == 0).sum()),
    }


def validate_source(df):
    required = [
        config.TIMESTAMP_COLUMN, "open", "high", "low", "close",
        config.ATR_COLUMN, config.PIP_SIZE_COLUMN,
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
        raise DataIntegrityError("Hay timestamps invalidos")
    if df[config.TIMESTAMP_COLUMN].duplicated().any():
        raise DataIntegrityError("Hay timestamps duplicados")
    if not df[config.TIMESTAMP_COLUMN].is_monotonic_increasing:
        raise DataIntegrityError("Timestamps fuera de orden")

    numeric_cols = ["open", "high", "low", "close", config.ATR_COLUMN, config.PIP_SIZE_COLUMN, *config.FEATURES]
    numeric = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        bad = numeric.columns[numeric.isna().any()].tolist()
        raise DataIntegrityError(f"NaN/no numerico en columnas requeridas: {bad}")
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise DataIntegrityError("Hay infinitos en columnas requeridas")
    if (df[config.ATR_COLUMN].astype(float) <= 0).any():
        raise DataIntegrityError("ATR no positivo")
    if (df[config.PIP_SIZE_COLUMN].astype(float) <= 0).any():
        raise DataIntegrityError("pip_size no positivo")

    dev = df.loc[
        (df[config.TIMESTAMP_COLUMN] >= _ts(config.DEVELOPMENT_START))
        & (df[config.TIMESTAMP_COLUMN] <= _ts(config.DEVELOPMENT_END))
    ].reset_index(drop=True)
    if len(dev) != config.EXPECTED_DEVELOPMENT_ROWS:
        raise DataIntegrityError(f"DEVELOPMENT inesperado: {len(dev)}")

    audited = dev.iloc[:-config.HORIZON_BARS]
    long_pos = int(audited[config.V3_TARGET_LONG].astype(int).sum())
    short_pos = int(audited[config.V3_TARGET_SHORT].astype(int).sum())
    if long_pos != config.EXPECTED_DEV_LONG_POSITIVES_V3:
        raise DataIntegrityError(
            f"dataset_v3 incorrecto/antiguo: LONG positivos={long_pos}, esperados={config.EXPECTED_DEV_LONG_POSITIVES_V3}"
        )
    if short_pos != config.EXPECTED_DEV_SHORT_POSITIVES_V3:
        raise DataIntegrityError(
            f"dataset_v3 incorrecto/antiguo: SHORT positivos={short_pos}, esperados={config.EXPECTED_DEV_SHORT_POSITIVES_V3}"
        )


def main():
    df = pd.read_csv(config.SOURCE_DATASET_PATH, low_memory=False)
    validate_source(df)

    n = len(df)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    atrs = df[config.ATR_COLUMN].to_numpy(dtype=float)
    pip_sizes = df[config.PIP_SIZE_COLUMN].to_numpy(dtype=float)

    long_r = np.full(n, np.nan, dtype=float)
    short_r = np.full(n, np.nan, dtype=float)
    long_reason = np.full(n, "UNAVAILABLE", dtype=object)
    short_reason = np.full(n, "UNAVAILABLE", dtype=object)

    last_signal = n - 1 - int(config.HORIZON_BARS)
    for t in range(last_signal + 1):
        long_r[t], long_reason[t] = realized_r_for_signal(
            opens, highs, lows, closes, atrs, pip_sizes, t, LONG
        )
        short_r[t], short_reason[t] = realized_r_for_signal(
            opens, highs, lows, closes, atrs, pip_sizes, t, SHORT
        )

    out = df.copy()
    out[config.TARGET_R_LONG] = long_r
    out[config.TARGET_R_SHORT] = short_r
    out[config.EXIT_REASON_LONG] = long_reason
    out[config.EXIT_REASON_SHORT] = short_reason

    dev_mask = (
        (out[config.TIMESTAMP_COLUMN] >= _ts(config.DEVELOPMENT_START))
        & (out[config.TIMESTAMP_COLUMN] <= _ts(config.DEVELOPMENT_END))
    )
    dev = out.loc[dev_mask].reset_index(drop=True)
    audited = dev.iloc[:-config.HORIZON_BARS].copy()

    if audited[[config.TARGET_R_LONG, config.TARGET_R_SHORT]].isna().any().any():
        raise DataIntegrityError("NaN inesperado en targets R DEVELOPMENT purgado")
    if np.isinf(audited[[config.TARGET_R_LONG, config.TARGET_R_SHORT]].to_numpy(dtype=float)).any():
        raise DataIntegrityError("Inf inesperado en targets R")

    # El target binario V3 debe corresponder exactamente a TP/TP_GAP.
    long_tp = audited[config.EXIT_REASON_LONG].isin(["TP", "TP_GAP"]).astype(int)
    short_tp = audited[config.EXIT_REASON_SHORT].isin(["TP", "TP_GAP"]).astype(int)
    long_mismatch = int((long_tp.to_numpy() != audited[config.V3_TARGET_LONG].astype(int).to_numpy()).sum())
    short_mismatch = int((short_tp.to_numpy() != audited[config.V3_TARGET_SHORT].astype(int).to_numpy()).sum())
    if long_mismatch or short_mismatch:
        raise DataIntegrityError(
            f"Inconsistencia con targets V3: LONG mismatches={long_mismatch}, SHORT mismatches={short_mismatch}"
        )

    out.to_csv(config.OUTPUT_DATASET_PATH, index=False)

    audit = {
        "source_dataset": config.SOURCE_DATASET_PATH.name,
        "output_dataset": config.OUTPUT_DATASET_PATH.name,
        "rows_total": int(len(out)),
        "columns_total": int(len(out.columns)),
        "first_timestamp": str(out[config.TIMESTAMP_COLUMN].iloc[0]),
        "last_timestamp": str(out[config.TIMESTAMP_COLUMN].iloc[-1]),
        "horizon_bars": config.HORIZON_BARS,
        "sl_atr_multiplier": config.SL_ATR_MULTIPLIER,
        "tp_atr_multiplier": config.TP_ATR_MULTIPLIER,
        "spread_pips": config.SPREAD_PIPS,
        "slippage_pips": config.SLIPPAGE_PIPS,
        "commission_mode": config.COMMISSION_MODE,
        "commission_rate_per_side": config.COMMISSION_RATE_PER_SIDE,
        "target_definition": "realized net R for hypothetical signal at close[t], entry open[t+1], SL/TP/H10 exact V3B execution",
        "development_period": {
            "start": config.DEVELOPMENT_START,
            "end": config.DEVELOPMENT_END,
            "rows": int(len(dev)),
            "audited_rows_after_boundary_purge": int(len(audited)),
        },
        "development_realized_r": {
            "LONG": _stats(audited[config.TARGET_R_LONG]),
            "SHORT": _stats(audited[config.TARGET_R_SHORT]),
        },
        "development_exit_reasons": {
            "LONG": dict(Counter(audited[config.EXIT_REASON_LONG].astype(str))),
            "SHORT": dict(Counter(audited[config.EXIT_REASON_SHORT].astype(str))),
        },
        "v3_binary_target_consistency": {
            "long_mismatches": long_mismatch,
            "short_mismatches": short_mismatch,
        },
        "final_unavailable_target_rows": {
            config.TARGET_R_LONG: int(out[config.TARGET_R_LONG].isna().sum()),
            config.TARGET_R_SHORT: int(out[config.TARGET_R_SHORT].isna().sum()),
        },
        "validation_and_test_target_statistics_intentionally_hidden": True,
    }
    config.OUTPUT_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"Dataset V3C creado: {config.OUTPUT_DATASET_PATH.name}")
    print(f"Filas: {len(out)}")
    print("LONG realized R DEVELOPMENT:", audit["development_realized_r"]["LONG"])
    print("SHORT realized R DEVELOPMENT:", audit["development_realized_r"]["SHORT"])
    print("Consistencia V3:", audit["v3_binary_target_consistency"])
    print(f"Auditoria: {config.OUTPUT_AUDIT_PATH.name}")


if __name__ == "__main__":
    main()
