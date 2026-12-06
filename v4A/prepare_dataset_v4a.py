import json

import numpy as np
import pandas as pd

import config_v4a as config
from trading_logic_v4a import excursions_for_signal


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
        "mean_atr": float(s.mean()),
        "median_atr": float(s.median()),
        "std_atr": float(s.std(ddof=1)),
        "min_atr": float(s.min()),
        "max_atr": float(s.max()),
        "p10_atr": float(s.quantile(0.10)),
        "p25_atr": float(s.quantile(0.25)),
        "p75_atr": float(s.quantile(0.75)),
        "p90_atr": float(s.quantile(0.90)),
    }


def validate_source(df):
    required = [
        config.TIMESTAMP_COLUMN,
        "open", "high", "low", "close",
        config.ATR_COLUMN,
        config.V3_TARGET_LONG, config.V3_TARGET_SHORT,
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
        raise DataIntegrityError("Hay timestamps invalidos")
    if df[config.TIMESTAMP_COLUMN].duplicated().any():
        raise DataIntegrityError("Hay timestamps duplicados")
    if not df[config.TIMESTAMP_COLUMN].is_monotonic_increasing:
        raise DataIntegrityError("Timestamps fuera de orden")

    numeric_cols = [
        "open", "high", "low", "close", config.ATR_COLUMN, *config.FEATURES
    ]
    numeric = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        bad = numeric.columns[numeric.isna().any()].tolist()
        raise DataIntegrityError(f"NaN/no numerico: {bad}")
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise DataIntegrityError("Hay infinitos en columnas requeridas")
    if (df[config.ATR_COLUMN].astype(float) <= 0).any():
        raise DataIntegrityError("ATR no positivo")

    ohlc_bad = (
        (df["high"].astype(float) < df[["open", "close", "low"]].max(axis=1).astype(float))
        | (df["low"].astype(float) > df[["open", "close", "high"]].min(axis=1).astype(float))
    )
    if ohlc_bad.any():
        raise DataIntegrityError(f"OHLC invalido en {int(ohlc_bad.sum())} filas")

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
            f"dataset_v3 incorrecto/antiguo: LONG positivos={long_pos}, "
            f"esperados={config.EXPECTED_DEV_LONG_POSITIVES_V3}"
        )
    if short_pos != config.EXPECTED_DEV_SHORT_POSITIVES_V3:
        raise DataIntegrityError(
            f"dataset_v3 incorrecto/antiguo: SHORT positivos={short_pos}, "
            f"esperados={config.EXPECTED_DEV_SHORT_POSITIVES_V3}"
        )


def main():
    df = pd.read_csv(config.SOURCE_DATASET_PATH, low_memory=False)
    validate_source(df)

    n = len(df)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    atrs = df[config.ATR_COLUMN].to_numpy(dtype=float)

    up = np.full(n, np.nan, dtype=float)
    down = np.full(n, np.nan, dtype=float)

    last_signal = n - 1 - int(config.HORIZON_BARS)
    for t in range(last_signal + 1):
        up[t], down[t] = excursions_for_signal(opens, highs, lows, atrs, t)

    out = df.copy()
    out[config.TARGET_UP] = up
    out[config.TARGET_DOWN] = down

    # Aliases direccionales explicitos para auditoria e interpretacion.
    out[config.TARGET_MFE_LONG] = up
    out[config.TARGET_MAE_LONG] = down
    out[config.TARGET_MFE_SHORT] = down
    out[config.TARGET_MAE_SHORT] = up

    dev_mask = (
        (out[config.TIMESTAMP_COLUMN] >= _ts(config.DEVELOPMENT_START))
        & (out[config.TIMESTAMP_COLUMN] <= _ts(config.DEVELOPMENT_END))
    )
    dev = out.loc[dev_mask].reset_index(drop=True)
    audited = dev.iloc[:-config.HORIZON_BARS].copy()

    targets = [
        config.TARGET_UP, config.TARGET_DOWN,
        config.TARGET_MFE_LONG, config.TARGET_MAE_LONG,
        config.TARGET_MFE_SHORT, config.TARGET_MAE_SHORT,
    ]
    if audited[targets].isna().any().any():
        raise DataIntegrityError("NaN inesperado en targets DEVELOPMENT purgado")
    if np.isinf(audited[targets].to_numpy(dtype=float)).any():
        raise DataIntegrityError("Inf inesperado en targets")
    if (audited[targets] < 0).any().any():
        raise DataIntegrityError("Excursion negativa inesperada")

    identity_checks = {
        "mfe_long_equals_up_max_abs_error": float(
            np.max(np.abs(audited[config.TARGET_MFE_LONG] - audited[config.TARGET_UP]))
        ),
        "mae_short_equals_up_max_abs_error": float(
            np.max(np.abs(audited[config.TARGET_MAE_SHORT] - audited[config.TARGET_UP]))
        ),
        "mae_long_equals_down_max_abs_error": float(
            np.max(np.abs(audited[config.TARGET_MAE_LONG] - audited[config.TARGET_DOWN]))
        ),
        "mfe_short_equals_down_max_abs_error": float(
            np.max(np.abs(audited[config.TARGET_MFE_SHORT] - audited[config.TARGET_DOWN]))
        ),
    }
    if any(v != 0.0 for v in identity_checks.values()):
        raise DataIntegrityError(f"Fallo en identidades direccionales: {identity_checks}")

    out.to_csv(config.OUTPUT_DATASET_PATH, index=False)

    audit = {
        "source_dataset": config.SOURCE_DATASET_PATH.name,
        "output_dataset": config.OUTPUT_DATASET_PATH.name,
        "rows_total": int(len(out)),
        "columns_total": int(len(out.columns)),
        "first_timestamp": str(out[config.TIMESTAMP_COLUMN].iloc[0]),
        "last_timestamp": str(out[config.TIMESTAMP_COLUMN].iloc[-1]),
        "horizon_bars": int(config.HORIZON_BARS),
        "entry_reference": "open[t+1]",
        "normalization": "ATR[t]",
        "costs_applied": False,
        "stops_or_targets_applied": False,
        "features": config.FEATURES,
        "development_period": {
            "start": config.DEVELOPMENT_START,
            "end": config.DEVELOPMENT_END,
            "rows": int(len(dev)),
            "audited_rows_after_boundary_purge": int(len(audited)),
        },
        "dataset_v3_fingerprint": {
            "long_positives": int(audited[config.V3_TARGET_LONG].astype(int).sum()),
            "short_positives": int(audited[config.V3_TARGET_SHORT].astype(int).sum()),
        },
        "development_excursion_stats": {
            "UP": _stats(audited[config.TARGET_UP]),
            "DOWN": _stats(audited[config.TARGET_DOWN]),
            "MFE_LONG": _stats(audited[config.TARGET_MFE_LONG]),
            "MAE_LONG": _stats(audited[config.TARGET_MAE_LONG]),
            "MFE_SHORT": _stats(audited[config.TARGET_MFE_SHORT]),
            "MAE_SHORT": _stats(audited[config.TARGET_MAE_SHORT]),
        },
        "directional_identity_checks": identity_checks,
        "final_unavailable_target_rows": {
            target: int(out[target].isna().sum()) for target in targets
        },
        "validation_and_test_target_statistics_intentionally_hidden": True,
    }
    config.OUTPUT_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"Dataset V4A creado: {config.OUTPUT_DATASET_PATH.name}")
    print(f"Filas: {len(out)}")
    print("UP DEVELOPMENT:", _stats(audited[config.TARGET_UP]))
    print("DOWN DEVELOPMENT:", _stats(audited[config.TARGET_DOWN]))
    print("Identidades direccionales:", identity_checks)
    print(f"Auditoria: {config.OUTPUT_AUDIT_PATH.name}")


if __name__ == "__main__":
    main()
