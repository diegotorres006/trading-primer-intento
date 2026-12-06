import json

import numpy as np
import pandas as pd

import config_v4b as config
from trading_logic_v4b import directional_bias_from_excursions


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
        "positive_rows": int((s > 0).sum()),
        "negative_rows": int((s < 0).sum()),
        "zero_rows": int((s == 0).sum()),
        "positive_rate": float((s > 0).mean()),
        "negative_rate": float((s < 0).mean()),
    }


def validate_source(df):
    required = [
        config.TIMESTAMP_COLUMN,
        config.TARGET_UP,
        config.TARGET_DOWN,
        config.TARGET_MFE_LONG,
        config.TARGET_MAE_LONG,
        config.TARGET_MFE_SHORT,
        config.TARGET_MAE_SHORT,
        config.V3_TARGET_LONG,
        config.V3_TARGET_SHORT,
        *config.FEATURES,
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataIntegrityError(f"Faltan columnas V4A: {missing}")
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
        *config.FEATURES,
        config.TARGET_UP,
        config.TARGET_DOWN,
        config.TARGET_MFE_LONG,
        config.TARGET_MAE_LONG,
        config.TARGET_MFE_SHORT,
        config.TARGET_MAE_SHORT,
    ]
    features_numeric = df[config.FEATURES].apply(pd.to_numeric, errors="coerce")
    if features_numeric.isna().any().any():
        bad = features_numeric.columns[features_numeric.isna().any()].tolist()
        raise DataIntegrityError(f"NaN/no numerico en features: {bad}")
    if np.isinf(features_numeric.to_numpy(dtype=float)).any():
        raise DataIntegrityError("Inf en features")

    dev = df.loc[
        (df[config.TIMESTAMP_COLUMN] >= _ts(config.DEVELOPMENT_START))
        & (df[config.TIMESTAMP_COLUMN] <= _ts(config.DEVELOPMENT_END))
    ].reset_index(drop=True)
    if len(dev) != config.EXPECTED_DEVELOPMENT_ROWS:
        raise DataIntegrityError(f"DEVELOPMENT inesperado: {len(dev)}")

    audited = dev.iloc[:-config.HORIZON_BARS].copy()
    if len(audited) != config.EXPECTED_PURGED_DEVELOPMENT_ROWS:
        raise DataIntegrityError(f"DEVELOPMENT purgado inesperado: {len(audited)}")

    target_numeric = audited[[
        config.TARGET_UP,
        config.TARGET_DOWN,
        config.TARGET_MFE_LONG,
        config.TARGET_MAE_LONG,
        config.TARGET_MFE_SHORT,
        config.TARGET_MAE_SHORT,
    ]].apply(pd.to_numeric, errors="coerce")
    if target_numeric.isna().any().any():
        raise DataIntegrityError("NaN inesperado en targets V4A DEVELOPMENT purgado")
    if np.isinf(target_numeric.to_numpy(dtype=float)).any():
        raise DataIntegrityError("Inf inesperado en targets V4A")
    if (target_numeric < 0).any().any():
        raise DataIntegrityError("Excursion negativa inesperada")

    long_pos = int(audited[config.V3_TARGET_LONG].astype(int).sum())
    short_pos = int(audited[config.V3_TARGET_SHORT].astype(int).sum())
    if long_pos != config.EXPECTED_DEV_LONG_POSITIVES_V3 or short_pos != config.EXPECTED_DEV_SHORT_POSITIVES_V3:
        raise DataIntegrityError(
            f"Fingerprint incorrecto: LONG={long_pos}, SHORT={short_pos}"
        )

    identity_errors = {
        "mfe_long_equals_up": float(np.max(np.abs(
            audited[config.TARGET_MFE_LONG].to_numpy(dtype=float)
            - audited[config.TARGET_UP].to_numpy(dtype=float)
        ))),
        "mae_short_equals_up": float(np.max(np.abs(
            audited[config.TARGET_MAE_SHORT].to_numpy(dtype=float)
            - audited[config.TARGET_UP].to_numpy(dtype=float)
        ))),
        "mfe_short_equals_down": float(np.max(np.abs(
            audited[config.TARGET_MFE_SHORT].to_numpy(dtype=float)
            - audited[config.TARGET_DOWN].to_numpy(dtype=float)
        ))),
        "mae_long_equals_down": float(np.max(np.abs(
            audited[config.TARGET_MAE_LONG].to_numpy(dtype=float)
            - audited[config.TARGET_DOWN].to_numpy(dtype=float)
        ))),
    }
    if any(v != 0.0 for v in identity_errors.values()):
        raise DataIntegrityError(f"Fallo identidades V4A: {identity_errors}")

    return identity_errors


def main():
    if not config.SOURCE_DATASET_PATH.exists():
        raise DataIntegrityError(
            f"No existe {config.SOURCE_DATASET_PATH.name}; copia dataset_v4a.csv desde V4A"
        )

    df = pd.read_csv(config.SOURCE_DATASET_PATH, low_memory=False)
    identity_errors = validate_source(df)

    up = pd.to_numeric(df[config.TARGET_UP], errors="coerce").to_numpy(dtype=float)
    down = pd.to_numeric(df[config.TARGET_DOWN], errors="coerce").to_numpy(dtype=float)

    bias = np.full(len(df), np.nan, dtype=float)
    valid = np.isfinite(up) & np.isfinite(down)
    bias[valid] = up[valid] - down[valid]

    # Auditoria independiente de la formula del target.
    for idx in np.flatnonzero(valid):
        direct = directional_bias_from_excursions(up[idx], down[idx])
        if direct != bias[idx]:
            raise DataIntegrityError(f"Mismatch de bias en fila {idx}")

    out = df.copy()
    out[config.TARGET_DIRECTIONAL_BIAS] = bias

    dev_mask = (
        (out[config.TIMESTAMP_COLUMN] >= _ts(config.DEVELOPMENT_START))
        & (out[config.TIMESTAMP_COLUMN] <= _ts(config.DEVELOPMENT_END))
    )
    dev = out.loc[dev_mask].reset_index(drop=True)
    audited = dev.iloc[:-config.HORIZON_BARS].copy()

    if audited[config.TARGET_DIRECTIONAL_BIAS].isna().any():
        raise DataIntegrityError("NaN en directional bias DEVELOPMENT purgado")
    if np.isinf(audited[config.TARGET_DIRECTIONAL_BIAS].to_numpy(dtype=float)).any():
        raise DataIntegrityError("Inf en directional bias")

    # Tres formulaciones equivalentes deben coincidir exactamente.
    bias_up_down = (
        audited[config.TARGET_UP].to_numpy(dtype=float)
        - audited[config.TARGET_DOWN].to_numpy(dtype=float)
    )
    bias_long = (
        audited[config.TARGET_MFE_LONG].to_numpy(dtype=float)
        - audited[config.TARGET_MAE_LONG].to_numpy(dtype=float)
    )
    bias_short_inverse = -(
        audited[config.TARGET_MFE_SHORT].to_numpy(dtype=float)
        - audited[config.TARGET_MAE_SHORT].to_numpy(dtype=float)
    )
    bias_saved = audited[config.TARGET_DIRECTIONAL_BIAS].to_numpy(dtype=float)

    bias_checks = {
        "saved_equals_up_minus_down_max_abs_error": float(np.max(np.abs(bias_saved - bias_up_down))),
        "saved_equals_mfe_long_minus_mae_long_max_abs_error": float(np.max(np.abs(bias_saved - bias_long))),
        "saved_equals_negative_short_bias_max_abs_error": float(np.max(np.abs(bias_saved - bias_short_inverse))),
    }
    if any(v != 0.0 for v in bias_checks.values()):
        raise DataIntegrityError(f"Fallo auditoria directional bias: {bias_checks}")

    out.to_csv(config.OUTPUT_DATASET_PATH, index=False)

    audit = {
        "source_dataset": config.SOURCE_DATASET_PATH.name,
        "output_dataset": config.OUTPUT_DATASET_PATH.name,
        "rows_total": int(len(out)),
        "columns_total": int(len(out.columns)),
        "first_timestamp": str(out[config.TIMESTAMP_COLUMN].iloc[0]),
        "last_timestamp": str(out[config.TIMESTAMP_COLUMN].iloc[-1]),
        "horizon_bars": int(config.HORIZON_BARS),
        "entry_reference": "open[t+1] inherited from V4A excursion targets",
        "normalization": "ATR[t] inherited from V4A",
        "target_definition": f"{config.TARGET_UP} - {config.TARGET_DOWN}",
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
        "v4a_identity_checks": identity_errors,
        "directional_bias_identity_checks": bias_checks,
        "development_directional_bias_stats": _stats(
            audited[config.TARGET_DIRECTIONAL_BIAS]
        ),
        "final_unavailable_target_rows": {
            config.TARGET_DIRECTIONAL_BIAS: int(out[config.TARGET_DIRECTIONAL_BIAS].isna().sum())
        },
        "validation_and_test_target_statistics_intentionally_hidden": True,
    }
    config.OUTPUT_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"Dataset V4B creado: {config.OUTPUT_DATASET_PATH.name}")
    print(f"Filas: {len(out)}")
    print("DIRECTIONAL BIAS DEVELOPMENT:", _stats(audited[config.TARGET_DIRECTIONAL_BIAS]))
    print("Identidades V4A:", identity_errors)
    print("Auditoria bias:", bias_checks)
    print(f"Auditoria: {config.OUTPUT_AUDIT_PATH.name}")


if __name__ == "__main__":
    main()
