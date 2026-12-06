import json

import numpy as np
import pandas as pd

import config_v5a as config
from feature_engineering_v5a import create_multitimeframe_features


class DataIntegrityError(Exception):
    pass


def _ts(value):
    return pd.Timestamp(value, tz="UTC")


def validate_source(df):
    required = [
        config.TIMESTAMP_COLUMN,
        "open", "high", "low", "close", config.ATR_COLUMN,
        config.TARGET_UP, config.TARGET_DOWN,
        config.V3_TARGET_LONG, config.V3_TARGET_SHORT,
        *config.BASE_FEATURES,
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataIntegrityError(f"Faltan columnas V4A: {missing}")
    if len(df) != config.EXPECTED_DATASET_ROWS:
        raise DataIntegrityError(f"Filas inesperadas: {len(df)}")

    df[config.TIMESTAMP_COLUMN] = pd.to_datetime(df[config.TIMESTAMP_COLUMN], utc=True, errors="coerce")
    if df[config.TIMESTAMP_COLUMN].isna().any():
        raise DataIntegrityError("Hay timestamps invalidos")
    if df[config.TIMESTAMP_COLUMN].duplicated().any():
        raise DataIntegrityError("Hay timestamps duplicados")
    if not df[config.TIMESTAMP_COLUMN].is_monotonic_increasing:
        raise DataIntegrityError("Timestamps fuera de orden")

    dev = df.loc[
        (df[config.TIMESTAMP_COLUMN] >= _ts(config.DEVELOPMENT_START))
        & (df[config.TIMESTAMP_COLUMN] <= _ts(config.DEVELOPMENT_END))
    ].reset_index(drop=True)
    if len(dev) != config.EXPECTED_DEVELOPMENT_ROWS:
        raise DataIntegrityError(f"DEVELOPMENT inesperado: {len(dev)}")
    audited = dev.iloc[:-config.HORIZON_BARS].copy()
    if len(audited) != config.EXPECTED_PURGED_DEVELOPMENT_ROWS:
        raise DataIntegrityError("DEVELOPMENT purgado inesperado")

    long_pos = int(audited[config.V3_TARGET_LONG].astype(int).sum())
    short_pos = int(audited[config.V3_TARGET_SHORT].astype(int).sum())
    if long_pos != config.EXPECTED_DEV_LONG_POSITIVES_V3 or short_pos != config.EXPECTED_DEV_SHORT_POSITIVES_V3:
        raise DataIntegrityError(f"Fingerprint incorrecto: LONG={long_pos}, SHORT={short_pos}")
    return long_pos, short_pos


def main():
    if not config.SOURCE_DATASET_PATH.exists():
        raise DataIntegrityError(
            f"No existe {config.SOURCE_DATASET_PATH.name}; copia dataset_v4a.csv desde V4A"
        )

    df = pd.read_csv(config.SOURCE_DATASET_PATH, low_memory=False)
    long_pos, short_pos = validate_source(df)

    out, causality_audit = create_multitimeframe_features(df)
    up = pd.to_numeric(out[config.TARGET_UP], errors="coerce")
    down = pd.to_numeric(out[config.TARGET_DOWN], errors="coerce")
    out[config.TARGET_DIRECTIONAL_BIAS] = up - down

    missing_features = [c for c in config.FEATURES if c not in out.columns]
    if missing_features:
        raise DataIntegrityError(f"No se crearon features: {missing_features}")

    feature_frame = out[config.FEATURES].apply(pd.to_numeric, errors="coerce")
    if feature_frame.isna().any().any():
        bad = feature_frame.columns[feature_frame.isna().any()].tolist()
        raise DataIntegrityError(f"NaN/no numerico en features V5A: {bad}")
    if np.isinf(feature_frame.to_numpy(dtype=float)).any():
        raise DataIntegrityError("Inf en features V5A")

    dev = out.loc[
        (out[config.TIMESTAMP_COLUMN] >= _ts(config.DEVELOPMENT_START))
        & (out[config.TIMESTAMP_COLUMN] <= _ts(config.DEVELOPMENT_END))
    ].reset_index(drop=True)
    audited = dev.iloc[:-config.HORIZON_BARS].copy()
    direct = audited[config.TARGET_UP].astype(float) - audited[config.TARGET_DOWN].astype(float)
    bias_error = float(np.max(np.abs(direct.to_numpy() - audited[config.TARGET_DIRECTIONAL_BIAS].astype(float).to_numpy())))
    if bias_error != 0.0:
        raise DataIntegrityError(f"Target bias inconsistente: {bias_error}")

    new_features = config.H4_FEATURES + config.D1_FEATURES + config.SESSION_FEATURES
    constants = [c for c in new_features if out[c].nunique(dropna=False) <= 1]
    if constants:
        raise DataIntegrityError(f"Features nuevas constantes: {constants}")

    audit = {
        "stage": "V5A_MULTI_TIMEFRAME_DIRECTIONAL_FEATURES",
        "source_dataset": config.SOURCE_DATASET_PATH.name,
        "rows": int(len(out)),
        "columns": int(len(out.columns)),
        "development_rows": int(len(dev)),
        "development_rows_after_boundary_purge": int(len(audited)),
        "feature_counts": {
            "base_h1": len(config.BASE_FEATURES),
            "h4": len(config.H4_FEATURES),
            "d1": len(config.D1_FEATURES),
            "session": len(config.SESSION_FEATURES),
            "total": len(config.FEATURES),
        },
        "features": config.FEATURES,
        "new_features": new_features,
        "fingerprint": {
            "v3_long_positives": long_pos,
            "v3_short_positives": short_pos,
        },
        "target": {
            "name": config.TARGET_DIRECTIONAL_BIAS,
            "definition": f"{config.TARGET_UP} - {config.TARGET_DOWN}",
            "development_max_abs_identity_error": bias_error,
        },
        "causality": causality_audit,
        "new_feature_constants": constants,
        "feature_nan_count": int(feature_frame.isna().sum().sum()),
        "feature_inf_count": int(np.isinf(feature_frame.to_numpy(dtype=float)).sum()),
        "validation_and_test_target_statistics_intentionally_hidden": True,
    }

    out.to_csv(config.OUTPUT_DATASET_PATH, index=False)
    with open(config.OUTPUT_AUDIT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print(f"Dataset V5A creado: {config.OUTPUT_DATASET_PATH.name}")
    print(f"Filas: {len(out)}")
    print(f"Features: H1={len(config.BASE_FEATURES)} H4={len(config.H4_FEATURES)} D1={len(config.D1_FEATURES)} SESSION={len(config.SESSION_FEATURES)} TOTAL={len(config.FEATURES)}")
    print(f"Fingerprint: LONG={long_pos} SHORT={short_pos}")
    print(f"Target bias max abs error: {bias_error}")
    print(f"HTF audit: {causality_audit}")
    print(f"Auditoria: {config.OUTPUT_AUDIT_PATH.name}")


if __name__ == "__main__":
    main()
