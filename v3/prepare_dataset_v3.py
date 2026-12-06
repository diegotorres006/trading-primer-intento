import json
import math
from collections import Counter

import numpy as np
import pandas as pd

import config_v3 as config
from trading_logic_v3 import LONG, SHORT, build_position


class DataIntegrityError(Exception):
    pass


def _timestamp(value):
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _safe_div(numerator, denominator):
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def _create_regimes(df):
    atr = pd.to_numeric(df["atr_14"], errors="coerce")
    rolling_median = atr.rolling(252, min_periods=50).median()
    expanding_median = atr.expanding(min_periods=1).median()
    atr_reference = rolling_median.fillna(expanding_median)
    df["atr_ratio_252"] = _safe_div(atr, atr_reference)

    uptrend = (
        (pd.to_numeric(df["above_ema200"], errors="coerce") > 0)
        & (pd.to_numeric(df["ema20_vs_ema50"], errors="coerce") > 0)
        & (pd.to_numeric(df["ema50_vs_ema100"], errors="coerce") > 0)
    )
    downtrend = (
        (pd.to_numeric(df["above_ema200"], errors="coerce") <= 0)
        & (pd.to_numeric(df["ema20_vs_ema50"], errors="coerce") < 0)
        & (pd.to_numeric(df["ema50_vs_ema100"], errors="coerce") < 0)
    )

    df["regime_uptrend"] = uptrend.astype(int)
    df["regime_downtrend"] = downtrend.astype(int)
    df["regime_range"] = (~(uptrend | downtrend)).astype(int)

    df["regime_high_vol"] = (df["atr_ratio_252"] >= 1.15).astype(int)
    df["regime_low_vol"] = (df["atr_ratio_252"] <= 0.85).astype(int)
    df["regime_normal_vol"] = (
        (df["atr_ratio_252"] > 0.85)
        & (df["atr_ratio_252"] < 1.15)
    ).astype(int)


def _create_normalized_features(df):
    atr = pd.to_numeric(df["atr_14"], errors="coerce")
    pip_size = pd.to_numeric(df["pip_size"], errors="coerce")
    atr_pips = _safe_div(atr, pip_size)

    price_unit_to_atr = {
        "macd": "macd_atr",
        "macd_histogram": "macd_hist_atr",
    }

    pip_unit_to_atr = {
        "close_vs_ema20": "close_vs_ema20_atr",
        "close_vs_ema50": "close_vs_ema50_atr",
        "close_vs_ema100": "close_vs_ema100_atr",
        "close_vs_ema200": "close_vs_ema200_atr",
        "ema20_vs_ema50": "ema20_vs_ema50_atr",
        "ema50_vs_ema100": "ema50_vs_ema100_atr",
        "ema100_vs_ema200": "ema100_vs_ema200_atr",
        "distance_from_previous_high": "distance_from_previous_high_atr",
        "distance_from_previous_low": "distance_from_previous_low_atr",
        "distance_to_high_5": "distance_to_high_5_atr",
        "distance_to_low_5": "distance_to_low_5_atr",
        "distance_to_high_10": "distance_to_high_10_atr",
        "distance_to_low_10": "distance_to_low_10_atr",
        "distance_to_high_20": "distance_to_high_20_atr",
        "distance_to_low_20": "distance_to_low_20_atr",
        "distance_to_high_50": "distance_to_high_50_atr",
        "distance_to_low_50": "distance_to_low_50_atr",
    }

    new_columns = {}
    for source, target in price_unit_to_atr.items():
        new_columns[target] = _safe_div(df[source], atr)
    for source, target in pip_unit_to_atr.items():
        new_columns[target] = _safe_div(df[source], atr_pips)

    normalized = pd.DataFrame(new_columns, index=df.index)
    return pd.concat([df, normalized], axis=1)


def _create_targets(df):
    n = len(df)
    horizon = int(config.HORIZON_BARS)

    opens = pd.to_numeric(df["open"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=float)
    atrs = pd.to_numeric(df["atr_14"], errors="coerce").to_numpy(dtype=float)
    pips = pd.to_numeric(df["pip_size"], errors="coerce").to_numpy(dtype=float)

    long_outcome = np.full(n, np.nan)
    short_outcome = np.full(n, np.nan)
    long_reason = np.full(n, "", dtype=object)
    short_reason = np.full(n, "", dtype=object)

    def evaluate_direction(i, direction):
        position = build_position(
            raw_entry=opens[i + 1],
            atr=atrs[i],
            pip_size=pips[i],
            direction=direction,
        )
        sl = float(position["raw_sl_trigger"])
        tp = float(position["raw_tp_trigger"])

        for j in range(i + 1, i + horizon + 1):
            op = opens[j]
            hi = highs[j]
            lo = lows[j]

            if direction == LONG:
                if op <= sl:
                    return config.OUTCOME_SL, "SL_GAP"
                if op >= tp:
                    return config.OUTCOME_TP, "TP_GAP"
                sl_hit = lo <= sl
                tp_hit = hi >= tp
            else:
                if op >= sl:
                    return config.OUTCOME_SL, "SL_GAP"
                if op <= tp:
                    return config.OUTCOME_TP, "TP_GAP"
                sl_hit = hi >= sl
                tp_hit = lo <= tp

            if sl_hit and tp_hit:
                return config.OUTCOME_SL, "SL_AMBIGUOUS"
            if sl_hit:
                return config.OUTCOME_SL, "SL"
            if tp_hit:
                return config.OUTCOME_TP, "TP"

        return config.OUTCOME_NONE, "NO_BARRIER"

    usable = n - horizon
    for i in range(usable):
        outcome, reason = evaluate_direction(i, LONG)
        long_outcome[i] = outcome
        long_reason[i] = reason

        outcome, reason = evaluate_direction(i, SHORT)
        short_outcome[i] = outcome
        short_reason[i] = reason

    df[config.OUTCOME_LONG] = long_outcome
    df[config.OUTCOME_SHORT] = short_outcome
    df[config.TARGET_LONG] = np.where(
        np.isnan(long_outcome),
        np.nan,
        (long_outcome == config.OUTCOME_TP).astype(float),
    )
    df[config.TARGET_SHORT] = np.where(
        np.isnan(short_outcome),
        np.nan,
        (short_outcome == config.OUTCOME_TP).astype(float),
    )

    return long_reason, short_reason

def _audit_distribution(values):
    series = pd.Series(values).dropna().astype(int)
    total = int(len(series))
    positives = int((series == 1).sum())
    return {
        "valid_rows": total,
        "positive_rows": positives,
        "negative_rows": total - positives,
        "positive_rate": positives / total if total else None,
    }


def main():
    if not config.SOURCE_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"No existe {config.SOURCE_DATASET_PATH}. Copia dataset_v2.csv a la carpeta V3."
        )

    df = pd.read_csv(config.SOURCE_DATASET_PATH)

    required = {
        "timestamp_utc", "open", "high", "low", "close", "atr_14", "pip_size",
        "above_ema200", "ema20_vs_ema50", "ema50_vs_ema100"
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise DataIntegrityError(f"Faltan columnas requeridas: {missing}")

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
    if df["timestamp_utc"].isna().any():
        raise DataIntegrityError("Hay timestamp_utc invalidos")
    if df["timestamp_utc"].duplicated().any():
        raise DataIntegrityError("Hay timestamps duplicados")
    if not df["timestamp_utc"].is_monotonic_increasing:
        raise DataIntegrityError("El dataset no esta ordenado cronologicamente")

    legacy = [
        c for c in df.columns
        if c.startswith("target_long_success_")
        or c.startswith("target_short_success_")
        or c.startswith("target_tp_before_sl_")
        or c.startswith("barrier_outcome_")
    ]
    if legacy:
        df = df.drop(columns=legacy)

    df = _create_normalized_features(df)
    _create_regimes(df)
    long_reason, short_reason = _create_targets(df)

    missing_features = [c for c in config.FEATURES if c not in df.columns]
    if missing_features:
        raise DataIntegrityError(f"Faltan features V3: {missing_features}")

    numeric_features = df[config.FEATURES].apply(pd.to_numeric, errors="coerce")
    if np.isinf(numeric_features.to_numpy(dtype=float)).any():
        raise DataIntegrityError("Hay infinitos en features V3")
    if numeric_features.isna().any().any():
        bad = numeric_features.columns[numeric_features.isna().any()].tolist()
        raise DataIntegrityError(f"Hay NaN en features V3: {bad}")

    dev_start = _timestamp(config.DEVELOPMENT_START)
    dev_end = _timestamp(config.DEVELOPMENT_END)
    dev_mask = (df["timestamp_utc"] >= dev_start) & (df["timestamp_utc"] <= dev_end)
    dev = df.loc[dev_mask].copy()
    dev_purged = dev.iloc[:-config.HORIZON_BARS].copy()

    audit = {
        "source_dataset": str(config.SOURCE_DATASET_PATH.name),
        "output_dataset": str(config.V3_DATASET_PATH.name),
        "rows_total": int(len(df)),
        "columns_total": int(len(df.columns)),
        "first_timestamp": str(df["timestamp_utc"].iloc[0]),
        "last_timestamp": str(df["timestamp_utc"].iloc[-1]),
        "horizon_bars": config.HORIZON_BARS,
        "sl_atr_multiplier": config.SL_ATR_MULTIPLIER,
        "tp_atr_multiplier": config.TP_ATR_MULTIPLIER,
        "features": config.FEATURES,
        "development_period": {
            "start": config.DEVELOPMENT_START,
            "end": config.DEVELOPMENT_END,
            "rows": int(len(dev)),
            "audited_rows_after_boundary_purge": int(len(dev_purged)),
        },
        "development_target_distribution": {
            config.TARGET_LONG: _audit_distribution(dev_purged[config.TARGET_LONG]),
            config.TARGET_SHORT: _audit_distribution(dev_purged[config.TARGET_SHORT]),
        },
        "development_barrier_outcomes": {
            "long": {
                "TP": int((dev_purged[config.OUTCOME_LONG] == config.OUTCOME_TP).sum()),
                "SL": int((dev_purged[config.OUTCOME_LONG] == config.OUTCOME_SL).sum()),
                "NONE": int((dev_purged[config.OUTCOME_LONG] == config.OUTCOME_NONE).sum()),
            },
            "short": {
                "TP": int((dev_purged[config.OUTCOME_SHORT] == config.OUTCOME_TP).sum()),
                "SL": int((dev_purged[config.OUTCOME_SHORT] == config.OUTCOME_SL).sum()),
                "NONE": int((dev_purged[config.OUTCOME_SHORT] == config.OUTCOME_NONE).sum()),
            },
        },
        "development_exit_reason_counts": {
            "long": dict(Counter(long_reason[dev_purged.index])),
            "short": dict(Counter(short_reason[dev_purged.index])),
        },
        "final_unavailable_target_rows": {
            config.TARGET_LONG: int(df[config.TARGET_LONG].isna().sum()),
            config.TARGET_SHORT: int(df[config.TARGET_SHORT].isna().sum()),
        },
        "validation_and_test_target_statistics_intentionally_hidden": True,
    }

    df.to_csv(config.V3_DATASET_PATH, index=False)
    with open(config.V3_AUDIT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=4, ensure_ascii=False)

    print(f"Dataset V3 creado: {config.V3_DATASET_PATH.name}")
    print(f"Filas: {len(df)}")
    print("LONG TP rate DEVELOPMENT:", audit["development_target_distribution"][config.TARGET_LONG])
    print("SHORT TP rate DEVELOPMENT:", audit["development_target_distribution"][config.TARGET_SHORT])
    print(f"Auditoria: {config.V3_AUDIT_PATH.name}")


if __name__ == "__main__":
    main()
