import json
from collections import Counter

import numpy as np
import pandas as pd

import config_v2 as config
from trading_logic_v2 import (
    SIGNAL_LONG,
    SIGNAL_SHORT,
    build_position,
    pnl_per_unit,
    resolve_bar_exit_values
)


class DatasetPreparationError(Exception):
    pass


def _timestamp(value):
    ts = pd.Timestamp(value)

    if ts.tzinfo is None:
        return ts.tz_localize("UTC")

    return ts.tz_convert("UTC")


def _validate_source(df):
    required = {
        config.TIMESTAMP_COLUMN,
        "open",
        "high",
        "low",
        "close",
        config.ATR_COLUMN,
        "pip_size",
        *config.V2_FEATURES
    }

    missing = sorted(required.difference(df.columns))

    if missing:
        raise DatasetPreparationError(
            f"Faltan columnas requeridas: {missing}"
        )

    df[config.TIMESTAMP_COLUMN] = pd.to_datetime(
        df[config.TIMESTAMP_COLUMN],
        utc=True,
        errors="coerce"
    )

    if df[config.TIMESTAMP_COLUMN].isna().any():
        raise DatasetPreparationError("Existen timestamps invalidos")

    df.sort_values(
        config.TIMESTAMP_COLUMN,
        inplace=True
    )

    df.reset_index(
        drop=True,
        inplace=True
    )

    if df[config.TIMESTAMP_COLUMN].duplicated().any():
        raise DatasetPreparationError("Existen timestamps duplicados")

    invalid_ohlc = (
        (df["high"] < df["open"])
        |
        (df["high"] < df["close"])
        |
        (df["low"] > df["open"])
        |
        (df["low"] > df["close"])
        |
        (df["high"] < df["low"])
    )

    if invalid_ohlc.any():
        raise DatasetPreparationError(
            f"OHLC invalidas: {int(invalid_ohlc.sum())}"
        )

    numeric = df.select_dtypes(include=[np.number])

    if np.isinf(numeric.to_numpy()).any():
        raise DatasetPreparationError("Se encontraron valores infinitos")

    feature_nan = df[config.V2_FEATURES].isna().any()

    bad_features = feature_nan[
        feature_nan
    ].index.tolist()

    if bad_features:
        raise DatasetPreparationError(
            f"NaN en features V2: {bad_features}"
        )

    if df[config.ATR_COLUMN].isna().any():
        raise DatasetPreparationError(
            f"NaN en {config.ATR_COLUMN}"
        )

    if df["pip_size"].isna().any():
        raise DatasetPreparationError("NaN en pip_size")

    if (df[config.ATR_COLUMN] <= 0).any():
        raise DatasetPreparationError(
            f"{config.ATR_COLUMN} debe ser > 0"
        )

    if (df["pip_size"] <= 0).any():
        raise DatasetPreparationError(
            "pip_size debe ser > 0"
        )


def _generate_direction_target(
    opens,
    highs,
    lows,
    closes,
    atrs,
    pip_sizes,
    direction,
    timestamps,
    development_start,
    development_end
):
    n = len(opens)
    horizon = int(config.HORIZON_BARS)

    labels = np.full(
        n,
        np.nan,
        dtype=float
    )

    development_reasons = Counter()

    for signal_index in range(
        0,
        n - horizon
    ):
        atr = float(
            atrs[signal_index]
        )

        entry_index = signal_index + 1

        pip_size = float(
            pip_sizes[entry_index]
        )

        position = build_position(
            raw_entry=opens[entry_index],
            atr=atr,
            pip_size=pip_size,
            direction=direction,
            entry_index=entry_index,
            entry_timestamp=timestamps[entry_index]
        )

        label = None
        reason = None

        last_index = (
            signal_index
            +
            horizon
        )

        for bar_index in range(
            entry_index,
            last_index + 1
        ):
            raw_exit, exit_reason = (
                resolve_bar_exit_values(
                    opens[bar_index],
                    highs[bar_index],
                    lows[bar_index],
                    position
                )
            )

            if raw_exit is None:
                continue

            if exit_reason.startswith("TP"):
                label = 1.0
            else:
                label = 0.0

            reason = exit_reason
            break

        if label is None:
            terminal_result = pnl_per_unit(
                position,
                closes[last_index],
                pip_sizes[last_index]
            )

            if (
                terminal_result[
                    "net_pnl_per_unit"
                ]
                >
                0
            ):
                label = 1.0
                reason = "TIME_PROFIT"
            else:
                label = 0.0
                reason = "TIME_LOSS"

        labels[
            signal_index
        ] = label

        if (
            timestamps[signal_index] >= development_start
            and
            timestamps[last_index] <= development_end
        ):
            development_reasons[reason] += 1

    return labels, development_reasons


def _distribution(series):
    valid = series.dropna()

    if valid.empty:
        return {
            "valid_rows": 0,
            "positive_rows": 0,
            "negative_rows": 0,
            "positive_rate": None
        }

    positive = int(
        (valid == 1).sum()
    )

    negative = int(
        (valid == 0).sum()
    )

    return {
        "valid_rows": int(
            len(valid)
        ),
        "positive_rows": positive,
        "negative_rows": negative,
        "positive_rate": float(
            positive / len(valid)
        )
    }


def main():
    df = pd.read_csv(
        config.RAW_DATASET_PATH
    )

    _validate_source(
        df
    )

    development_start = _timestamp(
        config.DEVELOPMENT_START
    )

    development_end = _timestamp(
        config.DEVELOPMENT_END
    )

    timestamps = df[
        config.TIMESTAMP_COLUMN
    ].to_numpy()

    opens = df[
        "open"
    ].to_numpy(
        dtype=float
    )

    highs = df[
        "high"
    ].to_numpy(
        dtype=float
    )

    lows = df[
        "low"
    ].to_numpy(
        dtype=float
    )

    closes = df[
        "close"
    ].to_numpy(
        dtype=float
    )

    atrs = df[
        config.ATR_COLUMN
    ].to_numpy(
        dtype=float
    )

    pip_sizes = df[
        "pip_size"
    ].to_numpy(
        dtype=float
    )

    long_labels, long_reasons = (
        _generate_direction_target(
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            atrs=atrs,
            pip_sizes=pip_sizes,
            direction=SIGNAL_LONG,
            timestamps=timestamps,
            development_start=development_start,
            development_end=development_end
        )
    )

    short_labels, short_reasons = (
        _generate_direction_target(
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            atrs=atrs,
            pip_sizes=pip_sizes,
            direction=SIGNAL_SHORT,
            timestamps=timestamps,
            development_start=development_start,
            development_end=development_end
        )
    )

    legacy_columns = [
        column
        for column in df.columns
        if (
            column.startswith("future_")
            or
            column.startswith("target_up_")
        )
    ]

    if legacy_columns:
        df.drop(
            columns=legacy_columns,
            inplace=True
        )

    df[
        config.TARGET_LONG
    ] = long_labels

    df[
        config.TARGET_SHORT
    ] = short_labels

    horizon = int(
        config.HORIZON_BARS
    )

    if not df[
        config.TARGET_LONG
    ].tail(
        horizon
    ).isna().all():
        raise DatasetPreparationError(
            "Las ultimas filas LONG deben quedar NaN"
        )

    if not df[
        config.TARGET_SHORT
    ].tail(
        horizon
    ).isna().all():
        raise DatasetPreparationError(
            "Las ultimas filas SHORT deben quedar NaN"
        )

    development_mask = (
        (
            df[
                config.TIMESTAMP_COLUMN
            ]
            >=
            development_start
        )
        &
        (
            df[
                config.TIMESTAMP_COLUMN
            ]
            <=
            development_end
        )
    )

    development_df = df.loc[
        development_mask
    ].copy().reset_index(drop=True)

    development_audit_df = development_df.iloc[
        :-int(config.HORIZON_BARS)
    ].copy()

    audit = {
        "source_dataset": (
            config.RAW_DATASET_PATH
        ),
        "output_dataset": (
            config.V2_DATASET_PATH
        ),
        "rows_total": int(
            len(df)
        ),
        "first_timestamp": str(
            df[
                config.TIMESTAMP_COLUMN
            ].min()
        ),
        "last_timestamp": str(
            df[
                config.TIMESTAMP_COLUMN
            ].max()
        ),
        "horizon_bars": int(
            config.HORIZON_BARS
        ),
        "sl_atr_multiplier": float(
            config.SL_ATR_MULTIPLIER
        ),
        "tp_atr_multiplier": float(
            config.TP_ATR_MULTIPLIER
        ),
        "features": list(
            config.V2_FEATURES
        ),
        "legacy_future_target_columns_removed": (
            legacy_columns
        ),
        "development_period": {
            "start": (
                config.DEVELOPMENT_START
            ),
            "end": (
                config.DEVELOPMENT_END
            ),
            "rows": int(
                len(
                    development_df
                )
            ),
            "audited_rows_after_boundary_purge": int(
                len(
                    development_audit_df
                )
            )
        },
        "development_target_distribution": {
            config.TARGET_LONG: (
                _distribution(
                    development_audit_df[
                        config.TARGET_LONG
                    ]
                )
            ),
            config.TARGET_SHORT: (
                _distribution(
                    development_audit_df[
                        config.TARGET_SHORT
                    ]
                )
            )
        },
        "development_exit_reason_counts": {
            "long": dict(
                long_reasons
            ),
            "short": dict(
                short_reasons
            )
        },
        "final_unavailable_target_rows": {
            config.TARGET_LONG: int(
                df[
                    config.TARGET_LONG
                ].tail(
                    horizon
                ).isna().sum()
            ),
            config.TARGET_SHORT: int(
                df[
                    config.TARGET_SHORT
                ].tail(
                    horizon
                ).isna().sum()
            )
        },
        "validation_and_test_target_statistics_intentionally_hidden": True
    }

    df.to_csv(
        config.V2_DATASET_PATH,
        index=False
    )

    with open(
        config.DATASET_AUDIT_FILE,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            audit,
            file,
            indent=4,
            default=str
        )

    print(
        f"Dataset V2 creado: {config.V2_DATASET_PATH}"
    )

    print(
        f"Filas: {len(df)}"
    )

    print(
        "Distribucion DEVELOPMENT LONG:",
        audit[
            "development_target_distribution"
        ][
            config.TARGET_LONG
        ]
    )

    print(
        "Distribucion DEVELOPMENT SHORT:",
        audit[
            "development_target_distribution"
        ][
            config.TARGET_SHORT
        ]
    )

    print(
        f"Auditoria: {config.DATASET_AUDIT_FILE}"
    )


if __name__ == "__main__":
    main()
