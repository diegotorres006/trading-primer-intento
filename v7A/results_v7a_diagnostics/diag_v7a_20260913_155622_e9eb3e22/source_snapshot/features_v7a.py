"""The 21 causal features frozen by V7A-PROPOSAL-02.

This module has no I/O, training, or import-time execution. The caller records
and executes ``run_synthetic_audits`` as part of the official pre-fit audit.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


M1_COLUMNS = ("Open", "High", "Low", "Close", "TickVolume")
CONTEXT_KEYS = frozenset({
    "timestamp_utc", "breakout_time_utc", "breakout_direction",
    "signal_high", "signal_low", "atr_14", "predicted_up_atr",
    "predicted_down_atr", "train_percentile_up", "train_percentile_down",
})
FEATURE_NAMES = (
    "v4a_predicted_total_atr",
    "v4a_expansion_percentile",
    "v4a_predicted_bias_aligned_atr",
    "v4a_percentile_bias_aligned",
    "breakout_delay_fraction",
    "breakout_overshoot_atr",
    "signal_h1_range_atr",
    "momentum_5m_aligned_atr",
    "momentum_15m_aligned_atr",
    "momentum_30m_aligned_atr",
    "path_efficiency_30m_aligned",
    "tick_volume_imbalance_15m_aligned",
    "tick_volume_acceleration_5_vs_25",
    "range_acceleration_5_vs_25",
    "breakout_body_aligned_atr",
    "breakout_close_location_aligned",
    "rejection_from_favorable_extreme_atr",
    "breakout_close_beyond_level_atr",
    "entry_open_beyond_level_atr",
    "entry_gap_aligned_atr",
    "history_coverage_30m",
)
_ONE_MINUTE = pd.Timedelta(minutes=1)
_MINUTE_NS = 60_000_000_000
_NS_UTC = pd.DatetimeTZDtype(unit="ns", tz="UTC")


def _utc_ns_timestamp(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("Context timestamps must be nonmissing and timezone-aware")
    timestamp = timestamp.tz_convert("UTC").as_unit("ns")
    if timestamp.value % _MINUTE_NS:
        raise ValueError("Context timestamp is not aligned to a whole minute")
    return timestamp


def _check_index(index: pd.Index) -> None:
    if not isinstance(index, pd.DatetimeIndex) or index.dtype != _NS_UTC:
        raise ValueError("M1 index must be datetime64[ns, UTC]")
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("M1 index must be unique, nonmissing, and sorted")


def build_features(
    past_m1_through_b: pd.DataFrame,
    entry_open_only: float,
    frozen_context: dict[str, Any],
) -> dict[str, float]:
    """Compute features using past OHLCV and the scalar entry Open only.

    The context whitelist prevents labels and realized future fields from
    entering this function. A future bar, even if unused by a formula, is an
    integrity error. Missing clock minutes are kept missing without padding.
    """
    if set(frozen_context) != CONTEXT_KEYS:
        raise ValueError("Frozen context must contain exactly CONTEXT_KEYS")
    if set(past_m1_through_b.columns) != set(M1_COLUMNS):
        raise ValueError("Past M1 frame must contain only the five OHLCV columns")
    _check_index(past_m1_through_b.index)
    b = _utc_ns_timestamp(frozen_context["breakout_time_utc"])
    t = _utc_ns_timestamp(frozen_context["timestamp_utc"])
    if len(past_m1_through_b) == 0 or b not in past_m1_through_b.index:
        raise ValueError("The confirmation M1 must exist in the past input")
    if past_m1_through_b.index[-1] > b:
        raise ValueError("Forbidden future OHLCV passed to build_features")
    if np.any(past_m1_through_b.index.asi8 % _MINUTE_NS):
        raise ValueError("Past M1 timestamps must be aligned to whole minutes")

    direction = frozen_context["breakout_direction"]
    if direction not in ("LONG", "SHORT"):
        raise ValueError("Direction must be the archived LONG or SHORT breakout")
    d = 1.0 if direction == "LONG" else -1.0
    numeric = {
        key: float(frozen_context[key])
        for key in CONTEXT_KEYS
        if key not in ("timestamp_utc", "breakout_time_utc", "breakout_direction")
    }
    if not all(math.isfinite(value) for value in numeric.values()):
        raise ValueError("Essential frozen context contains a nonfinite value")
    entry_open = float(entry_open_only)
    if not math.isfinite(entry_open):
        raise ValueError("Entry Open must be finite")
    atr = numeric["atr_14"]
    if atr <= 0 or numeric["signal_high"] < numeric["signal_low"]:
        raise ValueError("Invalid ATR or signal range")
    if not all(0.0 <= numeric[key] <= 1.0 for key in
               ("train_percentile_up", "train_percentile_down")):
        raise ValueError("Archived V4A percentiles must be in [0, 1]")

    ohlc = past_m1_through_b.loc[:, ["Open", "High", "Low", "Close"]].to_numpy(dtype=float)
    if not np.isfinite(ohlc).all():
        raise ValueError("Observed historical OHLC must be finite")
    opens, highs, lows, closes = ohlc.T
    if np.any(highs < lows) or np.any(highs < np.maximum(opens, closes)) or np.any(lows > np.minimum(opens, closes)):
        raise ValueError("Observed historical OHLC geometry is invalid")

    # Exactly 31 clock timestamps: previous close at b-30 plus W30.
    clock = pd.date_range(b - pd.Timedelta(minutes=30), b, freq="min").as_unit("ns")
    observed = clock.isin(past_m1_through_b.index)
    history = past_m1_through_b.reindex(clock)
    op = history["Open"].to_numpy(dtype=float)
    hi = history["High"].to_numpy(dtype=float)
    lo = history["Low"].to_numpy(dtype=float)
    cl = history["Close"].to_numpy(dtype=float)
    vol = history["TickVolume"].to_numpy(dtype=float)
    nan = float("nan")

    def momentum(k: int) -> float:
        # Includes the immediately preceding close and every minute in Wk.
        return d * (cl[-1] - cl[30 - k]) / atr if observed[30 - k:].all() else nan

    efficiency = nan
    if observed.all():
        denominator = float(np.abs(np.diff(cl)).sum())
        efficiency = d * (cl[-1] - cl[0]) / denominator if denominator != 0 else 0.0

    imbalance = nan
    vol15 = vol[-15:]
    if observed[-15:].all() and np.isfinite(vol15).all() and np.all(vol15 >= 0):
        denominator = float(vol15.sum())
        imbalance = float((d * np.sign(cl[-15:] - op[-15:]) * vol15).sum()) / denominator if denominator != 0 else 0.0

    volume_acceleration = nan
    range_acceleration = nan
    if observed[1:].all():
        vol30 = vol[1:]
        if np.isfinite(vol30).all() and np.all(vol30 >= 0):
            recent_volume = float(vol[-5:].mean())
            previous_volume = float(vol[1:26].mean())
            volume_acceleration = math.log((recent_volume + 1.0) / (previous_volume + 1.0))
        ranges = (hi - lo) / atr
        recent_range = float(ranges[-5:].mean())
        previous_range = float(ranges[1:26].mean())
        denominator = recent_range + previous_range
        range_acceleration = (recent_range - previous_range) / denominator if denominator != 0 else 0.0

    level = numeric["signal_high"] if d == 1 else numeric["signal_low"]
    favorable_extreme = hi[-1] if d == 1 else lo[-1]
    confirmation_range = hi[-1] - lo[-1]
    close_location = d * (2.0 * (cl[-1] - lo[-1]) / confirmation_range - 1.0) if confirmation_range != 0 else 0.0
    predicted_up = numeric["predicted_up_atr"]
    predicted_down = numeric["predicted_down_atr"]
    percentile_up = numeric["train_percentile_up"]
    percentile_down = numeric["train_percentile_down"]

    values = (
        predicted_up + predicted_down,
        max(percentile_up, percentile_down),
        d * (predicted_up - predicted_down),
        d * (percentile_up - percentile_down),
        (b - (t + pd.Timedelta(hours=1))).total_seconds() / 60.0 / 120.0,
        d * (favorable_extreme - level) / atr,
        (numeric["signal_high"] - numeric["signal_low"]) / atr,
        momentum(5), momentum(15), momentum(30), efficiency, imbalance,
        volume_acceleration, range_acceleration,
        d * (cl[-1] - op[-1]) / atr,
        close_location,
        -d * (favorable_extreme - cl[-1]) / atr,
        d * (cl[-1] - level) / atr,
        d * (entry_open - level) / atr,
        d * (entry_open - cl[-1]) / atr,
        float(observed[1:].sum()) / 30.0,
    )
    features = dict(zip(FEATURE_NAMES, map(float, values), strict=True))
    if any(math.isinf(value) for value in features.values()):
        raise ValueError("Infinite feature is an integrity error")
    return features


def extract_features(
    m1: pd.DataFrame,
    context: dict[str, Any],
    entry_open_only: float,
) -> dict[str, float]:
    """Cut the index to [b-30min,b] before selecting any OHLCV values.

    Entry Open is obtained and audited by the caller independently. This
    wrapper never reads the entry row's High/Low/Close/TickVolume or any future
    row. The full input index must have been audited for sortedness/uniqueness.
    """
    _check_index(m1.index)
    b = _utc_ns_timestamp(context["breakout_time_utc"])
    start = int(m1.index.searchsorted(b - pd.Timedelta(minutes=30), side="left"))
    stop = int(m1.index.searchsorted(b, side="right"))
    past = m1.iloc[start:stop].loc[:, list(M1_COLUMNS)]
    return build_features(past, entry_open_only, context)


def run_synthetic_audits() -> dict[str, Any]:
    """Run deterministic causal/formula tests; any failure raises immediately."""
    tests: list[dict[str, Any]] = []

    def record(name: str) -> None:
        tests.append({"name": name, "passed": True})

    def equal(left: dict[str, float], right: dict[str, float]) -> None:
        assert tuple(left) == FEATURE_NAMES and tuple(right) == FEATURE_NAMES
        np.testing.assert_allclose(list(left.values()), list(right.values()), rtol=0, atol=1e-10, equal_nan=True)

    b = pd.Timestamp("2020-06-15T10:00:00Z").as_unit("ns")
    idx = pd.date_range(b - pd.Timedelta(minutes=30), b + pd.Timedelta(minutes=30), freq="min").as_unit("ns")
    counter = np.arange(len(idx), dtype=float)
    bars = pd.DataFrame({
        "Open": 100.0 + counter,
        "High": 103.0 + counter,
        "Low": 98.0 + counter,
        "Close": 101.0 + counter,
        "TickVolume": np.where(counter <= 25, 10.0, 20.0),
    }, index=idx)
    context = {
        "timestamp_utc": b - pd.Timedelta(minutes=75),
        "breakout_time_utc": b,
        "breakout_direction": "LONG",
        "signal_high": 132.0, "signal_low": 120.0, "atr_14": 10.0,
        "predicted_up_atr": 3.0, "predicted_down_atr": 2.0,
        "train_percentile_up": 0.95, "train_percentile_down": 0.70,
    }
    entry_open = 131.0
    original = extract_features(bars, context, entry_open)
    expected_values = (
        5.0, 0.95, 1.0, 0.25, 0.125, 0.1, 1.2,
        0.5, 1.5, 3.0, 1.0, 1.0, math.log(21.0 / 11.0), 0.0,
        0.1, 0.2, -0.2, -0.1, -0.1, 0.0, 1.0,
    )
    equal(original, dict(zip(FEATURE_NAMES, expected_values, strict=True)))
    record("all_21_formulas_hand_calculated")

    e = b + _ONE_MINUTE
    mutated = bars.copy(deep=True)
    mutated.loc[e, ["High", "Low", "Close", "TickVolume"]] = [np.nan, -999.0, 999999.0, -999.0]
    mutated.loc[mutated.index > e, list(M1_COLUMNS)] = np.nan
    equal(original, extract_features(mutated, context, entry_open))
    record("entry_HLCV_and_all_future_values_do_not_affect_features")

    no_future = bars.loc[bars.index <= b].copy()
    equal(original, extract_features(no_future, context, entry_open))
    gaps_future = bars.drop(index=bars.index[(bars.index > b) & (bars.index.minute % 2 == 0)])
    equal(original, extract_features(gaps_future, context, entry_open))
    shifted_future = bars.copy()
    shifted_future.index = pd.DatetimeIndex([
        stamp + pd.Timedelta(days=10) if stamp > b else stamp for stamp in bars.index
    ]).as_unit("ns")
    equal(original, extract_features(shifted_future, context, entry_open))
    record("entry_absence_and_future_gaps_timestamps_do_not_affect_features")

    reflected = bars.copy(deep=True)
    reflected["Open"] = 500.0 - bars["Open"]
    reflected["Close"] = 500.0 - bars["Close"]
    reflected["High"] = 500.0 - bars["Low"]
    reflected["Low"] = 500.0 - bars["High"]
    reflected_context = dict(context)
    reflected_context.update({
        "breakout_direction": "SHORT",
        "signal_high": 500.0 - context["signal_low"],
        "signal_low": 500.0 - context["signal_high"],
        "predicted_up_atr": context["predicted_down_atr"],
        "predicted_down_atr": context["predicted_up_atr"],
        "train_percentile_up": context["train_percentile_down"],
        "train_percentile_down": context["train_percentile_up"],
    })
    equal(original, extract_features(reflected, reflected_context, 500.0 - entry_open))
    record("LONG_SHORT_price_reflection_and_archived_score_swap")

    flat = no_future.copy()
    flat.loc[:, ["Open", "High", "Low", "Close"]] = 100.0
    flat["TickVolume"] = 0.0
    flat_context = dict(context, signal_high=100.0, signal_low=100.0)
    flat_features = extract_features(flat, flat_context, 100.0)
    for key in ("path_efficiency_30m_aligned", "tick_volume_imbalance_15m_aligned",
                "tick_volume_acceleration_5_vs_25", "range_acceleration_5_vs_25",
                "breakout_close_location_aligned"):
        assert flat_features[key] == 0.0, key
    record("zero_denominators_and_zero_tick_volume")

    absent_recent = extract_features(bars.drop(index=b - pd.Timedelta(minutes=2)), context, entry_open)
    for key in ("momentum_5m_aligned_atr", "momentum_15m_aligned_atr",
                "momentum_30m_aligned_atr", "path_efficiency_30m_aligned",
                "tick_volume_imbalance_15m_aligned", "tick_volume_acceleration_5_vs_25",
                "range_acceleration_5_vs_25"):
        assert math.isnan(absent_recent[key]), key
    assert absent_recent["history_coverage_30m"] == 29.0 / 30.0
    record("missing_recent_minute_invalidates_exact_clock_windows")

    absent_old = extract_features(bars.drop(index=b - pd.Timedelta(minutes=20)), context, entry_open)
    for key in ("momentum_5m_aligned_atr", "momentum_15m_aligned_atr", "tick_volume_imbalance_15m_aligned"):
        assert absent_old[key] == original[key], key
    for key in ("momentum_30m_aligned_atr", "path_efficiency_30m_aligned",
                "tick_volume_acceleration_5_vs_25", "range_acceleration_5_vs_25"):
        assert math.isnan(absent_old[key]), key
    record("missing_older_minute_does_not_invalidate_unaffected_short_windows")

    absent_previous = extract_features(bars.drop(index=b - pd.Timedelta(minutes=30)), context, entry_open)
    assert math.isnan(absent_previous["momentum_30m_aligned_atr"])
    assert math.isnan(absent_previous["path_efficiency_30m_aligned"])
    assert absent_previous["history_coverage_30m"] == 1.0
    assert absent_previous["tick_volume_acceleration_5_vs_25"] == original["tick_volume_acceleration_5_vs_25"]
    assert absent_previous["range_acceleration_5_vs_25"] == original["range_acceleration_5_vs_25"]
    record("W30_previous_close_is_required_only_by_momentum_and_efficiency")

    for bad_volume in (float("nan"), float("inf"), -1.0):
        bad = bars.copy(deep=True)
        bad.loc[b - pd.Timedelta(minutes=3), "TickVolume"] = bad_volume
        features_bad = extract_features(bad, context, entry_open)
        assert math.isnan(features_bad["tick_volume_imbalance_15m_aligned"])
        assert math.isnan(features_bad["tick_volume_acceleration_5_vs_25"])
        assert features_bad["momentum_30m_aligned_atr"] == original["momentum_30m_aligned_atr"]
    record("invalid_tick_volume_yields_NaN_only_for_dependent_volume_features")

    # Negative-control tests establish that the low-level boundary is enforced.
    try:
        build_features(bars, entry_open, context)
    except ValueError as exc:
        assert "future OHLCV" in str(exc)
    else:
        raise AssertionError("build_features accepted a future bar")
    record("direct_future_input_is_rejected")

    try:
        build_features(no_future, entry_open, dict(context, post_edge_atr=1.0))
    except ValueError as exc:
        assert "CONTEXT_KEYS" in str(exc)
    else:
        raise AssertionError("build_features accepted a target in context")
    record("target_or_other_nonwhitelisted_context_is_rejected")

    return {"status": "PASSED", "n_tests": len(tests), "tests": tests,
            "feature_names": list(FEATURE_NAMES), "n_features": len(FEATURE_NAMES)}
