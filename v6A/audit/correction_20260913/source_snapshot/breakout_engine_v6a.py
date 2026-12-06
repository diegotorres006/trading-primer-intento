from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd


NS_PER_MIN = 60 * 1_000_000_000
NS_PER_HOUR = 60 * NS_PER_MIN


@dataclass
class M1Store:
    ts_ns: np.ndarray
    open_: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray


def _first_true_idx(mask: np.ndarray) -> Optional[int]:
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None


def _first_passage(
    high: np.ndarray,
    low: np.ndarray,
    entry: float,
    atr: float,
    direction: str,
    distance_atr: float,
) -> str:
    if atr <= 0 or len(high) == 0:
        return "NONE"

    d = distance_atr * atr
    if direction == "LONG":
        favorable = high >= entry + d
        adverse = low <= entry - d
    else:
        favorable = low <= entry - d
        adverse = high >= entry + d

    f = _first_true_idx(favorable)
    a = _first_true_idx(adverse)

    if f is None and a is None:
        return "NONE"
    if f is not None and a is not None and f == a:
        return "AMBIGUOUS"
    if a is None or (f is not None and f < a):
        return "FAVORABLE"
    return "ADVERSE"


def evaluate_signal(
    signal_timestamp: pd.Timestamp,
    signal_high: float,
    signal_low: float,
    atr: float,
    m1: M1Store,
    confirmation_minutes: int,
    horizon_minutes: int,
    first_passage_atr: float,
) -> Dict[str, Any]:
    t_ns = int(signal_timestamp.value)
    start_ns = t_ns + NS_PER_HOUR
    confirm_end_ns = start_ns + confirmation_minutes * NS_PER_MIN
    horizon_end_ns = start_ns + horizon_minutes * NS_PER_MIN

    c0 = int(np.searchsorted(m1.ts_ns, start_ns, side="left"))
    c1 = int(np.searchsorted(m1.ts_ns, confirm_end_ns, side="left"))

    base = {
        "breakout_status": "NO_BREAKOUT",
        "breakout_direction": "NONE",
        "breakout_time_utc": pd.NaT,
        "entry_time_utc": pd.NaT,
        "entry_price": np.nan,
        "breakout_delay_minutes": np.nan,
        "entry_delay_after_breakout_minutes": np.nan,
        "post_mfe_atr": np.nan,
        "post_mae_atr": np.nan,
        "post_edge_atr": np.nan,
        "dominance_correct": np.nan,
        "final_return_atr": np.nan,
        "first_1atr_outcome": "NONE",
        "post_minutes_available": 0,
    }

    if c1 <= c0:
        base["breakout_status"] = "NO_M1_CONFIRMATION_DATA"
        return base

    h = m1.high[c0:c1]
    l = m1.low[c0:c1]
    up_rel = _first_true_idx(h >= signal_high)
    down_rel = _first_true_idx(l <= signal_low)

    if up_rel is None and down_rel is None:
        return base

    if up_rel is not None and down_rel is not None and up_rel == down_rel:
        base["breakout_status"] = "AMBIGUOUS_SAME_M1"
        return base

    if down_rel is None or (up_rel is not None and up_rel < down_rel):
        breakout_idx = c0 + int(up_rel)
        direction = "LONG"
    else:
        breakout_idx = c0 + int(down_rel)
        direction = "SHORT"

    breakout_ts_ns = int(m1.ts_ns[breakout_idx])
    entry_idx = breakout_idx + 1

    if entry_idx >= len(m1.ts_ns) or int(m1.ts_ns[entry_idx]) >= horizon_end_ns:
        base["breakout_status"] = "NO_POST_BREAKOUT_ENTRY"
        base["breakout_direction"] = direction
        base["breakout_time_utc"] = pd.to_datetime(breakout_ts_ns, utc=True)
        return base

    e1 = int(np.searchsorted(m1.ts_ns, horizon_end_ns, side="left"))
    if e1 <= entry_idx:
        base["breakout_status"] = "NO_POST_BREAKOUT_DATA"
        base["breakout_direction"] = direction
        base["breakout_time_utc"] = pd.to_datetime(breakout_ts_ns, utc=True)
        return base

    entry_ts_ns = int(m1.ts_ns[entry_idx])
    entry = float(m1.open_[entry_idx])
    eval_high = m1.high[entry_idx:e1]
    eval_low = m1.low[entry_idx:e1]
    eval_close = m1.close[entry_idx:e1]

    if not np.isfinite(atr) or atr <= 0 or not np.isfinite(entry):
        base["breakout_status"] = "INVALID_ATR_OR_ENTRY"
        return base

    if direction == "LONG":
        mfe = max(float(np.nanmax(eval_high)) - entry, 0.0) / atr
        mae = max(entry - float(np.nanmin(eval_low)), 0.0) / atr
        final_ret = (float(eval_close[-1]) - entry) / atr
    else:
        mfe = max(entry - float(np.nanmin(eval_low)), 0.0) / atr
        mae = max(float(np.nanmax(eval_high)) - entry, 0.0) / atr
        final_ret = (entry - float(eval_close[-1])) / atr

    edge = mfe - mae
    first_pass = _first_passage(
        eval_high,
        eval_low,
        entry,
        atr,
        direction,
        first_passage_atr,
    )

    base.update(
        {
            "breakout_status": "CONFIRMED",
            "breakout_direction": direction,
            "breakout_time_utc": pd.to_datetime(breakout_ts_ns, utc=True),
            "entry_time_utc": pd.to_datetime(entry_ts_ns, utc=True),
            "entry_price": entry,
            "breakout_delay_minutes": (breakout_ts_ns - start_ns) / NS_PER_MIN,
            "entry_delay_after_breakout_minutes": (entry_ts_ns - breakout_ts_ns) / NS_PER_MIN,
            "post_mfe_atr": mfe,
            "post_mae_atr": mae,
            "post_edge_atr": edge,
            "dominance_correct": float(edge > 0.0),
            "final_return_atr": final_ret,
            "first_1atr_outcome": first_pass,
            "post_minutes_available": int(max((horizon_end_ns - entry_ts_ns) / NS_PER_MIN, 0)),
        }
    )
    return base
