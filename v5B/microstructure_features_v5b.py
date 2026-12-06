import math
from pathlib import Path

import numpy as np
import pandas as pd


def _safe_ratio(a, b):
    try:
        a = float(a)
        b = float(b)
    except Exception:
        return np.nan
    if not np.isfinite(a) or not np.isfinite(b) or abs(b) < 1e-15:
        return np.nan
    return a / b


def _pct_change(a, b):
    # cambio desde a hasta b, en porcentaje
    return 100.0 * _safe_ratio(float(b) - float(a), float(a))


def _corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a = a[ok]
    b = b[ok]
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _realized_vol_pct(open_, close):
    close = np.asarray(close, dtype=float)
    if len(close) == 0:
        return np.nan
    prev = np.concatenate([[float(open_)], close[:-1]])
    r = np.where(prev != 0, (close - prev) / prev * 100.0, np.nan)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return 0.0 if len(r) == 1 else np.nan
    return float(np.sqrt(np.sum(r * r)))


def _max_run(mask):
    best = 0
    cur = 0
    for x in mask:
        if bool(x):
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def _pressure(close, open_, volume):
    close = np.asarray(close, dtype=float)
    open_ = np.asarray(open_, dtype=float)
    volume = np.asarray(volume, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(open_ != 0, (close - open_) / open_, 0.0)
    num = float(np.nansum(r * volume))
    den = float(np.nansum(np.abs(r) * volume))
    return _safe_ratio(num, den)


def _hour_features(g):
    g = g.sort_values("timestamp_utc")
    ts = g["timestamp_utc"].to_numpy()
    o = g["open"].to_numpy(dtype=float)
    h = g["high"].to_numpy(dtype=float)
    l = g["low"].to_numpy(dtype=float)
    c = g["close"].to_numpy(dtype=float)
    v = g["tick_volume"].to_numpy(dtype=float)
    n = len(g)

    hour_open = float(o[0])
    hour_high = float(np.nanmax(h))
    hour_low = float(np.nanmin(l))
    hour_close = float(c[-1])
    hour_range = hour_high - hour_low

    prev_close = np.concatenate([[hour_open], c[:-1]])
    segments = c - prev_close
    total_path = float(np.nansum(np.abs(segments)))
    net_move = hour_close - hour_open

    ranges = h - l
    body = c - o
    bullish = body > 0
    bearish = body < 0
    doji = np.where(ranges > 0, np.abs(body) <= 0.10 * ranges, True)

    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l
    upper_ratio = np.where(ranges > 0, np.maximum(upper_wick, 0.0) / ranges, 0.0)
    lower_ratio = np.where(ranges > 0, np.maximum(lower_wick, 0.0) / ranges, 0.0)

    total_v = float(np.nansum(v))
    mean_v = float(np.nanmean(v)) if n else np.nan
    std_v = float(np.nanstd(v)) if n else np.nan
    volume_cv = _safe_ratio(std_v, mean_v)
    volume_share = v / total_v if total_v > 0 else np.full(n, np.nan)
    max_volume_share = float(np.nanmax(volume_share)) if total_v > 0 else np.nan
    volume_concentration = float(np.nansum(volume_share ** 2)) if total_v > 0 else np.nan
    if total_v > 0 and n > 1:
        p = volume_share[np.isfinite(volume_share) & (volume_share > 0)]
        volume_entropy_norm = float(-np.sum(p * np.log(p)) / math.log(n)) if len(p) else np.nan
    else:
        volume_entropy_norm = np.nan

    bar_ret = np.where(o != 0, (c - o) / o * 100.0, np.nan)
    signed_return_volume_corr = _corr(bar_ret, v)
    abs_return_volume_corr = _corr(np.abs(bar_ret), v)

    bull_v = float(np.nansum(v[bullish]))
    bear_v = float(np.nansum(v[bearish]))
    bull_volume_ratio = _safe_ratio(bull_v, total_v)
    bear_volume_ratio = _safe_ratio(bear_v, total_v)
    volume_imbalance = _safe_ratio(bull_v - bear_v, total_v)

    lower_wick_v = _safe_ratio(float(np.nansum(v * lower_ratio)), total_v)
    upper_wick_v = _safe_ratio(float(np.nansum(v * upper_ratio)), total_v)
    wick_imbalance = (
        lower_wick_v - upper_wick_v
        if np.isfinite(lower_wick_v) and np.isfinite(upper_wick_v)
        else np.nan
    )

    if hour_range > 0:
        close_loc_each = (c - hour_low) / hour_range
        high_zone_volume_share = _safe_ratio(float(np.nansum(v[close_loc_each >= 0.80])), total_v)
        low_zone_volume_share = _safe_ratio(float(np.nansum(v[close_loc_each <= 0.20])), total_v)
        close_location = float((hour_close - hour_low) / hour_range)
    else:
        high_zone_volume_share = np.nan
        low_zone_volume_share = np.nan
        close_location = 0.5

    typical = (h + l + c) / 3.0
    vwap_proxy = _safe_ratio(float(np.nansum(typical * v)), total_v)

    high_pos = int(np.nanargmax(h)) if n else 0
    low_pos = int(np.nanargmin(l)) if n else 0
    denom_pos = max(n - 1, 1)

    ret_sign = np.sign(segments)
    nz = ret_sign[ret_sign != 0]
    if len(nz) >= 2:
        reversal_rate = float(np.sum(nz[1:] != nz[:-1]) / (len(nz) - 1))
    else:
        reversal_rate = 0.0

    def trailing_return(minutes):
        if n < 1:
            return np.nan
        start_idx = max(0, n - minutes)
        return _pct_change(o[start_idx], c[-1])

    def block_return(start, stop):
        if n == 0 or start >= n:
            return np.nan
        stop = min(stop, n)
        if stop <= start:
            return np.nan
        return _pct_change(o[start], c[stop - 1])

    first15 = slice(0, min(15, n))
    last15_start = max(0, n - 15)
    last15 = slice(last15_start, n)
    first30 = slice(0, min(30, n))
    last30_start = max(0, n - 30)
    last30 = slice(last30_start, n)

    previous15_return = block_return(max(0, n - 30), max(0, n - 15)) if n >= 16 else np.nan
    last15_return = block_return(last15_start, n)
    momentum_accel = (
        last15_return - previous15_return
        if np.isfinite(last15_return) and np.isfinite(previous15_return)
        else np.nan
    )

    first15_vol = _realized_vol_pct(o[first15][0], c[first15]) if n else np.nan
    last15_vol = _realized_vol_pct(o[last15][0], c[last15]) if n else np.nan
    volatility_accel = _safe_ratio(last15_vol, first15_vol)

    first15_v = float(np.nansum(v[first15])) if n else np.nan
    last15_v = float(np.nansum(v[last15])) if n else np.nan
    first15_mean_v = float(np.nanmean(v[first15])) if n else np.nan
    last15_mean_v = float(np.nanmean(v[last15])) if n else np.nan
    volume_acceleration = _safe_ratio(last15_mean_v, first15_mean_v)

    last5_v = float(np.nansum(v[max(0, n - 5):])) if n else np.nan
    last5_volume_share = _safe_ratio(last5_v, total_v)
    last15_volume_share = _safe_ratio(last15_v, total_v)

    first45_end = max(1, n - 15)
    first45_range = float(np.nanmax(h[:first45_end]) - np.nanmin(l[:first45_end])) if first45_end > 0 else np.nan
    last15_range = float(np.nanmax(h[last15]) - np.nanmin(l[last15])) if n else np.nan
    last15_range_vs_first45 = _safe_ratio(last15_range, first45_range)

    return {
        "timestamp_utc": pd.Timestamp(g["hour_bucket"].iloc[0]),
        "m1_first_timestamp": pd.Timestamp(ts[0]),
        "m1_last_timestamp": pd.Timestamp(ts[-1]),
        "m1_raw_open": hour_open,
        "m1_raw_high": hour_high,
        "m1_raw_low": hour_low,
        "m1_raw_close": hour_close,
        "m1_raw_total_path": total_path,
        "m1_raw_hour_range": hour_range,
        "m1_raw_vwap_proxy": vwap_proxy,
        "m1_count": float(n),
        "m1_coverage_ratio": float(n / 60.0),
        "m1_hour_return_pct": _pct_change(hour_open, hour_close),
        "m1_return_5_pct": trailing_return(5),
        "m1_return_15_pct": trailing_return(15),
        "m1_return_30_pct": trailing_return(30),
        "m1_first15_return_pct": block_return(0, 15),
        "m1_last15_return_pct": last15_return,
        "m1_first30_return_pct": block_return(0, 30),
        "m1_last30_return_pct": block_return(last30_start, n),
        "m1_momentum_accel_15_pct": momentum_accel,
        "m1_bullish_ratio": float(np.mean(bullish)) if n else np.nan,
        "m1_bearish_ratio": float(np.mean(bearish)) if n else np.nan,
        "m1_doji_ratio": float(np.mean(doji)) if n else np.nan,
        "m1_efficiency_ratio": _safe_ratio(abs(net_move), total_path),
        "m1_signed_efficiency": _safe_ratio(net_move, total_path),
        "m1_realized_vol_pct": _realized_vol_pct(hour_open, c),
        "m1_first15_vol_pct": first15_vol,
        "m1_last15_vol_pct": last15_vol,
        "m1_volatility_acceleration": volatility_accel,
        "m1_close_location": close_location,
        "m1_high_time_fraction": float(high_pos / denom_pos),
        "m1_low_time_fraction": float(low_pos / denom_pos),
        "m1_low_before_high": float(low_pos < high_pos),
        "m1_max_bull_run_ratio": float(_max_run(bullish) / max(n, 1)),
        "m1_max_bear_run_ratio": float(_max_run(bearish) / max(n, 1)),
        "m1_tick_volume_cv": volume_cv,
        "m1_max_volume_share": max_volume_share,
        "m1_volume_concentration": volume_concentration,
        "m1_volume_entropy_norm": volume_entropy_norm,
        "m1_last5_volume_share": last5_volume_share,
        "m1_last15_volume_share": last15_volume_share,
        "m1_volume_acceleration": volume_acceleration,
        "m1_bull_volume_ratio": bull_volume_ratio,
        "m1_bear_volume_ratio": bear_volume_ratio,
        "m1_volume_imbalance": volume_imbalance,
        "m1_signed_return_volume_corr": signed_return_volume_corr,
        "m1_abs_return_volume_corr": abs_return_volume_corr,
        "m1_lower_wick_volume_weighted": lower_wick_v,
        "m1_upper_wick_volume_weighted": upper_wick_v,
        "m1_wick_volume_imbalance": wick_imbalance,
        "m1_high_zone_volume_share": high_zone_volume_share,
        "m1_low_zone_volume_share": low_zone_volume_share,
        "m1_high_volume_signed_pressure": _pressure(c, o, v),
        "m1_late_volume_signed_pressure": _pressure(c[last15], o[last15], v[last15]) if n else np.nan,
        "m1_reversal_rate": reversal_rate,
        "m1_last15_range_vs_first45": last15_range_vs_first45,
    }


def _normalize_columns(frame):
    rename = {}
    for c in frame.columns:
        key = c.strip().lower().replace(" ", "").replace("_", "")
        mapping = {
            "timestamputc": "timestamp_utc",
            "timestamp": "timestamp_utc",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "tickvolume": "tick_volume",
            "symbol": "symbol",
        }
        if key in mapping:
            rename[c] = mapping[key]
    frame = frame.rename(columns=rename)
    required = ["timestamp_utc", "open", "high", "low", "close", "tick_volume"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"Columnas M1 faltantes: {missing}. Encontradas: {list(frame.columns)}")
    return frame


def build_hourly_microstructure(m1_path, start_utc, end_exclusive_utc, chunksize=250000, progress=None):
    m1_path = Path(m1_path)
    if not m1_path.exists():
        raise FileNotFoundError(str(m1_path))

    start = pd.Timestamp(start_utc, tz="UTC")
    end = pd.Timestamp(end_exclusive_utc, tz="UTC")
    carry = pd.DataFrame()
    rows = []
    source_rows = 0
    kept_rows = 0
    duplicate_rows = 0
    chunk_index = 0
    source_first = None
    source_last = None

    for chunk in pd.read_csv(m1_path, chunksize=chunksize):
        chunk_index += 1
        chunk = _normalize_columns(chunk)
        chunk["timestamp_utc"] = pd.to_datetime(chunk["timestamp_utc"], utc=True, errors="coerce")
        for c in ["open", "high", "low", "close", "tick_volume"]:
            chunk[c] = pd.to_numeric(chunk[c], errors="coerce")
        chunk = chunk.dropna(subset=["timestamp_utc", "open", "high", "low", "close", "tick_volume"])
        source_rows += len(chunk)
        if len(chunk):
            cmin = chunk["timestamp_utc"].min()
            cmax = chunk["timestamp_utc"].max()
            source_first = cmin if source_first is None else min(source_first, cmin)
            source_last = cmax if source_last is None else max(source_last, cmax)

        chunk = chunk.loc[(chunk["timestamp_utc"] >= start) & (chunk["timestamp_utc"] < end)].copy()
        if len(chunk) == 0 and len(carry) == 0:
            if progress:
                progress(chunk_index, source_rows, kept_rows, len(rows))
            continue

        data = pd.concat([carry, chunk], ignore_index=True) if len(carry) else chunk
        data = data.sort_values("timestamp_utc")
        before = len(data)
        data = data.drop_duplicates(subset=["timestamp_utc"], keep="last")
        duplicate_rows += before - len(data)
        data["hour_bucket"] = data["timestamp_utc"].dt.floor("h")

        if len(data) == 0:
            carry = data
            continue

        last_hour = data["hour_bucket"].iloc[-1]
        complete = data.loc[data["hour_bucket"] < last_hour].copy()
        carry = data.loc[data["hour_bucket"] == last_hour].drop(columns=["hour_bucket"]).copy()

        if len(complete):
            kept_rows += len(complete)
            for _, g in complete.groupby("hour_bucket", sort=False):
                rows.append(_hour_features(g))

        if progress:
            progress(chunk_index, source_rows, kept_rows, len(rows))

    if len(carry):
        carry = carry.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"], keep="last")
        carry["hour_bucket"] = carry["timestamp_utc"].dt.floor("h")
        kept_rows += len(carry)
        for _, g in carry.groupby("hour_bucket", sort=False):
            rows.append(_hour_features(g))

    hourly = pd.DataFrame(rows).sort_values("timestamp_utc").reset_index(drop=True)
    meta = {
        "m1_file": str(m1_path),
        "source_valid_rows": int(source_rows),
        "filtered_rows_2016_2023": int(kept_rows),
        "duplicate_timestamps_removed": int(duplicate_rows),
        "source_first_timestamp": str(source_first) if source_first is not None else None,
        "source_last_timestamp": str(source_last) if source_last is not None else None,
        "hourly_micro_rows": int(len(hourly)),
    }
    return hourly, meta
