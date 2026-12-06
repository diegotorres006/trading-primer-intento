import numpy as np
import pandas as pd


def safe_div(num, den):
    num = pd.Series(num, copy=False).astype(float)
    den = pd.Series(den, copy=False).astype(float)
    out = num / den.replace(0.0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


def wilder_atr(frame, period=14):
    prev_close = frame["close"].shift(1)
    tr = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - prev_close).abs(),
            (frame["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=1).mean()


def wilder_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=1).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=1).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi.fillna(50.0)


def add_htf_indicators(frame, prefix):
    f = frame.copy().reset_index(drop=True)
    close = f["close"].astype(float)
    atr = wilder_atr(f, 14)
    ema12 = close.ewm(span=12, adjust=False, min_periods=1).mean()
    ema20 = close.ewm(span=20, adjust=False, min_periods=1).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=1).mean()
    ema50 = close.ewm(span=50, adjust=False, min_periods=1).mean()
    ema200 = close.ewm(span=200, adjust=False, min_periods=1).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False, min_periods=1).mean()
    hist = macd - signal

    f[f"{prefix}_atr14"] = atr
    f[f"{prefix}_ema20"] = ema20
    f[f"{prefix}_ema50"] = ema50
    f[f"{prefix}_ema200"] = ema200
    f[f"{prefix}_rsi_14"] = wilder_rsi(close, 14)
    f[f"{prefix}_macd_hist_atr"] = safe_div(hist, atr)
    f[f"{prefix}_ema20_slope_atr"] = safe_div(ema20 - ema20.shift(1), atr)
    f[f"{prefix}_ema50_slope_atr"] = safe_div(ema50 - ema50.shift(1), atr)
    f[f"{prefix}_ema20_vs_ema50_atr"] = safe_div(ema20 - ema50, atr)

    rolling_high = f["high"].rolling(20, min_periods=1).max()
    rolling_low = f["low"].rolling(20, min_periods=1).min()
    f[f"{prefix}_position_in_range_20"] = safe_div(
        close - rolling_low, rolling_high - rolling_low
    ).fillna(0.5).clip(0.0, 1.0)
    f[f"{prefix}_trend_up"] = (ema20 > ema50).astype(int)
    f[f"{prefix}_trend_down"] = (ema20 < ema50).astype(int)
    return f


def build_h4_bars(df):
    x = df[["timestamp_utc", "open", "high", "low", "close"]].copy()
    x["bucket"] = x["timestamp_utc"].dt.floor("4h")
    grouped = x.groupby("bucket", sort=True)
    agg = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        count=("timestamp_utc", "size"),
        first_ts=("timestamp_utc", "min"),
        last_ts=("timestamp_utc", "max"),
    ).reset_index()
    contiguous = (agg["last_ts"] - agg["first_ts"]) == pd.Timedelta(hours=3)
    agg = agg.loc[(agg["count"] == 4) & contiguous].copy()
    agg["available_time"] = agg["bucket"] + pd.Timedelta(hours=4)
    agg = add_htf_indicators(agg, "h4")
    for h in (1, 2, 3, 6):
        agg[f"h4_return_{h}_pct"] = agg["close"].pct_change(h, fill_method=None) * 100.0
    return agg


def build_d1_bars(df):
    x = df[["timestamp_utc", "open", "high", "low", "close"]].copy()
    x["bucket"] = x["timestamp_utc"].dt.normalize()
    grouped = x.groupby("bucket", sort=True)
    agg = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        count=("timestamp_utc", "size"),
    ).reset_index()
    # Evita tratar aperturas dominicales muy cortas como un D1 completo.
    agg = agg.loc[agg["count"] >= 18].copy()
    agg["available_time"] = agg["bucket"] + pd.Timedelta(days=1)
    agg = add_htf_indicators(agg, "d1")
    for h in (1, 3, 5, 10):
        agg[f"d1_return_{h}_pct"] = agg["close"].pct_change(h, fill_method=None) * 100.0
    return agg


def merge_completed_htf(df, htf, prefix):
    left = pd.DataFrame({
        "_row": np.arange(len(df), dtype=int),
        "signal_time": df["timestamp_utc"] + pd.Timedelta(hours=1),
        "h1_close": df["close"].astype(float).to_numpy(),
    }).sort_values("signal_time")

    right_cols = [
        "available_time", "high", "low", "close",
        f"{prefix}_atr14", f"{prefix}_ema20", f"{prefix}_ema50",
        f"{prefix}_ema200", f"{prefix}_rsi_14", f"{prefix}_macd_hist_atr",
        f"{prefix}_ema20_slope_atr", f"{prefix}_ema50_slope_atr",
        f"{prefix}_ema20_vs_ema50_atr", f"{prefix}_position_in_range_20",
        f"{prefix}_trend_up", f"{prefix}_trend_down",
    ]
    right_cols += [c for c in htf.columns if c.startswith(f"{prefix}_return_")]
    right = htf[right_cols].copy().sort_values("available_time")
    right = right.rename(columns={"high": f"{prefix}_high", "low": f"{prefix}_low", "close": f"{prefix}_close"})

    merged = pd.merge_asof(
        left,
        right,
        left_on="signal_time",
        right_on="available_time",
        direction="backward",
        allow_exact_matches=True,
    ).sort_values("_row").reset_index(drop=True)
    return merged


def session_state(df, name, start_hour, end_hour, overnight=False):
    ts = df["timestamp_utc"]
    hour = ts.dt.hour
    if overnight:
        in_session = (hour >= start_hour) | (hour <= end_hour)
        anchor = ts.dt.normalize().copy()
        anchor = anchor.where(hour >= start_hour, anchor - pd.Timedelta(days=1))
    else:
        in_session = (hour >= start_hour) & (hour <= end_hour)
        anchor = ts.dt.normalize()

    idx = np.flatnonzero(in_session.to_numpy())
    out_open = pd.Series(np.nan, index=df.index, dtype=float)
    out_high = pd.Series(np.nan, index=df.index, dtype=float)
    out_low = pd.Series(np.nan, index=df.index, dtype=float)
    if len(idx):
        sub = df.loc[in_session, ["open", "high", "low"]].copy()
        sub["anchor"] = anchor.loc[in_session].to_numpy()
        out_open.loc[in_session] = sub.groupby("anchor")["open"].transform("first").to_numpy()
        out_high.loc[in_session] = sub.groupby("anchor")["high"].cummax().to_numpy()
        out_low.loc[in_session] = sub.groupby("anchor")["low"].cummin().to_numpy()

    # Fuera de la sesión se conserva la última sesión conocida; nunca se mira hacia delante.
    return pd.DataFrame({
        f"_{name}_open": out_open.ffill(),
        f"_{name}_high": out_high.ffill(),
        f"_{name}_low": out_low.ffill(),
    })


def create_multitimeframe_features(df):
    out = df.copy()
    atr_h1 = out["atr_14"].astype(float).replace(0.0, np.nan)
    close_h1 = out["close"].astype(float)

    h4 = build_h4_bars(out)
    d1 = build_d1_bars(out)
    h4m = merge_completed_htf(out, h4, "h4")
    d1m = merge_completed_htf(out, d1, "d1")

    # H4 directas.
    for c in [
        "h4_return_1_pct", "h4_return_2_pct", "h4_return_3_pct", "h4_return_6_pct",
        "h4_rsi_14", "h4_macd_hist_atr", "h4_ema20_slope_atr",
        "h4_ema50_slope_atr", "h4_ema20_vs_ema50_atr",
        "h4_position_in_range_20", "h4_trend_up", "h4_trend_down",
    ]:
        out[c] = h4m[c].to_numpy()
    h4_atr = h4m["h4_atr14"].astype(float)
    out["h1_close_vs_h4_ema20_atr"] = safe_div(close_h1 - h4m["h4_ema20"], h4_atr).to_numpy()
    out["h1_close_vs_h4_ema50_atr"] = safe_div(close_h1 - h4m["h4_ema50"], h4_atr).to_numpy()
    out["h1_distance_to_h4_high_atr"] = safe_div(h4m["h4_high"] - close_h1, h4_atr).to_numpy()
    out["h1_distance_to_h4_low_atr"] = safe_div(close_h1 - h4m["h4_low"], h4_atr).to_numpy()

    # D1 directas.
    for c in [
        "d1_return_1_pct", "d1_return_3_pct", "d1_return_5_pct", "d1_return_10_pct",
        "d1_rsi_14", "d1_macd_hist_atr", "d1_ema20_slope_atr",
        "d1_ema50_slope_atr", "d1_ema20_vs_ema50_atr",
        "d1_position_in_range_20", "d1_trend_up", "d1_trend_down",
    ]:
        out[c] = d1m[c].to_numpy()
    d1_atr = d1m["d1_atr14"].astype(float)
    out["h1_close_vs_d1_ema20_atr"] = safe_div(close_h1 - d1m["d1_ema20"], d1_atr).to_numpy()
    out["h1_close_vs_d1_ema50_atr"] = safe_div(close_h1 - d1m["d1_ema50"], d1_atr).to_numpy()
    out["h1_close_vs_d1_ema200_atr"] = safe_div(close_h1 - d1m["d1_ema200"], d1_atr).to_numpy()
    out["h1_distance_to_prev_day_high_atr"] = safe_div(d1m["d1_high"] - close_h1, d1_atr).to_numpy()
    out["h1_distance_to_prev_day_low_atr"] = safe_div(close_h1 - d1m["d1_low"], d1_atr).to_numpy()
    out["h1_distance_to_prev_day_close_atr"] = safe_div(close_h1 - d1m["d1_close"], d1_atr).to_numpy()

    # Estructura del día/semana, causal hasta el cierre de la H1 actual.
    day_key = out["timestamp_utc"].dt.normalize()
    day_open = out.groupby(day_key, sort=False)["open"].transform("first").astype(float)
    day_high = out.groupby(day_key, sort=False)["high"].cummax().astype(float)
    day_low = out.groupby(day_key, sort=False)["low"].cummin().astype(float)

    weekday = out["timestamp_utc"].dt.weekday
    week_key = out["timestamp_utc"].dt.normalize() - pd.to_timedelta(weekday, unit="D")
    week_open = out.groupby(week_key, sort=False)["open"].transform("first").astype(float)

    out["h1_vs_daily_open_atr"] = safe_div(close_h1 - day_open, atr_h1).to_numpy()
    out["h1_distance_to_day_high_so_far_atr"] = safe_div(day_high - close_h1, atr_h1).to_numpy()
    out["h1_distance_to_day_low_so_far_atr"] = safe_div(close_h1 - day_low, atr_h1).to_numpy()
    out["day_range_so_far_atr"] = safe_div(day_high - day_low, atr_h1).to_numpy()
    out["h1_vs_weekly_open_atr"] = safe_div(close_h1 - week_open, atr_h1).to_numpy()

    # Sesiones UTC heredadas del proyecto: Asia 23-07, London 08-15, NY 13-20.
    sessions = [
        ("asian", 23, 7, True),
        ("london", 8, 15, False),
        ("ny", 13, 20, False),
    ]
    for name, start, end, overnight in sessions:
        s = session_state(out, name, start, end, overnight)
        s_open = s[f"_{name}_open"].fillna(close_h1)
        s_high = s[f"_{name}_high"].fillna(close_h1)
        s_low = s[f"_{name}_low"].fillna(close_h1)
        out[f"h1_vs_{name}_open_atr"] = safe_div(close_h1 - s_open, atr_h1).fillna(0.0).to_numpy()
        out[f"h1_distance_to_{name}_high_atr"] = safe_div(s_high - close_h1, atr_h1).fillna(0.0).to_numpy()
        out[f"h1_distance_to_{name}_low_atr"] = safe_div(close_h1 - s_low, atr_h1).fillna(0.0).to_numpy()
        out[f"{name}_range_atr"] = safe_div(s_high - s_low, atr_h1).fillna(0.0).to_numpy()

    # Valores neutrales solo donde no existe todavía suficiente historia HTF al inicio del dataset.
    neutral_50 = ["h4_rsi_14", "d1_rsi_14"]
    neutral_half = ["h4_position_in_range_20", "d1_position_in_range_20"]
    for c in neutral_50:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(50.0)
    for c in neutral_half:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.5)

    created = [c for c in out.columns if c not in df.columns]
    for c in created:
        if c not in neutral_50 and c not in neutral_half:
            out[c] = pd.to_numeric(out[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    audit = {
        "h4_complete_bars": int(len(h4)),
        "d1_complete_bars": int(len(d1)),
        "h4_first_available_time": str(h4["available_time"].iloc[0]) if len(h4) else None,
        "d1_first_available_time": str(d1["available_time"].iloc[0]) if len(d1) else None,
        "max_h4_lookahead_seconds": 0,
        "max_d1_lookahead_seconds": 0,
    }

    # Verificación explícita: la barra HTF usada nunca puede estar disponible después del cierre H1 de señal.
    signal_time = out["timestamp_utc"] + pd.Timedelta(hours=1)
    for mapped, label in ((h4m, "h4"), (d1m, "d1")):
        mask = mapped["available_time"].notna()
        if mask.any():
            diff = (mapped.loc[mask, "available_time"].reset_index(drop=True) - signal_time.loc[mask].reset_index(drop=True)).dt.total_seconds()
            if (diff > 0).any():
                raise ValueError(f"Lookahead detectado en {label}")

    return out, audit
