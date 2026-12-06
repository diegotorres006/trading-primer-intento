import math

import config_v3 as config

LONG = 1
SHORT = -1


def _cost_components(pip_size):
    if not config.APPLY_TRADING_COSTS:
        return 0.0, 0.0
    half_spread = float(config.SPREAD_PIPS) * float(pip_size) / 2.0
    slippage = float(config.SLIPPAGE_PIPS) * float(pip_size)
    return half_spread, slippage


def execution_price(raw_price, direction, is_entry, pip_size):
    raw_price = float(raw_price)
    half_spread, slippage = _cost_components(pip_size)

    if direction == LONG:
        return raw_price + half_spread + slippage if is_entry else raw_price - half_spread - slippage
    if direction == SHORT:
        return raw_price - half_spread - slippage if is_entry else raw_price + half_spread + slippage
    raise ValueError("Direccion invalida")


def raw_price_from_execution(execution_value, direction, is_entry, pip_size):
    execution_value = float(execution_value)
    half_spread, slippage = _cost_components(pip_size)

    if direction == LONG:
        return execution_value - half_spread - slippage if is_entry else execution_value + half_spread + slippage
    if direction == SHORT:
        return execution_value + half_spread + slippage if is_entry else execution_value - half_spread - slippage
    raise ValueError("Direccion invalida")


def build_position(raw_entry, atr, pip_size, direction):
    raw_entry = float(raw_entry)
    atr = float(atr)
    pip_size = float(pip_size)

    if not math.isfinite(raw_entry) or raw_entry <= 0:
        raise ValueError("raw_entry invalido")
    if not math.isfinite(atr) or atr <= 0:
        raise ValueError("ATR invalido")
    if not math.isfinite(pip_size) or pip_size <= 0:
        raise ValueError("pip_size invalido")

    entry_execution = execution_price(raw_entry, direction, True, pip_size)
    sl_distance = atr * float(config.SL_ATR_MULTIPLIER)
    tp_distance = atr * float(config.TP_ATR_MULTIPLIER)

    if direction == LONG:
        sl_execution = entry_execution - sl_distance
        tp_execution = entry_execution + tp_distance
    elif direction == SHORT:
        sl_execution = entry_execution + sl_distance
        tp_execution = entry_execution - tp_distance
    else:
        raise ValueError("Direccion invalida")

    raw_sl_trigger = raw_price_from_execution(sl_execution, direction, False, pip_size)
    raw_tp_trigger = raw_price_from_execution(tp_execution, direction, False, pip_size)

    return {
        "direction": direction,
        "entry_execution": entry_execution,
        "raw_sl_trigger": raw_sl_trigger,
        "raw_tp_trigger": raw_tp_trigger,
    }


def resolve_barrier(open_price, high, low, position):
    open_price = float(open_price)
    high = float(high)
    low = float(low)
    direction = position["direction"]
    sl = float(position["raw_sl_trigger"])
    tp = float(position["raw_tp_trigger"])

    if direction == LONG:
        if open_price <= sl:
            return config.OUTCOME_SL, "SL_GAP"
        if open_price >= tp:
            return config.OUTCOME_TP, "TP_GAP"
        sl_hit = low <= sl
        tp_hit = high >= tp
    elif direction == SHORT:
        if open_price >= sl:
            return config.OUTCOME_SL, "SL_GAP"
        if open_price <= tp:
            return config.OUTCOME_TP, "TP_GAP"
        sl_hit = high >= sl
        tp_hit = low <= tp
    else:
        raise ValueError("Direccion invalida")

    if sl_hit and tp_hit:
        return config.OUTCOME_SL, "SL_AMBIGUOUS"
    if sl_hit:
        return config.OUTCOME_SL, "SL"
    if tp_hit:
        return config.OUTCOME_TP, "TP"
    return config.OUTCOME_NONE, None


def label_barrier_path(df, row_index, direction):
    horizon = int(config.HORIZON_BARS)
    n = len(df)
    if row_index + horizon >= n:
        return None, "UNAVAILABLE"

    signal_row = df.iloc[row_index]
    entry_row = df.iloc[row_index + 1]

    position = build_position(
        raw_entry=entry_row["open"],
        atr=signal_row["atr_14"],
        pip_size=signal_row["pip_size"],
        direction=direction,
    )

    for j in range(row_index + 1, row_index + horizon + 1):
        row = df.iloc[j]
        outcome, reason = resolve_barrier(
            row["open"],
            row["high"],
            row["low"],
            position,
        )
        if outcome != config.OUTCOME_NONE:
            return outcome, reason

    return config.OUTCOME_NONE, "NO_BARRIER"
