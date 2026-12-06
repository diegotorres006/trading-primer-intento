import math

import config_v3c as config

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


def commission_per_unit(price):
    if not config.APPLY_TRADING_COSTS:
        return 0.0
    if config.COMMISSION_MODE == "NONE":
        return 0.0
    if config.COMMISSION_MODE == "NOTIONAL_RATE_PER_SIDE":
        return abs(float(price)) * float(config.COMMISSION_RATE_PER_SIDE)
    raise ValueError(f"COMMISSION_MODE invalido: {config.COMMISSION_MODE}")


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

    if sl_execution <= 0 or tp_execution <= 0:
        raise ValueError("Barreras invalidas")

    return {
        "direction": direction,
        "entry_execution_price": entry_execution,
        "sl_execution_price": sl_execution,
        "tp_execution_price": tp_execution,
        "raw_sl_trigger": raw_price_from_execution(sl_execution, direction, False, pip_size),
        "raw_tp_trigger": raw_price_from_execution(tp_execution, direction, False, pip_size),
    }


def resolve_bar_exit(open_price, high, low, position):
    open_price = float(open_price)
    high = float(high)
    low = float(low)
    direction = position["direction"]
    sl = float(position["raw_sl_trigger"])
    tp = float(position["raw_tp_trigger"])

    if direction == LONG:
        if open_price <= sl:
            return open_price, "SL_GAP"
        if open_price >= tp:
            return open_price, "TP_GAP"
        sl_hit = low <= sl
        tp_hit = high >= tp
    elif direction == SHORT:
        if open_price >= sl:
            return open_price, "SL_GAP"
        if open_price <= tp:
            return open_price, "TP_GAP"
        sl_hit = high >= sl
        tp_hit = low <= tp
    else:
        raise ValueError("Direccion invalida")

    if sl_hit and tp_hit:
        return sl, "SL_AMBIGUOUS"
    if sl_hit:
        return sl, "SL"
    if tp_hit:
        return tp, "TP"
    return None, None


def pnl_per_unit(position, raw_exit_price, pip_size):
    direction = position["direction"]
    exit_execution = execution_price(raw_exit_price, direction, False, pip_size)
    entry_execution = float(position["entry_execution_price"])

    if direction == LONG:
        gross = exit_execution - entry_execution
    elif direction == SHORT:
        gross = entry_execution - exit_execution
    else:
        raise ValueError("Direccion invalida")

    commission = commission_per_unit(entry_execution) + commission_per_unit(exit_execution)
    net = gross - commission
    return {
        "exit_execution_price": exit_execution,
        "gross_pnl_per_unit": gross,
        "commission_per_unit": commission,
        "net_pnl_per_unit": net,
    }


def risk_per_unit_at_stop(position, pip_size):
    result = pnl_per_unit(position, position["raw_sl_trigger"], pip_size)
    risk = -float(result["net_pnl_per_unit"])
    if not math.isfinite(risk) or risk <= 0:
        raise ValueError("Riesgo por unidad invalido")
    return risk


def realized_r_for_signal(opens, highs, lows, closes, atrs, pip_sizes, signal_index, direction):
    horizon = int(config.HORIZON_BARS)
    entry_index = int(signal_index) + 1
    final_index = int(signal_index) + horizon

    if entry_index >= len(opens) or final_index >= len(opens):
        return float("nan"), "UNAVAILABLE"

    atr = float(atrs[signal_index])
    entry_pip_size = float(pip_sizes[entry_index])
    position = build_position(
        raw_entry=float(opens[entry_index]),
        atr=atr,
        pip_size=entry_pip_size,
        direction=direction,
    )
    risk = risk_per_unit_at_stop(position, entry_pip_size)

    raw_exit = None
    exit_reason = None
    exit_index = None

    for i in range(entry_index, final_index + 1):
        raw_exit, exit_reason = resolve_bar_exit(opens[i], highs[i], lows[i], position)
        if raw_exit is not None:
            exit_index = i
            break

    if raw_exit is None:
        exit_index = final_index
        raw_exit = float(closes[exit_index])
        exit_reason = "TIME_EXIT"

    result = pnl_per_unit(position, raw_exit, float(pip_sizes[exit_index]))
    realized_r = float(result["net_pnl_per_unit"]) / float(risk)
    if not math.isfinite(realized_r):
        raise ValueError("realized_r no finito")
    return realized_r, exit_reason
