import math

import config_v2 as config

SIGNAL_LONG = 1
SIGNAL_SHORT = -1
SIGNAL_NO_TRADE = 0


def _cost_components(pip_size):
    if not config.APPLY_TRADING_COSTS:
        return 0.0, 0.0

    half_spread = float(config.SPREAD_PIPS) * float(pip_size) / 2.0
    slippage = float(config.SLIPPAGE_PIPS) * float(pip_size)

    return half_spread, slippage


def execution_price(raw_price, direction, is_entry, pip_size):
    raw_price = float(raw_price)
    half_spread, slippage = _cost_components(pip_size)

    if direction == SIGNAL_LONG:
        if is_entry:
            return raw_price + half_spread + slippage
        return raw_price - half_spread - slippage

    if direction == SIGNAL_SHORT:
        if is_entry:
            return raw_price - half_spread - slippage
        return raw_price + half_spread + slippage

    raise ValueError("Direccion invalida")


def raw_price_from_execution(execution_value, direction, is_entry, pip_size):
    execution_value = float(execution_value)
    half_spread, slippage = _cost_components(pip_size)

    if direction == SIGNAL_LONG:
        if is_entry:
            return execution_value - half_spread - slippage
        return execution_value + half_spread + slippage

    if direction == SIGNAL_SHORT:
        if is_entry:
            return execution_value + half_spread + slippage
        return execution_value - half_spread - slippage

    raise ValueError("Direccion invalida")


def commission_per_unit(price):
    if not config.APPLY_TRADING_COSTS:
        return 0.0

    mode = config.COMMISSION_MODE

    if mode == "NONE":
        return 0.0

    if mode == "NOTIONAL_RATE_PER_SIDE":
        return abs(float(price)) * float(config.COMMISSION_RATE_PER_SIDE)

    raise ValueError(f"COMMISSION_MODE invalido: {mode}")


def build_position(raw_entry, atr, pip_size, direction, entry_index=None, entry_timestamp=None):
    raw_entry = float(raw_entry)
    atr = float(atr)
    pip_size = float(pip_size)

    if not math.isfinite(raw_entry) or raw_entry <= 0:
        raise ValueError("raw_entry invalido")

    if not math.isfinite(atr) or atr <= 0:
        raise ValueError("ATR invalido")

    if not math.isfinite(pip_size) or pip_size <= 0:
        raise ValueError("pip_size invalido")

    entry_execution = execution_price(
        raw_entry,
        direction,
        True,
        pip_size
    )

    sl_distance = atr * float(config.SL_ATR_MULTIPLIER)
    tp_distance = atr * float(config.TP_ATR_MULTIPLIER)

    if direction == SIGNAL_LONG:
        sl_execution = entry_execution - sl_distance
        tp_execution = entry_execution + tp_distance
    elif direction == SIGNAL_SHORT:
        sl_execution = entry_execution + sl_distance
        tp_execution = entry_execution - tp_distance
    else:
        raise ValueError("Direccion invalida")

    if sl_execution <= 0 or tp_execution <= 0:
        raise ValueError("Barreras invalidas")

    raw_sl_trigger = raw_price_from_execution(
        sl_execution,
        direction,
        False,
        pip_size
    )

    raw_tp_trigger = raw_price_from_execution(
        tp_execution,
        direction,
        False,
        pip_size
    )

    return {
        "direction": direction,
        "entry_index": entry_index,
        "entry_timestamp": entry_timestamp,
        "raw_entry": raw_entry,
        "entry_execution_price": entry_execution,
        "sl_execution_price": sl_execution,
        "tp_execution_price": tp_execution,
        "raw_sl_trigger": raw_sl_trigger,
        "raw_tp_trigger": raw_tp_trigger
    }


def resolve_bar_exit_values(open_price, high, low, position):
    open_price = float(open_price)
    high = float(high)
    low = float(low)

    direction = position["direction"]
    sl = float(position["raw_sl_trigger"])
    tp = float(position["raw_tp_trigger"])

    if direction == SIGNAL_LONG:
        if open_price <= sl:
            return open_price, "SL_GAP"

        if open_price >= tp:
            return open_price, "TP_GAP"

        sl_hit = low <= sl
        tp_hit = high >= tp

        if sl_hit and tp_hit:
            return sl, "SL_AMBIGUOUS"

        if sl_hit:
            return sl, "SL"

        if tp_hit:
            return tp, "TP"

        return None, None

    if direction == SIGNAL_SHORT:
        if open_price >= sl:
            return open_price, "SL_GAP"

        if open_price <= tp:
            return open_price, "TP_GAP"

        sl_hit = high >= sl
        tp_hit = low <= tp

        if sl_hit and tp_hit:
            return sl, "SL_AMBIGUOUS"

        if sl_hit:
            return sl, "SL"

        if tp_hit:
            return tp, "TP"

        return None, None

    raise ValueError("Direccion invalida")


def pnl_per_unit(position, raw_exit_price, pip_size):
    direction = position["direction"]

    exit_execution = execution_price(
        raw_exit_price,
        direction,
        False,
        pip_size
    )

    entry_execution = float(position["entry_execution_price"])

    if direction == SIGNAL_LONG:
        gross = exit_execution - entry_execution
    elif direction == SIGNAL_SHORT:
        gross = entry_execution - exit_execution
    else:
        raise ValueError("Direccion invalida")

    commission = (
        commission_per_unit(entry_execution)
        +
        commission_per_unit(exit_execution)
    )

    net = gross - commission

    return {
        "exit_execution_price": exit_execution,
        "gross_pnl_per_unit": gross,
        "commission_per_unit": commission,
        "net_pnl_per_unit": net
    }


def risk_per_unit_at_stop(position, pip_size):
    result = pnl_per_unit(
        position,
        position["raw_sl_trigger"],
        pip_size
    )

    risk = -float(result["net_pnl_per_unit"])

    if not math.isfinite(risk) or risk <= 0:
        raise ValueError("Riesgo por unidad invalido")

    return risk


def choose_signal(prob_long, prob_short, threshold_long, threshold_short):
    prob_long = float(prob_long)
    prob_short = float(prob_short)
    threshold_long = float(threshold_long)
    threshold_short = float(threshold_short)

    long_ready = prob_long >= threshold_long
    short_ready = prob_short >= threshold_short

    if long_ready and short_ready:
        if config.CONFLICT_POLICY == "NO_TRADE":
            return SIGNAL_NO_TRADE

        if config.CONFLICT_POLICY == "HIGHER_PROBABILITY":
            if prob_long > prob_short:
                return SIGNAL_LONG
            if prob_short > prob_long:
                return SIGNAL_SHORT
            return SIGNAL_NO_TRADE

        raise ValueError(
            f"CONFLICT_POLICY invalido: {config.CONFLICT_POLICY}"
        )

    if long_ready:
        return SIGNAL_LONG

    if short_ready:
        return SIGNAL_SHORT

    return SIGNAL_NO_TRADE
