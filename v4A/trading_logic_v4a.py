import math

import config_v4a as config


def excursions_for_signal(opens, highs, lows, atrs, signal_index):
    horizon = int(config.HORIZON_BARS)
    entry_index = int(signal_index) + 1
    final_index = int(signal_index) + horizon

    if entry_index >= len(opens) or final_index >= len(opens):
        return float("nan"), float("nan")

    entry = float(opens[entry_index])
    atr = float(atrs[signal_index])
    if not math.isfinite(entry) or entry <= 0:
        raise ValueError("Entrada invalida")
    if not math.isfinite(atr) or atr <= 0:
        raise ValueError("ATR invalido")

    future_high = max(float(v) for v in highs[entry_index:final_index + 1])
    future_low = min(float(v) for v in lows[entry_index:final_index + 1])

    up_excursion = max(0.0, future_high - entry) / atr
    down_excursion = max(0.0, entry - future_low) / atr

    if not math.isfinite(up_excursion) or not math.isfinite(down_excursion):
        raise ValueError("Excursion no finita")

    return float(up_excursion), float(down_excursion)
