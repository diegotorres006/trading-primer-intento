import math


def directional_bias_from_excursions(up_excursion_atr, down_excursion_atr):
    up = float(up_excursion_atr)
    down = float(down_excursion_atr)
    if not math.isfinite(up) or not math.isfinite(down):
        return float("nan")
    if up < 0 or down < 0:
        raise ValueError("Las excursiones no pueden ser negativas")
    return float(up - down)
