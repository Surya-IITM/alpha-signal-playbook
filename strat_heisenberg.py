heisenberg_prices = []
heisenberg_prev_pos = 0

def reset():
    global heisenberg_prices, heisenberg_prev_pos
    heisenberg_prices = []
    heisenberg_prev_pos = 0

def strategy_Heisenberg_Crystals(bar):
    global heisenberg_prev_pos
    price = bar["close"]
    heisenberg_prices.append(price)

    w = 13
    if len(heisenberg_prices) < w:
        return "FLAT"

    window = heisenberg_prices[-w:]
    sma = sum(window) / w
    std = (sum((x - sma) ** 2 for x in window) / w) ** 0.5

    if std == 0:
        pos = heisenberg_prev_pos
    elif price > sma + 0.57 * std:
        pos = -1
    elif price < sma - 0.57 * std:
        pos = 1
    else:
        pos = heisenberg_prev_pos

    heisenberg_prev_pos = pos
    if pos == 1:
        return "LONG"
    elif pos == -1:
        return "SHORT"
    return "FLAT"
