import math

valyrian_prices = []
valyrian_prev_sig = "FLAT"

FAST = 2
SLOW = 7
CS_HOLD = 0.4

def _make_weights(n):
    w = [math.exp(-1 + i / (n - 1)) if n > 1 else 1.0 for i in range(n)]
    s = sum(w)
    return w, s

_wf, _wf_sum = _make_weights(FAST)
_ws, _ws_sum = _make_weights(SLOW)

def reset():
    global valyrian_prices, valyrian_prev_sig
    valyrian_prices = []
    valyrian_prev_sig = "FLAT"

def strategy_Valyrian_Steel(bar):
    global valyrian_prev_sig
    price = bar["close"]
    high_ = bar["high"]
    low_  = bar["low"]
    valyrian_prices.append(price)

    if len(valyrian_prices) < SLOW:
        return "FLAT"

    ma_fast = sum(w * p for w, p in zip(_wf, valyrian_prices[-FAST:])) / _wf_sum
    ma_slow = sum(w * p for w, p in zip(_ws, valyrian_prices[-SLOW:])) / _ws_sum
    wma_sig = "LONG" if ma_fast > ma_slow else "SHORT"

    # Candle strength hold filter: hold through indecisive bars
    wick_range = high_ - low_
    cs = abs(price - bar["open"]) / wick_range if wick_range > 0 else 0
    if cs > CS_HOLD:
        valyrian_prev_sig = wma_sig
    elif valyrian_prev_sig != "FLAT":
        pass  # hold previous
    else:
        valyrian_prev_sig = wma_sig

    return valyrian_prev_sig
