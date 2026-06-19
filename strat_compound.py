compound_prices = []
compound_prev_close = None
compound_prev_sig = "FLAT"

SMA_FAST = 5
SMA_SLOW = 10
BB_W     = 10
BB_MULT  = 2.0
CS_BB    = 0.6     # candle strength for BB breakout override
CS_HOLD  = 0.8     # only flip on strong candles; hold through weak ones
BODY_THRESH = 0.005

def reset():
    global compound_prices, compound_prev_close, compound_prev_sig
    compound_prices = []
    compound_prev_close = None
    compound_prev_sig = "FLAT"

def strategy_Compound_V_Vials(bar):
    global compound_prev_close, compound_prev_sig
    price = bar["close"]
    open_ = bar["open"]
    high_ = bar["high"]
    low_  = bar["low"]
    compound_prices.append(price)

    warmup = max(BB_W, SMA_SLOW)
    if len(compound_prices) < warmup:
        compound_prev_close = price
        return "FLAT"

    # Fast SMA crossover (base trend signal)
    sma_fast = sum(compound_prices[-SMA_FAST:]) / SMA_FAST
    sma_slow = sum(compound_prices[-SMA_SLOW:]) / SMA_SLOW
    base_sig = "LONG" if sma_fast > sma_slow else "SHORT"

    # Bollinger Bands
    window = compound_prices[-BB_W:]
    sma_bb = sum(window) / BB_W
    std = (sum((x - sma_bb) ** 2 for x in window) / BB_W) ** 0.5
    upper = sma_bb + BB_MULT * std
    lower = sma_bb - BB_MULT * std

    # Candle strength: body / full range
    wick_range = high_ - low_
    body_abs = abs(price - open_)
    cs = body_abs / wick_range if wick_range > 0 else 0

    # Default: hold previous signal
    signal = compound_prev_sig if compound_prev_sig != "FLAT" else base_sig

    # Priority 1: Gap signal
    prev = compound_prev_close
    compound_prev_close = price
    if prev is not None and abs(open_ - prev) > 1e-8:
        signal = "LONG" if open_ > prev else "SHORT"

    # Priority 2: BB breakout + strong candle
    elif std > 0 and price > upper and cs > CS_BB:
        signal = "LONG"
    elif std > 0 and price < lower and cs > CS_BB:
        signal = "SHORT"

    # Priority 3: Large body override
    elif body_abs / open_ > BODY_THRESH:
        signal = "LONG" if price > open_ else "SHORT"

    # Priority 4: Strong candle -> follow SMA crossover
    elif cs > CS_HOLD:
        signal = base_sig

    # else: hold previous signal (weak candle = indecision)

    compound_prev_sig = signal
    return signal
