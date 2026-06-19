import math

# ── Heisenberg Crystals ─────────────────────────────────────────────────────
# Mean-reverting asset. Bollinger Band strategy: SHORT above upper band, LONG below lower.

heisenberg_prices = []
heisenberg_prev_pos = 0

def reset_heisenberg():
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


# ── Pieces of Eight ─────────────────────────────────────────────────────────
# Strong lag-1 momentum. Follow previous bar's direction.

pieces_prev_close = None

def reset_pieces():
    global pieces_prev_close
    pieces_prev_close = None

def strategy_Pieces_Of_Eight(bar):
    global pieces_prev_close
    price = bar["close"]
    if pieces_prev_close is None:
        pieces_prev_close = price
        return "FLAT"
    direction = "LONG" if price > pieces_prev_close else "SHORT"
    pieces_prev_close = price
    return direction


# ── Compound V Vials ────────────────────────────────────────────────────────
# Momentum asset. SMA crossover + Bollinger breakout + candle strength hold filter.
# Only flip on high-conviction signals; hold through indecisive bars.

compound_prices = []
compound_prev_close = None
compound_prev_sig = "FLAT"

SMA_FAST_compound = 5
SMA_SLOW_compound = 10
BB_W_compound     = 10
BB_MULT_compound  = 2.0
CS_BB_compound    = 0.6
CS_HOLD_compound  = 0.8
BODY_THRESH       = 0.005

def reset_compound():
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

    warmup = max(BB_W_compound, SMA_SLOW_compound)
    if len(compound_prices) < warmup:
        compound_prev_close = price
        return "FLAT"

    # SMA crossover — base trend signal
    sma_fast = sum(compound_prices[-SMA_FAST_compound:]) / SMA_FAST_compound
    sma_slow = sum(compound_prices[-SMA_SLOW_compound:]) / SMA_SLOW_compound
    base_sig = "LONG" if sma_fast > sma_slow else "SHORT"

    # Bollinger Bands
    window = compound_prices[-BB_W_compound:]
    sma_bb = sum(window) / BB_W_compound
    std = (sum((x - sma_bb) ** 2 for x in window) / BB_W_compound) ** 0.5
    upper = sma_bb + BB_MULT_compound * std
    lower = sma_bb - BB_MULT_compound * std

    # Candle strength = body / full range
    wick_range = high_ - low_
    body_abs = abs(price - open_)
    cs = body_abs / wick_range if wick_range > 0 else 0

    # Default: hold previous position
    signal = compound_prev_sig if compound_prev_sig != "FLAT" else base_sig

    prev = compound_prev_close
    compound_prev_close = price

    if prev is not None and abs(open_ - prev) > 1e-8:
        # Gap signal — open != prev close
        signal = "LONG" if open_ > prev else "SHORT"
    elif std > 0 and price > upper and cs > CS_BB_compound:
        signal = "LONG"
    elif std > 0 and price < lower and cs > CS_BB_compound:
        signal = "SHORT"
    elif body_abs / open_ > BODY_THRESH:
        # Large candle body — follow intrabar direction
        signal = "LONG" if price > open_ else "SHORT"
    elif cs > CS_HOLD_compound:
        # Decisive candle — trust SMA crossover
        signal = base_sig
    # else: weak candle, hold previous

    compound_prev_sig = signal
    return signal


# ── Valyrian Steel ──────────────────────────────────────────────────────────
# Near-random asset. WMA crossover with candle strength hold — skip weak bars.

valyrian_prices = []
valyrian_prev_sig = "FLAT"

FAST_valyrian = 2
SLOW_valyrian = 7
CS_HOLD_valyrian = 0.4

def _make_weights_valyrian(n):
    w = [math.exp(-1 + i / (n - 1)) if n > 1 else 1.0 for i in range(n)]
    s = sum(w)
    return w, s

_wf_valyrian, _wf_sum_valyrian = _make_weights_valyrian(FAST_valyrian)
_ws_valyrian, _ws_sum_valyrian = _make_weights_valyrian(SLOW_valyrian)

def reset_valyrian():
    global valyrian_prices, valyrian_prev_sig
    valyrian_prices = []
    valyrian_prev_sig = "FLAT"

def strategy_Valyrian_Steel(bar):
    global valyrian_prev_sig
    price = bar["close"]
    high_ = bar["high"]
    low_  = bar["low"]
    valyrian_prices.append(price)

    if len(valyrian_prices) < SLOW_valyrian:
        return "FLAT"

    ma_fast = sum(w * p for w, p in zip(_wf_valyrian, valyrian_prices[-FAST_valyrian:])) / _wf_sum_valyrian
    ma_slow = sum(w * p for w, p in zip(_ws_valyrian, valyrian_prices[-SLOW_valyrian:])) / _ws_sum_valyrian
    wma_sig = "LONG" if ma_fast > ma_slow else "SHORT"

    # Only update signal on decisive candles
    wick_range = high_ - low_
    cs = abs(price - bar["open"]) / wick_range if wick_range > 0 else 0
    if cs > CS_HOLD_valyrian:
        valyrian_prev_sig = wma_sig
    elif valyrian_prev_sig == "FLAT":
        valyrian_prev_sig = wma_sig

    return valyrian_prev_sig


# ── Infinity Stones ─────────────────────────────────────────────────────────
# Bounded price (75-125). Volume spikes mark trend starts. Price extremes override.

infinity_pos        = "FLAT"
infinity_vol_hist   = []
infinity_close_hist = []
infinity_spike_dir  = 0

LONG_THRESH  = 82
SHORT_THRESH = 117
VOL_W        = 20
VOL_MULT     = 5.0
PREV_N       = 5

def reset_infinity():
    global infinity_pos, infinity_vol_hist, infinity_close_hist, infinity_spike_dir
    infinity_pos        = "FLAT"
    infinity_vol_hist   = []
    infinity_close_hist = []
    infinity_spike_dir  = 0

def strategy_Infinity_Stones(bar):
    global infinity_pos, infinity_vol_hist, infinity_close_hist, infinity_spike_dir

    price  = bar["close"]
    volume = bar["volume"]
    infinity_vol_hist.append(volume)
    infinity_close_hist.append(price)

    # Detect volume spikes and set trend direction
    if len(infinity_vol_hist) >= VOL_W and len(infinity_close_hist) > PREV_N:
        vol_ma = sum(infinity_vol_hist[-VOL_W:]) / VOL_W
        if vol_ma > 0 and volume > VOL_MULT * vol_ma:
            prev_price = infinity_close_hist[-(PREV_N + 1)]
            infinity_spike_dir = 1 if price > prev_price else -1

    # Price extremes override; otherwise follow spike direction
    if price <= LONG_THRESH:
        infinity_pos = "LONG"
        infinity_spike_dir = 1
    elif price >= SHORT_THRESH:
        infinity_pos = "SHORT"
        infinity_spike_dir = -1
    elif infinity_spike_dir == 1:
        infinity_pos = "LONG"
    elif infinity_spike_dir == -1:
        infinity_pos = "SHORT"

    return infinity_pos


# ── Solaris Stardust ────────────────────────────────────────────────────────
# Strong momentum asset. 1-bar momentum with chop filter and high-volume override.

solaris_prev_close = None
solaris_dir_history = []
solaris_prev_sig = "FLAT"
solaris_vol_history = []

CHOP_W = 9
CHOP_K = 4
VOL_W  = 20

def reset_solaris():
    global solaris_prev_close, solaris_dir_history, solaris_prev_sig, solaris_vol_history
    solaris_prev_close  = None
    solaris_dir_history = []
    solaris_prev_sig    = "FLAT"
    solaris_vol_history = []

def strategy_Solaris_Stardust(bar):
    global solaris_prev_close, solaris_dir_history, solaris_prev_sig, solaris_vol_history

    price = bar["close"]
    volume = bar["volume"]
    solaris_vol_history.append(volume)

    if solaris_prev_close is None:
        solaris_prev_close = price
        return "FLAT"

    bar_dir      = "UP" if price > solaris_prev_close else "DOWN"
    momentum_sig = "LONG" if bar_dir == "UP" else "SHORT"

    # High-volume bars skip the chop filter — they carry conviction
    is_high_vol = False
    if len(solaris_vol_history) >= VOL_W:
        vol_ma = sum(solaris_vol_history[-VOL_W:]) / VOL_W
        is_high_vol = vol_ma > 0 and volume > 2 * vol_ma

    # Chop filter: if too many flips recently, hold position
    if not is_high_vol and len(solaris_dir_history) >= CHOP_W:
        recent = solaris_dir_history[-CHOP_W:]
        flips  = sum(1 for a, b in zip(recent, recent[1:]) if a != b)
        if flips >= CHOP_K:
            momentum_sig = solaris_prev_sig

    solaris_dir_history.append(bar_dir)
    solaris_prev_close = price
    solaris_prev_sig   = momentum_sig
    return momentum_sig


# ── Reset all ───────────────────────────────────────────────────────────────

def reset_strategy_state():
    reset_heisenberg()
    reset_pieces()
    reset_compound()
    reset_valyrian()
    reset_infinity()
    reset_solaris()
