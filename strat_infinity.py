infinity_pos        = "FLAT"
infinity_vol_hist   = []
infinity_close_hist = []
infinity_spike_dir  = 0   # +1 = LONG, -1 = SHORT, 0 = undecided

LONG_THRESH  = 82
SHORT_THRESH = 117
VOL_W        = 20
VOL_MULT     = 5.0
PREV_N       = 5     # lookback bars for spike direction signal

def reset():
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

    # ── Volume spike detection ───────────────────────────────────────────────
    # Big spikes (~every 100 bars) signal the start of a new trend.
    # Direction: compare current close to close PREV_N bars ago.
    if len(infinity_vol_hist) >= VOL_W and len(infinity_close_hist) > PREV_N:
        vol_ma = sum(infinity_vol_hist[-VOL_W:]) / VOL_W
        if vol_ma > 0 and volume > VOL_MULT * vol_ma:
            prev_price = infinity_close_hist[-(PREV_N + 1)]
            infinity_spike_dir = 1 if price > prev_price else -1

    # ── Position logic ───────────────────────────────────────────────────────
    # Price extremes override everything — at the floor go LONG, at ceiling SHORT.
    # In the mid-zone, follow the most recent spike direction.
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
    # else: stay FLAT until first signal

    return infinity_pos
