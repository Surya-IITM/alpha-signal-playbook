solaris_prev_close = None
solaris_dir_history = []
solaris_prev_sig = "FLAT"
solaris_vol_history = []

CHOP_W = 9   # look-back window
CHOP_K = 4   # min direction flips to declare chop
VOL_W  = 20  # volume MA window for high-vol detection

def reset():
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

    # High-volume override: high-vol bars carry directional conviction — don't suppress
    # with chop filter. Consistent signal: +0.12% H1, +0.10% H2 on training data.
    is_high_vol = False
    if len(solaris_vol_history) >= VOL_W:
        vol_ma = sum(solaris_vol_history[-VOL_W:]) / VOL_W
        is_high_vol = vol_ma > 0 and volume > 2 * vol_ma

    # Chop filter: hold position through oscillating noise zones
    if not is_high_vol and len(solaris_dir_history) >= CHOP_W:
        recent = solaris_dir_history[-CHOP_W:]
        flips  = sum(1 for a, b in zip(recent, recent[1:]) if a != b)
        if flips >= CHOP_K:
            momentum_sig = solaris_prev_sig   # hold — return same signal as last bar

    solaris_dir_history.append(bar_dir)
    solaris_prev_close = price
    solaris_prev_sig   = momentum_sig
    return momentum_sig
