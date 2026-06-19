"""
ATR trailing stop sweep for Compound V Vials.

Tests ATR multipliers from 0.5 to 4.0 and reports return vs baseline.
The stop fires when price retreats N×ATR from the position's peak (LONG)
or trough (SHORT). On stop: go FLAT; re-entry on next WMA signal.

Run:
    python test_compound_atr.py
"""

import math
import pandas as pd

DATASET_PATH = "dataset_quantguildapp.csv"
ASSET        = "Compound_V_Vials"
FAST         = 3
SLOW         = 5
ATR_WINDOW   = 14
STARTING_CAPITAL = 10_000.0


def make_weights(n):
    w = [math.exp(-1 + i / (n - 1)) if n > 1 else 1.0 for i in range(n)]
    s = sum(w)
    return w, s


_wf, _wf_sum = make_weights(FAST)
_ws, _ws_sum = make_weights(SLOW)


def wma(prices, weights, w_sum):
    return sum(wi * p for wi, p in zip(weights, prices[-len(weights):])) / w_sum


def load_data():
    raw = pd.read_csv(DATASET_PATH).sort_values("timestamp").reset_index(drop=True)
    return {
        "close":  raw[f"{ASSET}_close"].tolist(),
        "high":   raw[f"{ASSET}_high"].tolist(),
        "low":    raw[f"{ASSET}_low"].tolist(),
    }


def simulate(data, atr_mult):
    closes = data["close"]
    highs  = data["high"]
    lows   = data["low"]
    n = len(closes)

    cash     = STARTING_CAPITAL
    shares   = 0.0
    position = "FLAT"
    prev_val = STARTING_CAPITAL

    atr      = None        # Wilder's smoothed ATR
    extreme  = None        # peak (LONG) or trough (SHORT)

    for i in range(n):
        price = closes[i]
        high  = highs[i]
        low   = lows[i]

        # ── Wilder ATR ────────────────────────────────────────────────────────
        prev_close = closes[i - 1] if i > 0 else price
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        if atr is None:
            atr = tr
        else:
            atr = (atr * (ATR_WINDOW - 1) + tr) / ATR_WINDOW

        # ── WMA crossover signal ──────────────────────────────────────────────
        if i >= SLOW - 1:
            fast = wma(closes[:i+1], _wf, _wf_sum)
            slow = wma(closes[:i+1], _ws, _ws_sum)
            wma_sig = "LONG" if fast > slow else "SHORT"
        else:
            wma_sig = "FLAT"

        # ── ATR trailing stop ─────────────────────────────────────────────────
        sig = wma_sig
        if atr_mult is not None and atr is not None:
            if position == "LONG":
                extreme = max(extreme, price) if extreme is not None else price
                if price < extreme - atr_mult * atr:
                    sig = "FLAT"   # stop out, wait for next WMA signal
            elif position == "SHORT":
                extreme = min(extreme, price) if extreme is not None else price
                if price > extreme + atr_mult * atr:
                    sig = "FLAT"

        # Reset extreme on position change
        if sig != position:
            extreme = price if sig in ("LONG", "SHORT") else None

        # ── Execute (mirrors backtester exactly) ──────────────────────────────
        if sig == "LONG":
            if position == "FLAT":
                qty = cash // price
                if qty > 0:
                    shares = qty; cash -= qty * price; position = "LONG"
            elif position == "SHORT":
                cash -= shares * price; shares = 0
                qty = cash // price
                if qty > 0:
                    shares = qty; cash -= qty * price; position = "LONG"
        elif sig == "SHORT":
            if position == "FLAT":
                qty = cash // price
                if qty > 0:
                    shares = qty; cash += qty * price; position = "SHORT"
            elif position == "LONG":
                cash += shares * price; shares = 0
                qty = cash // price
                if qty > 0:
                    shares = qty; cash += qty * price; position = "SHORT"
        elif sig == "FLAT":
            if position == "LONG":
                cash += shares * price; shares = 0; position = "FLAT"
            elif position == "SHORT":
                cash -= shares * price; shares = 0; position = "FLAT"

        if position == "LONG":    value = cash + shares * price
        elif position == "SHORT": value = cash - shares * price
        else:                     value = cash

        prev_val = value

    return (value - STARTING_CAPITAL) / STARTING_CAPITAL * 100


def main():
    data = load_data()

    # Baseline (no ATR stop)
    baseline = simulate(data, atr_mult=None)
    print(f"{'Mult':>6}  {'Return':>12}  {'vs Baseline':>12}")
    print("-" * 36)
    print(f"{'(none)':>6}  {baseline:>11.0f}%  {'—':>12}")

    best_mult   = None
    best_return = baseline

    for mult in [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0]:
        ret  = simulate(data, atr_mult=mult)
        diff = ret - baseline
        flag = " ◄ best" if ret > best_return else ""
        if ret > best_return:
            best_return = ret
            best_mult   = mult
        print(f"{mult:>6.2f}  {ret:>11.0f}%  {diff:>+11.0f}%{flag}")

    print()
    if best_mult is not None:
        print(f"Best multiplier: {best_mult}  →  {best_return:.0f}%  (vs baseline {baseline:.0f}%)")
    else:
        print("ATR trailing stop does not improve returns on training data.")


if __name__ == "__main__":
    main()
