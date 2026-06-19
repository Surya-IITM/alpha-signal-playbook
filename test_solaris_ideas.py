"""
Solaris — test two ideas to reduce entry-bar losses:

1. ATR threshold filter: only flip direction if |price move| > N×ATR
   (small moves below threshold -> hold current position, don't flip)

2. Chop filter: if too many direction changes in last W bars -> stay FLAT/hold
   (detects oscillating regime and sits out)

Baseline: pure 1-bar momentum = 144,657%
"""

import pandas as pd
import numpy as np

DATASET_PATH     = "dataset_quantguildapp.csv"
ASSET            = "Solaris_Stardust"
STARTING_CAPITAL = 10_000.0
ATR_WINDOW       = 14


def load():
    raw = pd.read_csv(DATASET_PATH).sort_values("timestamp").reset_index(drop=True)
    return {
        "close":  raw[f"{ASSET}_close"].tolist(),
        "high":   raw[f"{ASSET}_high"].tolist(),
        "low":    raw[f"{ASSET}_low"].tolist(),
    }


def simulate(data, atr_mult=None, chop_window=None, chop_max_flips=None):
    closes = data["close"]
    highs  = data["high"]
    lows   = data["low"]
    n = len(closes)

    cash, shares, position = STARTING_CAPITAL, 0.0, "FLAT"
    atr = None
    direction_history = []   # recent 1-bar directions for chop detection

    for i in range(n):
        price     = closes[i]
        prev_close = closes[i-1] if i > 0 else price

        # Wilder ATR
        high, low = highs[i], lows[i]
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        atr = tr if atr is None else (atr * (ATR_WINDOW - 1) + tr) / ATR_WINDOW

        # Base signal: 1-bar momentum
        if i == 0:
            sig = "FLAT"
        else:
            move = price - prev_close
            raw_dir = "LONG" if move > 0 else "SHORT"

            # ── ATR threshold filter ──────────────────────────────────────────
            if atr_mult is not None and atr is not None:
                if abs(move) < atr_mult * atr:
                    raw_dir = position if position != "FLAT" else "FLAT"  # hold

            # ── Chop filter ───────────────────────────────────────────────────
            if chop_window is not None and len(direction_history) >= chop_window:
                recent = direction_history[-chop_window:]
                flips = sum(1 for a, b in zip(recent, recent[1:]) if a != b)
                if flips >= chop_max_flips:
                    raw_dir = position if position != "FLAT" else "FLAT"  # hold/flat

            sig = raw_dir
            direction_history.append("UP" if price > prev_close else "DOWN")

        # Execute (mirrors backtester)
        if sig == "LONG":
            if position == "FLAT":
                qty = cash // price
                if qty > 0: shares = qty; cash -= qty * price; position = "LONG"
            elif position == "SHORT":
                cash -= shares * price; shares = 0
                qty = cash // price
                if qty > 0: shares = qty; cash -= qty * price; position = "LONG"
        elif sig == "SHORT":
            if position == "FLAT":
                qty = cash // price
                if qty > 0: shares = qty; cash += qty * price; position = "SHORT"
            elif position == "LONG":
                cash += shares * price; shares = 0
                qty = cash // price
                if qty > 0: shares = qty; cash += qty * price; position = "SHORT"
        elif sig == "FLAT":
            if position == "LONG":  cash += shares * price; shares = 0; position = "FLAT"
            elif position == "SHORT": cash -= shares * price; shares = 0; position = "FLAT"

        if position == "LONG":    value = cash + shares * price
        elif position == "SHORT": value = cash - shares * price
        else:                     value = cash

    return (value - STARTING_CAPITAL) / STARTING_CAPITAL * 100


data = load()
baseline = simulate(data)
print(f"Baseline (1-bar momentum): {baseline:.0f}%\n")

# ── ATR threshold sweep ───────────────────────────────────────────────────────
print(f"=== ATR threshold filter (only flip if |move| > N×ATR) ===")
print(f"{'Mult':>6}  {'Return':>12}  {'vs Baseline':>12}")
print("-" * 36)
best_atr, best_atr_ret = None, baseline
for mult in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5]:
    ret = simulate(data, atr_mult=mult)
    diff = ret - baseline
    flag = " <--" if ret > best_atr_ret else ""
    if ret > best_atr_ret:
        best_atr_ret = ret; best_atr = mult
    print(f"{mult:>6.2f}  {ret:>11.0f}%  {diff:>+11.0f}%{flag}")
print()

# ── Chop filter sweep ─────────────────────────────────────────────────────────
print(f"=== Chop filter (hold if >=K flips in last W bars) ===")
print(f"{'W':>4} {'K':>4}  {'Return':>12}  {'vs Baseline':>12}")
print("-" * 40)
best_chop, best_chop_ret = None, baseline
for w in [3, 4, 5, 6]:
    for k in range(2, w+1):
        ret = simulate(data, chop_window=w, chop_max_flips=k)
        diff = ret - baseline
        flag = " <--" if ret > best_chop_ret else ""
        if ret > best_chop_ret:
            best_chop_ret = ret; best_chop = (w, k)
        print(f"{w:>4} {k:>4}  {ret:>11.0f}%  {diff:>+11.0f}%{flag}")
print()

print("=== Summary ===")
if best_atr:
    print(f"Best ATR mult: {best_atr}  -> {best_atr_ret:.0f}%  ({best_atr_ret-baseline:+.0f}% vs baseline)")
else:
    print("ATR threshold: no improvement found")
if best_chop:
    print(f"Best chop filter: W={best_chop[0]}, K={best_chop[1]}  -> {best_chop_ret:.0f}%  ({best_chop_ret-baseline:+.0f}% vs baseline)")
else:
    print("Chop filter: no improvement found")
