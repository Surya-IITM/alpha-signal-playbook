"""
Infinity Stones — test price-level mean-reversion strategies.
The asset bounces between 75-125 with predictable snaps at extremes.
"""
import pandas as pd
import numpy as np

DATASET_PATH     = "dataset_quantguildapp.csv"
ASSET            = "Infinity_Stones"
STARTING_CAPITAL = 10_000.0

df  = pd.read_csv(DATASET_PATH).sort_values("timestamp").reset_index(drop=True)
closes  = df[f"{ASSET}_close"].values
volumes = df[f"{ASSET}_volume"].values


def simulate(closes, strategy_fn):
    n = len(closes)
    cash, shares, position = STARTING_CAPITAL, 0.0, "FLAT"
    prev_val = STARTING_CAPITAL

    for i in range(n):
        price = closes[i]
        sig   = strategy_fn(i, closes, volumes)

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
        prev_val = value

    return (value - STARTING_CAPITAL) / STARTING_CAPITAL * 100


# ── Strategy 1: 1-bar momentum (current approach = FLAT) ─────────────────────
def s_momentum(i, closes, volumes):
    if i == 0: return "FLAT"
    return "LONG" if closes[i] > closes[i-1] else "SHORT"

# ── Strategy 2: price-level mean reversion ────────────────────────────────────
# Long when price is low (near 75), Short when price is high (near 125)
def make_reversion(low_thresh, high_thresh):
    state = {"pos": "FLAT"}
    def fn(i, closes, volumes):
        p = closes[i]
        if p <= low_thresh:
            state["pos"] = "LONG"
        elif p >= high_thresh:
            state["pos"] = "SHORT"
        return state["pos"]
    return fn

# ── Strategy 3: only trade near extremes, FLAT in the middle ─────────────────
def make_extremes_only(low_entry, low_exit, high_entry, high_exit):
    state = {"pos": "FLAT"}
    def fn(i, closes, volumes):
        p = closes[i]
        if p <= low_entry:
            state["pos"] = "LONG"
        elif p >= low_exit and state["pos"] == "LONG":
            state["pos"] = "FLAT"
        if p >= high_entry:
            state["pos"] = "SHORT"
        elif p <= high_exit and state["pos"] == "SHORT":
            state["pos"] = "FLAT"
        return state["pos"]
    return fn

# ── Strategy 4: 1-bar momentum but FLAT on volume spike bars ─────────────────
vol_mean = volumes.mean()
def s_momentum_no_spikes(i, closes, volumes):
    if i == 0: return "FLAT"
    if volumes[i] > 5 * vol_mean: return "FLAT"
    return "LONG" if closes[i] > closes[i-1] else "SHORT"


print("=== Infinity Stones strategy sweep ===\n")
print(f"{'Strategy':<45}  {'Return':>18}  {'Contribution':>14}")
print("-" * 85)

strategies = [
    ("FLAT (current)",                   lambda i,c,v: "FLAT"),
    ("1-bar momentum",                   s_momentum),
    ("1-bar momentum (skip vol spikes)", s_momentum_no_spikes),
]

# Price-level reversion sweeps
for lo in [76, 78, 80, 82, 85]:
    for hi in [115, 118, 120, 122, 124]:
        name = f"Reversion: LONG<={lo}, SHORT>={hi}"
        strategies.append((name, make_reversion(lo, hi)))

# Extremes-only
for lo_e, lo_x, hi_e, hi_x in [
    (78, 90, 120, 110),
    (80, 93, 120, 107),
    (78, 93, 122, 107),
    (76, 93, 124, 107),
    (80, 95, 118, 105),
]:
    name = f"Extremes: L<={lo_e}->FLAT@{lo_x}, S>={hi_e}->FLAT@{hi_x}"
    strategies.append((name, make_extremes_only(lo_e, lo_x, hi_e, hi_x)))

best_ret  = 0
best_name = ""
for name, fn in strategies:
    ret    = simulate(closes, fn)
    contrib = ret * 0.0001
    flag   = " <-- best" if ret > best_ret else ""
    if ret > best_ret:
        best_ret = ret; best_name = name
    print(f"{name:<45}  {ret:>17,.0f}%  {contrib:>13,.2f}{flag}")

print(f"\nBest: {best_name}  ->  {best_ret:,.0f}%  (composite contrib: {best_ret*0.0001:,.2f})")

# ── Show what prices the snap bars came FROM ──────────────────────────────────
print("\n=== Where do large up/down moves originate? ===")
returns = np.diff(closes) / closes[:-1] * 100
big_up   = [(i+1, closes[i], closes[i+1], returns[i]) for i in range(len(returns)) if returns[i] > 10]
big_down = [(i+1, closes[i], closes[i+1], returns[i]) for i in range(len(returns)) if returns[i] < -10]

print(f"\nBig UP moves (>10%):")
print(f"  {'Bar':>6}  {'From':>8}  {'To':>8}  {'Ret%':>8}")
for bar, frm, to, ret in big_up:
    print(f"  {bar:>6}  {frm:>8.4f}  {to:>8.4f}  {ret:>7.2f}%")

print(f"\nBig DOWN moves (<-10%):")
print(f"  {'Bar':>6}  {'From':>8}  {'To':>8}  {'Ret%':>8}")
for bar, frm, to, ret in big_down:
    print(f"  {bar:>6}  {frm:>8.4f}  {to:>8.4f}  {ret:>7.2f}%")
