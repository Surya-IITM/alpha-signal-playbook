"""
Check if Maestro signals have predictive power for Compound V next-bar returns.
Also tests whether adding Maestro signals to the WMA crossover improves returns.
"""
import math
import pandas as pd
import numpy as np

DATASET_PATH     = "dataset_quantguildapp.csv"
ASSET            = "Compound_V_Vials"
FAST             = 3
SLOW             = 5
STARTING_CAPITAL = 10_000.0
MAESTROS         = ["Ace", "King", "Queen", "Jack", "Black_Joker", "Red_Joker"]


def make_weights(n):
    w = [math.exp(-1 + i / (n - 1)) if n > 1 else 1.0 for i in range(n)]
    return w, sum(w)

_wf, _wf_sum = make_weights(FAST)
_ws, _ws_sum = make_weights(SLOW)

def wma(prices, weights, w_sum):
    return sum(wi * p for wi, p in zip(weights, prices[-len(weights):])) / w_sum


# ── 1. Correlation analysis ───────────────────────────────────────────────────
df = pd.read_csv(DATASET_PATH).sort_values("timestamp").reset_index(drop=True)
close = df[f"{ASSET}_close"]
df["next_ret"] = close.pct_change().shift(-1) * 100

print("=== Maestro signal vs Compound V next-bar return ===\n")
print(f"{'Signal':<12} {'Val':>4} {'N':>5}  {'Avg next ret':>13}  {'Hit%>0':>7}  {'Avg when signal active':>22}")
print("-" * 70)

interesting = []
for col in MAESTROS:
    for val in [-1, 1]:   # skip 0 (inactive)
        mask = df[col] == val
        subset = df.loc[mask, "next_ret"].dropna()
        if len(subset) == 0:
            continue
        avg = subset.mean()
        hit = (subset > 0).mean() * 100
        flag = " ◄" if abs(avg) > 1.0 else ""
        print(f"{col:<12} {val:>4} {len(subset):>5}  {avg:>12.3f}%  {hit:>6.1f}%{flag}")
        if abs(avg) > 1.0:
            interesting.append((col, val, avg))
print()

# Also check unconditional baseline
base = df["next_ret"].dropna()
print(f"Unconditional avg next-bar return: {base.mean():.4f}%  hit%: {(base>0).mean()*100:.1f}%\n")


# ── 2. Check signals around the known big reversal bars ────────────────────────
print("=== Maestro state at big reversal bars ===\n")
big_reversals = [4288, 4122, 4317, 4965, 4859]
print(f"{'Bar':>5}  " + "  ".join(f"{m[:8]:>8}" for m in MAESTROS))
print("-" * 65)
for bar in big_reversals:
    if bar < len(df):
        row = df.iloc[bar - 1]   # signal from PREVIOUS bar (what we'd act on)
        vals = [str(int(row[m])) for m in MAESTROS]
        print(f"{bar:>5}  " + "  ".join(f"{v:>8}" for v in vals))
print()


# ── 3. Simulate WMA + Maestro override ────────────────────────────────────────
def simulate(rows, use_maestro=False, maestro_col=None, maestro_val=None, override_sig=None):
    closes = rows[f"{ASSET}_close"].tolist()
    n      = len(closes)
    cash, shares, position = STARTING_CAPITAL, 0.0, "FLAT"
    prev_val = STARTING_CAPITAL

    for i in range(n):
        price = closes[i]

        if i >= SLOW - 1:
            fast = wma(closes[:i+1], _wf, _wf_sum)
            slow = wma(closes[:i+1], _ws, _ws_sum)
            sig = "LONG" if fast > slow else "SHORT"
        else:
            sig = "FLAT"

        # Maestro override: if signal present on THIS bar, override WMA
        if use_maestro and maestro_col:
            mval = rows[maestro_col].iloc[i]
            if mval == maestro_val:
                sig = override_sig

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


baseline = simulate(df)
print(f"Baseline (WMA only): {baseline:.0f}%\n")

if interesting:
    print("=== Testing Maestro overrides for signals with |avg| > 1% ===\n")
    print(f"{'Signal':<12} {'Val':>4} {'Override':>8}  {'Return':>10}  {'vs Base':>10}")
    print("-" * 52)
    for col, val, avg in interesting:
        override = "SHORT" if avg < 0 else "LONG"
        ret = simulate(df, use_maestro=True, maestro_col=col,
                       maestro_val=val, override_sig=override)
        diff = ret - baseline
        print(f"{col:<12} {val:>4} {override:>8}  {ret:>9.0f}%  {diff:>+9.0f}%")
else:
    print("No Maestro signal has |avg next-bar return| > 1% — signals not predictive for Compound V.")
