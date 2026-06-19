"""
Deep dive into what's achievable without Valyrian, and specifically
what Infinity Stones looks like - we've been leaving it at 0%.
"""
import pandas as pd
import numpy as np

DATASET_PATH = "dataset_quantguildapp.csv"
ASSETS = [
    ("Heisenberg_Crystals", 0.20),
    ("Pieces_Of_Eight",     0.008),
    ("Compound_V_Vials",    0.25),
    ("Solaris_Stardust",    0.50),
    ("Infinity_Stones",     0.0001),
]
CURRENT = {
    "Heisenberg_Crystals": 346821,
    "Pieces_Of_Eight":     13272461,
    "Compound_V_Vials":    42242,
    "Solaris_Stardust":    161480,
    "Infinity_Stones":     0,
}

df = pd.read_csv(DATASET_PATH).sort_values("timestamp").reset_index(drop=True)

# ── 1. What composite is achievable without Valyrian ─────────────────────────
print("=== Max composite WITHOUT Valyrian (all others at theoretical perfect) ===\n")
total_perfect = 0
for name, w in ASSETS:
    close = df[f"{name}_close"].values
    capital = 10_000.0
    for i in range(1, len(close)):
        move = abs(close[i] - close[i-1]) / close[i-1]
        capital *= (1 + move)
    ret = (capital - 10_000) / 10_000 * 100
    contrib = ret * w
    total_perfect += contrib
    print(f"  {name:<25}  perfect={ret:>25,.0f}%  contrib={contrib:>20,.0f}")

valyrian_current = 10277 * 0.5
print(f"\n  {'Valyrian_Steel (current)':<25}  current={10277:>25,.0f}%  contrib={valyrian_current:>20,.0f}")
print(f"\n  {'TOTAL':>25}  {total_perfect + valyrian_current:>47,.0f}")
print(f"\n  Leaderboard target: ~5,000,000,000")
print(f"  Achievable (non-Valyrian perfect + Valyrian current): {total_perfect + valyrian_current:,.0f}")

# ── 2. Infinity Stones deep dive ──────────────────────────────────────────────
print("\n\n=== Infinity Stones — what does it actually look like? ===\n")
inf_close  = df["Infinity_Stones_close"].values
inf_vol    = df["Infinity_Stones_volume"].values
inf_high   = df["Infinity_Stones_high"].values
inf_low    = df["Infinity_Stones_low"].values
inf_open   = df["Infinity_Stones_open"].values

# Basic stats
print(f"Price range:   {inf_close.min():.4f}  to  {inf_close.max():.4f}")
print(f"Price mean:    {inf_close.mean():.4f}")
print(f"Price std:     {inf_close.std():.4f}")
print(f"Volume range:  {inf_vol.min():.2f}  to  {inf_vol.max():.2f}")
print(f"Volume mean:   {inf_vol.mean():.2f}")
print(f"Volume std:    {inf_vol.std():.2f}")

# Bar returns
returns = np.diff(inf_close) / inf_close[:-1] * 100
print(f"\nBar return stats:")
print(f"  Mean:   {returns.mean():.4f}%")
print(f"  Std:    {returns.std():.4f}%")
print(f"  Min:    {returns.min():.4f}%")
print(f"  Max:    {returns.max():.4f}%")
print(f"  >1%:    {(returns > 1).sum()} bars")
print(f"  >5%:    {(returns > 5).sum()} bars")
print(f"  >10%:   {(returns > 10).sum()} bars")
print(f"  <-1%:   {(returns < -1).sum()} bars")
print(f"  <-5%:   {(returns < -5).sum()} bars")
print(f"  <-10%:  {(returns < -10).sum()} bars")

# Volume spike detection
vol_mean = inf_vol.mean()
vol_std  = inf_vol.std()
print(f"\nVolume spike bars (>5x mean):")
spikes = [(i, inf_vol[i], returns[i-1] if i > 0 else 0, inf_close[i])
          for i in range(len(inf_vol)) if inf_vol[i] > 5 * vol_mean]
print(f"  Count: {len(spikes)}")
if spikes:
    print(f"  {'Bar':>6}  {'Volume':>12}  {'Bar return%':>12}  {'Price':>10}")
    for bar, vol, ret, price in spikes[:30]:
        print(f"  {bar:>6}  {vol:>12.2f}  {ret:>11.4f}%  {price:>10.4f}")

# Bars where price moves significantly
print(f"\nLargest single-bar moves in Infinity Stones:")
big_moves = sorted(enumerate(returns), key=lambda x: abs(x[1]), reverse=True)[:20]
print(f"  {'Bar':>6}  {'Return%':>12}  {'Volume':>12}  {'Price':>10}")
for i, ret in big_moves:
    bar = i + 1
    print(f"  {bar:>6}  {ret:>11.4f}%  {inf_vol[bar]:>12.2f}  {inf_close[bar]:>10.4f}")
