"""
Gap analysis: where is the composite headroom, and are Maestro signals
predictive for any asset we haven't fully exploited?
"""
import pandas as pd
import numpy as np

DATASET_PATH = "dataset_quantguildapp.csv"
MAESTROS     = ["Ace", "King", "Queen", "Jack", "Black_Joker", "Red_Joker"]

ASSETS = [
    ("Heisenberg_Crystals", 0.20),
    ("Pieces_Of_Eight",     0.008),
    ("Compound_V_Vials",    0.25),
    ("Solaris_Stardust",    0.50),
    ("Valyrian_Steel",      0.50),
    ("Infinity_Stones",     0.0001),
]

CURRENT_RETURNS = {
    "Heisenberg_Crystals": 346821,
    "Pieces_Of_Eight":     13272460,
    "Compound_V_Vials":    42242,
    "Solaris_Stardust":    161480,
    "Valyrian_Steel":      10277,
    "Infinity_Stones":     0,
}

df = pd.read_csv(DATASET_PATH).sort_values("timestamp").reset_index(drop=True)

# ── 1. Composite breakdown and headroom ───────────────────────────────────────
print("=== Composite breakdown ===\n")
print(f"{'Asset':<25} {'Weight':>7} {'Return%':>12} {'Contribution':>13} {'Share':>7}")
print("-" * 68)

composite = 0
contribs  = {}
for name, w in ASSETS:
    ret    = CURRENT_RETURNS[name]
    contrib = ret * w
    composite += contrib
    contribs[name] = contrib

for name, w in ASSETS:
    ret    = CURRENT_RETURNS[name]
    contrib = contribs[name]
    share  = contrib / composite * 100
    print(f"{name:<25} {w:>7.4f} {ret:>12,.0f}% {contrib:>13,.0f}  {share:>6.1f}%")

print(f"\n{'Composite':>25} {'':>7} {'':>12}  {composite:>13,.0f}")
print(f"\nLeaderboard top (est): ~5,000,000,000%")
print(f"Gap multiplier: ~{5_000_000_000/composite:.0f}x\n")

# ── 2. What return per asset needed for 5B composite ─────────────────────────
TARGET = 5_000_000_000
print("=== What each asset needs to hit 5B composite (others fixed) ===\n")
for name, w in ASSETS:
    if w == 0:
        print(f"{name:<25}  weight=0, irrelevant")
        continue
    others = sum(CURRENT_RETURNS[n] * ww for n, ww in ASSETS if n != name)
    needed = (TARGET - others) / w
    current = CURRENT_RETURNS[name]
    mult = f"{needed/current:.0f}x" if current > 0 else "N/A"
    print(f"{name:<25}  needs {needed:>20,.0f}%  (currently {current:>12,.0f}%,  {mult})")

# ── 3. Theoretical max return (predict every bar correctly) ───────────────────
print("\n=== Theoretical max return (perfect direction prediction) ===\n")
for name, w in ASSETS:
    close = df[f"{name}_close"].values
    # Sum of all |bar returns| compounded
    capital = 10_000.0
    for i in range(1, len(close)):
        move = abs(close[i] - close[i-1]) / close[i-1]
        capital *= (1 + move)
    ret = (capital - 10_000) / 10_000 * 100
    contrib = ret * w
    print(f"{name:<25}  perfect={ret:>20,.0f}%  contrib={contrib:>15,.0f}  (weight={w})")

# ── 4. Maestro signal predictive power across ALL assets ─────────────────────
print("\n=== Maestro signal predictive power for each asset ===")
print("(showing signals with |avg next-bar return| > 0.5%)\n")

found_any = False
results = []
for name, w in ASSETS:
    close = df[f"{name}_close"]
    next_ret = close.pct_change().shift(-1) * 100
    for col in MAESTROS:
        for val in [-1, 1]:
            mask   = df[col] == val
            subset = next_ret[mask].dropna()
            if len(subset) < 10:
                continue
            avg  = subset.mean()
            hit  = (subset > 0).mean() * 100
            base = next_ret.dropna().mean()
            edge = avg - base
            if abs(edge) > 0.5:
                results.append((abs(edge), name, w, col, val, len(subset), avg, hit, edge))
                found_any = True

results.sort(reverse=True)
if found_any:
    print(f"{'Asset':<25} {'Signal':<12} {'Val':>4} {'N':>5}  {'Avg ret':>9}  {'Hit%':>6}  {'Edge':>8}")
    print("-" * 76)
    for _, name, w, col, val, n, avg, hit, edge in results:
        print(f"{name:<25} {col:<12} {val:>4} {n:>5}  {avg:>8.3f}%  {hit:>5.1f}%  {edge:>+7.3f}%")
else:
    print("No Maestro signal has >0.5% edge on any asset.")
