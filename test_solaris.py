"""
Solaris Stardust — loss and missed-profit analysis.
"""
import pandas as pd
import numpy as np

DATASET_PATH = "dataset_quantguildapp.csv"
ASSET        = "Solaris_Stardust"

df_verbose = pd.read_csv("verbose_full_20260406_121345.csv")
sol = df_verbose[df_verbose["dataset"] == ASSET].reset_index(drop=True)

raw = pd.read_csv(DATASET_PATH).sort_values("timestamp").reset_index(drop=True)
sol["high"] = raw[f"{ASSET}_high"].values
sol["low"]  = raw[f"{ASSET}_low"].values
sol["open"] = raw[f"{ASSET}_open"].values

print(f"=== Solaris Stardust — overview ===")
print(f"Total bars: {len(sol)}")
print(f"Final value: ${sol['total_value'].iloc[-1]:,.2f}")
ret = (sol['total_value'].iloc[-1] - 10000) / 10000 * 100
print(f"Return: {ret:,.0f}%\n")

# Position breakdown
pos_counts = sol['position'].value_counts()
print(f"Position breakdown: {dict(pos_counts)}\n")

# Daily PnL distribution
print(f"=== PnL distribution ===")
print(f"Positive bars: {(sol['daily_pnl'] > 0).sum()}")
print(f"Negative bars: {(sol['daily_pnl'] < 0).sum()}")
print(f"Zero bars:     {(sol['daily_pnl'] == 0).sum()}")
print(f"Avg win:  ${sol[sol['daily_pnl'] > 0]['daily_pnl'].mean():,.2f}")
print(f"Avg loss: ${sol[sol['daily_pnl'] < 0]['daily_pnl'].mean():,.2f}\n")

# Worst losses
print("=== 15 worst loss bars ===")
worst = sol.nsmallest(15, 'daily_pnl')[['timestamp','signal','position','price','daily_pnl','total_value']]
print(worst.to_string())
print()

# Where are we going FLAT (missing profit)?
flat_bars = sol[sol['position'] == 'FLAT']
print(f"=== FLAT bars: {len(flat_bars)} ===")
print(flat_bars[['timestamp','signal','position','price','daily_pnl']].to_string())
print()

# Whipsaw analysis: how many single-bar reversals (flip then flip back next bar)?
prev_pos = sol['position'].shift(1)
next_pos = sol['position'].shift(-1)
whipsaws = sol[(sol['position'] != prev_pos) & (sol['position'] != next_pos) & (sol['position'] != 'FLAT')]
print(f"=== Whipsaw bars (position held for only 1 bar): {len(whipsaws)} ===")
if len(whipsaws) > 0:
    print(whipsaws[['timestamp','signal','position','price','daily_pnl']].head(20).to_string())
print()

# How much PnL is lost on position-change bars (entry bars)?
entry_mask = sol['position'] != sol['position'].shift(1).fillna('FLAT')
entry_bars = sol[entry_mask]
print(f"=== Entry bars: {len(entry_bars)} ===")
print(f"PnL on entry bars:     ${entry_bars['daily_pnl'].sum():,.2f}")
print(f"PnL on non-entry bars: ${sol[~entry_mask]['daily_pnl'].sum():,.2f}")
print()

# Look at context around biggest losses
print("=== Context around top 5 losses ===")
for idx in sol.nsmallest(5, 'daily_pnl').index:
    bar = int(sol.loc[idx, 'timestamp'])
    print(f"\n--- Around bar {bar} ---")
    window = sol.iloc[max(0,idx-4):idx+5][['timestamp','signal','position','price','daily_pnl']]
    print(window.to_string())
