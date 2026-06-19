"""
Solaris - test fast chop-exit trigger.

Base chop filter: W=5, K=3 (hold if >=3 flips in last 5 bars) -> 161480%

Fast exit: while in chop-hold mode, if the last C consecutive bars all moved
in the same direction, treat that as a clear trend and exit chop immediately.

C=1 means exit chop on any single bar (same as no chop filter on exit side).
C=2 means 2 consecutive same-direction bars needed to exit.
C=3 means 3 consecutive same-direction bars needed.
"""

import pandas as pd

DATASET_PATH     = "dataset_quantguildapp.csv"
ASSET            = "Solaris_Stardust"
STARTING_CAPITAL = 10_000.0
ATR_WINDOW       = 14

CHOP_W = 5
CHOP_K = 3


def load():
    raw = pd.read_csv(DATASET_PATH).sort_values("timestamp").reset_index(drop=True)
    return {
        "close": raw[f"{ASSET}_close"].tolist(),
        "high":  raw[f"{ASSET}_high"].tolist(),
        "low":   raw[f"{ASSET}_low"].tolist(),
    }


def simulate(data, chop_w, chop_k, trend_confirm):
    closes = data["close"]
    highs  = data["high"]
    lows   = data["low"]
    n = len(closes)

    cash, shares, position = STARTING_CAPITAL, 0.0, "FLAT"
    atr = None
    dir_history = []   # "UP" / "DOWN" per bar

    for i in range(n):
        price      = closes[i]
        prev_close = closes[i-1] if i > 0 else price
        high, low  = highs[i], lows[i]

        # Wilder ATR
        tr  = max(high - low, abs(high - prev_close), abs(low - prev_close))
        atr = tr if atr is None else (atr * (ATR_WINDOW - 1) + tr) / ATR_WINDOW

        if i == 0:
            sig = "FLAT"
        else:
            bar_dir = "UP" if price > prev_close else "DOWN"

            # 1-bar momentum base signal
            momentum_sig = "LONG" if bar_dir == "UP" else "SHORT"

            # Chop detection on PREVIOUS bars (append current dir AFTER check)
            in_chop = False
            if chop_w is not None and len(dir_history) >= chop_w:
                recent = dir_history[-chop_w:]
                flips  = sum(1 for a, b in zip(recent, recent[1:]) if a != b)
                in_chop = flips >= chop_k

            # Fast exit: even if in chop, override if last C bars (prev) all same direction
            trend_override = False
            if in_chop and trend_confirm > 0 and len(dir_history) >= trend_confirm:
                last_c = dir_history[-trend_confirm:]
                if len(set(last_c)) == 1:   # all same direction
                    trend_override = True

            if in_chop and not trend_override:
                sig = position if position != "FLAT" else "FLAT"  # hold
            else:
                sig = momentum_sig

            dir_history.append(bar_dir)   # append after check

        # Execute (mirrors backtester exactly)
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
baseline    = simulate(data, chop_w=None, chop_k=None, trend_confirm=0)
chop_only   = simulate(data, chop_w=CHOP_W, chop_k=CHOP_K, trend_confirm=0)

print(f"Baseline (pure 1-bar momentum):  {baseline:.0f}%")
print(f"Chop filter only (W=5,K=3):      {chop_only:.0f}%  ({chop_only-baseline:+.0f}%)\n")

print(f"=== Chop W={CHOP_W}, K={CHOP_K}  +  fast exit after C consecutive same-dir bars ===")
print(f"{'C':>4}  {'Return':>12}  {'vs chop-only':>13}  {'vs baseline':>12}")
print("-" * 48)

best_ret = chop_only
best_c   = None
for c in [1, 2, 3, 4, 5]:
    ret  = simulate(data, chop_w=CHOP_W, chop_k=CHOP_K, trend_confirm=c)
    d1   = ret - chop_only
    d2   = ret - baseline
    flag = " <-- best" if ret > best_ret else ""
    if ret > best_ret:
        best_ret = ret; best_c = c
    print(f"{c:>4}  {ret:>11.0f}%  {d1:>+12.0f}%  {d2:>+11.0f}%{flag}")

print()

# Also do a mini-sweep: vary W and K together with best exit C
if best_c:
    print(f"=== Best exit C={best_c}: sweep W/K combinations ===")
    print(f"{'W':>4} {'K':>4}  {'Return':>12}  {'vs baseline':>12}")
    print("-" * 40)
    for w in [3, 4, 5, 6]:
        for k in range(2, w):
            ret  = simulate(data, chop_w=w, chop_k=k, trend_confirm=best_c)
            diff = ret - baseline
            flag = " <-- best" if ret > best_ret else ""
            if ret > best_ret:
                best_ret = ret
            print(f"{w:>4} {k:>4}  {ret:>11.0f}%  {diff:>+11.0f}%{flag}")
    print()

print(f"=== Best overall: {best_ret:.0f}%  ({best_ret-baseline:+.0f}% vs baseline) ===")
