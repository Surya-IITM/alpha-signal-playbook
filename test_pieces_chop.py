"""
Pieces of Eight — chop filter sweep.
Same logic as Solaris: if >=K direction flips in last W bars, hold position.
"""
import pandas as pd

DATASET_PATH     = "dataset_quantguildapp.csv"
ASSET            = "Pieces_Of_Eight"
STARTING_CAPITAL = 10_000.0


def load():
    raw = pd.read_csv(DATASET_PATH).sort_values("timestamp").reset_index(drop=True)
    return raw[f"{ASSET}_close"].tolist()


def simulate(closes, chop_w=None, chop_k=None):
    n = len(closes)
    cash, shares, position = STARTING_CAPITAL, 0.0, "FLAT"
    prev_val    = STARTING_CAPITAL
    dir_history = []
    prev_sig    = "FLAT"

    for i in range(n):
        price = closes[i]

        if i == 0:
            sig = "FLAT"
        else:
            bar_dir = "UP" if price > closes[i-1] else "DOWN"
            sig     = "LONG" if bar_dir == "UP" else "SHORT"

            if chop_w is not None and len(dir_history) >= chop_w:
                recent = dir_history[-chop_w:]
                flips  = sum(1 for a, b in zip(recent, recent[1:]) if a != b)
                if flips >= chop_k:
                    sig = prev_sig   # hold

            dir_history.append(bar_dir)
            prev_sig = sig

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


closes   = load()
baseline = simulate(closes)
print(f"Baseline (1-bar momentum): {baseline:,.0f}%\n")

print(f"=== Chop filter sweep ===")
print(f"{'W':>4} {'K':>4}  {'Return':>18}  {'vs Baseline':>16}")
print("-" * 50)

best_ret, best_wk = baseline, None
for w in [3, 4, 5, 6, 7, 8]:
    for k in range(2, w):
        ret  = simulate(closes, chop_w=w, chop_k=k)
        diff = ret - baseline
        flag = " <--" if ret > best_ret else ""
        if ret > best_ret:
            best_ret = ret; best_wk = (w, k)
        print(f"{w:>4} {k:>4}  {ret:>17,.0f}%  {diff:>+15,.0f}%{flag}")
    print()

print(f"\nBest: W={best_wk[0]}, K={best_wk[1]}  ->  {best_ret:,.0f}%  ({best_ret-baseline:+,.0f}% vs baseline)" if best_wk else "No improvement found.")
