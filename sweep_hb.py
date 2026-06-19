import pandas as pd
import numpy as np

df = pd.read_csv('dataset_quantguildapp.csv')
prices = df['Heisenberg_Crystals_close'].values

def backtest(prices, w, mult, start=0, end=None):
    if end is None:
        end = len(prices)
    p = prices[start:end]
    CASH = 10000.0
    shares = 0
    position = 0
    trades = 0
    for i in range(len(p)):
        price = p[i]
        if i < w:
            continue
        window = p[max(0,i-w+1):i+1]
        sma = np.mean(window)
        std = np.std(window, ddof=0)
        if std == 0:
            continue
        upper = sma + mult * std
        lower = sma - mult * std
        if price > upper:
            new_pos = -1
        elif price < lower:
            new_pos = 1
        else:
            new_pos = position
        if new_pos != position:
            if position == 1:
                CASH += shares * price
                shares = 0
                trades += 1
            elif position == -1:
                CASH -= shares * price
                shares = 0
                trades += 1
            if new_pos == 1:
                qty = int(CASH // price)
                shares = qty
                CASH -= qty * price
                trades += 1
            elif new_pos == -1:
                qty = int(CASH // price)
                shares = qty
                CASH += qty * price
                trades += 1
            position = new_pos
    if position == 1:
        CASH += shares * p[-1]
    elif position == -1:
        CASH -= shares * p[-1]
    return (CASH / 10000.0 - 1) * 100, trades

ws = list(range(5, 26))
mults = [round(x * 0.05, 2) for x in range(6, 21)]

results = []
for w in ws:
    for m in mults:
        r, t = backtest(prices, w, m)
        r1, t1 = backtest(prices, w, m, 0, 2500)
        r2, t2 = backtest(prices, w, m, 2500, 5000)
        results.append((r, w, m, t, r1, t1, r2, t2))

results.sort(reverse=True)
print(f"{'Rank':<5} {'W':<5} {'Mult':<6} {'Full%':<14} {'H1%':<12} {'H2%':<12} {'Trades':<8}")
print('-'*63)
for i, (r, w, m, t, r1, t1, r2, t2) in enumerate(results[:20], 1):
    print(f"{i:<5} {w:<5} {m:<6} {r:<14.0f} {r1:<12.0f} {r2:<12.0f} {t:<8}")

# Stability analysis: for top configs, check neighbors
print("\n--- STABILITY ANALYSIS (top 10 configs, neighbor variance) ---")
print(f"{'W':<5} {'Mult':<6} {'Full%':<14} {'Neighbor_StdDev%':<18} {'Stable?'}")
print('-'*55)
result_dict = {(r[1], r[2]): r[0] for r in results}
for i, (r, w, m, t, r1, t1, r2, t2) in enumerate(results[:10], 1):
    neighbors = []
    for dw in [-1, 0, 1]:
        for dm in [-0.05, 0, 0.05]:
            nw = w + dw
            nm = round(m + dm, 2)
            if (nw, nm) in result_dict and not (dw == 0 and dm == 0):
                neighbors.append(result_dict[(nw, nm)])
    if neighbors:
        std_n = np.std(neighbors)
        stable = "YES" if std_n < 0.2 * abs(r) else "NO"
        print(f"{w:<5} {m:<6} {r:<14.0f} {std_n:<18.0f} {stable}")
