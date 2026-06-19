"""
Valyrian Steel — comprehensive strategy sweep.
Autocorrelation: lag1=+0.064, lag2=+0.057, lag3=+0.043 (weak positive, near-random)
Price has enormous regime swings (993->1563->324->900+)

Tests:
  1. WMA crossover parameter sweep (current approach)
  2. 1-bar momentum
  3. Chop filter on top of 1-bar momentum
  4. N-bar breakout (go long on N-bar high, short on N-bar low)
  5. WMA + chop filter
"""
import math
import pandas as pd

DATASET_PATH     = "dataset_quantguildapp.csv"
ASSET            = "Valyrian_Steel"
STARTING_CAPITAL = 10_000.0

raw    = pd.read_csv(DATASET_PATH).sort_values("timestamp").reset_index(drop=True)
closes = raw[f"{ASSET}_close"].tolist()
highs  = raw[f"{ASSET}_high"].tolist()
lows   = raw[f"{ASSET}_low"].tolist()


def make_weights(n):
    w = [math.exp(-1 + i / (n - 1)) if n > 1 else 1.0 for i in range(n)]
    return w, sum(w)


def execute(closes, signals):
    """Run backtester given pre-computed signal list."""
    n = len(closes)
    cash, shares, position = STARTING_CAPITAL, 0.0, "FLAT"
    for i in range(n):
        price = closes[i]
        sig   = signals[i]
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


# ── signal generators ─────────────────────────────────────────────────────────
def sig_wma(closes, fast, slow):
    wf, wfs = make_weights(fast)
    ws, wss = make_weights(slow)
    sigs = []
    for i in range(len(closes)):
        if i < slow - 1:
            sigs.append("FLAT")
        else:
            mf = sum(w*p for w,p in zip(wf, closes[i-fast+1:i+1])) / wfs
            ms = sum(w*p for w,p in zip(ws, closes[i-slow+1:i+1])) / wss
            sigs.append("LONG" if mf > ms else "SHORT")
    return sigs


def sig_momentum(closes):
    sigs = ["FLAT"]
    for i in range(1, len(closes)):
        sigs.append("LONG" if closes[i] > closes[i-1] else "SHORT")
    return sigs


def sig_breakout(closes, highs, lows, n):
    """Go LONG if close = N-bar high, SHORT if close = N-bar low."""
    sigs = []
    for i in range(len(closes)):
        if i < n:
            sigs.append("FLAT")
        else:
            window_h = highs[i-n:i]
            window_l = lows[i-n:i]
            if closes[i] >= max(window_h):
                sigs.append("LONG")
            elif closes[i] <= min(window_l):
                sigs.append("SHORT")
            else:
                sigs.append(sigs[-1] if sigs else "FLAT")  # hold
    return sigs


def apply_chop(base_sigs, closes, chop_w, chop_k):
    dirs = []
    out  = []
    prev = "FLAT"
    for i, sig in enumerate(base_sigs):
        if i == 0:
            dirs.append("UP")
            out.append(sig)
            prev = sig
            continue
        bar_dir = "UP" if closes[i] > closes[i-1] else "DOWN"
        if len(dirs) >= chop_w:
            recent = dirs[-chop_w:]
            flips  = sum(1 for a,b in zip(recent, recent[1:]) if a != b)
            if flips >= chop_k:
                sig = prev
        out.append(sig)
        prev = sig
        dirs.append(bar_dir)
    return out


baseline = execute(closes, sig_wma(closes, 2, 7))
print(f"Baseline WMA(2,7): {baseline:,.0f}%\n")

best_ret  = 0
best_desc = ""

results = []

# ── 1. WMA sweep ──────────────────────────────────────────────────────────────
print("=== WMA crossover sweep ===")
print(f"{'F':>4} {'S':>4}  {'Return':>12}  {'vs Base':>10}")
print("-" * 38)
for fast in range(2, 8):
    for slow in range(fast+1, 16):
        ret  = execute(closes, sig_wma(closes, fast, slow))
        diff = ret - baseline
        flag = " <--" if ret > best_ret else ""
        if ret > best_ret: best_ret = ret; best_desc = f"WMA({fast},{slow})"
        results.append(("WMA", fast, slow, ret))
        if abs(diff) > 500 or ret > baseline:
            print(f"{fast:>4} {slow:>4}  {ret:>11,.0f}%  {diff:>+9,.0f}%{flag}")
print()

# ── 2. 1-bar momentum ─────────────────────────────────────────────────────────
ret = execute(closes, sig_momentum(closes))
diff = ret - baseline
flag = " <--" if ret > best_ret else ""
if ret > best_ret: best_ret = ret; best_desc = "1-bar momentum"
print(f"1-bar momentum:     {ret:>12,.0f}%  {diff:>+9,.0f}%{flag}\n")

# ── 3. Breakout sweep ─────────────────────────────────────────────────────────
print("=== N-bar breakout sweep ===")
print(f"{'N':>4}  {'Return':>12}  {'vs Base':>10}")
print("-" * 32)
for n in [3, 5, 7, 10, 14, 20, 30, 50]:
    ret  = execute(closes, sig_breakout(closes, highs, lows, n))
    diff = ret - baseline
    flag = " <--" if ret > best_ret else ""
    if ret > best_ret: best_ret = ret; best_desc = f"Breakout({n})"
    print(f"{n:>4}  {ret:>11,.0f}%  {diff:>+9,.0f}%{flag}")
print()

# ── 4. Chop filter on 1-bar momentum ─────────────────────────────────────────
print("=== Chop filter on 1-bar momentum ===")
print(f"{'W':>4} {'K':>4}  {'Return':>12}  {'vs Base':>10}")
print("-" * 38)
mom = sig_momentum(closes)
for w in [3, 4, 5, 6, 7]:
    for k in range(2, w):
        ret  = execute(closes, apply_chop(mom, closes, w, k))
        diff = ret - baseline
        flag = " <--" if ret > best_ret else ""
        if ret > best_ret: best_ret = ret; best_desc = f"Momentum+Chop(W={w},K={k})"
        if ret > baseline or abs(diff) > 500:
            print(f"{w:>4} {k:>4}  {ret:>11,.0f}%  {diff:>+9,.0f}%{flag}")
print()

# ── 5. Chop filter on best WMA ────────────────────────────────────────────────
print("=== Chop filter on WMA(2,7) ===")
wma27 = sig_wma(closes, 2, 7)
for w in [3, 4, 5, 6, 7]:
    for k in range(2, w):
        ret  = execute(closes, apply_chop(wma27, closes, w, k))
        diff = ret - baseline
        flag = " <--" if ret > best_ret else ""
        if ret > best_ret: best_ret = ret; best_desc = f"WMA(2,7)+Chop(W={w},K={k})"
        if ret > baseline or abs(diff) > 500:
            print(f"W={w},K={k}  {ret:>11,.0f}%  {diff:>+9,.0f}%{flag}")
print()

print(f"=== Best overall: {best_desc}  ->  {best_ret:,.0f}%  ({best_ret-baseline:+,.0f}% vs WMA(2,7)) ===")
