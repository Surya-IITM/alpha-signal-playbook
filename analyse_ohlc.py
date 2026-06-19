"""
analyse_ohlc.py
Comprehensive OHLC signal analysis for the Quant Guild synthetic asset competition.
Focus assets: Compound_V_Vials (weight 0.25), Solaris_Stardust (weight 0.50)
"""

import pandas as pd
import numpy as np

# ── helpers ──────────────────────────────────────────────────────────────────

ASSETS = [
    "Compound_V_Vials",
    "Heisenberg_Crystals",
    "Pieces_Of_Eight",
    "Solaris_Stardust",
    "Valyrian_Steel",
    "Infinity_Stones",
]

FOCUS = {"Compound_V_Vials", "Solaris_Stardust"}

STRONG_THRESH = 0.55
MIN_SAMPLES   = 200


def flag(acc, n, label=""):
    tag = ""
    if n >= MIN_SAMPLES and acc > STRONG_THRESH:
        tag = "  *** STRONG SIGNAL ***"
    elif n >= MIN_SAMPLES and acc < (1 - STRONG_THRESH):
        tag = "  *** STRONG SIGNAL (FADE) ***"
    return f"{label:55s}  acc={acc:.1%}  n={n:5d}{tag}"


def pct_up(series):
    """Fraction of True values, ignoring NaN."""
    s = series.dropna()
    return s.mean(), len(s)


def backtest(closes, signals, capital=10_000):
    cash, shares, pos = capital, 0.0, "FLAT"
    for i in range(len(closes)):
        price = closes[i]
        sig   = signals[i]
        if sig == "LONG":
            if pos == "FLAT":
                qty = cash // price
                shares = qty; cash -= qty * price; pos = "LONG"
            elif pos == "SHORT":
                cash -= shares * price; shares = 0
                qty = cash // price
                shares = qty; cash -= qty * price; pos = "LONG"
        elif sig == "SHORT":
            if pos == "FLAT":
                qty = cash // price
                shares = qty; cash += qty * price; pos = "SHORT"
            elif pos == "LONG":
                cash += shares * price; shares = 0
                qty = cash // price
                shares += qty; cash += qty * price; pos = "SHORT"
    if pos == "LONG":
        value = cash + shares * closes[-1]
    elif pos == "SHORT":
        value = cash - shares * closes[-1]
    else:
        value = cash
    return (value - capital) / capital * 100


def section(title):
    print()
    print("=" * 80)
    print(f"  {title}")
    print("=" * 80)


# ── load data ─────────────────────────────────────────────────────────────────

df = pd.read_csv(
    r"C:\Users\HP\OneDrive\Desktop\Quant Finance\Quant Guild\dataset_quantguildapp.csv"
)
print(f"Loaded {len(df)} bars, {len(df.columns)} columns.\n")

# ── per-asset analysis ────────────────────────────────────────────────────────

strong_signals = []   # collect (asset, description, accuracy, n, direction) for backtesting

for asset in ASSETS:
    O = df[f"{asset}_open"].values.astype(float)
    H = df[f"{asset}_high"].values.astype(float)
    L = df[f"{asset}_low"].values.astype(float)
    C = df[f"{asset}_close"].values.astype(float)

    focus_tag = " [FOCUS]" if asset in FOCUS else ""
    section(f"{asset}{focus_tag}")

    # derived series
    bar_up      = C > O                              # intrabar up
    bar_up_s    = pd.Series(bar_up)

    _nbu = (C > O).astype(float)
    _nbu_rolled = np.roll(_nbu, -1); _nbu_rolled[-1] = np.nan
    next_bar_up = pd.Series(_nbu_rolled)

    _c2c = (np.diff(C, prepend=C[0]) > 0).astype(float)
    _c2c_rolled = np.roll(_c2c, -1); _c2c_rolled[-1] = np.nan
    next_c2c_up = pd.Series(_c2c_rolled)

    prev_close  = pd.Series(np.roll(C, 1))
    prev_close.iloc[0] = np.nan

    gap_up   = pd.Series(O) > prev_close            # open > prev close
    gap_down = pd.Series(O) < prev_close

    close_s  = pd.Series(C)
    open_s   = pd.Series(O)
    high_s   = pd.Series(H)
    low_s    = pd.Series(L)

    # bar position 0-1
    hl_range = H - L
    bar_pos  = np.where(hl_range > 0, (C - L) / hl_range, 0.5)
    bar_pos_s = pd.Series(bar_pos)

    # body size
    body = np.abs(C - O) / np.where(O > 0, O, 1)
    body_s = pd.Series(body)

    # ── 1. INTRABAR DIRECTION SIGNAL ─────────────────────────────────────────
    print("\n--- 1. Intrabar Direction Signal ---")

    # A) bar_up → next bar up
    mask_A = bar_up_s == True
    acc, n = pct_up(next_bar_up[mask_A])
    print(flag(acc, n, "  P(next_bar_up  | this_bar_up)"))
    if n >= MIN_SAMPLES and (acc > STRONG_THRESH or acc < 1 - STRONG_THRESH):
        strong_signals.append((asset, "intrabar_up->next_bar_up", acc, n,
                                "LONG" if acc > STRONG_THRESH else "SHORT", mask_A))

    mask_B = bar_up_s == False
    acc2, n2 = pct_up(next_bar_up[mask_B])
    print(flag(acc2, n2, "  P(next_bar_up  | this_bar_down)"))
    if n2 >= MIN_SAMPLES and (acc2 > STRONG_THRESH or acc2 < 1 - STRONG_THRESH):
        strong_signals.append((asset, "intrabar_down->next_bar_up", acc2, n2,
                                "LONG" if acc2 > STRONG_THRESH else "SHORT", mask_B))

    # B) bar_up → next close > this close
    acc3, n3 = pct_up(next_c2c_up[mask_A])
    print(flag(acc3, n3, "  P(next_c2c_up  | this_bar_up)"))
    acc4, n4 = pct_up(next_c2c_up[mask_B])
    print(flag(acc4, n4, "  P(next_c2c_up  | this_bar_down)"))

    # C) baseline: close-to-close autocorrelation
    c2c = pd.Series(C).diff()
    lag1_autocorr = c2c.autocorr(lag=1)
    print(f"  Lag-1 c2c autocorr: {lag1_autocorr:+.4f}")

    # ── 2. GAP SIGNAL ────────────────────────────────────────────────────────
    print("\n--- 2. Gap Signal ---")

    # P(close > open | gap_up)
    close_gt_open = close_s > open_s

    acc_gu, n_gu = pct_up(close_gt_open[gap_up & gap_up.notna()])
    print(flag(acc_gu, n_gu, "  P(close>open | gap_up)"))
    if n_gu >= MIN_SAMPLES and (acc_gu > STRONG_THRESH or acc_gu < 1 - STRONG_THRESH):
        strong_signals.append((asset, "gap_up->close>open", acc_gu, n_gu,
                                "LONG" if acc_gu > STRONG_THRESH else "SHORT",
                                gap_up & gap_up.notna()))

    acc_gd, n_gd = pct_up(close_gt_open[gap_down & gap_down.notna()])
    print(flag(acc_gd, n_gd, "  P(close>open | gap_down)"))
    if n_gd >= MIN_SAMPLES and (acc_gd > STRONG_THRESH or acc_gd < 1 - STRONG_THRESH):
        strong_signals.append((asset, "gap_down->close>open", acc_gd, n_gd,
                                "LONG" if acc_gd > STRONG_THRESH else "SHORT",
                                gap_down & gap_down.notna()))

    # Also: does gap direction predict next bar return?
    acc_gunc, n_gunc = pct_up(next_c2c_up[gap_up & gap_up.notna()])
    print(flag(acc_gunc, n_gunc, "  P(next_c2c_up | gap_up)"))
    acc_gdnc, n_gdnc = pct_up(next_c2c_up[gap_down & gap_down.notna()])
    print(flag(acc_gdnc, n_gdnc, "  P(next_c2c_up | gap_down)"))

    # ── 3. BAR RANGE POSITION (quintiles) ────────────────────────────────────
    print("\n--- 3. Bar Range Position (quintiles -> next bar return) ---")

    # next_return: close[i+1]/close[i] - 1
    next_ret = pd.Series(np.roll(C / np.roll(C, 1) - 1, -1))
    next_ret.iloc[0]  = np.nan
    next_ret.iloc[-1] = np.nan

    # Also boolean version: next bar up
    quintile_labels = ["Q1(low)", "Q2", "Q3", "Q4", "Q5(high)"]
    try:
        quintiles = pd.qcut(bar_pos_s, 5, labels=quintile_labels)
        for ql in quintile_labels:
            mask_q = quintiles == ql
            acc_q, n_q = pct_up(next_bar_up[mask_q])
            mean_ret = next_ret[mask_q].mean()
            print(flag(acc_q, n_q, f"  bar_pos {ql}: P(next_bar_up)") +
                  f"  mean_next_ret={mean_ret:+.4%}")
            if n_q >= MIN_SAMPLES and (acc_q > STRONG_THRESH or acc_q < 1 - STRONG_THRESH):
                strong_signals.append((asset, f"bar_pos_{ql}->next_bar_up", acc_q, n_q,
                                        "LONG" if acc_q > STRONG_THRESH else "SHORT", mask_q))
    except Exception as e:
        print(f"  Quintile error: {e}")

    # ── 4. HIGH / LOW TOUCH SIGNALS ──────────────────────────────────────────
    print("\n--- 4. High/Low Touch Signals ---")

    tol = 0.001  # 0.1%
    near_high = (H - C) / np.where(H > 0, H, 1) <= tol
    near_low  = (C - L) / np.where(H > 0, H, 1) <= tol

    near_high_s = pd.Series(near_high)
    near_low_s  = pd.Series(near_low)

    acc_nh, n_nh = pct_up(next_bar_up[near_high_s])
    print(flag(acc_nh, n_nh, "  P(next_bar_up | close near HIGH)"))
    if n_nh >= MIN_SAMPLES and (acc_nh > STRONG_THRESH or acc_nh < 1 - STRONG_THRESH):
        strong_signals.append((asset, "near_high->next_bar_up", acc_nh, n_nh,
                                "LONG" if acc_nh > STRONG_THRESH else "SHORT", near_high_s))

    acc_nl, n_nl = pct_up(next_bar_up[near_low_s])
    print(flag(acc_nl, n_nl, "  P(next_bar_up | close near LOW)"))
    if n_nl >= MIN_SAMPLES and (acc_nl > STRONG_THRESH or acc_nl < 1 - STRONG_THRESH):
        strong_signals.append((asset, "near_low->next_bar_up", acc_nl, n_nl,
                                "LONG" if acc_nl > STRONG_THRESH else "SHORT", near_low_s))

    # mean next return
    mean_nh = next_ret[near_high_s].mean()
    mean_nl = next_ret[near_low_s].mean()
    print(f"  Mean next_ret | near HIGH: {mean_nh:+.4%}  | near LOW: {mean_nl:+.4%}")

    # ── 5. BODY SIZE SIGNAL ───────────────────────────────────────────────────
    print("\n--- 5. Body Size Signal ---")

    large_body = body_s > 0.005   # >0.5%
    small_body = body_s < 0.001   # <0.1% (doji)

    acc_lb, n_lb = pct_up(next_bar_up[large_body])
    print(flag(acc_lb, n_lb, "  P(next_bar_up | large_body >0.5%)"))

    acc_sb, n_sb = pct_up(next_bar_up[small_body])
    print(flag(acc_sb, n_sb, "  P(next_bar_up | small_body/doji <0.1%)"))

    # large body up vs down
    large_up   = large_body & bar_up_s
    large_down = large_body & (~bar_up_s)

    acc_lbu, n_lbu = pct_up(next_bar_up[large_up])
    print(flag(acc_lbu, n_lbu, "  P(next_bar_up | large body + bar UP)"))
    if n_lbu >= MIN_SAMPLES and (acc_lbu > STRONG_THRESH or acc_lbu < 1 - STRONG_THRESH):
        strong_signals.append((asset, "large_body_up->next_bar_up", acc_lbu, n_lbu,
                                "LONG" if acc_lbu > STRONG_THRESH else "SHORT", large_up))

    acc_lbd, n_lbd = pct_up(next_bar_up[large_down])
    print(flag(acc_lbd, n_lbd, "  P(next_bar_up | large body + bar DOWN)"))
    if n_lbd >= MIN_SAMPLES and (acc_lbd > STRONG_THRESH or acc_lbd < 1 - STRONG_THRESH):
        strong_signals.append((asset, "large_body_dn->next_bar_up", acc_lbd, n_lbd,
                                "LONG" if acc_lbd > STRONG_THRESH else "SHORT", large_down))

    # ── 6a. EXTENDED: consecutive bar direction ───────────────────────────────
    print("\n--- 6a. Consecutive Bar Streaks ---")
    prev_bar_up = bar_up_s.shift(1)
    two_up   = bar_up_s & (prev_bar_up == True)
    two_down = (~bar_up_s) & (prev_bar_up == False)

    acc_2u, n_2u = pct_up(next_bar_up[two_up])
    print(flag(acc_2u, n_2u, "  P(next_bar_up | 2 consecutive UP bars)"))
    if n_2u >= MIN_SAMPLES and (acc_2u > STRONG_THRESH or acc_2u < 1 - STRONG_THRESH):
        strong_signals.append((asset, "two_up->next_bar_up", acc_2u, n_2u,
                                "LONG" if acc_2u > STRONG_THRESH else "SHORT", two_up))

    acc_2d, n_2d = pct_up(next_bar_up[two_down])
    print(flag(acc_2d, n_2d, "  P(next_bar_up | 2 consecutive DOWN bars)"))
    if n_2d >= MIN_SAMPLES and (acc_2d > STRONG_THRESH or acc_2d < 1 - STRONG_THRESH):
        strong_signals.append((asset, "two_down->next_bar_up", acc_2d, n_2d,
                                "LONG" if acc_2d > STRONG_THRESH else "SHORT", two_down))

    # Three consecutive
    prev2_bar_up = bar_up_s.shift(2)
    three_up   = bar_up_s & (prev_bar_up == True) & (prev2_bar_up == True)
    three_down = (~bar_up_s) & (prev_bar_up == False) & (prev2_bar_up == False)

    acc_3u, n_3u = pct_up(next_bar_up[three_up])
    print(flag(acc_3u, n_3u, "  P(next_bar_up | 3 consecutive UP bars)"))
    if n_3u >= MIN_SAMPLES and (acc_3u > STRONG_THRESH or acc_3u < 1 - STRONG_THRESH):
        strong_signals.append((asset, "three_up->next_bar_up", acc_3u, n_3u,
                                "LONG" if acc_3u > STRONG_THRESH else "SHORT", three_up))

    acc_3d, n_3d = pct_up(next_bar_up[three_down])
    print(flag(acc_3d, n_3d, "  P(next_bar_up | 3 consecutive DOWN bars)"))
    if n_3d >= MIN_SAMPLES and (acc_3d > STRONG_THRESH or acc_3d < 1 - STRONG_THRESH):
        strong_signals.append((asset, "three_down->next_bar_up", acc_3d, n_3d,
                                "LONG" if acc_3d > STRONG_THRESH else "SHORT", three_down))


# ── 7. CROSS-ASSET OHLC SIGNALS ──────────────────────────────────────────────
section("7. Cross-Asset OHLC Signals (intrabar direction of A -> next bar of B)")

cross_results = []

for src in ASSETS:
    C_src = df[f"{src}_close"].values.astype(float)
    O_src = df[f"{src}_open"].values.astype(float)
    bar_up_src = pd.Series(C_src > O_src)

    for tgt in ASSETS:
        if src == tgt:
            continue
        C_tgt = df[f"{tgt}_close"].values.astype(float)
        O_tgt = df[f"{tgt}_open"].values.astype(float)
        _nbu_tgt = (C_tgt > O_tgt).astype(float)
        _nbu_tgt_r = np.roll(_nbu_tgt, -1); _nbu_tgt_r[-1] = np.nan
        next_bar_up_tgt = pd.Series(_nbu_tgt_r)

        acc_up,  n_up  = pct_up(next_bar_up_tgt[bar_up_src])
        acc_dn,  n_dn  = pct_up(next_bar_up_tgt[~bar_up_src])

        for acc, n, cond in [(acc_up, n_up, "src_UP"), (acc_dn, n_dn, "src_DN")]:
            if n >= MIN_SAMPLES and (acc > STRONG_THRESH or acc < 1 - STRONG_THRESH):
                tag = "*** STRONG ***"
                cross_results.append((src, tgt, cond, acc, n, tag))
            else:
                cross_results.append((src, tgt, cond, acc, n, ""))

# print only the notable ones
print("\nCross-asset signals (all pairs, flagged if strong):")
header = f"  {'SRC':25s}  {'TGT':25s}  {'COND':8s}  ACC      N"
print(header)
print("  " + "-" * 78)
for src, tgt, cond, acc, n, tag in cross_results:
    line = f"  {src:25s}  {tgt:25s}  {cond:8s}  {acc:.1%}  {n:5d}  {tag}"
    print(line)


# ── 6. BACKTESTING STRONG SIGNALS ────────────────────────────────────────────
section("6. Backtesting Strong Signals (>55% accuracy, n>200)")

if not strong_signals:
    print("  No signals met the STRONG threshold. Relaxing to >52% for interest...")
    STRONG_THRESH_BT = 0.52
else:
    STRONG_THRESH_BT = STRONG_THRESH

bt_results = []

for asset, desc, acc, n, direction, mask in strong_signals:
    C = df[f"{asset}_close"].values.astype(float)

    # Build a signal array
    # The signal is generated at bar i based on mask[i], and we trade at bar i+1
    # So shift the mask forward by 1 to generate a NEXT-BAR entry signal
    signals = ["FLAT"] * len(C)
    mask_arr = mask.values if hasattr(mask, "values") else np.array(mask)
    for i in range(len(mask_arr) - 1):
        if pd.isna(mask_arr[i]):
            continue
        if mask_arr[i]:
            signals[i + 1] = direction   # act next bar
        # else stay FLAT (no fade here, just long or short the signal)

    ret = backtest(C, signals)
    bt_results.append((asset, desc, acc, n, direction, ret))
    print(f"  {asset:25s}  {desc:35s}  acc={acc:.1%}  dir={direction:5s}  ret={ret:+.1f}%")

# ── SUMMARY ──────────────────────────────────────────────────────────────────
section("SUMMARY — All STRONG SIGNALS (>55% accuracy, n>200)")

focus_signals = [(a, d, ac, n, di, r)
                 for (a, d, ac, n, di, r) in bt_results
                 if a in FOCUS]
other_signals = [(a, d, ac, n, di, r)
                 for (a, d, ac, n, di, r) in bt_results
                 if a not in FOCUS]

if focus_signals:
    print("\nFOCUS ASSETS (Compound_V_Vials, Solaris_Stardust):")
    for a, d, ac, n, di, r in sorted(focus_signals, key=lambda x: -abs(x[2] - 0.5)):
        print(f"  {a:25s}  {d:35s}  acc={ac:.1%}  n={n:5d}  dir={di:5s}  backtest={r:+.1f}%")
else:
    print("\nNo STRONG signals found for focus assets at >55%.")

if other_signals:
    print("\nOther assets:")
    for a, d, ac, n, di, r in sorted(other_signals, key=lambda x: -abs(x[2] - 0.5)):
        print(f"  {a:25s}  {d:35s}  acc={ac:.1%}  n={n:5d}  dir={di:5s}  backtest={r:+.1f}%")

# ── CROSS-ASSET STRONG ────────────────────────────────────────────────────────
section("SUMMARY — Strong Cross-Asset Signals")
cross_strong = [(s, t, c, a, n, tg) for (s, t, c, a, n, tg) in cross_results if tg]
if cross_strong:
    for src, tgt, cond, acc, n, tag in sorted(cross_strong, key=lambda x: -abs(x[3]-0.5)):
        print(f"  {src:25s} ({cond}) → {tgt:25s}  acc={acc:.1%}  n={n:5d}")
else:
    print("  No strong cross-asset signals found.")

print("\nDone.")
