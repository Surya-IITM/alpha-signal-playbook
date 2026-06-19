"""
Compound V Vials — WMA Crossover strategy visualiser.

Shows the exact MAs used in strat_compound.py:
  - Fast WMA (3-bar, exp-weighted)  → direction signal
  - Slow WMA (5-bar, exp-weighted)
  - LONG when fast > slow, SHORT when fast < slow
  - Entry / exit markers at every position change
  - Volume panel

Also writes compound_verbose.csv (per-bar P&L trace).

Usage:
    python plot_compound_plotly.py
"""

import csv
import math
from pathlib import Path

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


ROOT         = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "dataset_quantguildapp.csv"
OUTPUT_DIR   = ROOT / "plotly_output"
OUTPUT_HTML  = OUTPUT_DIR / "compoundV_wma_crossover.html"
VERBOSE_CSV  = ROOT / "compoundV_verbose.csv"
ASSET        = "Compound_V_Vials"

# ── Strategy parameters (must match strat_compound.py) ───────────────────────
FAST = 3
SLOW = 5
STARTING_CAPITAL = 10_000.0


# ── WMA helpers ───────────────────────────────────────────────────────────────
def _make_weights(n: int):
    w = [math.exp(-1 + i / (n - 1)) if n > 1 else 1.0 for i in range(n)]
    s = sum(w)
    return w, s


_wf, _wf_sum = _make_weights(FAST)
_ws, _ws_sum = _make_weights(SLOW)


def wma(prices: list[float], weights: list[float], w_sum: float) -> float:
    return sum(wi * p for wi, p in zip(weights, prices[-len(weights):])) / w_sum


# ── Data loading ──────────────────────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    raw = pd.read_csv(DATASET_PATH).sort_values("timestamp").reset_index(drop=True)
    df = pd.DataFrame({
        "timestamp": raw["timestamp"].astype(float),
        "open":      raw[f"{ASSET}_open"].astype(float),
        "high":      raw[f"{ASSET}_high"].astype(float),
        "low":       raw[f"{ASSET}_low"].astype(float),
        "close":     raw[f"{ASSET}_close"].astype(float),
        "volume":    raw[f"{ASSET}_volume"].astype(float),
    })
    return df


# ── Strategy simulation + P&L ─────────────────────────────────────────────────
def simulate(df: pd.DataFrame) -> pd.DataFrame:
    prices      = df["close"].tolist()
    n           = len(prices)
    fast_ma     = [np.nan] * n
    slow_ma     = [np.nan] * n
    signals     = ["FLAT"] * n
    positions   = ["FLAT"] * n
    daily_pnl   = [0.0] * n
    total_value = [0.0] * n
    cash_arr    = [0.0] * n
    shares_arr  = [0.0] * n

    cash     = STARTING_CAPITAL
    shares   = 0.0
    position = "FLAT"
    prev_val = STARTING_CAPITAL

    for i in range(n):
        price = prices[i]

        # compute MAs once enough bars
        if i >= SLOW - 1:
            fast_ma[i] = wma(prices[:i+1], _wf, _wf_sum)
            slow_ma[i] = wma(prices[:i+1], _ws, _ws_sum)
            sig = "LONG" if fast_ma[i] > slow_ma[i] else "SHORT"
        else:
            if i >= FAST - 1:
                fast_ma[i] = wma(prices[:i+1], _wf, _wf_sum)
            sig = "FLAT"

        signals[i] = sig

        # ── execute signal (mirrors backtester._backtest_single exactly) ──
        if sig == "LONG":
            if position == "FLAT":
                qty = cash // price
                if qty > 0:
                    shares = qty; cash -= qty * price; position = "LONG"
            elif position == "SHORT":
                cash -= shares * price; shares = 0
                qty = cash // price
                if qty > 0:
                    shares = qty; cash -= qty * price; position = "LONG"
        elif sig == "SHORT":
            if position == "FLAT":
                qty = cash // price
                if qty > 0:
                    shares = qty; cash += qty * price; position = "SHORT"
            elif position == "LONG":
                cash += shares * price; shares = 0
                qty = cash // price
                if qty > 0:
                    shares = qty; cash += qty * price; position = "SHORT"
        elif sig == "FLAT":
            if position == "LONG":
                cash += shares * price; shares = 0; position = "FLAT"
            elif position == "SHORT":
                cash -= shares * price; shares = 0; position = "FLAT"

        if position == "LONG":   value = cash + shares * price
        elif position == "SHORT": value = cash - shares * price
        else:                     value = cash

        pnl_i = value - prev_val
        prev_val = value

        positions[i]   = position
        daily_pnl[i]   = pnl_i
        total_value[i] = value
        cash_arr[i]    = cash
        shares_arr[i]  = shares

    df = df.copy()
    df["fast_ma"]    = fast_ma
    df["slow_ma"]    = slow_ma
    df["signal"]     = signals
    df["position"]   = positions
    df["daily_pnl"]  = daily_pnl
    df["total_value"]= total_value
    df["cash"]       = cash_arr
    df["shares"]     = shares_arr

    # entry / exit markers (position changes)
    prev = df["position"].shift(1).fillna("FLAT")
    df["entry_long"]  = (df["position"] == "LONG")  & (prev != "LONG")
    df["entry_short"] = (df["position"] == "SHORT") & (prev != "SHORT")
    df["exit"]        = (df["position"] == "FLAT")  & (prev != "FLAT")

    df["vol_color"] = df.apply(
        lambda r: "#2ca02c" if r["close"] >= r["open"] else "#d62728", axis=1
    )
    df["vol_ma20"] = df["volume"].rolling(20, min_periods=1).mean()

    return df


# ── Verbose CSV ───────────────────────────────────────────────────────────────
def write_verbose_csv(df: pd.DataFrame) -> None:
    fields = ["dataset", "timestamp", "signal", "position", "price",
              "daily_pnl", "total_value", "cash", "shares"]
    with open(VERBOSE_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for _, row in df.iterrows():
            w.writerow({
                "dataset":     ASSET,
                "timestamp":   row["timestamp"],
                "signal":      row["signal"],
                "position":    row["position"],
                "price":       round(row["close"], 4),
                "daily_pnl":   round(row["daily_pnl"], 4),
                "total_value": round(row["total_value"], 4),
                "cash":        round(row["cash"], 4),
                "shares":      round(row["shares"], 4),
            })
    print(f"Verbose CSV saved: {VERBOSE_CSV}")


# ── Plotly chart ──────────────────────────────────────────────────────────────
def build_figure(df: pd.DataFrame) -> go.Figure:
    x = df["timestamp"]

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
        subplot_titles=(
            f"Compound V Vials — WMA Crossover  (fast={FAST}, slow={SLOW})",
            "Volume",
        ),
    )

    # ── MA crossover fill (bullish / bearish zones) ───────────────────────────
    fast = df["fast_ma"].values
    slow = df["slow_ma"].values
    xs   = df["timestamp"].values

    bull_x, bull_y = [], []
    bear_x, bear_y = [], []
    for i in range(len(xs)):
        if np.isnan(fast[i]) or np.isnan(slow[i]):
            continue
        if fast[i] >= slow[i]:
            bull_x += [xs[i], xs[i], None]
            bull_y += [slow[i], fast[i], None]
        else:
            bear_x += [xs[i], xs[i], None]
            bear_y += [fast[i], slow[i], None]

    fig.add_trace(
        go.Scatter(
            x=bull_x, y=bull_y,
            fill="toself",
            fillcolor="rgba(84,162,75,0.18)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Bullish zone",
            showlegend=True,
            hoverinfo="skip",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=bear_x, y=bear_y,
            fill="toself",
            fillcolor="rgba(228,87,86,0.18)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Bearish zone",
            showlegend=True,
            hoverinfo="skip",
        ),
        row=1, col=1,
    )

    # ── Fast / slow WMAs ─────────────────────────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=x, y=df["fast_ma"],
            mode="lines",
            name=f"Fast WMA ({FAST}-bar)",
            line=dict(color="#54a24b", width=1.6),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=df["slow_ma"],
            mode="lines",
            name=f"Slow WMA ({SLOW}-bar)",
            line=dict(color="#e45756", width=1.6),
        ),
        row=1, col=1,
    )

    # ── Candlestick ───────────────────────────────────────────────────────────
    fig.add_trace(
        go.Candlestick(
            x=x,
            open=df["open"], high=df["high"],
            low=df["low"],   close=df["close"],
            name="OHLC",
            increasing_line_color="#2ca02c",
            decreasing_line_color="#d62728",
        ),
        row=1, col=1,
    )

    # ── Entry / exit markers ──────────────────────────────────────────────────
    longs  = df[df["entry_long"]]
    shorts = df[df["entry_short"]]

    fig.add_trace(
        go.Scatter(
            x=longs["timestamp"],
            y=longs["low"] * 0.9992,
            mode="markers",
            name="LONG entry",
            marker=dict(symbol="triangle-up", color="#54a24b", size=9),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=shorts["timestamp"],
            y=shorts["high"] * 1.0008,
            mode="markers",
            name="SHORT entry",
            marker=dict(symbol="triangle-down", color="#e45756", size=9),
        ),
        row=1, col=1,
    )

    # ── Volume ────────────────────────────────────────────────────────────────
    fig.add_trace(
        go.Bar(
            x=x, y=df["volume"],
            name="Volume",
            marker=dict(color=df["vol_color"]),
            opacity=0.75,
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=df["vol_ma20"],
            mode="lines",
            name="Vol MA20",
            line=dict(color="white", width=1.2, dash="dash"),
        ),
        row=2, col=1,
    )

    # ── Layout ────────────────────────────────────────────────────────────────
    long_count  = int(df["entry_long"].sum())
    short_count = int(df["entry_short"].sum())
    final_val   = df["total_value"].iloc[-1]
    ret_pct     = (final_val - STARTING_CAPITAL) / STARTING_CAPITAL * 100

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=(
                f"Compound V Vials — WMA Crossover  (fast={FAST}, slow={SLOW})<br>"
                f"<sup>{long_count} LONG entries · {short_count} SHORT entries · "
                f"Return: {ret_pct:,.0f}%</sup>"
            ),
            x=0.5, xanchor="center",
        ),
        height=900,
        width=1600,
        hovermode="x unified",
        bargap=0.0,
        paper_bgcolor="#0b1118",
        plot_bgcolor="#121a24",
        margin=dict(l=70, r=30, t=100, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    fig.update_xaxes(
        rangeslider_visible=False,
        showgrid=True, gridcolor="rgba(196,208,220,0.08)",
    )
    fig.update_yaxes(showgrid=True, gridcolor="rgba(196,208,220,0.08)")
    fig.update_yaxes(title_text="Price",  row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)

    return fig


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    df  = load_data()
    df  = simulate(df)
    write_verbose_csv(df)

    fig = build_figure(df)
    fig.write_html(
        OUTPUT_HTML,
        include_plotlyjs=True,
        full_html=True,
        config={"responsive": True, "displaylogo": False, "scrollZoom": True},
    )

    final_val = df["total_value"].iloc[-1]
    ret_pct   = (final_val - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    print(f"Plot saved:  {OUTPUT_HTML}")
    print(f"  Bars: {len(df)}")
    print(f"  LONG entries: {df['entry_long'].sum()}  |  SHORT entries: {df['entry_short'].sum()}")
    print(f"  Return: {ret_pct:,.0f}%  |  Final value: ${final_val:,.2f}")


if __name__ == "__main__":
    main()
