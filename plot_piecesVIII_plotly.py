"""
Pieces of Eight — 1-bar momentum visualiser.

Shows:
  - Price (candlestick)
  - LONG/SHORT position shading
  - Entry markers + biggest loss bars highlighted
  - Running portfolio value (secondary axis)
  - Volume panel

Also writes piecesVIII_verbose.csv.

Usage:
    python plot_piecesVIII_plotly.py
"""

import csv
from pathlib import Path

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT         = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "dataset_quantguildapp.csv"
OUTPUT_DIR   = ROOT / "plotly_output"
OUTPUT_HTML  = OUTPUT_DIR / "piecesVIII_momentum.html"
VERBOSE_CSV  = ROOT / "piecesVIII_verbose.csv"
ASSET        = "Pieces_Of_Eight"
STARTING_CAPITAL = 10_000.0


# ── Simulation (mirrors backtester exactly) ───────────────────────────────────
def simulate(df: pd.DataFrame) -> pd.DataFrame:
    closes = df["close"].tolist()
    n      = len(closes)

    cash, shares, position = STARTING_CAPITAL, 0.0, "FLAT"
    prev_val = STARTING_CAPITAL

    signals, positions = [], []
    daily_pnl, total_value, cash_arr, shares_arr = [], [], [], []

    for i in range(n):
        price = closes[i]

        if i == 0:
            sig = "FLAT"
        else:
            sig = "LONG" if price > closes[i-1] else "SHORT"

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

        if position == "LONG":    value = cash + shares * price
        elif position == "SHORT": value = cash - shares * price
        else:                     value = cash

        pnl = value - prev_val
        prev_val = value

        signals.append(sig)
        positions.append(position)
        daily_pnl.append(pnl)
        total_value.append(value)
        cash_arr.append(cash)
        shares_arr.append(shares)

    df = df.copy()
    df["signal"]      = signals
    df["position"]    = positions
    df["daily_pnl"]   = daily_pnl
    df["total_value"] = total_value
    df["cash"]        = cash_arr
    df["shares"]      = shares_arr

    prev_pos = df["position"].shift(1).fillna("FLAT")
    df["entry_long"]  = (df["position"] == "LONG")  & (prev_pos != "LONG")
    df["entry_short"] = (df["position"] == "SHORT") & (prev_pos != "SHORT")

    df["vol_color"] = df.apply(
        lambda r: "#2ca02c" if r["close"] >= r["open"] else "#d62728", axis=1)
    df["vol_ma20"]  = df["volume"].rolling(20, min_periods=1).mean()
    return df


# ── Verbose CSV ───────────────────────────────────────────────────────────────
def write_verbose_csv(df: pd.DataFrame) -> None:
    fields = ["dataset","timestamp","signal","position","price",
              "daily_pnl","total_value","cash","shares"]
    with open(VERBOSE_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for _, row in df.iterrows():
            w.writerow({
                "dataset":     ASSET,
                "timestamp":   row["timestamp"],
                "signal":      row["signal"],
                "position":    row["position"],
                "price":       round(row["close"],   4),
                "daily_pnl":   round(row["daily_pnl"],   4),
                "total_value": round(row["total_value"], 4),
                "cash":        round(row["cash"],    4),
                "shares":      round(row["shares"],  4),
            })
    print(f"Verbose CSV saved: {VERBOSE_CSV}")


# ── Plotly ────────────────────────────────────────────────────────────────────
def build_figure(df: pd.DataFrame) -> go.Figure:
    x = df["timestamp"]

    # Top 20 loss bars for annotation
    worst20 = df.nsmallest(20, "daily_pnl")

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.50, 0.28, 0.22],
        subplot_titles=(
            "Pieces of Eight — Price & Position",
            "Portfolio Value ($)",
            "Volume",
        ),
    )

    # ── Position background shading ───────────────────────────────────────────
    long_x, long_y   = [], []
    short_x, short_y = [], []
    prices = df["close"].values
    for i, (ts, pos) in enumerate(zip(x, df["position"])):
        p = prices[i]
        band = p * 0.03
        if pos == "LONG":
            long_x  += [ts, ts, None]
            long_y  += [p - band, p + band, None]
        elif pos == "SHORT":
            short_x += [ts, ts, None]
            short_y += [p - band, p + band, None]

    fig.add_trace(go.Scatter(
        x=long_x, y=long_y, fill="toself",
        fillcolor="rgba(84,162,75,0.12)", line=dict(color="rgba(0,0,0,0)"),
        name="LONG zone", hoverinfo="skip", showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=short_x, y=short_y, fill="toself",
        fillcolor="rgba(228,87,86,0.12)", line=dict(color="rgba(0,0,0,0)"),
        name="SHORT zone", hoverinfo="skip", showlegend=True), row=1, col=1)

    # ── Candlestick ───────────────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=x, open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        name="OHLC",
        increasing_line_color="#2ca02c",
        decreasing_line_color="#d62728"), row=1, col=1)

    # ── Entry markers ─────────────────────────────────────────────────────────
    longs  = df[df["entry_long"]]
    shorts = df[df["entry_short"]]
    fig.add_trace(go.Scatter(
        x=longs["timestamp"], y=longs["low"] * 0.992,
        mode="markers", name="LONG entry",
        marker=dict(symbol="triangle-up", color="#54a24b", size=7)), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=shorts["timestamp"], y=shorts["high"] * 1.008,
        mode="markers", name="SHORT entry",
        marker=dict(symbol="triangle-down", color="#e45756", size=7)), row=1, col=1)

    # ── Biggest loss markers ──────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=worst20["timestamp"],
        y=worst20["close"],
        mode="markers",
        name="Top-20 loss bars",
        marker=dict(symbol="x", color="#ff7f0e", size=11, line=dict(width=2)),
        hovertemplate="Bar %{x}<br>Price: %{y:.4f}<br>PnL: %{customdata:,.0f}",
        customdata=worst20["daily_pnl"].values), row=1, col=1)

    # ── Portfolio value ───────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=x, y=df["total_value"],
        mode="lines", name="Portfolio value",
        line=dict(color="#d4af37", width=1.5)), row=2, col=1)

    # ── Volume ────────────────────────────────────────────────────────────────
    fig.add_trace(go.Bar(
        x=x, y=df["volume"], name="Volume",
        marker=dict(color=df["vol_color"]), opacity=0.75), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=x, y=df["vol_ma20"], mode="lines", name="Vol MA20",
        line=dict(color="white", width=1.2, dash="dash")), row=3, col=1)

    # ── Layout ────────────────────────────────────────────────────────────────
    final_val = df["total_value"].iloc[-1]
    ret_pct   = (final_val - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    long_n    = int(df["entry_long"].sum())
    short_n   = int(df["entry_short"].sum())

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=(f"Pieces of Eight — 1-Bar Momentum<br>"
                  f"<sup>{long_n} LONG entries  {short_n} SHORT entries  "
                  f"Return: {ret_pct:,.0f}%  |  orange X = top-20 loss bars</sup>"),
            x=0.5, xanchor="center"),
        height=1000, width=1600,
        hovermode="x unified", bargap=0.0,
        paper_bgcolor="#0b1118", plot_bgcolor="#121a24",
        margin=dict(l=70, r=30, t=100, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
    )
    fig.update_xaxes(rangeslider_visible=False,
                     showgrid=True, gridcolor="rgba(196,208,220,0.08)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(196,208,220,0.08)")
    fig.update_yaxes(title_text="Price",     row=1, col=1)
    fig.update_yaxes(title_text="Portfolio", row=2, col=1)
    fig.update_yaxes(title_text="Volume",    row=3, col=1)
    return fig


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    raw = pd.read_csv(DATASET_PATH).sort_values("timestamp").reset_index(drop=True)
    df  = pd.DataFrame({
        "timestamp": raw["timestamp"].astype(float),
        "open":      raw[f"{ASSET}_open"].astype(float),
        "high":      raw[f"{ASSET}_high"].astype(float),
        "low":       raw[f"{ASSET}_low"].astype(float),
        "close":     raw[f"{ASSET}_close"].astype(float),
        "volume":    raw[f"{ASSET}_volume"].astype(float),
    })

    df = simulate(df)
    write_verbose_csv(df)

    # Print chop analysis
    print("\n=== Loss analysis ===")
    print(f"Total bars: {len(df)}")
    entry_mask = df["position"] != df["position"].shift(1).fillna("FLAT")
    print(f"Entry bars (position changes): {entry_mask.sum()}")
    print(f"PnL on entry bars:     ${df[entry_mask]['daily_pnl'].sum():>20,.2f}")
    print(f"PnL on hold bars:      ${df[~entry_mask]['daily_pnl'].sum():>20,.2f}")
    whipsaws = df[(df["position"] != df["position"].shift(1)) &
                  (df["position"] != df["position"].shift(-1)) &
                  (df["position"] != "FLAT")]
    print(f"Whipsaw bars (held 1 bar only): {len(whipsaws)}")
    print(f"Return: {(df['total_value'].iloc[-1]-STARTING_CAPITAL)/STARTING_CAPITAL*100:,.0f}%")

    fig = build_figure(df)
    fig.write_html(OUTPUT_HTML, include_plotlyjs=True, full_html=True,
                   config={"responsive": True, "displaylogo": False, "scrollZoom": True})
    print(f"\nPlot saved: {OUTPUT_HTML}")


if __name__ == "__main__":
    main()
