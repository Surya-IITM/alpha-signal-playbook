"""
Infinity Stones — Strategy visualiser.

Shows:
  - Candlestick OHLC
  - LONG threshold (price <= 82) and SHORT threshold (price >= 115) as horizontal lines
  - Mid-pivot at 100 (mean-reversion boundary in flat zone)
  - Background shading: green = LONG, red = SHORT, grey = FLAT
  - Entry / exit markers
  - Volume panel with spike detection (>1.5x MA20) highlighted
  - Volume MA20

Usage:
    python plot_infinity_plotly.py
"""

from pathlib import Path

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT         = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "dataset_quantguildapp.csv"
OUTPUT_DIR   = ROOT / "plotly_output"
OUTPUT_HTML  = OUTPUT_DIR / "infinity_stones.html"
ASSET        = "Infinity_Stones"

LONG_THRESH = 82
SHORT_THRESH = 115
MID_PIVOT   = 100
VOL_SPIKE_MULT = 1.5


def simulate_strategy(close: np.ndarray) -> np.ndarray:
    """Replay strat_infinity logic; return per-bar position array (+1 LONG, -1 SHORT, 0 FLAT)."""
    pos = 0
    positions = []
    for p in close:
        if p <= LONG_THRESH:
            pos = 1
        elif p >= SHORT_THRESH:
            pos = -1
        elif p < MID_PIVOT:
            pos = 1
        else:
            pos = -1
        positions.append(pos)
    return np.array(positions)


def load_data() -> pd.DataFrame:
    df  = pd.read_csv(DATASET_PATH)
    df  = df.sort_values("timestamp").reset_index(drop=True)
    out = pd.DataFrame({
        "timestamp": df["timestamp"].astype(int),
        "open":   df[f"{ASSET}_open"].astype(float),
        "high":   df[f"{ASSET}_high"].astype(float),
        "low":    df[f"{ASSET}_low"].astype(float),
        "close":  df[f"{ASSET}_close"].astype(float),
        "volume": df[f"{ASSET}_volume"].astype(float),
    })

    out["position"] = simulate_strategy(out["close"].values)

    # Volume analysis
    out["vol_ma20"]  = out["volume"].rolling(20, min_periods=5).mean()
    out["vol_spike"] = out["volume"] > VOL_SPIKE_MULT * out["vol_ma20"]
    out["vol_color"] = out.apply(
        lambda r: "#ff4444" if r["vol_spike"] else (
            "#2ca02c" if r["close"] >= r["open"] else "#d62728"
        ), axis=1
    )

    # Entry / exit detection (position changes)
    prev = out["position"].shift(1).fillna(0)
    out["entry_long"]   = (out["position"] ==  1) & (prev !=  1)
    out["entry_short"]  = (out["position"] == -1) & (prev != -1)
    out["exit_to_flat"] = (out["position"] ==  0) & (prev !=  0)

    return out


def build_figure(data: pd.DataFrame) -> go.Figure:
    x = data["timestamp"]

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.70, 0.30],
        subplot_titles=(
            "Infinity Stones — Strategy (LONG≤82 | MID pivot@100 | SHORT≥115)",
            "Volume  (red = spike > 1.5× MA20)",
        ),
    )

    # ── Background position shading ───────────────────────────────────────────
    pos_arr  = data["position"].values
    x_vals   = x.values
    n        = len(pos_arr)
    i = 0
    while i < n:
        p = pos_arr[i]
        if p == 0:
            i += 1
            continue
        j = i
        while j < n and pos_arr[j] == p:
            j += 1
        color = "rgba(44,160,44,0.12)" if p == 1 else "rgba(214,39,40,0.12)"
        fig.add_vrect(
            x0=x_vals[i], x1=x_vals[min(j, n-1)],
            fillcolor=color, line_width=0,
            row=1, col=1,
        )
        i = j

    # ── Threshold lines ───────────────────────────────────────────────────────
    for y_val, label, color, dash in [
        (LONG_THRESH,  f"LONG threshold ({LONG_THRESH})",   "#54a24b", "dash"),
        (SHORT_THRESH, f"SHORT threshold ({SHORT_THRESH})", "#e45756", "dash"),
        (MID_PIVOT,    f"Mid pivot ({MID_PIVOT})",          "#d4af37", "dot"),
    ]:
        fig.add_hline(
            y=y_val, line_color=color, line_dash=dash, line_width=1.5,
            annotation_text=label,
            annotation_position="top left",
            annotation_font_color=color,
            row=1, col=1,
        )

    # ── Candlestick ───────────────────────────────────────────────────────────
    fig.add_trace(
        go.Candlestick(
            x=x,
            open=data["open"], high=data["high"],
            low=data["low"],   close=data["close"],
            name="OHLC",
            increasing_line_color="#2ca02c",
            decreasing_line_color="#d62728",
        ),
        row=1, col=1,
    )

    # ── Entry / exit markers ──────────────────────────────────────────────────
    long_entries  = data[data["entry_long"]]
    short_entries = data[data["entry_short"]]

    fig.add_trace(
        go.Scatter(
            x=long_entries["timestamp"],
            y=long_entries["low"] * 0.9993,
            mode="markers",
            name="LONG entry",
            marker=dict(symbol="triangle-up", color="#54a24b", size=9),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=short_entries["timestamp"],
            y=short_entries["high"] * 1.0007,
            mode="markers",
            name="SHORT entry",
            marker=dict(symbol="triangle-down", color="#e45756", size=9),
        ),
        row=1, col=1,
    )

    # ── Volume bars ───────────────────────────────────────────────────────────
    fig.add_trace(
        go.Bar(
            x=x, y=data["volume"],
            name="Volume",
            marker=dict(color=data["vol_color"]),
            opacity=0.80,
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=data["vol_ma20"],
            mode="lines",
            name="Vol MA20",
            line=dict(color="white", width=1.4, dash="dash"),
        ),
        row=2, col=1,
    )
    # 1.5x spike line
    fig.add_trace(
        go.Scatter(
            x=x, y=data["vol_ma20"] * VOL_SPIKE_MULT,
            mode="lines",
            name=f"Vol {VOL_SPIKE_MULT}× MA20 (spike threshold)",
            line=dict(color="#ff9900", width=1.0, dash="dot"),
        ),
        row=2, col=1,
    )

    # ── Layout ────────────────────────────────────────────────────────────────
    long_n  = int(data["entry_long"].sum())
    short_n = int(data["entry_short"].sum())

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=(
                f"Infinity Stones — Mean-Reversion Strategy<br>"
                f"<sup>LONG ≤ {LONG_THRESH} | SHORT ≥ {SHORT_THRESH} | "
                f"mid-zone pivot @ {MID_PIVOT} · "
                f"{long_n} LONG entries · {short_n} SHORT entries · "
                f"red vol bars = spike > {VOL_SPIKE_MULT}× MA20</sup>"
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


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_data()
    fig  = build_figure(data)
    fig.write_html(
        OUTPUT_HTML,
        include_plotlyjs=True,
        full_html=True,
        config={"responsive": True, "displaylogo": False, "scrollZoom": True},
    )
    print(f"Saved: {OUTPUT_HTML}")
    spike_n = int(data["vol_spike"].sum())
    print(f"  Bars: {len(data)}  |  LONG entries: {data['entry_long'].sum()}  |  SHORT entries: {data['entry_short'].sum()}")
    print(f"  Volume spikes (>{VOL_SPIKE_MULT}× MA20): {spike_n}")


if __name__ == "__main__":
    main()
