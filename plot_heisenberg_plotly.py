"""
Heisenberg Crystals — Bollinger Band strategy visualiser.

Shows the exact bands used in strat_heisenberg.py:
  - 20-bar SMA (middle)
  - Upper band: SMA + 0.5 × std  → SHORT entry threshold
  - Lower band: SMA − 0.5 × std  → LONG  entry threshold
  - Strategy position (LONG / SHORT) overlaid as background shading
  - Entry markers where the band is crossed
  - Volume panel

Usage:
    python plot_heisenberg_plotly.py
"""

from pathlib import Path

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


ROOT         = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "dataset_quantguildapp.csv"
OUTPUT_DIR   = ROOT / "plotly_output"
OUTPUT_HTML  = OUTPUT_DIR / "heisenberg_bollinger.html"
ASSET        = "Heisenberg_Crystals"

# ── Strategy parameters (must match strat_heisenberg.py) ─────────────────────
BB_WINDOW = 20
BB_MULT   = 0.5   # ← change this to experiment with tighter / wider bands


def compute_bands(close: pd.Series, window: int, mult: float):
    sma  = close.rolling(window, min_periods=window).mean()
    std  = close.rolling(window, min_periods=window).std(ddof=0)
    upper = sma + mult * std
    lower = sma - mult * std
    return sma, upper, lower


def simulate_strategy(close: np.ndarray, sma: np.ndarray,
                      upper: np.ndarray, lower: np.ndarray):
    """Replay strat_heisenberg logic; return per-bar position array."""
    pos  = 0
    positions = []
    for i in range(len(close)):
        if np.isnan(sma[i]):
            positions.append(0)
            continue
        u, l, p = upper[i], lower[i], close[i]
        if u == l:          # std == 0
            pass
        elif p > u:
            pos = -1        # SHORT
        elif p < l:
            pos =  1        # LONG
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

    sma, upper, lower = compute_bands(out["close"], BB_WINDOW, BB_MULT)
    out["sma"]   = sma
    out["upper"] = upper
    out["lower"] = lower

    out["position"] = simulate_strategy(
        out["close"].values, sma.values, upper.values, lower.values
    )

    out["vol_ma20"] = out["volume"].rolling(20, min_periods=1).mean()
    out["vol_color"] = out.apply(
        lambda r: "#2ca02c" if r["close"] >= r["open"] else "#d62728", axis=1
    )

    # Detect entries (position changes)
    prev_pos = out["position"].shift(1).fillna(0)
    out["entry_long"]  = (out["position"] ==  1) & (prev_pos != 1)
    out["entry_short"] = (out["position"] == -1) & (prev_pos != -1)

    return out


def build_figure(data: pd.DataFrame) -> go.Figure:
    x  = data["timestamp"]

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
        subplot_titles=(
            f"Heisenberg Crystals — Bollinger Bands  (window={BB_WINDOW}, mult=±{BB_MULT}σ)",
            "Volume",
        ),
    )

    # ── Bollinger band fill ───────────────────────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=pd.concat([x, x[::-1]]),
            y=pd.concat([data["upper"], data["lower"][::-1]]),
            fill="toself",
            fillcolor="rgba(100,149,237,0.10)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Band fill",
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1, col=1,
    )

    # ── Upper / lower bands ───────────────────────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=x, y=data["upper"],
            mode="lines",
            name=f"Upper  SMA+{BB_MULT}σ  (SHORT entry)",
            line=dict(color="#e45756", width=1.2, dash="dash"),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=data["lower"],
            mode="lines",
            name=f"Lower  SMA−{BB_MULT}σ  (LONG entry)",
            line=dict(color="#54a24b", width=1.2, dash="dash"),
        ),
        row=1, col=1,
    )

    # ── SMA (middle) ──────────────────────────────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=x, y=data["sma"],
            mode="lines",
            name=f"{BB_WINDOW}-bar SMA",
            line=dict(color="#d4af37", width=1.4),
        ),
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

    # ── Entry markers ─────────────────────────────────────────────────────────
    long_entries  = data[data["entry_long"]]
    short_entries = data[data["entry_short"]]

    fig.add_trace(
        go.Scatter(
            x=long_entries["timestamp"],
            y=long_entries["low"] * 0.9995,
            mode="markers",
            name="LONG entry",
            marker=dict(symbol="triangle-up", color="#54a24b", size=9),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=short_entries["timestamp"],
            y=short_entries["high"] * 1.0005,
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
            opacity=0.75,
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=data["vol_ma20"],
            mode="lines",
            name="Vol MA20",
            line=dict(color="white", width=1.2, dash="dash"),
        ),
        row=2, col=1,
    )

    # ── Layout ────────────────────────────────────────────────────────────────
    long_count  = int(data["entry_long"].sum())
    short_count = int(data["entry_short"].sum())

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=(
                f"Heisenberg Crystals — Bollinger Band Mean Reversion  "
                f"(window={BB_WINDOW}, threshold=±{BB_MULT}σ)<br>"
                f"<sup>{long_count} LONG entries · {short_count} SHORT entries · "
                f"edit BB_WINDOW / BB_MULT in the script to experiment</sup>"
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
    print(f"  Bars: {len(data)}  |  LONG entries: {data['entry_long'].sum()}  |  SHORT entries: {data['entry_short'].sum()}")
    print(f"  Strategy params: BB_WINDOW={BB_WINDOW}, BB_MULT={BB_MULT}")


if __name__ == "__main__":
    main()
