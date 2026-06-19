"""
Mystic Markets – Asset Visualizer (Plotly)
Interactive OHLCV overview for all 6 assets with MAESTROS signal overlay for Pieces of Eight.
Output: plotly_output/mystic_markets_overview.html
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "dataset_quantguildapp.csv"
OUTPUT_DIR = ROOT / "plotly_output"
OUTPUT_HTML = OUTPUT_DIR / "mystic_markets_overview.html"

ASSETS = [
    ("Heisenberg_Crystals", "Heisenberg Crystals", "#FF6B6B"),
    ("Pieces_Of_Eight",     "Pieces of Eight",     "#FFD700"),
    ("Compound_V_Vials",    "Compound V Vials",    "#4ECDC4"),
    ("Valyrian_Steel",      "Valyrian Steel",      "#96CEB4"),
    ("Infinity_Stones",     "Infinity Stones",     "#C77DFF"),
    ("Solaris_Stardust",    "Solaris Stardust",    "#74C0FC"),
]

MAESTROS_COLS = ["Jack", "Queen", "Ace", "King", "Black_Joker", "Red_Joker"]

# Row index (1-based) of Pieces_Of_Eight — needs secondary y for MAESTROS
POE_ROW = next(i + 1 for i, (p, _, _) in enumerate(ASSETS) if p == "Pieces_Of_Eight")


def _ma(series: pd.Series, w: int) -> pd.Series:
    return series.rolling(w, min_periods=1).mean()


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATASET_PATH)
    x = df.index.tolist()

    # Build specs: Pieces_Of_Eight price panel needs secondary_y for MAESTROS overlay
    specs = []
    for prefix, _, _ in ASSETS:
        specs.append([{"secondary_y": prefix == "Pieces_Of_Eight"}, {}])

    subplot_titles = []
    for _, label, _ in ASSETS:
        subplot_titles += [f"{label} — Price", f"{label} — Volume"]

    fig = make_subplots(
        rows=6,
        cols=2,
        shared_xaxes=False,
        vertical_spacing=0.045,
        horizontal_spacing=0.07,
        subplot_titles=subplot_titles,
        specs=specs,
    )

    for row_idx, (prefix, label, color) in enumerate(ASSETS, start=1):
        close  = df[f"{prefix}_close"].astype(float)
        open_  = df[f"{prefix}_open"].astype(float)
        high   = df[f"{prefix}_high"].astype(float)
        low    = df[f"{prefix}_low"].astype(float)
        volume = df[f"{prefix}_volume"].astype(float)

        ma50    = _ma(close, 50)
        ma200   = _ma(close, 200)
        vol_ma20 = _ma(volume, 20)
        delta   = close.diff().fillna(0)
        vol_colors = ["#2ca02c" if d >= 0 else "#d62728" for d in delta]

        show_in_legend = row_idx == 1  # only first asset populates shared legend entries

        # ── Price panel ──────────────────────────────────────────────────────────
        fig.add_trace(
            go.Candlestick(
                x=x, open=open_, high=high, low=low, close=close,
                name=f"{label} OHLC",
                increasing_line_color="#2ca02c",
                decreasing_line_color="#d62728",
                showlegend=False,
            ),
            row=row_idx, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x, y=ma50, mode="lines", name="MA50",
                line=dict(color="white", width=0.9, dash="dash"),
                showlegend=show_in_legend,
            ),
            row=row_idx, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x, y=ma200, mode="lines", name="MA200",
                line=dict(color="#FFA500", width=0.9, dash="dot"),
                showlegend=show_in_legend,
            ),
            row=row_idx, col=1,
        )

        # MAESTROS composite overlay — only for Pieces of Eight
        if prefix == "Pieces_Of_Eight":
            maestros = df[MAESTROS_COLS].sum(axis=1)
            fig.add_trace(
                go.Scatter(
                    x=x, y=maestros, mode="lines", name="MAESTROS \u03a3",
                    line=dict(color="#FF69B4", width=0.8),
                    showlegend=True,
                    opacity=0.6,
                ),
                row=row_idx, col=1, secondary_y=True,
            )

        # ── Volume panel ─────────────────────────────────────────────────────────
        fig.add_trace(
            go.Bar(
                x=x, y=volume,
                name=f"{label} Volume",
                marker=dict(color=vol_colors),
                opacity=0.7,
                showlegend=False,
            ),
            row=row_idx, col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=x, y=vol_ma20, mode="lines", name="Vol MA20",
                line=dict(color="white", width=0.9, dash="dash"),
                showlegend=show_in_legend,
            ),
            row=row_idx, col=2,
        )

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text="Mystic Markets \u2014 Asset Dashboard (5000 bars)",
            x=0.5, xanchor="center",
        ),
        height=3200,
        width=1600,
        hovermode="x",
        bargap=0.0,
        legend=dict(orientation="h", yanchor="bottom", y=1.005, xanchor="left", x=0.0),
        paper_bgcolor="#0b1118",
        plot_bgcolor="#121a24",
        margin=dict(l=60, r=30, t=80, b=40),
    )
    fig.update_xaxes(rangeslider_visible=False, showgrid=True, gridcolor="rgba(196,208,220,0.08)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(196,208,220,0.08)")

    fig.write_html(
        OUTPUT_HTML,
        include_plotlyjs=True,
        full_html=True,
        config={"responsive": True, "displaylogo": False, "scrollZoom": True},
    )
    print(f"Saved {OUTPUT_HTML}")


if __name__ == "__main__":
    main()
