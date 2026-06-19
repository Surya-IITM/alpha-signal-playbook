from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "dataset_quantguildapp.csv"
OUTPUT_DIR = ROOT / "plotly_output"
OUTPUT_HTML = OUTPUT_DIR / "valyrian_steel_plotly.html"
ASSET = "Valyrian_Steel"


def load_valyrian_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    data = pd.DataFrame(
        {
            "timestamp": df["timestamp"].astype(int),
            "open": df[f"{ASSET}_open"].astype(float),
            "high": df[f"{ASSET}_high"].astype(float),
            "low": df[f"{ASSET}_low"].astype(float),
            "close": df[f"{ASSET}_close"].astype(float),
            "volume": df[f"{ASSET}_volume"].astype(float),
        }
    )

    data["close_ma20"] = data["close"].rolling(20, min_periods=1).mean()
    data["volume_ma20"] = data["volume"].rolling(20, min_periods=1).mean()
    data["relative_volume"] = data["volume"] / data["volume_ma20"].replace(0, pd.NA)
    data["relative_volume"] = data["relative_volume"].fillna(0.0)
    data["return_pct"] = data["close"].pct_change().fillna(0.0) * 100.0
    data["range_pct"] = ((data["high"] - data["low"]) / data["close"].replace(0, pd.NA)).fillna(0.0) * 100.0
    data["volume_color"] = data.apply(
        lambda row: "#2ca02c" if row["close"] >= row["open"] else "#d62728",
        axis=1,
    )
    data["is_spike"] = data["relative_volume"] >= 1.8
    return data


def build_figure(data: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
        subplot_titles=(
            "Valyrian Steel Price",
            "Valyrian Steel Volume",
        ),
    )

    hover_text = list(
        zip(
            data["volume"],
            data["volume_ma20"],
            data["relative_volume"],
            data["return_pct"],
            data["range_pct"],
        )
    )

    fig.add_trace(
        go.Candlestick(
            x=data["timestamp"],
            open=data["open"],
            high=data["high"],
            low=data["low"],
            close=data["close"],
            name="OHLC",
            increasing_line_color="#2ca02c",
            decreasing_line_color="#d62728",
            customdata=hover_text,
            hovertemplate=(
                "t=%{x}<br>"
                "Open: %{open:.2f}<br>"
                "High: %{high:.2f}<br>"
                "Low: %{low:.2f}<br>"
                "Close: %{close:.2f}<br>"
                "Volume: %{customdata[0]:,.0f}<br>"
                "Vol MA20: %{customdata[1]:,.0f}<br>"
                "Rel Vol: %{customdata[2]:.2f}x<br>"
                "Return: %{customdata[3]:.2f}%<br>"
                "Range: %{customdata[4]:.2f}%<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data["close_ma20"],
            mode="lines",
            name="Close MA20",
            line=dict(color="#d4af37", width=1.4),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=data["timestamp"],
            y=data["volume"],
            name="Volume",
            marker=dict(color=data["volume_color"]),
            opacity=0.8,
            customdata=data["relative_volume"],
            hovertemplate=(
                "t=%{x}<br>"
                "Volume: %{y:,.0f}<br>"
                "Relative Volume: %{customdata:.2f}x<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text="Valyrian Steel OHLCV Chart",
            x=0.5,
            xanchor="center",
        ),
        height=900,
        width=1600,
        hovermode="x unified",
        bargap=0.0,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        paper_bgcolor="#0b1118",
        plot_bgcolor="#121a24",
        margin=dict(l=70, r=30, t=90, b=50),
    )

    fig.update_xaxes(
        title_text="Timestamp",
        rangeslider_visible=False,
        showgrid=True,
        gridcolor="rgba(196,208,220,0.08)",
    )
    fig.update_yaxes(showgrid=True, gridcolor="rgba(196,208,220,0.08)")
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)

    return fig


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_valyrian_data(DATASET_PATH)
    fig = build_figure(data)
    fig.write_html(
        OUTPUT_HTML,
        include_plotlyjs=True,
        full_html=True,
        config={"responsive": True, "displaylogo": False, "scrollZoom": True},
    )
    print(f"Saved {OUTPUT_HTML}")


if __name__ == "__main__":
    main()
