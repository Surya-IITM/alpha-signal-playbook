"""
Micro/Macro analysis with signal generation for all six assets.
Interactive candlestick + volume charts per asset, saved as HTML.

Usage:
    python asset_signal_analysis.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


DATA_PATH = Path(__file__).resolve().parent / "dataset_quantguildapp.csv"
OUT_DIR = Path(__file__).resolve().parent / "plotly_output"

ASSETS = [
    "Compound_V_Vials",
    "Heisenberg_Crystals",
    "Infinity_Stones",
    "Pieces_Of_Eight",
    "Solaris_Stardust",
    "Valyrian_Steel",
]

CANDLE_BARS = 320
VOL_MA = 30


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    avg_up = up.rolling(window, min_periods=window).mean()
    avg_down = down.rolling(window, min_periods=window).mean()
    rs = avg_up / (avg_down + 1e-12)
    return 100 - (100 / (1 + rs))


def clamp_score(value: float) -> int:
    return int(max(-2, min(2, round(value))))


def micro_analysis(close: pd.Series, volume: pd.Series) -> dict:
    ma10 = close.rolling(10, min_periods=1).mean()
    ma20 = close.rolling(20, min_periods=1).mean()
    rsi14 = rsi(close, 14).fillna(50)
    mom5 = close.pct_change(5).fillna(0)
    vol_ma10 = volume.rolling(10, min_periods=1).mean()

    score = 0
    notes = []

    if close.iloc[-1] > ma10.iloc[-1] > ma20.iloc[-1]:
        score += 1
        notes.append("short-term moving averages are positively aligned")
    elif close.iloc[-1] < ma10.iloc[-1] < ma20.iloc[-1]:
        score -= 1
        notes.append("short-term moving averages are negatively aligned")

    if rsi14.iloc[-1] < 30:
        score += 1
        notes.append("RSI indicates oversold conditions")
    elif rsi14.iloc[-1] > 70:
        score -= 1
        notes.append("RSI indicates overbought conditions")

    if mom5.iloc[-1] > 0.01:
        score += 1
        notes.append("5-bar momentum is positive")
    elif mom5.iloc[-1] < -0.01:
        score -= 1
        notes.append("5-bar momentum is negative")

    if volume.iloc[-1] > 1.2 * vol_ma10.iloc[-1]:
        notes.append("recent volume is elevated, confirming short-term move")

    return {
        "score": clamp_score(score),
        "ma10": ma10,
        "ma20": ma20,
        "rsi14": rsi14,
        "mom5": float(mom5.iloc[-1] * 100),
        "notes": notes if notes else ["short-term readings are mixed"],
    }


def macro_analysis(close: pd.Series, volume: pd.Series) -> dict:
    ma50 = close.rolling(50, min_periods=1).mean()
    ma200 = close.rolling(200, min_periods=1).mean()
    ret120 = close.pct_change(120).fillna(0)
    ret252 = close.pct_change(252).fillna(0)
    drawdown = close / close.cummax() - 1
    vol60 = close.pct_change().rolling(60, min_periods=20).std().fillna(0)

    score = 0
    notes = []

    if ma50.iloc[-1] > ma200.iloc[-1]:
        score += 1
        notes.append("MA50 is above MA200 (constructive long-term regime)")
    else:
        score -= 1
        notes.append("MA50 is below MA200 (weak long-term regime)")

    if ret252.iloc[-1] > 0.08:
        score += 1
        notes.append("1-year return is strong")
    elif ret252.iloc[-1] < -0.08:
        score -= 1
        notes.append("1-year return is weak")

    if drawdown.iloc[-1] < -0.25:
        score -= 1
        notes.append("asset remains in a deep drawdown")

    if vol60.iloc[-1] < vol60.quantile(0.6):
        score += 0.5
        notes.append("medium-term volatility is not extreme")

    vol_ma60 = volume.rolling(60, min_periods=1).mean()
    if volume.iloc[-1] > 1.5 * vol_ma60.iloc[-1]:
        notes.append("volume regime recently expanded")

    return {
        "score": clamp_score(score),
        "ma50": ma50,
        "ma200": ma200,
        "ret120": float(ret120.iloc[-1] * 100),
        "ret252": float(ret252.iloc[-1] * 100),
        "drawdown": float(drawdown.iloc[-1] * 100),
        "notes": notes,
    }


def combine_signal(micro_score: int, macro_score: int) -> tuple[str, float]:
    total = 0.45 * micro_score + 0.55 * macro_score
    if total >= 0.75:
        return "BUY", total
    if total <= -0.75:
        return "SELL", total
    return "HOLD", total


def build_chart(asset: str, data: pd.DataFrame, micro: dict, macro: dict, signal: str, strength: float) -> None:
    o = data[f"{asset}_open"].astype(float)
    h = data[f"{asset}_high"].astype(float)
    l = data[f"{asset}_low"].astype(float)
    c = data[f"{asset}_close"].astype(float)
    v = data[f"{asset}_volume"].astype(float)

    start = max(0, len(c) - CANDLE_BARS)
    x = list(range(start, len(c)))

    o_w = o.iloc[start:].tolist()
    h_w = h.iloc[start:].tolist()
    l_w = l.iloc[start:].tolist()
    c_w = c.iloc[start:].tolist()
    v_w = v.iloc[start:].tolist()

    ma20_w  = micro["ma20"].iloc[start:].tolist()
    ma50_w  = macro["ma50"].iloc[start:].tolist()
    ma200_w = macro["ma200"].iloc[start:].tolist()
    vol_ma  = v.rolling(VOL_MA, min_periods=1).mean().iloc[start:].tolist()

    delta = [c_w[i] - o_w[i] for i in range(len(c_w))]
    vol_colors = ["#2ca02c" if d >= 0 else "#d62728" for d in delta]

    signal_color = {"BUY": "#2ca02c", "SELL": "#d62728", "HOLD": "#d4af37"}.get(signal, "white")
    micro_text = " | ".join(micro["notes"][:3])
    macro_text = " | ".join(macro["notes"][:3])
    subtitle = (
        f"Signal: <b><span style='color:{signal_color}'>{signal}</span></b> "
        f"(strength {strength:+.2f})  |  "
        f"Micro: {micro['score']}  Macro: {macro['score']}"
    )

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.70, 0.30],
        subplot_titles=(
            f"{asset.replace('_', ' ')} — last {CANDLE_BARS} bars",
            "Volume",
        ),
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=x, open=o_w, high=h_w, low=l_w, close=c_w,
            name="OHLC",
            increasing_line_color="#2ca02c",
            decreasing_line_color="#d62728",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=x, y=ma20_w, mode="lines", name="Micro MA20",
                   line=dict(color="#1f77b4", width=1.4)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=x, y=ma50_w, mode="lines", name="Macro MA50",
                   line=dict(color="#9467bd", width=1.2, dash="dash")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=x, y=ma200_w, mode="lines", name="Macro MA200",
                   line=dict(color="#ff7f0e", width=1.6, dash="dot")),
        row=1, col=1,
    )

    # Volume
    fig.add_trace(
        go.Bar(x=x, y=v_w, name="Volume",
               marker=dict(color=vol_colors), opacity=0.8),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=x, y=vol_ma, mode="lines", name=f"Vol MA{VOL_MA}",
                   line=dict(color="white", width=1.2, dash="dash")),
        row=2, col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=(
                f"{asset.replace('_', ' ')} — Signal Analysis<br>"
                f"<sup>{subtitle}</sup><br>"
                f"<sup style='color:#aaa'>Micro: {micro_text}</sup><br>"
                f"<sup style='color:#aaa'>Macro: {macro_text}</sup>"
            ),
            x=0.5, xanchor="center",
        ),
        height=750,
        width=1400,
        hovermode="x unified",
        bargap=0.0,
        paper_bgcolor="#0b1118",
        plot_bgcolor="#121a24",
        margin=dict(l=70, r=30, t=130, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    fig.update_xaxes(rangeslider_visible=False, showgrid=True, gridcolor="rgba(196,208,220,0.08)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(196,208,220,0.08)")
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)

    out_file = OUT_DIR / f"{asset}_signal_analysis.html"
    fig.write_html(
        out_file,
        include_plotlyjs=True,
        full_html=True,
        config={"responsive": True, "displaylogo": False, "scrollZoom": True},
    )


def write_report(rows: list[dict]) -> None:
    report = [
        "Micro and Macro Signal Analysis",
        "=" * 80,
        "",
    ]
    for row in rows:
        report.append(row["asset"].replace("_", " "))
        report.append("-" * len(row["asset"].replace("_", " ")))
        report.append(
            f"Signal: {row['signal']} (strength {row['strength']:+.2f}) | "
            f"Micro score {row['micro_score']}, Macro score {row['macro_score']}"
        )
        report.append(
            f"Micro snapshot: RSI14={row['rsi14']:.2f}, 5-bar momentum={row['mom5']:+.2f}%"
        )
        report.append(
            f"Macro snapshot: 120-bar return={row['ret120']:+.2f}%, "
            f"252-bar return={row['ret252']:+.2f}%, current drawdown={row['drawdown']:.2f}%"
        )
        report.append(f"Micro reasoning: {row['micro_notes']}")
        report.append(f"Macro reasoning: {row['macro_notes']}")
        report.append("")

    (OUT_DIR / "asset_signals_report.txt").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing file: {DATA_PATH.resolve()}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    rows = []
    for asset in ASSETS:
        close = df[f"{asset}_close"].astype(float)
        volume = df[f"{asset}_volume"].astype(float)

        micro = micro_analysis(close, volume)
        macro = macro_analysis(close, volume)
        signal, strength = combine_signal(micro["score"], macro["score"])

        build_chart(asset, df, micro, macro, signal, strength)

        rows.append({
            "asset": asset,
            "signal": signal,
            "strength": strength,
            "micro_score": micro["score"],
            "macro_score": macro["score"],
            "rsi14": float(micro["rsi14"].iloc[-1]),
            "mom5": micro["mom5"],
            "ret120": macro["ret120"],
            "ret252": macro["ret252"],
            "drawdown": macro["drawdown"],
            "micro_notes": "; ".join(micro["notes"]),
            "macro_notes": "; ".join(macro["notes"]),
        })

    write_report(rows)
    print(f"Saved charts + report to: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
