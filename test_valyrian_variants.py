"""
Test multiple Valyrian Steel strategy variants.
Evaluates on full dataset + split halves to check robustness.
"""
import pandas as pd
import numpy as np
import math

DATA_PATH = "dataset_quantguildapp.csv"
PREFIX = "Valyrian_Steel"
STARTING_CASH = 10_000.0

MAESTRO_COLS = ["Ace", "King", "Queen", "Jack", "Black_Joker", "Red_Joker"]


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.sort_values("timestamp").reset_index(drop=True)
    bars = []
    for _, row in df.iterrows():
        bar = {
            "timestamp": str(row["timestamp"])[:10],
            "open": float(row[f"{PREFIX}_open"]),
            "high": float(row[f"{PREFIX}_high"]),
            "low": float(row[f"{PREFIX}_low"]),
            "close": float(row[f"{PREFIX}_close"]),
            "volume": float(row.get(f"{PREFIX}_volume", 0)),
        }
        for col in MAESTRO_COLS:
            bar[col] = float(row.get(col, 0))
        bars.append(bar)
    return bars


def backtest(strategy_class, bars):
    """Run backtest matching backtester.py logic exactly."""
    strat = strategy_class()
    cash = STARTING_CASH
    shares = 0.0
    position = "FLAT"
    prev_value = STARTING_CASH
    daily_pnl = []
    trade_count = 0

    for bar in bars:
        signal = strat.step(bar)
        price = bar["close"]

        if signal == "LONG":
            if position == "FLAT":
                qty = cash // price
                if qty > 0:
                    shares = qty; cash -= qty * price; position = "LONG"; trade_count += 1
            elif position == "SHORT":
                cash -= shares * price; shares = 0
                qty = cash // price
                if qty > 0:
                    shares = qty; cash -= qty * price; position = "LONG"; trade_count += 1
        elif signal == "SHORT":
            if position == "FLAT":
                qty = cash // price
                if qty > 0:
                    shares = qty; cash += qty * price; position = "SHORT"; trade_count += 1
            elif position == "LONG":
                cash += shares * price; shares = 0
                qty = cash // price
                if qty > 0:
                    shares = qty; cash += qty * price; position = "SHORT"; trade_count += 1
        elif signal == "FLAT":
            if position == "LONG":
                cash += shares * price; shares = 0; position = "FLAT"; trade_count += 1
            elif position == "SHORT":
                cash -= shares * price; shares = 0; position = "FLAT"; trade_count += 1

        if position == "LONG":
            value = cash + shares * price
        elif position == "SHORT":
            value = cash - shares * price
        else:
            value = cash

        pnl = value - prev_value
        daily_pnl.append(pnl)
        prev_value = value

    if position != "FLAT":
        last_price = bars[-1]["close"]
        if position == "LONG":
            cash += shares * last_price
        else:
            cash -= shares * last_price
        prev_value = cash

    final_value = prev_value
    total_return = (final_value - STARTING_CASH) / STARTING_CASH * 100
    returns_arr = np.array(daily_pnl) / STARTING_CASH
    sharpe = 0.0
    if len(returns_arr) > 1 and returns_arr.std() > 0:
        sharpe = float((returns_arr.mean() / returns_arr.std()) * np.sqrt(252))

    return {
        "return": round(total_return, 2),
        "sharpe": round(sharpe, 4),
        "trades": trade_count,
    }


# --- Strategy Variants ---

class Variant0_CurrentWMA:
    """Current strategy: WMA crossover fast=2, slow=5"""
    def __init__(self):
        self.prices = []
        FAST, SLOW = 2, 5
        self._wf = [math.exp(-1 + i / (FAST - 1)) if FAST > 1 else 1.0 for i in range(FAST)]
        self._wf_sum = sum(self._wf)
        self._ws = [math.exp(-1 + i / (SLOW - 1)) if SLOW > 1 else 1.0 for i in range(SLOW)]
        self._ws_sum = sum(self._ws)
        self.FAST = FAST
        self.SLOW = SLOW

    def step(self, bar):
        self.prices.append(bar["close"])
        if len(self.prices) < self.SLOW:
            return "FLAT"
        ma_fast = sum(w * p for w, p in zip(self._wf, self.prices[-self.FAST:])) / self._wf_sum
        ma_slow = sum(w * p for w, p in zip(self._ws, self.prices[-self.SLOW:])) / self._ws_sum
        return "LONG" if ma_fast > ma_slow else "SHORT"


class Variant1_PureMaestro:
    """Only trade on Maestro consensus >= 2, FLAT otherwise"""
    def __init__(self):
        pass

    def step(self, bar):
        maestro_sum = int(bar["Ace"] + bar["King"] + bar["Queen"] +
                         bar["Jack"] + bar["Black_Joker"] + bar["Red_Joker"])
        if maestro_sum >= 2:
            return "LONG"
        if maestro_sum <= -2:
            return "SHORT"
        return "FLAT"


class Variant2_MaestroMomentum:
    """Maestro consensus + large-move momentum, FLAT otherwise"""
    def __init__(self, threshold=1.5):
        self.prices = []
        self.threshold = threshold

    def step(self, bar):
        price = bar["close"]
        self.prices.append(price)

        maestro_sum = int(bar["Ace"] + bar["King"] + bar["Queen"] +
                         bar["Jack"] + bar["Black_Joker"] + bar["Red_Joker"])

        if maestro_sum >= 2:
            return "LONG"
        if maestro_sum <= -2:
            return "SHORT"

        if len(self.prices) < 2:
            return "FLAT"

        ret = (price - self.prices[-2]) / self.prices[-2] * 100
        if ret > self.threshold:
            return "LONG"
        if ret < -self.threshold:
            return "SHORT"

        return "FLAT"


class Variant3_MaestroWMA:
    """WMA cross as base, but Maestro consensus overrides when strong"""
    def __init__(self):
        self.prices = []
        FAST, SLOW = 2, 5
        self._wf = [math.exp(-1 + i / (FAST - 1)) if FAST > 1 else 1.0 for i in range(FAST)]
        self._wf_sum = sum(self._wf)
        self._ws = [math.exp(-1 + i / (SLOW - 1)) if SLOW > 1 else 1.0 for i in range(SLOW)]
        self._ws_sum = sum(self._ws)
        self.FAST = FAST
        self.SLOW = SLOW

    def step(self, bar):
        price = bar["close"]
        self.prices.append(price)

        maestro_sum = int(bar["Ace"] + bar["King"] + bar["Queen"] +
                         bar["Jack"] + bar["Black_Joker"] + bar["Red_Joker"])

        # Strong Maestro signal overrides
        if maestro_sum >= 2:
            return "LONG"
        if maestro_sum <= -2:
            return "SHORT"

        # Otherwise use WMA cross
        if len(self.prices) < self.SLOW:
            return "FLAT"
        ma_fast = sum(w * p for w, p in zip(self._wf, self.prices[-self.FAST:])) / self._wf_sum
        ma_slow = sum(w * p for w, p in zip(self._ws, self.prices[-self.SLOW:])) / self._ws_sum
        return "LONG" if ma_fast > ma_slow else "SHORT"


class Variant4_MaestroGap:
    """Maestro consensus + gap continuation (close vs open), FLAT otherwise"""
    def __init__(self):
        pass

    def step(self, bar):
        maestro_sum = int(bar["Ace"] + bar["King"] + bar["Queen"] +
                         bar["Jack"] + bar["Black_Joker"] + bar["Red_Joker"])

        if maestro_sum >= 2:
            return "LONG"
        if maestro_sum <= -2:
            return "SHORT"

        # Gap continuation: if close > open, momentum up
        if bar["close"] > bar["open"]:
            return "LONG"
        elif bar["close"] < bar["open"]:
            return "SHORT"
        return "FLAT"


class Variant5_1BarMomentum:
    """Simple 1-bar momentum (like Pieces/Solaris)"""
    def __init__(self):
        self.prev_close = None

    def step(self, bar):
        price = bar["close"]
        if self.prev_close is None:
            self.prev_close = price
            return "FLAT"
        direction = "LONG" if price > self.prev_close else "SHORT"
        self.prev_close = price
        return direction


class Variant6_MaestroHold:
    """Maestro consensus with position holding until opposite signal"""
    def __init__(self):
        self.prev_pos = "FLAT"

    def step(self, bar):
        maestro_sum = int(bar["Ace"] + bar["King"] + bar["Queen"] +
                         bar["Jack"] + bar["Black_Joker"] + bar["Red_Joker"])

        if maestro_sum >= 2:
            self.prev_pos = "LONG"
        elif maestro_sum <= -2:
            self.prev_pos = "SHORT"
        # else: hold previous position (don't go FLAT)

        return self.prev_pos


class Variant7_MaestroMomentumHold:
    """Maestro + large-move momentum, HOLD position between signals"""
    def __init__(self, threshold=1.5):
        self.prices = []
        self.threshold = threshold
        self.prev_pos = "FLAT"

    def step(self, bar):
        price = bar["close"]
        self.prices.append(price)

        maestro_sum = int(bar["Ace"] + bar["King"] + bar["Queen"] +
                         bar["Jack"] + bar["Black_Joker"] + bar["Red_Joker"])

        if maestro_sum >= 2:
            self.prev_pos = "LONG"
            return "LONG"
        if maestro_sum <= -2:
            self.prev_pos = "SHORT"
            return "SHORT"

        if len(self.prices) >= 2:
            ret = (price - self.prices[-2]) / self.prices[-2] * 100
            if ret > self.threshold:
                self.prev_pos = "LONG"
                return "LONG"
            if ret < -self.threshold:
                self.prev_pos = "SHORT"
                return "SHORT"

        return self.prev_pos


if __name__ == "__main__":
    print("Loading data...")
    bars = load_data()
    half = len(bars) // 2
    first_half = bars[:half]
    second_half = bars[half:]

    variants = [
        ("V0: Current WMA f=2/s=5", Variant0_CurrentWMA),
        ("V1: Pure Maestro (cons>=2)", Variant1_PureMaestro),
        ("V2: Maestro+Momentum t=1.0", lambda: Variant2_MaestroMomentum(1.0)),
        ("V2: Maestro+Momentum t=1.25", lambda: Variant2_MaestroMomentum(1.25)),
        ("V2: Maestro+Momentum t=1.5", lambda: Variant2_MaestroMomentum(1.5)),
        ("V2: Maestro+Momentum t=2.0", lambda: Variant2_MaestroMomentum(2.0)),
        ("V3: Maestro+WMA override", Variant3_MaestroWMA),
        ("V4: Maestro+Gap continuation", Variant4_MaestroGap),
        ("V5: 1-bar momentum", Variant5_1BarMomentum),
        ("V6: Maestro hold position", Variant6_MaestroHold),
        ("V7: Maestro+Mom hold t=1.0", lambda: Variant7_MaestroMomentumHold(1.0)),
        ("V7: Maestro+Mom hold t=1.5", lambda: Variant7_MaestroMomentumHold(1.5)),
    ]

    print(f"\n{'Variant':<32} {'Full':>10} {'1stHalf':>10} {'2ndHalf':>10} {'Sharpe':>8} {'Trades':>7}")
    print("-" * 82)

    for name, cls in variants:
        # Handle both class and lambda constructors
        if callable(cls) and not isinstance(cls, type):
            full = backtest(cls, bars)
            h1 = backtest(cls, first_half)
            h2 = backtest(cls, second_half)
        else:
            full = backtest(cls, bars)
            h1 = backtest(cls, first_half)
            h2 = backtest(cls, second_half)

        # Mark if both halves are positive
        both_ok = "+" if h1["return"] > 0 and h2["return"] > 0 else " "
        print(f"{name:<32} {full['return']:>9.0f}% {h1['return']:>9.0f}% {h2['return']:>9.0f}% {full['sharpe']:>8.4f} {full['trades']:>7} {both_ok}")
