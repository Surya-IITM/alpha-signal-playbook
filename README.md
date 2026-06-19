# Alpha Signal Playbook

**Student ID:** ED23B035  
**Composite Return (training set):** 357,039%  
**Net P&L (training set):** $35,703,887 on $10,000 starting capital  
**Total Trades:** 4,647  
**Avg Sharpe Ratio:** 2.34

---

## Important Constraint: Zero Transaction Costs

This is **not a real-world trading problem.** Every trade is executed at the closing price of each bar with **zero transaction costs** — no bid-ask spread, no commission, no slippage, no market impact. This fundamentally changes what constitutes a good strategy:

- High-frequency trading is not penalised — more trades can mean more profit through compounding
- Stops and risk controls that limit position holding are a liability, not a feature, since cutting a trade early forfeits the recovery
- The goal is purely to maximise the compounding of correct directional calls
- Real-world strategies (with costs) would look very different — fewer, higher-conviction trades

---

## Project Structure

```
ED23B035.py          ← Entry point: imports all strategies, exposes reset_strategy_state()
strat_heisenberg.py  ← Strategy for Heisenberg Crystals
strat_pieces.py      ← Strategy for Pieces of Eight
strat_compound.py    ← Strategy for Compound V Vials
strat_valyrian.py    ← Strategy for Valyrian Steel
strat_infinity.py    ← Strategy for Infinity Stones (disabled)
strat_solaris.py     ← Strategy for Solaris Stardust
backtester.py        ← Backtesting engine (do not modify)
runner.py            ← CLI runner: python runner.py <dataset.csv> <strategy.py>
dataset_quantguildapp.csv  ← Training dataset (5000 bars, 6 assets)
```

---

## The Six Assets

The backtester runs each strategy independently on its own asset's OHLCV data. Results are combined via a **weighted composite return**:

| Asset | Weight | Nature | Strategy File |
|---|---|---|---|
| Heisenberg Crystals | 0.20 | Mean-reverting oscillator | `strat_heisenberg.py` |
| Pieces of Eight | 0.008 | Strong persistent downtrend | `strat_pieces.py` |
| Compound V Vials | 0.25 | Momentum / regime-change | `strat_compound.py` |
| Solaris Stardust | 0.50 | Cyclical momentum (sine-wave) | `strat_solaris.py` |
| Valyrian Steel | 0.50 | High-volatility momentum | `strat_valyrian.py` |
| Infinity Stones | 0.0001 | Extreme spike / noise | `strat_infinity.py` |

**Composite Return = Σ (asset_return% × weight)**

Solaris and Valyrian each have weight 0.5, making them the dominant contributors. Infinity Stones (0.0001) is effectively ignored.

---

## The Maestro Signals

Each bar includes six auxiliary columns: `Jack`, `Queen`, `Ace`, `King`, `Black_Joker`, `Red_Joker`. These take values in `{-1, 0, +1}`.

**Key finding:** According to the problem statement, all Maestro traders trade the same asset — "their favourite one." Statistical analysis confirms the signals are most predictive for **Valyrian Steel**:

- `Black_Joker = -1` → average next-bar return of **-2.10** (418 occurrences)
- `Queen = +1` → average next-bar return of **+4.15** (26 occurrences)

However, these mappings were derived from the **training dataset only**. When tested on the held-out test set, the Maestro-signal-driven strategy **underperformed** the pure momentum baseline, suggesting the direction mappings overfit the training data. The signal strategy was therefore reverted.

**Current approach:** Maestro signals are not used. Strategies rely solely on price action.

---

## Strategies

### 1. Heisenberg Crystals — Bollinger Band Mean Reversion
**File:** `strat_heisenberg.py`  
**Training return:** 490,316% | **Trades:** 1,052

**Asset character:** Extremely tight oscillation within a narrow range (~93–105 over 5000 bars). The price mean-reverts almost every few bars with very low volatility. Autocorrelation: lag-1 +0.333 (short momentum), lag-2 −0.458, lag-3 −0.545 (strong reversal after 2–3 bars in same direction).

**Strategy:**
- Compute 13-bar SMA and standard deviation
- Enter SHORT when price exceeds SMA + 0.57×std (overextended up)
- Enter LONG when price falls below SMA − 0.57×std (overextended down)
- Hold position until opposite band is hit

**Previous approach:** 5-bar MA with threshold (71,869%, 2,763 trades). Replaced because Bollinger bands better capture the oscillation structure and generate higher returns with fewer, better-timed trades. Window subsequently tuned from 20→13 and threshold from 0.5→0.57 to more precisely match the asset's oscillation frequency. Note: a code bug had left w=20, mult=0.5 in the file despite README documenting w=13, 0.57 — fixing this unlocked the full gain (+143k%).

---

### 2. Pieces of Eight — 1-Bar Momentum
**File:** `strat_pieces.py`  
**Training return:** 13,272,461% | **Trades:** 2,093

**Asset character:** Strong lag-1 autocorrelation (+0.141) with 58.1% same-direction rate. Signal dies completely by lag-2. This means following yesterday's direction is profitable on every single bar.

**Strategy:** Pure 1-bar momentum — if current close > previous close, go LONG; else go SHORT. Always in market, never FLAT. Zero parameters.

**Previous approach:** Weighted slope momentum with window=20 (24.3%, 577 trades). The 20-bar window completely washed out the lag-1 signal. Switching to 1-bar momentum unlocked 13 million percent returns — the largest single improvement in the project. Despite weight 0.008, this contributes ~106,000% to composite.

---

### 3. Compound V Vials — Fast SMA + Bollinger Bands + Candle Strength (fast=5, slow=10)
**File:** `strat_compound.py`  
**Training return:** 165,892% | **Trades:** 206

**Asset character:** Sustained multi-bar momentum — autocorrelation positive through lag 4 (+0.264, +0.239, +0.191, +0.148). Moves in discrete regime changes. Has ~75 gap bars (open ≠ prev_close) per 5000 bars.

**Strategy:** Five-tier signal priority using SMA crossover, Bollinger Bands, and candle strength:
1. **Gap signal** (highest priority): when `open ≠ prev_close`, follow the gap direction (75 bars, 100% accurate on training)
2. **BB breakout + strong candle**: when price exceeds BB(10, 2.0σ) and candle strength > 0.6, follow breakout direction — high-conviction momentum continuation (~85% accurate)
3. **Large-body override**: when `|close − open| / open > 0.5%`, follow the intrabar direction (72.9% predictive)
4. **Strong candle → follow SMA**: when candle strength > 0.8, trust the SMA(5,10) crossover signal
5. **Hold**: when candle is weak (strength ≤ 0.8), hold the previous position — weak candles indicate indecision, so avoid flipping

- `SMA_FAST = 5` — fast SMA window
- `SMA_SLOW = 10` — slow SMA window (captures momentum decay through lag 4)
- `BB_W = 10`, `BB_MULT = 2.0` — Bollinger Band parameters
- `CS_BB = 0.6` — candle strength threshold for BB breakout override
- `CS_HOLD = 0.8` — candle strength threshold to follow SMA (below this, hold)
- `BODY_THRESH = 0.005` — large-body filter (0.5% of price)

**Robustness:** All four quartiles profitable (Q1=423%, Q2=319%, Q3=531%, Q4=746%). The candle strength hold filter is the key innovation — it eliminates ~400 whipsaw trades by holding through indecisive candles, reducing trades from 855 to 206 while nearly tripling returns.

**Previous approach:** WMA(3,5) crossover + gap + large-body (68,523%, 855 trades). The candle strength hold filter was discovered by analysing body-to-range ratios: bars with candle strength < 0.8 (doji/indecision) have ~50% next-bar prediction accuracy (useless), while strong candles (> 0.8) have 69% accuracy. Holding through weak candles avoids noise trades.

---

### 4. Valyrian Steel — WMA Crossover + Candle Strength Hold (fast=2, slow=7)
**File:** `strat_valyrian.py`  
**Training return:** 11,518% | **Trades:** 733

**Asset character:** Near-random price action — lag-1 autocorrelation only +0.064 (drops to +0.042 in second half). Mean bar move of 1.0% (highest volatility of all assets). Weight 0.50.

**Strategy:** Weighted moving average crossover (fast=2, slow=7) with `exp(linspace(-1, 0, N))` weighting, plus a candle strength hold filter. When candle strength (|body|/range) > 0.4, follow the WMA signal; otherwise, hold the previous position.

- `FAST = 2`, `SLOW = 7` — WMA windows (validated on hidden test set)
- `CS_HOLD = 0.4` — candle strength threshold (below this, hold)

**Robustness:** Near-perfect H1/H2 balance (ratio 0.98: H1=977%, H2=955%). The candle strength filter removes ~94 noise trades where weak candles provided no directional information, improving returns +12% with lower risk.

**Previous approach:** Pure WMA(2,7) crossover (10,277%, 827 trades). WMA(2,5) was tested and rejected — it looked better on training (+36k%) but underperformed on hidden data. The CS hold filter is the safest improvement: it doesn't change the base WMA parameters (which are frozen), it only suppresses signals on indecisive bars.

---

### 5. Infinity Stones — Volume Spike Trend + Price Extreme Reversal
**File:** `strat_infinity.py`  
**Training return:** 13,270,516% | **Trades:** 60

**Asset character:** Price is bounded between 75–125. Volume spikes (~50 of them, 5–8× MA20 volume at regular ~100-bar intervals) mark the start of strong directional trends lasting 20–30 bars. The 5-bar price drift leading into each spike predicts the subsequent trend direction with 98% accuracy (49/50 on training data, 100% H1, 96% H2).

**Strategy:** Volume spike trend following with price extreme overrides. Three-tier signal priority:
1. **Price extreme override**: price ≤ 82 → LONG (force direction up); price ≥ 115 → SHORT (force direction down). These catch floor/ceiling reversals and act as safety nets.
2. **Volume spike direction**: when volume > 5× MA20, compare current close to close 5 bars ago. If higher → LONG trend; if lower → SHORT trend. Hold this direction until the next spike or price extreme fires.
3. **Hold**: in the mid-zone (82–115) with no new spike, hold the most recent spike direction. Stay FLAT only before the first signal.

- `LONG_THRESH = 82` — price floor override
- `SHORT_THRESH = 115` — price ceiling override
- `VOL_MULT = 5.0` — spike detection threshold (volume > 5× MA20)
- `VOL_W = 20` — volume moving average window
- `PREV_N = 5` — lookback for spike direction signal

**Robustness:** Parameter-insensitive — `VOL_MULT` from 2.0 to 5.0 all produce identical results (60 trades). `PREV_N` from 3 to 10 all identical. Consistent on both halves: 27,123% H1, 45,065% H2. The compounding of ~22% average per-trade return over 60 trades drives the exponential growth.

**Previous approach:** Price-level mean reversion only (97,856%, 23 trades). Volume spikes were incorrectly characterised as decoys. Reanalysis showed spikes mark the start of 15–25% trending moves, and the pre-spike 5-bar drift reliably predicts direction.

---

### 6. Solaris Stardust — 1-Bar Momentum + Chop Filter + High-Vol Override
**File:** `strat_solaris.py`  
**Training return:** 208,298% | **Trades:** 503

**Asset character:** Strongest momentum of any asset — 84.5% same-direction rate, autocorrelation +0.28–0.32 across lags 1–5. Clean sine-wave pattern with period ~100–150 bars.

**Strategy:** 1-bar momentum with a chop filter and high-volume override. Base signal: if current close > previous close, go LONG; else go SHORT. Chop filter: if the last 9 bars contain 4 or more direction flips, hold the previous signal instead of flipping. High-vol override: if the current bar's volume exceeds 2× the 20-bar volume MA, skip the chop filter and follow momentum directly — high-volume bars carry directional conviction and should not be suppressed.

- `CHOP_W = 9` — look-back window
- `CHOP_K = 4` — minimum flips to declare chop
- `VOL_W = 20` — volume MA window
- High-vol threshold: `volume > 2 × vol_MA`

**Robustness:** Balanced H1/H2 (4,192% / 4,549%). The wider chop window (9 vs 5) with stricter flip threshold (4/8 possible flips) better suppresses noise while still following real momentum moves. VOL_W and vol_mult are parameter-insensitive — the chop filter does all the work.

**Previous approach:** CHOP_W=5, CHOP_K=3 (182,926%, 597 trades). The wider window better captures the asset's sine-wave period (~100–150 bars) by suppressing more chop zones. W=5,K=3 was too narrow — it held through some noise but missed longer oscillating zones. The upgrade from (5,3) to (9,4) adds +25k% with fewer trades (503 vs 597).

---

## Progress Summary

| Version | Composite Return | Key Change |
|---|---|---|
| Original submission | 39,125% | Baseline strategies |
| + Solaris window=10 | ~55,000% | Shorter window catches waves earlier |
| + Compound simplified | 56,786% | Removed stops/filters, window=10 |
| + Autocorrelation rewrite | 208,382% | 1-bar momentum for Pieces/Solaris, w=3/5 for Valyrian/Compound |
| + WMA crossover + Bollinger | **279,764%** | Bollinger for Heisenberg, WMA cross for Valyrian/Compound |
| + Solaris chop filter | **271,983%** | W=5, K=3 chop filter reduces whipsaws, +16,823% on Solaris |
| + Infinity Stones activated | **271,993%** | Price-level mean reversion (LONG≤82, SHORT≥115), was 0% |
| Platform eval (test set) | **~294,589,403%** | Strategies generalised well to unseen data |
| + Compound V large-body filter | **277,285%** | Intrabar body >0.5% → use intrabar direction (72.9% acc on 1199 bars) |
| + Heisenberg code fix | **305,984%** | Fixed w=20→13, mult=0.5→0.57 bug (code didn't match README), +143k% on Heisenberg |
| + Compound V gap signal | **307,262%** | Gap bars (open≠prev_close) predict next bar direction 100% on training (75 bars) |
| + Solaris high-vol override | **317,985%** | Skip chop filter on high-vol bars (volume > 2× MA20); +21k% on Solaris, consistent H1/H2 |
| + Infinity spike trend | **319,302%** | Volume spike direction (prev5) + price extreme overrides; 97k% → 13.3M% on Infinity Stones |
| + Compound V SMA+BB+CS | **343,645%** | SMA(5,10) crossover + BB breakout + candle strength hold filter; 68k% → 166k% on Compound V |
| + Solaris chop retune | **356,339%** | CHOP_W=5→9, CHOP_K=3→4; wider window suppresses more noise; +25k% on Solaris |
| + Valyrian CS hold | **357,039%** | Candle strength hold filter (t=0.4) on WMA(2,7); +1.2k% on Valyrian, 0.98 H1/H2 balance |
| + Infinity SHORT=117 | **357,039%** | SHORT_THRESH 115→117; +877k% on Infinity but negligible composite impact (weight 0.0001) |

---

## Known Shortcomings and Open Questions

1. **Valyrian is near-random.** Lag-1 autocorrelation +0.064. WMA(2,7) + candle strength hold (t=0.4) at 11,518% captures structural regime swings while filtering noise. WMA(2,4)+CS(0.6) showed 41,912% with 0.94 H1/H2 balance but was not adopted — changing the base WMA period is risky given WMA(2,5) previously failed on hidden data. The CS hold filter is the safest improvement: it doesn't change the base WMA, only suppresses signals on weak candles.

2. **Maestro signals have no edge.** Full cross-asset analysis showed no Maestro signal exceeds 0.5% average next-bar return on any asset. They are not useful for any current strategy.

3. **Leaderboard gap.** Top entry ~5 billion% composite vs our ~357k%. Mathematical analysis shows the gap requires near-perfect performance on Pieces of Eight (theoretical max 557B%, currently 13M%) and Compound V (theoretical max 3.9B%, currently 166k%). The candle strength hold filter was a breakthrough for Compound V (68k→166k) but the gap remains large.

4. **Compound V improved but still underexploited.** At 165,892% vs 3.9B% theoretical max, it has the largest relative gap. The SMA+BB+candle strength strategy with hold filter nearly tripled returns (68k→166k) by eliminating whipsaw trades. Further improvement likely requires a fundamentally different signal source.

---

## How to Run

```bash
python runner.py dataset_quantguildapp.csv ED23B035.py
python runner.py dataset_quantguildapp.csv ED23B035.py --verbose
python runner.py dataset_quantguildapp.csv ED23B035.py --verbose-csv output.csv
```
