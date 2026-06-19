import pandas as pd
import numpy as np
from scipy import stats
from scipy.fft import fft
import warnings
warnings.filterwarnings('ignore')

# Load data
df = pd.read_csv('dataset_quantguildapp.csv')
print(f"Total rows: {len(df)}")

# Extract Valyrian Steel data
vs = pd.DataFrame({
    'timestamp': df['timestamp'],
    'open': df['Valyrian_Steel_open'],
    'high': df['Valyrian_Steel_high'],
    'low': df['Valyrian_Steel_low'],
    'close': df['Valyrian_Steel_close'],
    'volume': df['Valyrian_Steel_volume'],
})

print(f"\nValyrian Steel data shape: {vs.shape}")
print(f"First 5 rows:\n{vs.head()}")
print(f"\nBasic stats:\n{vs[['open','high','low','close','volume']].describe()}")

# Compute returns
vs['return_pct'] = vs['close'].pct_change() * 100
vs['return_abs'] = vs['close'].diff()
vs['direction'] = np.sign(vs['return_pct'])

print(f"\n=== AUTOCORRELATION ANALYSIS (Lags 1-10) ===")
returns = vs['return_pct'].dropna()
for lag in range(1, 11):
    acf = returns.autocorr(lag=lag)
    print(f"Lag {lag:2d}: {acf:8.5f}")

print(f"\n=== DISTRIBUTION OF BAR RETURNS ===")
print(f"Mean return: {returns.mean():.6f}%")
print(f"Std dev: {returns.std():.6f}%")
print(f"Skewness: {stats.skew(returns):.6f}")
print(f"Kurtosis: {stats.kurtosis(returns):.6f}")
print(f"Min: {returns.min():.6f}%")
print(f"Max: {returns.max():.6f}%")
print(f"25th percentile: {returns.quantile(0.25):.6f}%")
print(f"50th percentile: {returns.quantile(0.50):.6f}%")
print(f"75th percentile: {returns.quantile(0.75):.6f}%")
print(f"95th percentile: {returns.quantile(0.95):.6f}%")
print(f"99th percentile: {returns.quantile(0.99):.6f}%")

print(f"\n=== OHLC RELATIONSHIPS ===")
# Does close > open predict next bar direction?
vs['close_gt_open'] = (vs['close'] > vs['open']).astype(int)
vs['next_direction'] = vs['direction'].shift(-1)
valid = vs['close_gt_open'].notna() & vs['next_direction'].notna()
cgo_next = vs[valid].copy()

up_bars = cgo_next[cgo_next['close_gt_open'] == 1]
up_next_up = (up_bars['next_direction'] > 0).sum()
up_next_down = (up_bars['next_direction'] < 0).sum()
up_next_flat = (up_bars['next_direction'] == 0).sum()

down_bars = cgo_next[cgo_next['close_gt_open'] == 0]
down_next_up = (down_bars['next_direction'] > 0).sum()
down_next_down = (down_bars['next_direction'] < 0).sum()
down_next_flat = (down_bars['next_direction'] == 0).sum()

print(f"Bars where close > open: {len(up_bars)}")
print(f"  -> Next bar up: {up_next_up} ({100*up_next_up/len(up_bars):.2f}%)")
print(f"  -> Next bar down: {up_next_down} ({100*up_next_down/len(up_bars):.2f}%)")
print(f"  -> Next bar flat: {up_next_flat} ({100*up_next_flat/len(up_bars):.2f}%)")

print(f"Bars where close <= open: {len(down_bars)}")
print(f"  -> Next bar up: {down_next_up} ({100*down_next_up/len(down_bars):.2f}%)")
print(f"  -> Next bar down: {down_next_down} ({100*down_next_down/len(down_bars):.2f}%)")
print(f"  -> Next bar flat: {down_next_flat} ({100*down_next_flat/len(down_bars):.2f}%)")

# Intra-bar range
vs['range_pct'] = ((vs['high'] - vs['low']) / vs['open']) * 100
vs['body_pct'] = np.abs(vs['close'] - vs['open']) / vs['open'] * 100
vs['upper_wick'] = (vs['high'] - np.maximum(vs['close'], vs['open'])) / vs['open'] * 100
vs['lower_wick'] = (np.minimum(vs['close'], vs['open']) - vs['low']) / vs['open'] * 100

print(f"\nIntra-bar range stats:")
print(f"Mean high-low range: {vs['range_pct'].mean():.6f}%")
print(f"Mean body size: {vs['body_pct'].mean():.6f}%")
print(f"Mean upper wick: {vs['upper_wick'].mean():.6f}%")
print(f"Mean lower wick: {vs['lower_wick'].mean():.6f}%")

print(f"\n=== VOLUME-RETURN RELATIONSHIP ===")
vol = vs['volume'].dropna()
ret_mag = vs['return_pct'].abs().dropna()
ret_dir = vs['direction'].dropna()

valid_idx = vs['volume'].notna() & vs['return_pct'].notna() & vs['direction'].notna()
vol_ret = vs[valid_idx][['volume', 'return_pct', 'direction']]

corr_vol_ret_mag = vol_ret['volume'].corr(vol_ret['return_pct'].abs())
print(f"Correlation (volume, |return|): {corr_vol_ret_mag:.6f}")

# Volume vs next bar return
vs['next_return'] = vs['return_pct'].shift(-1)
valid_vol_next = vs['volume'].notna() & vs['next_return'].notna()
vol_next = vs[valid_vol_next][['volume', 'next_return']]
corr_vol_next_ret = vol_next['volume'].corr(vol_next['next_return'].abs())
print(f"Correlation (volume, |next_return|): {corr_vol_next_ret:.6f}")

print(f"\n=== REGIME STABILITY (First 2500 vs Last 2500 bars) ===")
first_half = vs[1:2501]
second_half = vs[2501:5001]

print(f"First half (bars 1-2500):")
r1 = first_half['return_pct'].dropna()
print(f"  Mean return: {r1.mean():.6f}%")
print(f"  Std dev: {r1.std():.6f}%")
print(f"  Skewness: {stats.skew(r1):.6f}")
print(f"  Kurtosis: {stats.kurtosis(r1):.6f}")

print(f"Second half (bars 2501-5000):")
r2 = second_half['return_pct'].dropna()
print(f"  Mean return: {r2.mean():.6f}%")
print(f"  Std dev: {r2.std():.6f}%")
print(f"  Skewness: {stats.skew(r2):.6f}")
print(f"  Kurtosis: {stats.kurtosis(r2):.6f}")

# T-test for mean difference
t_stat, p_val = stats.ttest_ind(r1, r2)
print(f"T-test (mean difference): t={t_stat:.6f}, p={p_val:.6f}")

# Levene's test for variance difference
lev_stat, lev_p = stats.levene(r1, r2)
print(f"Levene's test (variance): stat={lev_stat:.6f}, p={lev_p:.6f}")

print(f"\n=== DIRECTIONAL PATTERNS (RUNS ANALYSIS) ===")
direction = vs['direction'].dropna()
direction = direction[direction != 0]  # Remove flat bars

if len(direction) > 0:
    runs = []
    current_run = 1
    for i in range(1, len(direction)):
        if direction.iloc[i] == direction.iloc[i-1]:
            current_run += 1
        else:
            runs.append(current_run)
            current_run = 1
    runs.append(current_run)
    
    print(f"Total non-flat bars: {len(direction)}")
    print(f"Total runs: {len(runs)}")
    print(f"Average run length: {np.mean(runs):.2f}")
    print(f"Max run length: {max(runs)}")
    print(f"Run length distribution:")
    for length in range(1, 8):
        count = sum(1 for r in runs if r == length)
        pct = 100 * count / len(runs)
        print(f"  Length {length}: {count:3d} ({pct:5.2f}%)")

print(f"\n=== REVERSAL PATTERNS ===")
for n_bars in [2, 3, 4, 5]:
    reversals = 0
    total = 0
    for i in range(n_bars, len(vs)-1):
        # Check if last n_bars all have same direction
        last_n = vs['direction'].iloc[i-n_bars+1:i+1].dropna()
        if len(last_n) == n_bars and len(set(last_n)) == 1 and last_n.iloc[0] != 0:
            total += 1
            if vs['direction'].iloc[i+1] != last_n.iloc[0] and vs['direction'].iloc[i+1] != 0:
                reversals += 1
    
    if total > 0:
        print(f"After {n_bars} bars same direction: {reversals}/{total} reversed ({100*reversals/total:.2f}%)")

print(f"\n=== HIGH-LOW RANGE PREDICTION ===")
vs['range'] = vs['high'] - vs['low']
vs['next_ret_sign'] = vs['return_pct'].shift(-1).apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
vs['next_ret_mag'] = vs['return_pct'].shift(-1).abs()

valid_range = vs['range'].notna() & vs['next_ret_sign'].notna() & vs['next_ret_mag'].notna()
range_data = vs[valid_range][['range', 'next_ret_sign', 
