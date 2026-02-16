#!/usr/bin/env python
# coding: utf-8

# In[2]:


"""
YIELD CURVE MONITOR
Institutional Grade Macro Signal Tool

Data Source: FRED (Federal Reserve Economic Data)
Author: Quantitative Research
Version: 1.0
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fredapi import Fred
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION PARAMETERS
# =============================================================================

START_DATE = "1990-01-01"
OUTPUT_DIR = "yield_curve_outputs"
ROLLING_WINDOW_YEARS = 10  # Rolling percentile window in years

# FRED series identifiers
SERIES = {
    "DGS2": "US 2Y Treasury Yield",
    "DGS10": "US 10Y Treasury Yield",
    "DGS3MO": "US 3M Treasury Yield"
}

# =============================================================================
# 1. INITIALIZE FRED CONNECTION
# =============================================================================

print("\n" + "="*80)
print("YIELD CURVE MONITOR - INSTITUTIONAL EDITION")
print("="*80)

# Validate FRED API key
api_key = os.environ.get('FRED_API_KEY')
if not api_key:
    print("ERROR: FRED_API_KEY environment variable not found")
    print("Please set using: conda env config vars set FRED_API_KEY=your_key")
    print("Then reactivate environment: conda deactivate && conda activate <env>")
    exit(1)

# Initialize FRED client
fred = Fred(api_key=api_key)
print("FRED API connection established")

# =============================================================================
# 2. DATA ACQUISITION
# =============================================================================

print("\n" + "-"*80)
print("DATA ACQUISITION")
print("-"*80)

df = pd.DataFrame()

for series_id, description in SERIES.items():
    try:
        data = fred.get_series(series_id, observation_start=START_DATE)
        df[series_id] = data
        print(f"  ✓ {description:<30} ({series_id}): {len(data):,} observations")
    except Exception as e:
        print(f"  ✗ Failed to fetch {series_id}: {str(e)}")
        raise

# Data preprocessing
df = df.sort_index()                      # Ensure chronological order
df = df.ffill()                            # Forward fill weekends/holidays
df = df.dropna()                            # Remove any remaining NaN at beginning

print(f"\nData Period: {df.index[0].date()} to {df.index[-1].date()}")
print(f"Trading Days: {len(df):,}")

# =============================================================================
# 3. SIGNAL CALCULATION
# =============================================================================

print("\n" + "-"*80)
print("SIGNAL CALCULATION")
print("-"*80)

# Calculate slopes in basis points (1% = 100 bps)
df['2s10s'] = (df['DGS10'] - df['DGS2']) * 100
df['3m10y'] = (df['DGS10'] - df['DGS3MO']) * 100

# Calculate rolling percentiles
window_days = ROLLING_WINDOW_YEARS * 252  # Trading days per year
print(f"Computing {ROLLING_WINDOW_YEARS}-year rolling percentiles (window={window_days} days)...")

def _rolling_percentile(x):
    """
    Calculate the percentile rank of the most recent observation
    within the rolling window. Returns value in [0,1].
    """
    if len(x) < 252:  # Minimum 1 year of data required
        return np.nan
    return (x <= x[-1]).sum() / len(x)

df['2s10s_percentile'] = df['2s10s'].rolling(
    window=window_days, 
    min_periods=252
).apply(_rolling_percentile, raw=True)

# Regime classification
df['regime'] = 'NORMAL'
df.loc[df['2s10s'] < 0, 'regime'] = 'INVERTED'
df.loc[df['2s10s'] < -50, 'regime'] = 'EXTREME_INVERSION'

# Inversion persistence (consecutive days)
df['inversion_flag'] = (df['2s10s'] < 0).astype(int)
df['inversion_streak'] = df['inversion_flag'].groupby(
    (df['inversion_flag'] != df['inversion_flag'].shift()).cumsum()
).cumsum()
df.loc[df['regime'] == 'NORMAL', 'inversion_streak'] = 0

print("Signal calculation complete")

# =============================================================================
# 4. CURRENT MARKET SNAPSHOT
# =============================================================================

# Get most recent valid observation
last = df.dropna(subset=['DGS2', 'DGS10', '2s10s']).iloc[-1]
last_date = last.name.date()

def _format_percentile(x):
    """Format percentile value for display"""
    if pd.isna(x):
        return "N/A"
    pct = x * 100
    # Add ordinal suffix (st, nd, rd, th)
    if 10 <= pct % 100 <= 20:
        suffix = 'th'
    else:
        suffix = {1: 'st', 2: 'nd', 3: 'rd'}.get(pct % 10, 'th')
    return f"{pct:.0f}{suffix}"

# =============================================================================
# 5. SIGNAL INTERPRETATION
# =============================================================================

print("\n" + "-"*80)
print("SIGNAL INTERPRETATION")
print("-"*80)

slope = last['2s10s']
percentile = last.get('2s10s_percentile', np.nan)
streak = last['inversion_streak']

# Primary signal determination
if slope < -50:
    signal = "BEARISH"
    risk_level = "HIGH"
    position_bias = "Defensive positioning: reduce cyclicals, increase duration"
    rationale = "Deep inversion (< -50bps) - historically precedes recession"
elif slope < 0:
    signal = "CAUTIOUS"
    risk_level = "ELEVATED"
    position_bias = "Hedged positioning: underweight banks, overweight defensives"
    rationale = "Curve inverted - growth expectations weakening"
elif slope > 50:
    signal = "BULLISH"
    risk_level = "LOW"
    position_bias = "Risk-on positioning: overweight cyclicals, underweight duration"
    rationale = "Curve steep - strong growth expectations"
else:
    signal = "NEUTRAL"
    risk_level = "MODERATE"
    position_bias = "Market weight positioning"
    rationale = "Curve within normal range"

# Add percentile context
if not pd.isna(percentile):
    if percentile < 0.10:
        rationale += f" | Extreme percentile ({_format_percentile(percentile)}) - mean reversion potential"
    elif percentile > 0.90:
        rationale += f" | Historically steep ({_format_percentile(percentile)}) - flattening risk"

# Add persistence context
if streak > 100:
    rationale += f" | Extended inversion ({int(streak)} days) - signal strengthening"

# =============================================================================
# 6. VISUALIZATION
# =============================================================================

print("\nGenerating visualization...")

# Create figure with three panels
fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(3, 1, height_ratios=[3, 1.5, 0.8], hspace=0.25)

# Panel 1: Yield Curve Slopes
ax1 = fig.add_subplot(gs[0])
ax1.plot(df.index, df['2s10s'], color='navy', linewidth=1.5, label='2s10s (bps)')
ax1.plot(df.index, df['3m10y'], color='crimson', linewidth=1.0, alpha=0.7, label='3m10y (bps)')

# Shade inversion periods
ax1.fill_between(df.index, df['2s10s'], 0, 
                 where=df['2s10s'] < 0, 
                 color='red', alpha=0.15, label='Inversion Periods')

ax1.axhline(y=0, color='black', linewidth=0.8, alpha=0.5)
ax1.set_ylabel('Basis Points (bps)')
ax1.set_title('Yield Curve Slopes', fontweight='bold', fontsize=12)
ax1.legend(loc='upper left', framealpha=0.95)
ax1.grid(True, alpha=0.3, linestyle='--')

# Mark current value
ax1.scatter(last.name, last['2s10s'], color='red', s=120, 
            zorder=5, edgecolor='white', linewidth=2,
            label=f'Current: {last["2s10s"]:.0f} bps')

# Panel 2: Historical Percentile
ax2 = fig.add_subplot(gs[1])
ax2.plot(df.index, df['2s10s_percentile'] * 100, color='darkgreen', 
         linewidth=1.5, label=f'{ROLLING_WINDOW_YEARS}Y Rolling Percentile')

# Reference lines
ax2.axhline(y=90, color='red', linestyle='--', alpha=0.5, linewidth=0.8, label='90% (Extreme Steep)')
ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.5, linewidth=0.8, label='50% (Median)')
ax2.axhline(y=10, color='blue', linestyle='--', alpha=0.5, linewidth=0.8, label='10% (Extreme Flat)')

ax2.set_ylabel('Percentile (%)')
ax2.set_ylim(0, 100)
ax2.legend(loc='upper left', fontsize=9)
ax2.grid(True, alpha=0.3, linestyle='--')

# Mark current percentile
if not pd.isna(percentile):
    ax2.scatter(last.name, percentile * 100, color='red', s=120, 
                zorder=5, edgecolor='white', linewidth=2)

# Panel 3: Regime Classification
ax3 = fig.add_subplot(gs[2])
regime_colors = {'NORMAL': 'green', 'INVERTED': 'orange', 'EXTREME_INVERSION': 'red'}
for regime, color in regime_colors.items():
    mask = df['regime'] == regime
    if mask.any():
        ax3.scatter(df.index[mask], [0] * mask.sum(), 
                   color=color, s=3, alpha=0.6, label=regime.replace('_', ' ').title())

ax3.set_yticks([])
ax3.set_xlabel('Date')
ax3.set_title('Regime Classification', fontweight='bold', fontsize=10)
ax3.legend(loc='upper left', ncol=3, fontsize=8)

# Main title
plt.suptitle(f'Yield Curve Monitor — {last_date} — Signal: {signal}', 
             fontsize=14, fontweight='bold', y=1.02)

plt.tight_layout()

# Save chart
os.makedirs(OUTPUT_DIR, exist_ok=True)
chart_path = os.path.join(OUTPUT_DIR, f"yield_curve_{last_date}.png")
plt.savefig(chart_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
plt.close()

# =============================================================================
# 7. DATA EXPORT
# =============================================================================

csv_path = os.path.join(OUTPUT_DIR, f"yield_curve_data_{last_date}.csv")
df.to_csv(csv_path)

# =============================================================================
# 8. DESK SUMMARY
# =============================================================================

print("\n" + "="*80)
print("DESK SUMMARY — YIELD CURVE SIGNAL")
print("="*80)

print(f"\nDate: {last_date}")
print(f"\nKEY METRICS:")
print(f"  • 2Y Yield:          {last['DGS2']:.2f}%")
print(f"  • 10Y Yield:         {last['DGS10']:.2f}%")
print(f"  • 3M Yield:          {last['DGS3MO']:.2f}%")
print(f"  • 2s10s Slope:       {last['2s10s']:.0f} bps")
print(f"  • 3m10y Slope:       {last['3m10y']:.0f} bps")
print(f"  • Historical Rank:   {_format_percentile(percentile)}")
print(f"  • Current Regime:    {last['regime']}")
print(f"  • Inversion Streak:  {int(streak)} days")

print(f"\nSIGNAL: {signal}")
print(f"RISK LEVEL: {risk_level}")
print(f"POSITIONING: {position_bias}")

print(f"\nRATIONALE:")
print(f"  → {rationale}")

# Trade implications
print(f"\nTRADE IMPLICATIONS:")
if slope < -50:
    print("  • Long volatility strategies")
    print("  • Increase duration exposure")
    print("  • Underweight financials")
    print("  • Consider steepener positions")
elif slope < 0:
    print("  • Curve steepener trades")
    print("  • Defensive sector rotation")
    print("  • Reduce cyclical exposure")
else:
    print("  • Risk-on positioning")
    print("  • Overweight cyclicals")
    print("  • Underweight duration")
    print("  • Consider flatteners")

print(f"\nOUTPUT FILES:")
print(f"  • Chart: {chart_path}")
print(f"  • Data:  {csv_path}")

print("\n" + "="*80)
print("MONITOR COMPLETE")
print("="*80)


# =============================================================================
# 9. ADDITIONAL STATISTICS (Optional - for deeper analysis)
# =============================================================================

print("\n" + "-"*80)
print("ADDITIONAL STATISTICS")
print("-"*80)

# Recent volatility
recent_vol = df['2s10s'].tail(60).std()
print(f"60-day volatility (2s10s): {recent_vol:.1f} bps")

# Year-to-date change
ytd_data = df[df.index >= f"{last_date.year}-01-01"]
if len(ytd_data) > 0:
    ytd_change = ytd_data['2s10s'].iloc[-1] - ytd_data['2s10s'].iloc[0]
    print(f"YTD change: {ytd_change:+.1f} bps")

# Historical extremes
historical_min = df['2s10s'].min()
historical_max = df['2s10s'].max()
print(f"Historical range: [{historical_min:.0f}, {historical_max:.0f}] bps")

# Current percentile vs recent history
recent_pct = (df['2s10s'].tail(252) <= last['2s10s']).mean()
print(f"1-year percentile: {recent_pct*100:.0f}th")


# In[ ]:




