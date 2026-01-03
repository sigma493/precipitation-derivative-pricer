# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Important Guidelines

**After any major code changes, always update:**
1. `CLAUDE.md` - Update architecture, classes, parameters as needed
2. `Documentation.md` - Update technical documentation, API reference, examples

## Project Overview

Precipitation Derivative Pricer - A quantitative finance application for pricing precipitation derivatives (DRI/ERI/CPI contracts) using Monte Carlo simulation with an Ornstein-Uhlenbeck process.

**Data Requirements**: 30-40 years of historical data recommended for robust calibration.

## Virtual Environment

This project uses **Python 3.11+** virtual environment:

```bash
# Activate virtual environment
source ../venv311/bin/activate

# Install dependencies
pip install numpy pandas scipy statsmodels requests matplotlib
```

## Commands

```bash
source ../venv311/bin/activate

# Run full analysis
python final_execution.py

# Test individual modules
python data_cleaning.py
python seasonal_trend_calibrator.py
python seasonality_decompose.py
python volatility_modeling.py
python OU_calibrator.py
```

## Architecture

The pricing pipeline flows through these modules in sequence:

```
data_cleaning.py          Fetches historical precipitation from Open-Meteo API
        │                 Retrieves Daily Precipitation (DP)
        │                 Recommended: 30-40 years of data (1985-2025)
        ▼
seasonal_trend_calibrator.py   Fits seasonal model with Fourier harmonics
        │                      P(t) = a + bt + Σ[αₖ·sin(kωt + φₖ)]
        │                      Auto-selects quadratic for 20+ years
        ▼
seasonality_decompose.py  Uses statsmodels seasonal_decompose (period=365)
        │                 Extracts trend, seasonal, residual components
        │                 Handles leap years by summing Feb 28/29
        ▼
volatility_modeling.py    Groups residuals by day-of-year
        │                 Fits LSQUnivariateSpline for seasonal volatility
        │                 Adaptive knots: 5-15 based on data length
        ▼
OU_calibrator.py          Calibrates Ornstein-Uhlenbeck parameters
        │                 κ (kappa) from lag-1 autocorrelation: κ = -ln(ρ)
        │                 σ (sigma) from residual standard deviation
        │                 Regime-aware: uses recent 10-year window
        ▼
precipitation_derivative_pricer.py   Monte Carlo simulation of precipitation paths
        │                            dP = κ(P̄(t) - P)dt + σ(t)dW + jumps
        │                            Enforces non-negativity (precip ≥ 0)
        ▼
estimate_payoff_and_risk.py    Calculates DRI/ERI/CPI payoffs
                               Risk metrics: VaR, T-VaR (CVaR), expected profit
```

## Key Classes

### Core Pipeline
- `LivePrecipitationData(lat, lon)` - Fetches data from `archive-api.open-meteo.com`
- `SeasonalTrendCalibrator(series, trend_model='auto')` - Fourier-based trend fitting
- `SeasonalityDecompose(series, handle_leap_years=True)` - Time series decomposition
- `VolatilityModeling(series)` - Adaptive spline-based volatility modeling
- `OUCalibrator(series, use_recent_window=10)` - Regime-aware OU calibration
- `PrecipitationDerivativePricer(ou_params, vol_spline)` - Core simulation engine
- `PayoffAnalyzer(contract_specs)` - Contract types: 'DRI', 'ERI', 'CPI'

### SOLID-Compliant Calculators
- `HistoricalPrecipitationCalculator(historical_data)` - For past dates
- `SimulatedPrecipitationCalculator(pricer, func, n_sims)` - For future dates
- `HybridPrecipitationCalculator(hist, sim, today)` - For mixed periods
- `PrecipitationCalculatorFactory(...)` - Auto-selects appropriate calculator

## Contract Types

### DRI (Drought Index)
- Pays when precipitation is BELOW a threshold
- DRI = max(0, Strike - Actual)
- Used by farmers, utilities to hedge drought risk

### ERI (Excess Rainfall Index)
- Pays when precipitation EXCEEDS a threshold
- ERI = max(0, Actual - Strike)
- Used for flood protection hedging

### CPI (Cumulative Precipitation Index)
- Based on total precipitation over a period
- Can be structured as calls (pay if above) or puts (pay if below)

## Contract Specification Format

```python
contract_specs = {
    'type': 'DRI',           # or 'ERI', 'CPI_CALL', 'CPI_PUT'
    'strike': 4.0,           # precipitation threshold (inches)
    'cap': 100000,           # maximum payout
    'notional_amount': 25000, # $ per inch
    'premium': 5000          # contract cost
}
```

## Data Source

Open-Meteo Archive API (free, no key required):
- Endpoint: `https://archive-api.open-meteo.com/v1/archive`
- Returns daily precipitation totals
- Historical data available from 1940 onwards

## Key Differences from Temperature Module

| Aspect | Temperature | Precipitation |
|--------|-------------|---------------|
| Seasonal Model | Simple sinusoid | Fourier series (2 harmonics) |
| Non-negativity | No constraint | Enforced (precip ≥ 0) |
| Leap Year | Average Feb 28/29 | Sum Feb 28/29 |
| Volatility | Always positive | Floor at 0.001 |
| Contract Types | HDD/CDD | DRI/ERI/CPI |
| Jump Events | Temperature shocks | Storm events |

## Model Selection Guidelines

| Data Length | Trend Model | OU Window | Spline Knots |
|-------------|-------------|-----------|--------------|
| 3-10 years  | Linear      | All data  | 5 knots      |
| 10-20 years | Linear      | All data  | 6-7 knots    |
| 20-30 years | Quadratic   | 10 years  | 8-10 knots   |
| 30-40 years | Quadratic   | 10 years  | 10-12 knots  |
