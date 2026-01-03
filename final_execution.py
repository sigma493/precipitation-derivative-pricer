"""
==============================================================================
FINAL EXECUTION - Complete Precipitation Derivative Pricing Pipeline
==============================================================================

PURPOSE:
    This is the MAIN EXECUTION SCRIPT that demonstrates the complete
    precipitation derivative pricing pipeline from start to finish.

THE COMPLETE PIPELINE:
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                                                                         │
    │   STEP 1: DATA COLLECTION                                              │
    │   • Fetch 30-40 years of historical precipitation data                 │
    │   • Calculate Daily Precipitation (DP)                                 │
    │                                                                         │
    │                              ↓                                          │
    │                                                                         │
    │   STEP 2: SEASONAL TREND CALIBRATION                                   │
    │   • Fit Fourier model: P(t) = a + bt + Σ[αₖ*sin(kωt + φₖ)]            │
    │   • Extract seasonal mean function for predictions                     │
    │                                                                         │
    │                              ↓                                          │
    │                                                                         │
    │   STEP 3: DECOMPOSITION & VOLATILITY MODELING                          │
    │   • Decompose: Trend + Seasonal + Residual                             │
    │   • Fit volatility spline to seasonal pattern                          │
    │                                                                         │
    │                              ↓                                          │
    │                                                                         │
    │   STEP 4: OU PROCESS CALIBRATION                                       │
    │   • Estimate κ (mean reversion speed)                                  │
    │   • Estimate σ (volatility)                                            │
    │                                                                         │
    │                              ↓                                          │
    │                                                                         │
    │   STEP 5: MONTE CARLO SIMULATION                                       │
    │   • Generate 10,000+ precipitation path simulations                    │
    │   • Apply seasonal mean, volatility, and storm jumps                   │
    │                                                                         │
    │                              ↓                                          │
    │                                                                         │
    │   STEP 6: PAYOFF & RISK ANALYSIS                                       │
    │   • Calculate DRI/ERI for each simulation                              │
    │   • Compute contract payoffs                                           │
    │   • Calculate risk metrics: VaR, T-VaR, Expected Profit                │
    │                                                                         │
    └─────────────────────────────────────────────────────────────────────────┘

USAGE:
    $ source venv311/bin/activate
    $ python final_execution.py

==============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

import numpy as np
import pandas as pd

from data_cleaning import LivePrecipitationData
from seasonal_trend_calibrator import SeasonalTrendCalibrator
from seasonality_decompose import SeasonalityDecompose
from volatility_modeling import VolatilityModeling
from OU_calibrator import OUCalibrator
from precipitation_derivative_pricer import PrecipitationDerivativePricer
from estimate_payoff_and_risk import PayoffAnalyzer


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """
    Execute the complete precipitation derivative pricing pipeline.
    """

    print("=" * 70)
    print("PRECIPITATION DERIVATIVE PRICING PIPELINE")
    print("=" * 70)

    # =========================================================================
    # STEP 1: FETCH HISTORICAL PRECIPITATION DATA
    # =========================================================================
    print("\n[1/6] Fetching historical precipitation data...")

    # Houston, TX - good test location with significant rainfall
    precip_data = LivePrecipitationData(lat=29.7604, lon=-95.3698)

    # Fetch 40 years of data for robust calibration
    df = precip_data.get_data(start_date="1985-01-01", end_date="2024-12-31")
    series = df['DP']

    n_years = len(series) / 365.25
    print(f"      Location: Houston, TX")
    print(f"      Data range: 1985-01-01 to 2024-12-31")
    print(f"      Total days: {len(series):,} ({n_years:.1f} years)")
    print(f"      Mean daily precip: {series.mean():.4f} inches")
    print(f"      Total annual precip: {series.mean() * 365.25:.1f} inches/year")

    # =========================================================================
    # STEP 2: CALIBRATE SEASONAL TREND MODEL
    # =========================================================================
    print("\n[2/6] Calibrating seasonal trend model...")

    trend_calibrator = SeasonalTrendCalibrator(series, trend_model='auto')
    trend_calibrator.calibrate_trend()

    trend_info = trend_calibrator.get_trend_info()
    print(f"      Model type: {trend_info['model_type']}")
    print(f"      Mean daily precip: {trend_info['mean_daily_precip']:.4f} inches")
    print(f"      Trend per decade: {trend_info['trend_rate_per_decade']:.6f} inches/day")

    # Get prediction function
    seasonal_mean_func = trend_calibrator.get_prediction_function(
        start_day_of_simulation=len(series)
    )

    # =========================================================================
    # STEP 3: DECOMPOSE SERIES AND MODEL VOLATILITY
    # =========================================================================
    print("\n[3/6] Decomposing series and modeling volatility...")

    decompose = SeasonalityDecompose(series)
    residuals = decompose.decompose()

    vol_modeling = VolatilityModeling(residuals)
    vol_spline = vol_modeling.fit_volatility(residuals)

    # Standardize residuals
    volatility = vol_spline(residuals.index.dayofyear - 1)
    standardized_residuals = residuals / volatility

    print(f"      Residuals extracted: {len(residuals):,} days")
    print(f"      Residual std: {residuals.std():.4f} inches")
    print(f"      Standardized residuals std: {standardized_residuals.std():.4f}")

    # =========================================================================
    # STEP 4: CALIBRATE OU PROCESS PARAMETERS
    # =========================================================================
    print("\n[4/6] Calibrating OU process parameters...")

    ou_calibrator = OUCalibrator(standardized_residuals, use_recent_window=10)
    ou_params = ou_calibrator.estimate_parameters()

    print(f"      Using last {ou_params['calibration_years']:.1f} years")
    print(f"      Kappa: {ou_params['kappa']:.4f}")
    print(f"      Sigma: {ou_params['sigma']:.4f}")
    print(f"      Half-life: {ou_calibrator.get_half_life():.1f} days")

    # =========================================================================
    # STEP 5: RUN MONTE CARLO SIMULATION
    # =========================================================================
    print("\n[5/6] Running Monte Carlo simulation...")

    pricer = PrecipitationDerivativePricer(ou_params, vol_spline)

    sim_days = 30  # One month contract
    n_sims = 10000

    sim_start_date = df.index[-1] + pd.Timedelta(days=1)

    # Simulate with storm jumps
    sim_result = pricer.simulate_cumulative(
        days=sim_days,
        n_simulations=n_sims,
        seasonal_mean_func=seasonal_mean_func,
        start_date=sim_start_date,
        jump_prob=0.05,  # 5% chance of storm per day
        jump_mean=0.5,   # Mean storm precipitation
        jump_std=0.5     # Storm variability
    )

    total_precip = sim_result['total']

    print(f"      Simulation period: {sim_days} days")
    print(f"      Number of simulations: {n_sims:,}")
    print(f"      Mean cumulative precip: {total_precip.mean():.2f} inches")
    print(f"      Std cumulative precip: {total_precip.std():.2f} inches")
    print(f"      Range: [{total_precip.min():.2f}, {total_precip.max():.2f}] inches")

    # =========================================================================
    # STEP 6: CALCULATE PAYOFF AND RISK METRICS
    # =========================================================================
    print("\n[6/6] Calculating payoffs and risk metrics...")

    # Define a DROUGHT contract (pays when precipitation is below normal)
    drought_contract = {
        'type': 'DRI',
        'strike': 4.0,  # Expected ~4 inches in a month
        'cap': 100000,
        'notional_amount': 25000,  # $25,000 per inch of deficit
        'premium': 5000
    }

    print(f"\n      Contract: Drought Index (DRI)")
    print(f"      Strike: {drought_contract['strike']} inches")
    print(f"      Notional: ${drought_contract['notional_amount']:,}/inch")
    print(f"      Cap: ${drought_contract['cap']:,}")
    print(f"      Premium: ${drought_contract['premium']:,}")

    analyzer = PayoffAnalyzer(drought_contract)
    results = analyzer.calculate_payoff(total_precip)

    # =========================================================================
    # DISPLAY RESULTS
    # =========================================================================
    print("\n" + "=" * 70)
    print("RISK ANALYSIS RESULTS")
    print("=" * 70)

    print(f"\nPrecipitation Statistics:")
    print(f"  Mean Cumulative: {results['Mean Cumulative Precip']:.2f} inches")
    print(f"  Std Cumulative:  {results['Std Cumulative Precip']:.2f} inches")

    print(f"\nContract Performance:")
    print(f"  Expected Profit:     ${results['Expected Profit']:>12,.2f}")
    print(f"  VaR 95%:             ${results['VaR 95%']:>12,.2f}")
    print(f"  T-VaR (CVaR):        ${results['T-VaR']:>12,.2f}")
    print(f"  Min Profit:          ${results['Min Profit']:>12,.2f}")
    print(f"  Max Profit:          ${results['Max Profit']:>12,.2f}")
    print(f"  Probability of Payout: {results['Probability of Payout']:>10.1%}")

    print("\n" + "=" * 70)

    # =========================================================================
    # BONUS: Excess Rainfall Contract
    # =========================================================================
    print("\nBONUS: Excess Rainfall Contract Analysis")
    print("-" * 50)

    excess_contract = {
        'type': 'ERI',
        'strike': 5.0,  # Trigger if > 5 inches
        'cap': 100000,
        'notional_amount': 20000,  # $20,000 per inch excess
        'premium': 3000
    }

    print(f"  Contract: Excess Rainfall Index (ERI)")
    print(f"  Strike: {excess_contract['strike']} inches")
    print(f"  Notional: ${excess_contract['notional_amount']:,}/inch")

    analyzer_excess = PayoffAnalyzer(excess_contract)
    results_excess = analyzer_excess.calculate_payoff(total_precip)

    print(f"\n  Expected Profit:       ${results_excess['Expected Profit']:>10,.2f}")
    print(f"  Probability of Payout: {results_excess['Probability of Payout']:>10.1%}")

    print("\n" + "=" * 70)
    print("Pipeline Complete!")
    print("=" * 70)


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
