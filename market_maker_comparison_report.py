"""
==============================================================================
MARKET MAKER COMPARISON REPORT: FOURIER vs TIMESFM
==============================================================================

PURPOSE:
    Generates a comprehensive PDF report comparing market maker pricing for
    precipitation derivatives using two forecasting approaches:

    1. FOURIER MODEL - Traditional parametric seasonal model
    2. TIMESFM 2.5 - Google AI Foundation Model

OUTPUT:
    market_maker_comparison_report.pdf - Multi-page PDF with:
    - Executive summary & comparison
    - Precipitation forecast comparison
    - Monte Carlo simulation paths
    - Market maker pricing breakdown
    - Risk metrics comparison
    - Strike analysis & recommendations

USAGE:
    source ../venv311/bin/activate
    python market_maker_comparison_report.py

==============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from datetime import datetime
import time
import warnings
warnings.filterwarnings('ignore')

# Precipitation pipeline imports
from data_cleaning import LivePrecipitationData
from seasonal_trend_calibrator import SeasonalTrendCalibrator
from timesfm_trend_calibrator import TimesFMTrendCalibrator

# Set style
plt.style.use('seaborn-v0_8-whitegrid')

# =============================================================================
# COLOR SCHEME
# =============================================================================

COLORS = {
    'fourier': '#A23B72',      # Magenta (Traditional)
    'timesfm': '#2E86AB',      # Blue (AI)
    'accent': '#F18F01',       # Orange
    'success': '#28A745',      # Green
    'danger': '#DC3545',       # Red
    'neutral': '#3B1F2B',      # Dark
}


# =============================================================================
# PRECIPITATION MONTE CARLO SIMULATOR
# =============================================================================

class PrecipitationSimulator:
    """
    Monte Carlo simulator for precipitation paths.

    Uses a modified approach for precipitation (non-negative, sporadic):
    - Mean trajectory from forecast model (Fourier or TimesFM)
    - Stochastic daily precipitation with gamma distribution
    - Accounts for dry days (zero precipitation)
    """

    def __init__(self, historical_data, forecast_func, dry_day_prob=0.7):
        """
        Initialize simulator.

        Args:
            historical_data: Historical precipitation series
            forecast_func: Function returning expected precipitation for day index
            dry_day_prob: Probability of zero precipitation (default 70%)
        """
        self.historical = historical_data
        self.forecast_func = forecast_func
        self.dry_day_prob = dry_day_prob

        # Calibrate from historical data
        self._calibrate()

    def _calibrate(self):
        """Calibrate simulation parameters from historical data."""
        # Calculate daily statistics
        wet_days = self.historical[self.historical > 0.01]

        if len(wet_days) > 0:
            self.wet_day_mean = wet_days.mean()
            self.wet_day_std = wet_days.std()
        else:
            self.wet_day_mean = 0.1
            self.wet_day_std = 0.2

        # Estimate dry day probability from data
        self.dry_day_prob = (self.historical <= 0.01).mean()

        # Gamma distribution parameters for wet days
        # shape = (mean/std)^2, scale = std^2/mean
        if self.wet_day_mean > 0 and self.wet_day_std > 0:
            self.gamma_shape = (self.wet_day_mean / self.wet_day_std) ** 2
            self.gamma_scale = (self.wet_day_std ** 2) / self.wet_day_mean
        else:
            self.gamma_shape = 1.0
            self.gamma_scale = 0.2

    def simulate(self, days, n_simulations, start_date):
        """
        Generate Monte Carlo precipitation paths.

        Args:
            days: Number of days to simulate
            n_simulations: Number of paths
            start_date: Simulation start date

        Returns:
            np.ndarray: Precipitation paths (days, n_simulations)
        """
        paths = np.zeros((days, n_simulations))

        for day in range(days):
            # Get expected precipitation from forecast
            expected = self.forecast_func(day)

            # Adjust gamma scale based on forecast (scale with seasonal pattern)
            scale_factor = max(expected / self.wet_day_mean, 0.5) if self.wet_day_mean > 0 else 1.0
            adjusted_scale = self.gamma_scale * scale_factor

            # Generate wet/dry days
            is_wet = np.random.random(n_simulations) > self.dry_day_prob

            # Generate precipitation amounts for wet days
            precip = np.zeros(n_simulations)
            n_wet = is_wet.sum()
            if n_wet > 0:
                precip[is_wet] = np.random.gamma(
                    self.gamma_shape,
                    adjusted_scale,
                    size=n_wet
                )

            paths[day] = precip

        return paths


# =============================================================================
# MARKET MAKER PRICING ENGINE
# =============================================================================

class MarketMakerPricer:
    """
    Market maker pricing engine for precipitation derivatives.

    Calculates:
    - Expected payout (market maker's expected loss)
    - Fair premium (with margin and capital cost)
    - Risk metrics (VaR, T-VaR)
    - Capital requirements
    - Bid/Ask spread
    """

    def __init__(self, contract_type='DRI', notional=10000, cap=100000,
                 cost_of_capital=0.12, target_margin=0.275, var_level=0.995,
                 bid_ask_spread=0.10):
        """
        Initialize market maker pricer.

        Args:
            contract_type: 'DRI' (Drought), 'ERI' (Excess Rain), or 'CPI' (Cumulative)
            notional: $ per inch of precipitation
            cap: Maximum payout
            cost_of_capital: Annual cost of capital (default 12%)
            target_margin: Target profit margin (default 27.5%)
            var_level: VaR confidence level (default 99.5%)
            bid_ask_spread: Spread around mid (default 10%)
        """
        self.contract_type = contract_type
        self.notional = notional
        self.cap = cap
        self.cost_of_capital = cost_of_capital
        self.target_margin = target_margin
        self.var_level = var_level
        self.bid_ask_spread = bid_ask_spread

    def calculate_payoffs(self, cumulative_precip, strike):
        """
        Calculate buyer payoffs based on contract type.

        Args:
            cumulative_precip: Array of cumulative precipitation values
            strike: Strike level (inches)

        Returns:
            np.ndarray: Payoffs for each simulation
        """
        if self.contract_type == 'DRI':
            # Drought Index: pays when precip BELOW strike
            payoffs = np.maximum(0, strike - cumulative_precip) * self.notional
        elif self.contract_type == 'ERI':
            # Excess Rain Index: pays when precip ABOVE strike
            payoffs = np.maximum(0, cumulative_precip - strike) * self.notional
        else:  # CPI
            # Cumulative Precipitation Index (like ERI)
            payoffs = np.maximum(0, cumulative_precip - strike) * self.notional

        # Apply cap
        return np.minimum(payoffs, self.cap)

    def price_contract(self, cumulative_precip, strike, period_days):
        """
        Full market maker pricing analysis.

        Args:
            cumulative_precip: Array of cumulative precipitation values
            strike: Strike level
            period_days: Contract period in days

        Returns:
            dict: Complete pricing breakdown
        """
        # Calculate payoffs (market maker's loss)
        payoffs = self.calculate_payoffs(cumulative_precip, strike)

        # Expected payout
        expected_payout = payoffs.mean()

        # Probability of payout (ITM probability)
        if self.contract_type == 'DRI':
            prob_itm = (cumulative_precip < strike).mean()
        else:
            prob_itm = (cumulative_precip > strike).mean()

        # Risk metrics
        var_95 = np.percentile(payoffs, 95)
        var_99 = np.percentile(payoffs, 99)
        var_995 = np.percentile(payoffs, self.var_level * 100)

        # T-VaR (tail risk)
        tail_threshold = np.percentile(payoffs, self.var_level * 100)
        tvar = payoffs[payoffs >= tail_threshold].mean() if (payoffs >= tail_threshold).any() else var_995

        # Capital requirement (based on VaR)
        capital_required = var_995

        # Capital cost
        capital_cost = capital_required * self.cost_of_capital * (period_days / 365)

        # Risk margin
        risk_margin = expected_payout * self.target_margin

        # Fair premium
        fair_premium = expected_payout + capital_cost + risk_margin

        # Bid/Ask
        half_spread = fair_premium * self.bid_ask_spread / 2
        bid_price = fair_premium - half_spread
        ask_price = fair_premium + half_spread

        # Market maker profit if selling at ASK
        mm_profits = ask_price - payoffs
        expected_profit = mm_profits.mean()
        profit_std = mm_profits.std()
        prob_profit = (mm_profits > 0).mean()
        max_loss = mm_profits.min()

        # Return on Capital
        roc_per_contract = expected_profit / capital_required if capital_required > 0 else 0
        roc_annualized = roc_per_contract * (365 / period_days)

        # Sharpe Ratio
        sharpe = (expected_profit / profit_std) * np.sqrt(365 / period_days) if profit_std > 0 else 0

        return {
            'strike': strike,
            'expected_payout': expected_payout,
            'prob_itm': prob_itm,
            'var_95': var_95,
            'var_99': var_99,
            'var_995': var_995,
            'tvar': tvar,
            'capital_required': capital_required,
            'capital_cost': capital_cost,
            'risk_margin': risk_margin,
            'fair_premium': fair_premium,
            'bid_price': bid_price,
            'ask_price': ask_price,
            'expected_profit': expected_profit,
            'profit_std': profit_std,
            'prob_profit': prob_profit,
            'max_loss': max_loss,
            'roc_annualized': roc_annualized,
            'sharpe_ratio': sharpe,
            'payoffs': payoffs,
            'mm_profits': mm_profits,
        }


# =============================================================================
# REPORT GENERATOR
# =============================================================================

def generate_market_maker_comparison_report():
    """
    Generate comprehensive PDF comparing Fourier vs TimesFM for market maker pricing.
    """

    print("=" * 70)
    print("   MARKET MAKER COMPARISON REPORT: FOURIER vs TIMESFM")
    print("=" * 70)

    # =========================================================================
    # CONFIGURATION
    # =========================================================================

    # Location
    LOCATION = {
        'name': 'Houston, TX',
        'lat': 29.7604,
        'lon': -95.3698,
    }

    # Data period
    HISTORY_START = "1985-01-01"
    HISTORY_END = "2024-12-31"

    # Simulation parameters
    SIM_DAYS = 30          # 30-day contract
    N_SIMULATIONS = 100000  # 100K Monte Carlo paths

    # Contract specifications (DRI - Drought Risk Index)
    CONTRACT = {
        'type': 'DRI',           # Drought pays when precip is LOW
        'notional': 10000,       # $10,000 per inch below strike
        'cap': 100000,           # $100,000 maximum payout
        'period_days': SIM_DAYS,
    }

    # Market maker parameters
    MM_PARAMS = {
        'cost_of_capital': 0.12,   # 12% annual
        'target_margin': 0.275,    # 27.5% margin
        'var_level': 0.995,        # 99.5% VaR
        'bid_ask_spread': 0.10,    # 10% spread
    }

    # =========================================================================
    # DATA FETCHING
    # =========================================================================

    print(f"\n[1/7] Fetching precipitation data for {LOCATION['name']}...")
    t0 = time.time()

    precip_data = LivePrecipitationData(lat=LOCATION['lat'], lon=LOCATION['lon'])
    df = precip_data.get_data(start_date=HISTORY_START, end_date=HISTORY_END)
    series = df['DP']

    print(f"      Loaded {len(series):,} days ({len(series)/365.25:.1f} years)")
    print(f"      Historical mean: {series.mean():.4f} inches/day")
    print(f"      Data fetch time: {time.time()-t0:.2f}s")

    # =========================================================================
    # FOURIER MODEL CALIBRATION
    # =========================================================================

    print("\n[2/7] Calibrating Fourier model...")
    t0 = time.time()

    fourier_calibrator = SeasonalTrendCalibrator(series, trend_model='auto')
    fourier_calibrator.calibrate_trend()
    fourier_func = fourier_calibrator.get_prediction_function(
        start_day_of_simulation=len(series)
    )
    fourier_info = fourier_calibrator.get_trend_info()

    fourier_time = time.time() - t0
    print(f"      Model: {fourier_info['model_type']}")
    print(f"      Calibration time: {fourier_time:.2f}s")

    # =========================================================================
    # TIMESFM MODEL CALIBRATION
    # =========================================================================

    print("\n[3/7] Loading TimesFM 2.5 and generating forecasts...")
    t0 = time.time()

    timesfm_calibrator = TimesFMTrendCalibrator(series)
    timesfm_calibrator.initialize_model()
    timesfm_results = timesfm_calibrator.generate_forecasts(horizon=SIM_DAYS)
    timesfm_func = timesfm_calibrator.get_prediction_function(horizon=SIM_DAYS)
    timesfm_info = timesfm_calibrator.get_trend_info()

    timesfm_time = time.time() - t0
    print(f"      Model: {timesfm_info['model_type']} v{timesfm_info['model_version']}")
    print(f"      Load + Forecast time: {timesfm_time:.2f}s")

    # =========================================================================
    # MONTE CARLO SIMULATIONS
    # =========================================================================

    print(f"\n[4/7] Running Monte Carlo simulations ({N_SIMULATIONS:,} paths)...")

    # Fourier simulation
    print("      Simulating Fourier paths...")
    t0 = time.time()
    np.random.seed(42)
    fourier_simulator = PrecipitationSimulator(series, fourier_func)
    fourier_paths = fourier_simulator.simulate(SIM_DAYS, N_SIMULATIONS, df.index[-1])
    fourier_cumulative = fourier_paths.sum(axis=0)
    fourier_sim_time = time.time() - t0
    print(f"      Fourier simulation: {fourier_sim_time:.2f}s")

    # TimesFM simulation
    print("      Simulating TimesFM paths...")
    t0 = time.time()
    np.random.seed(42)  # Same seed for fair comparison
    timesfm_simulator = PrecipitationSimulator(series, timesfm_func)
    timesfm_paths = timesfm_simulator.simulate(SIM_DAYS, N_SIMULATIONS, df.index[-1])
    timesfm_cumulative = timesfm_paths.sum(axis=0)
    timesfm_sim_time = time.time() - t0
    print(f"      TimesFM simulation: {timesfm_sim_time:.2f}s")

    # =========================================================================
    # STRIKE ANALYSIS
    # =========================================================================

    print("\n[5/7] Analyzing strike levels...")

    # Test multiple strikes
    historical_monthly_mean = series.mean() * SIM_DAYS
    strikes = np.linspace(
        historical_monthly_mean * 0.3,
        historical_monthly_mean * 1.5,
        20
    )

    # Market maker pricer
    mm_pricer = MarketMakerPricer(
        contract_type=CONTRACT['type'],
        notional=CONTRACT['notional'],
        cap=CONTRACT['cap'],
        **MM_PARAMS
    )

    # Analyze both models across strikes
    fourier_strike_analysis = []
    timesfm_strike_analysis = []

    for strike in strikes:
        fourier_result = mm_pricer.price_contract(fourier_cumulative, strike, SIM_DAYS)
        timesfm_result = mm_pricer.price_contract(timesfm_cumulative, strike, SIM_DAYS)
        fourier_strike_analysis.append(fourier_result)
        timesfm_strike_analysis.append(timesfm_result)

    # Find ATM strike (closest to 50% ITM)
    fourier_atm_idx = np.argmin([abs(r['prob_itm'] - 0.5) for r in fourier_strike_analysis])
    timesfm_atm_idx = np.argmin([abs(r['prob_itm'] - 0.5) for r in timesfm_strike_analysis])

    # Use average of both ATM strikes
    atm_strike = (strikes[fourier_atm_idx] + strikes[timesfm_atm_idx]) / 2

    print(f"      Fourier ATM strike: {strikes[fourier_atm_idx]:.2f} inches")
    print(f"      TimesFM ATM strike: {strikes[timesfm_atm_idx]:.2f} inches")
    print(f"      Using strike: {atm_strike:.2f} inches")

    # =========================================================================
    # FINAL PRICING AT ATM STRIKE
    # =========================================================================

    print("\n[6/7] Calculating final market maker pricing...")

    fourier_pricing = mm_pricer.price_contract(fourier_cumulative, atm_strike, SIM_DAYS)
    timesfm_pricing = mm_pricer.price_contract(timesfm_cumulative, atm_strike, SIM_DAYS)

    # =========================================================================
    # GENERATE PDF REPORT
    # =========================================================================

    print("\n[7/7] Generating PDF report...")

    report_path = '/home/gis/Sigma/weather_derivative_google_ai/precipitation/market_maker_comparison_report.pdf'

    with PdfPages(report_path) as pdf:

        # =====================================================================
        # PAGE 1: TITLE PAGE
        # =====================================================================

        fig = plt.figure(figsize=(11, 8.5))
        fig.patch.set_facecolor('white')

        plt.text(0.5, 0.78, 'Market Maker Pricing Report',
                fontsize=32, fontweight='bold', ha='center', va='center',
                color=COLORS['neutral'])
        plt.text(0.5, 0.68, 'Precipitation Derivatives: Fourier vs TimesFM',
                fontsize=20, ha='center', va='center', color=COLORS['timesfm'])

        plt.text(0.5, 0.55, f"{LOCATION['name']} | {CONTRACT['type']} Contract",
                fontsize=16, ha='center', va='center', color='gray')

        # Key info box
        box_text = f"""
        Contract Type:       {CONTRACT['type']} (Drought Risk Index)
        Contract Period:     {SIM_DAYS} days
        Notional:            ${CONTRACT['notional']:,} per inch
        Cap:                 ${CONTRACT['cap']:,}
        Strike:              {atm_strike:.2f} inches

        Historical Data:     {len(series):,} days ({HISTORY_START} to {HISTORY_END})
        Monte Carlo:         {N_SIMULATIONS:,} simulations

        Models Compared:
        - Fourier: Traditional seasonal harmonic model
        - TimesFM 2.5: Google AI Foundation Model (200M parameters)
        """
        plt.text(0.5, 0.28, box_text, fontsize=11, ha='center', va='center',
                family='monospace', bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))

        plt.text(0.5, 0.05, f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
                fontsize=10, ha='center', va='center', color='gray')

        plt.axis('off')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

        # =====================================================================
        # PAGE 2: EXECUTIVE SUMMARY
        # =====================================================================

        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle('Executive Summary', fontsize=20, fontweight='bold', y=0.95)

        # Create summary table
        summary_text = f"""
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                              PRICING COMPARISON                                      │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│                              FOURIER              TIMESFM            DIFFERENCE     │
│                              ───────              ───────            ──────────     │
│  ASK Price (Sell at):        ${fourier_pricing['ask_price']:>10,.2f}       ${timesfm_pricing['ask_price']:>10,.2f}       ${timesfm_pricing['ask_price']-fourier_pricing['ask_price']:>+10,.2f}     │
│  MID Price (Fair):           ${fourier_pricing['fair_premium']:>10,.2f}       ${timesfm_pricing['fair_premium']:>10,.2f}       ${timesfm_pricing['fair_premium']-fourier_pricing['fair_premium']:>+10,.2f}     │
│  BID Price (Buy at):         ${fourier_pricing['bid_price']:>10,.2f}       ${timesfm_pricing['bid_price']:>10,.2f}       ${timesfm_pricing['bid_price']-fourier_pricing['bid_price']:>+10,.2f}     │
│                                                                                     │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                              RISK METRICS                                           │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  Expected Payout:            ${fourier_pricing['expected_payout']:>10,.2f}       ${timesfm_pricing['expected_payout']:>10,.2f}       ${timesfm_pricing['expected_payout']-fourier_pricing['expected_payout']:>+10,.2f}     │
│  VaR 99.5%:                  ${fourier_pricing['var_995']:>10,.2f}       ${timesfm_pricing['var_995']:>10,.2f}       ${timesfm_pricing['var_995']-fourier_pricing['var_995']:>+10,.2f}     │
│  T-VaR (CVaR):               ${fourier_pricing['tvar']:>10,.2f}       ${timesfm_pricing['tvar']:>10,.2f}       ${timesfm_pricing['tvar']-fourier_pricing['tvar']:>+10,.2f}     │
│  P(In-the-Money):            {fourier_pricing['prob_itm']*100:>10.1f}%       {timesfm_pricing['prob_itm']*100:>10.1f}%       {(timesfm_pricing['prob_itm']-fourier_pricing['prob_itm'])*100:>+10.1f}%     │
│                                                                                     │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                              PROFITABILITY (at ASK)                                 │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  Expected Profit:            ${fourier_pricing['expected_profit']:>10,.2f}       ${timesfm_pricing['expected_profit']:>10,.2f}       ${timesfm_pricing['expected_profit']-fourier_pricing['expected_profit']:>+10,.2f}     │
│  P(Profit > 0):              {fourier_pricing['prob_profit']*100:>10.1f}%       {timesfm_pricing['prob_profit']*100:>10.1f}%       {(timesfm_pricing['prob_profit']-fourier_pricing['prob_profit'])*100:>+10.1f}%     │
│  ROC (Annualized):           {fourier_pricing['roc_annualized']*100:>10.1f}%       {timesfm_pricing['roc_annualized']*100:>10.1f}%       {(timesfm_pricing['roc_annualized']-fourier_pricing['roc_annualized'])*100:>+10.1f}%     │
│  Sharpe Ratio:               {fourier_pricing['sharpe_ratio']:>10.2f}        {timesfm_pricing['sharpe_ratio']:>10.2f}        {timesfm_pricing['sharpe_ratio']-fourier_pricing['sharpe_ratio']:>+10.2f}      │
│                                                                                     │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                              CAPITAL REQUIREMENTS                                   │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  Required Capital:           ${fourier_pricing['capital_required']:>10,.2f}       ${timesfm_pricing['capital_required']:>10,.2f}       ${timesfm_pricing['capital_required']-fourier_pricing['capital_required']:>+10,.2f}     │
│  Capital Cost:               ${fourier_pricing['capital_cost']:>10,.2f}       ${timesfm_pricing['capital_cost']:>10,.2f}       ${timesfm_pricing['capital_cost']-fourier_pricing['capital_cost']:>+10,.2f}     │
│  Max Loss:                   ${fourier_pricing['max_loss']:>10,.2f}       ${timesfm_pricing['max_loss']:>10,.2f}       ${timesfm_pricing['max_loss']-fourier_pricing['max_loss']:>+10,.2f}     │
│                                                                                     │
└─────────────────────────────────────────────────────────────────────────────────────┘
        """

        plt.text(0.5, 0.45, summary_text, ha='center', va='center',
                fontsize=9, family='monospace',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#fafafa', edgecolor='#2E86AB', linewidth=2))

        plt.axis('off')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

        # =====================================================================
        # PAGE 3: PRECIPITATION FORECAST COMPARISON
        # =====================================================================

        fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
        fig.suptitle('Precipitation Forecast Comparison', fontsize=16, fontweight='bold', y=0.98)

        days_range = np.arange(SIM_DAYS)

        # Chart 1: Mean Forecast Comparison
        ax1 = axes[0, 0]
        fourier_forecast = [fourier_func(i) for i in range(SIM_DAYS)]
        timesfm_forecast = [timesfm_func(i) for i in range(SIM_DAYS)]

        ax1.plot(days_range, fourier_forecast, '-', color=COLORS['fourier'],
                linewidth=2.5, label='Fourier')
        ax1.plot(days_range, timesfm_forecast, '-', color=COLORS['timesfm'],
                linewidth=2.5, label='TimesFM 2.5')
        ax1.set_xlabel('Day')
        ax1.set_ylabel('Expected Precip (inches/day)')
        ax1.set_title('Mean Forecast Trajectory')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Chart 2: Cumulative Distribution
        ax2 = axes[0, 1]
        ax2.hist(fourier_cumulative, bins=50, alpha=0.6, color=COLORS['fourier'],
                density=True, label='Fourier')
        ax2.hist(timesfm_cumulative, bins=50, alpha=0.6, color=COLORS['timesfm'],
                density=True, label='TimesFM')
        ax2.axvline(atm_strike, color=COLORS['accent'], linestyle='--',
                   linewidth=2.5, label=f'Strike: {atm_strike:.2f}"')
        ax2.set_xlabel('Cumulative Precipitation (inches)')
        ax2.set_ylabel('Density')
        ax2.set_title(f'{SIM_DAYS}-Day Cumulative Precipitation Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Chart 3: Daily Mean Comparison
        ax3 = axes[1, 0]
        ax3.bar(days_range - 0.2, fourier_paths.mean(axis=1), 0.4,
               color=COLORS['fourier'], alpha=0.7, label='Fourier')
        ax3.bar(days_range + 0.2, timesfm_paths.mean(axis=1), 0.4,
               color=COLORS['timesfm'], alpha=0.7, label='TimesFM')
        ax3.set_xlabel('Day')
        ax3.set_ylabel('Mean Daily Precip (inches)')
        ax3.set_title('Simulated Daily Mean Precipitation')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Chart 4: Statistics Summary
        ax4 = axes[1, 1]
        ax4.axis('off')

        stats_text = f"""
        PRECIPITATION STATISTICS
        ────────────────────────────────────────

                              Fourier    TimesFM
                              ───────    ───────
        Mean Cumulative:      {fourier_cumulative.mean():>7.2f}"   {timesfm_cumulative.mean():>7.2f}"
        Std Dev:              {fourier_cumulative.std():>7.2f}"   {timesfm_cumulative.std():>7.2f}"
        Min:                  {fourier_cumulative.min():>7.2f}"   {timesfm_cumulative.min():>7.2f}"
        Max:                  {fourier_cumulative.max():>7.2f}"   {timesfm_cumulative.max():>7.2f}"

        Historical Monthly:   {historical_monthly_mean:>7.2f}" (reference)

        P(Below Strike):      {(fourier_cumulative < atm_strike).mean()*100:>7.1f}%   {(timesfm_cumulative < atm_strike).mean()*100:>7.1f}%
        """

        ax4.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                va='center', transform=ax4.transAxes,
                bbox=dict(boxstyle='round', facecolor='#f8f9fa', alpha=0.8))

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

        # =====================================================================
        # PAGE 4: MARKET MAKER PRICING BREAKDOWN
        # =====================================================================

        fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
        fig.suptitle('Market Maker Pricing Analysis', fontsize=16, fontweight='bold', y=0.98)

        # Chart 1: Pricing Components Comparison
        ax1 = axes[0, 0]
        components = ['Expected\nPayout', 'Capital\nCost', 'Risk\nMargin', 'Fair\nPremium']
        fourier_vals = [fourier_pricing['expected_payout'], fourier_pricing['capital_cost'],
                       fourier_pricing['risk_margin'], fourier_pricing['fair_premium']]
        timesfm_vals = [timesfm_pricing['expected_payout'], timesfm_pricing['capital_cost'],
                       timesfm_pricing['risk_margin'], timesfm_pricing['fair_premium']]

        x = np.arange(len(components))
        width = 0.35
        ax1.bar(x - width/2, fourier_vals, width, label='Fourier', color=COLORS['fourier'])
        ax1.bar(x + width/2, timesfm_vals, width, label='TimesFM', color=COLORS['timesfm'])
        ax1.set_ylabel('USD ($)')
        ax1.set_title('Pricing Components')
        ax1.set_xticks(x)
        ax1.set_xticklabels(components)
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')

        # Chart 2: Risk Metrics Comparison
        ax2 = axes[0, 1]
        risk_metrics = ['VaR 95%', 'VaR 99%', 'VaR 99.5%', 'T-VaR']
        fourier_risk = [fourier_pricing['var_95'], fourier_pricing['var_99'],
                       fourier_pricing['var_995'], fourier_pricing['tvar']]
        timesfm_risk = [timesfm_pricing['var_95'], timesfm_pricing['var_99'],
                       timesfm_pricing['var_995'], timesfm_pricing['tvar']]

        x = np.arange(len(risk_metrics))
        ax2.bar(x - width/2, fourier_risk, width, label='Fourier', color=COLORS['fourier'])
        ax2.bar(x + width/2, timesfm_risk, width, label='TimesFM', color=COLORS['timesfm'])
        ax2.set_ylabel('USD ($)')
        ax2.set_title('Risk Metrics (Value at Risk)')
        ax2.set_xticks(x)
        ax2.set_xticklabels(risk_metrics)
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')

        # Chart 3: Payout Distribution
        ax3 = axes[1, 0]
        ax3.hist(fourier_pricing['payoffs'], bins=50, alpha=0.6,
                color=COLORS['fourier'], density=True, label='Fourier')
        ax3.hist(timesfm_pricing['payoffs'], bins=50, alpha=0.6,
                color=COLORS['timesfm'], density=True, label='TimesFM')
        ax3.axvline(fourier_pricing['expected_payout'], color=COLORS['fourier'],
                   linestyle='--', linewidth=2)
        ax3.axvline(timesfm_pricing['expected_payout'], color=COLORS['timesfm'],
                   linestyle='--', linewidth=2)
        ax3.set_xlabel('Payout (USD)')
        ax3.set_ylabel('Density')
        ax3.set_title('Payout Distribution (Market Maker Loss)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Chart 4: Profit Distribution
        ax4 = axes[1, 1]
        ax4.hist(fourier_pricing['mm_profits'], bins=50, alpha=0.6,
                color=COLORS['fourier'], density=True, label='Fourier')
        ax4.hist(timesfm_pricing['mm_profits'], bins=50, alpha=0.6,
                color=COLORS['timesfm'], density=True, label='TimesFM')
        ax4.axvline(0, color='black', linestyle='-', linewidth=2, label='Break-even')
        ax4.axvline(fourier_pricing['expected_profit'], color=COLORS['fourier'],
                   linestyle='--', linewidth=2)
        ax4.axvline(timesfm_pricing['expected_profit'], color=COLORS['timesfm'],
                   linestyle='--', linewidth=2)
        ax4.set_xlabel('Profit (USD)')
        ax4.set_ylabel('Density')
        ax4.set_title('Market Maker Profit Distribution')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

        # =====================================================================
        # PAGE 5: STRIKE ANALYSIS
        # =====================================================================

        fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
        fig.suptitle('Strike Level Analysis', fontsize=16, fontweight='bold', y=0.98)

        # Extract data for plotting
        fourier_expected = [r['expected_payout'] for r in fourier_strike_analysis]
        timesfm_expected = [r['expected_payout'] for r in timesfm_strike_analysis]
        fourier_prob = [r['prob_itm'] * 100 for r in fourier_strike_analysis]
        timesfm_prob = [r['prob_itm'] * 100 for r in timesfm_strike_analysis]
        fourier_profit = [r['expected_profit'] for r in fourier_strike_analysis]
        timesfm_profit = [r['expected_profit'] for r in timesfm_strike_analysis]
        fourier_var = [r['var_995'] for r in fourier_strike_analysis]
        timesfm_var = [r['var_995'] for r in timesfm_strike_analysis]

        # Chart 1: Strike vs Expected Payout
        ax1 = axes[0, 0]
        ax1.plot(strikes, fourier_expected, '-', color=COLORS['fourier'],
                linewidth=2.5, label='Fourier')
        ax1.plot(strikes, timesfm_expected, '-', color=COLORS['timesfm'],
                linewidth=2.5, label='TimesFM')
        ax1.axvline(atm_strike, color=COLORS['accent'], linestyle='--', linewidth=2)
        ax1.set_xlabel('Strike (inches)')
        ax1.set_ylabel('Expected Payout ($)')
        ax1.set_title('Strike vs Expected Payout')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Chart 2: Strike vs ITM Probability
        ax2 = axes[0, 1]
        ax2.plot(strikes, fourier_prob, '-', color=COLORS['fourier'],
                linewidth=2.5, label='Fourier')
        ax2.plot(strikes, timesfm_prob, '-', color=COLORS['timesfm'],
                linewidth=2.5, label='TimesFM')
        ax2.axhline(50, color='gray', linestyle=':', linewidth=1, label='50% (ATM)')
        ax2.axvline(atm_strike, color=COLORS['accent'], linestyle='--', linewidth=2)
        ax2.set_xlabel('Strike (inches)')
        ax2.set_ylabel('P(In-the-Money) %')
        ax2.set_title('Strike vs ITM Probability')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 100)

        # Chart 3: Strike vs Expected Profit
        ax3 = axes[1, 0]
        ax3.plot(strikes, fourier_profit, '-', color=COLORS['fourier'],
                linewidth=2.5, label='Fourier')
        ax3.plot(strikes, timesfm_profit, '-', color=COLORS['timesfm'],
                linewidth=2.5, label='TimesFM')
        ax3.axhline(0, color='black', linestyle='-', linewidth=1)
        ax3.axvline(atm_strike, color=COLORS['accent'], linestyle='--', linewidth=2)
        ax3.set_xlabel('Strike (inches)')
        ax3.set_ylabel('Expected Profit ($)')
        ax3.set_title('Strike vs Expected Profit (at ASK)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Chart 4: Strike vs VaR
        ax4 = axes[1, 1]
        ax4.plot(strikes, fourier_var, '-', color=COLORS['fourier'],
                linewidth=2.5, label='Fourier')
        ax4.plot(strikes, timesfm_var, '-', color=COLORS['timesfm'],
                linewidth=2.5, label='TimesFM')
        ax4.axvline(atm_strike, color=COLORS['accent'], linestyle='--', linewidth=2)
        ax4.set_xlabel('Strike (inches)')
        ax4.set_ylabel('VaR 99.5% ($)')
        ax4.set_title('Strike vs Capital Requirement')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

        # =====================================================================
        # PAGE 6: MODEL COMPARISON & METHODOLOGY
        # =====================================================================

        fig = plt.figure(figsize=(11, 8.5))
        fig.patch.set_facecolor('white')

        plt.text(0.5, 0.95, 'Model Comparison & Methodology',
                fontsize=18, fontweight='bold', ha='center', va='top')

        methodology_text = f"""
FOURIER MODEL (Traditional)
────────────────────────────────────────────────────────────────────────────
Model Type:           {fourier_info['model_type']}
Formula:              P(t) = a + bt + ct^2 + Sum[alpha_k * sin(k*omega*t + phi_k)]
Harmonics:            2 (annual + semi-annual cycles)
Parameters:           {fourier_info.get('n_params', 7)}
Calibration Time:     {fourier_time:.2f}s

Strengths:
  - Fast computation (milliseconds)
  - Highly interpretable parameters
  - No external dependencies
  - Works well for stable seasonal patterns

Weaknesses:
  - Assumes sinusoidal seasonality
  - Cannot capture regime changes
  - Limited to polynomial trends


TIMESFM 2.5 MODEL (Google AI)
────────────────────────────────────────────────────────────────────────────
Model Type:           {timesfm_info['model_type']} v{timesfm_info['model_version']}
Architecture:         Transformer-based foundation model
Parameters:           200 Million (pretrained)
Max Context:          {timesfm_info['max_context']} days
Max Horizon:          {timesfm_info['max_horizon']} days
Load + Forecast Time: {timesfm_time:.2f}s

Strengths:
  - Captures complex non-linear patterns
  - Zero-shot forecasting (no training needed)
  - Adapts to recent climate patterns
  - Uncertainty quantification via quantiles

Weaknesses:
  - Slower inference (~seconds)
  - Less interpretable (black box)
  - Requires Python 3.11+


MONTE CARLO SIMULATION
────────────────────────────────────────────────────────────────────────────
Simulations:          {N_SIMULATIONS:,} paths
Horizon:              {SIM_DAYS} days
Distribution:         Gamma (for wet days) + Bernoulli (dry day probability)
Dry Day Probability:  {fourier_simulator.dry_day_prob*100:.1f}% (calibrated from data)
Random Seed:          42 (reproducible)


MARKET MAKER PARAMETERS
────────────────────────────────────────────────────────────────────────────
Cost of Capital:      {MM_PARAMS['cost_of_capital']*100:.0f}% per annum
Target Margin:        {MM_PARAMS['target_margin']*100:.1f}% of expected payout
VaR Level:            {MM_PARAMS['var_level']*100:.1f}%
Bid-Ask Spread:       {MM_PARAMS['bid_ask_spread']*100:.0f}%
        """

        plt.text(0.05, 0.88, methodology_text, fontsize=9.5, ha='left', va='top',
                family='monospace', transform=fig.transFigure)

        plt.axis('off')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

        # =====================================================================
        # PAGE 7: CONCLUSIONS & RECOMMENDATIONS
        # =====================================================================

        fig = plt.figure(figsize=(11, 8.5))
        fig.patch.set_facecolor('white')

        plt.text(0.5, 0.95, 'Conclusions & Recommendations',
                fontsize=18, fontweight='bold', ha='center', va='top')

        # Determine winner in each category
        premium_diff = timesfm_pricing['fair_premium'] - fourier_pricing['fair_premium']
        profit_diff = timesfm_pricing['expected_profit'] - fourier_pricing['expected_profit']
        risk_diff = timesfm_pricing['var_995'] - fourier_pricing['var_995']

        conclusions_text = f"""
KEY FINDINGS
────────────────────────────────────────────────────────────────────────────

1. PRICING DIFFERENCE
   Fair Premium:  Fourier ${fourier_pricing['fair_premium']:,.2f}  vs  TimesFM ${timesfm_pricing['fair_premium']:,.2f}
   Difference:    ${abs(premium_diff):,.2f} {'higher' if premium_diff > 0 else 'lower'} with TimesFM

   {'TimesFM prices the contract higher, suggesting it sees more drought risk.' if premium_diff > 0 else 'Fourier prices the contract higher, suggesting it sees more drought risk.'}

2. PROFITABILITY
   Expected Profit:  Fourier ${fourier_pricing['expected_profit']:,.2f}  vs  TimesFM ${timesfm_pricing['expected_profit']:,.2f}

   {'TimesFM offers better expected returns for the market maker.' if profit_diff > 0 else 'Fourier offers better expected returns for the market maker.'}

3. RISK PROFILE
   VaR 99.5%:  Fourier ${fourier_pricing['var_995']:,.2f}  vs  TimesFM ${timesfm_pricing['var_995']:,.2f}

   {'TimesFM shows higher tail risk (requires more capital).' if risk_diff > 0 else 'Fourier shows higher tail risk (requires more capital).'}

4. FORECAST CHARACTERISTICS
   - Fourier mean forecast: {np.mean(fourier_forecast):.4f} inches/day
   - TimesFM mean forecast: {np.mean(timesfm_forecast):.4f} inches/day
   - {'TimesFM predicts drier conditions' if np.mean(timesfm_forecast) < np.mean(fourier_forecast) else 'TimesFM predicts wetter conditions'}


RECOMMENDATIONS
────────────────────────────────────────────────────────────────────────────

FOR MARKET MAKERS:
  - Use FOURIER when speed and interpretability are priorities
  - Use TIMESFM when adapting to recent climate patterns is important
  - Consider ensemble pricing (average of both) for robust estimates

FOR RISK MANAGEMENT:
  - Capital should be based on the more conservative VaR estimate
  - Run both models to understand model risk
  - Stress test with historical drought events

FOR CONTRACT STRUCTURING:
  - ATM strike ({atm_strike:.2f} inches) provides balanced risk/reward
  - Lower strikes = higher premium, lower volume
  - Higher strikes = lower premium, higher volume


────────────────────────────────────────────────────────────────────────────
Report generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Location: {LOCATION['name']} ({LOCATION['lat']}, {LOCATION['lon']})
Contract: {CONTRACT['type']} | Strike: {atm_strike:.2f}" | Period: {SIM_DAYS} days
        """

        plt.text(0.05, 0.88, conclusions_text, fontsize=10, ha='left', va='top',
                family='monospace', transform=fig.transFigure)

        plt.axis('off')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

    # =========================================================================
    # PRINT SUMMARY
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("MARKET MAKER COMPARISON SUMMARY")
    print(f"{'=' * 70}")

    print(f"""
    Contract: {CONTRACT['type']} - {LOCATION['name']}
    Strike:   {atm_strike:.2f} inches
    Period:   {SIM_DAYS} days

                          FOURIER         TIMESFM         DIFF
                          ───────         ───────         ────
    ASK Price:            ${fourier_pricing['ask_price']:>10,.2f}  ${timesfm_pricing['ask_price']:>10,.2f}  ${premium_diff:>+10,.2f}
    Expected Profit:      ${fourier_pricing['expected_profit']:>10,.2f}  ${timesfm_pricing['expected_profit']:>10,.2f}  ${profit_diff:>+10,.2f}
    VaR 99.5%:            ${fourier_pricing['var_995']:>10,.2f}  ${timesfm_pricing['var_995']:>10,.2f}  ${risk_diff:>+10,.2f}
    ROC (Annualized):     {fourier_pricing['roc_annualized']*100:>10.1f}%  {timesfm_pricing['roc_annualized']*100:>10.1f}%
    """)

    print(f"\n{'=' * 70}")
    print(f"   REPORT SAVED: {report_path}")
    print(f"{'=' * 70}")

    return {
        'report_path': report_path,
        'fourier_pricing': fourier_pricing,
        'timesfm_pricing': timesfm_pricing,
        'atm_strike': atm_strike,
    }


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    results = generate_market_maker_comparison_report()
