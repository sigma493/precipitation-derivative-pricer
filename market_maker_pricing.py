"""
Market Maker Precipitation Derivative Pricing Engine
=====================================================

This script prices DRI/ERI contracts from a MARKET MAKER perspective.

As a market maker, you:
- SELL contracts to hedgers (farmers, utilities, construction companies)
- Collect premium upfront
- Pay out if the contract finishes in-the-money
- Need capital reserves to cover potential losses
- Target a profit margin above expected payout

Key Metrics Calculated:
1. Expected Payout (your expected loss if you sell the contract)
2. Fair Premium (what you should charge)
3. Capital Requirement (based on VaR)
4. Return on Capital (profitability)
5. Bid/Ask Spread

Contract Types:
- DRI (Drought Index): Pays when precipitation < strike
- ERI (Excess Rainfall Index): Pays when precipitation > strike
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import time
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from data_cleaning import LivePrecipitationData
from seasonal_trend_calibrator import SeasonalTrendCalibrator
from seasonality_decompose import SeasonalityDecompose
from volatility_modeling import VolatilityModeling
from OU_calibrator import OUCalibrator
from precipitation_derivative_pricer import PrecipitationDerivativePricer


def run_market_maker_analysis():
    """
    Complete market maker pricing analysis for Houston precipitation contracts.
    """

    print("=" * 70)
    print("MARKET MAKER PRICING ENGINE - Precipitation Derivatives")
    print("=" * 70)

    # =========================================================================
    # CONTRACT SPECIFICATIONS
    # =========================================================================
    contract = {
        'type': 'DRI',  # Drought Index (also analyze ERI)
        'location': 'Houston, TX',
        'lat': 29.7604,
        'lon': -95.3698,
        'notional': 25000,        # $25,000 per inch
        'cap': 100000,            # $100,000 maximum payout
        'period_days': 30,        # 30-day contract
    }

    # Market maker parameters
    mm_params = {
        'cost_of_capital': 0.12,  # 12% annual cost of capital
        'target_margin': 0.30,    # 30% target margin
        'var_level': 0.995,       # 99.5% VaR for capital requirement
        'bid_ask_spread': 0.12,   # 12% bid-ask spread
    }

    print(f"\nLocation: {contract['location']}")
    print(f"Period: Next {contract['period_days']} days")
    print(f"Notional: ${contract['notional']:,} per inch")
    print(f"Cap: ${contract['cap']:,}")

    # =========================================================================
    # STEP 1: FETCH AND CALIBRATE MODEL
    # =========================================================================
    print("\n[1/4] Calibrating precipitation model...")
    t_start = time.time()

    precip_data = LivePrecipitationData(lat=contract['lat'], lon=contract['lon'])
    df = precip_data.get_data(start_date="1985-01-01", end_date="2024-12-31")
    series = df['DP']

    # Calibrate seasonal trend
    trend_calibrator = SeasonalTrendCalibrator(series, trend_model='auto')
    trend_calibrator.calibrate_trend()
    seasonal_mean_func = trend_calibrator.get_prediction_function(start_day_of_simulation=len(series))

    # Decompose and model volatility
    decompose = SeasonalityDecompose(series)
    residuals = decompose.decompose()

    vol_modeling = VolatilityModeling(residuals)
    vol_spline = vol_modeling.fit_volatility(residuals)

    volatility = vol_spline(residuals.index.dayofyear - 1)
    standardized_residuals = residuals / volatility

    # Calibrate OU parameters
    ou_calibrator = OUCalibrator(standardized_residuals, use_recent_window=10)
    ou_params = ou_calibrator.estimate_parameters()

    calibration_time = time.time() - t_start
    print(f"    Calibration complete: {calibration_time:.2f}s")
    print(f"    Mean daily precip: {series.mean():.4f} inches")
    print(f"    Annual precip: {series.mean() * 365.25:.1f} inches/year")

    # =========================================================================
    # STEP 2: MONTE CARLO SIMULATION (1 Million Paths)
    # =========================================================================
    print("\n[2/4] Running Monte Carlo simulation (1M paths)...")
    t_start = time.time()

    pricer = PrecipitationDerivativePricer(ou_params, vol_spline)

    sim_start_date = df.index[-1] + pd.Timedelta(days=1)
    n_sims = 1_000_000

    sim_result = pricer.simulate_cumulative(
        days=contract['period_days'],
        n_simulations=n_sims,
        seasonal_mean_func=seasonal_mean_func,
        start_date=sim_start_date,
        jump_prob=0.05,
        jump_mean=0.5,
        jump_std=0.5
    )

    cumulative_precip = sim_result['total']

    mc_time = time.time() - t_start
    print(f"    Simulation complete: {mc_time:.2f}s ({n_sims/mc_time:,.0f} paths/sec)")

    # =========================================================================
    # STEP 3: PRECIPITATION STATISTICS
    # =========================================================================
    print("\n[3/4] Calculating precipitation distribution...")

    precip_mean = np.mean(cumulative_precip)
    precip_std = np.std(cumulative_precip)
    precip_min = np.min(cumulative_precip)
    precip_max = np.max(cumulative_precip)

    print(f"\n    Precipitation Distribution ({contract['period_days']} days):")
    print(f"    Mean:   {precip_mean:.2f} inches")
    print(f"    Std:    {precip_std:.2f} inches")
    print(f"    Range:  {precip_min:.2f} - {precip_max:.2f} inches")

    # =========================================================================
    # STEP 4: MARKET MAKER PRICING - ANALYZE BOTH DRI AND ERI
    # =========================================================================
    print("\n[4/4] Calculating market maker pricing...")

    # Analyze multiple strike levels
    strikes = np.arange(1.0, 12.0, 0.5)  # 1 to 11.5 inches

    dri_results = []
    eri_results = []

    for strike in strikes:
        # DRI (Drought): pays when precip < strike
        dri_payout = np.minimum(
            np.maximum(0, strike - cumulative_precip) * contract['notional'],
            contract['cap']
        )

        # ERI (Excess): pays when precip > strike
        eri_payout = np.minimum(
            np.maximum(0, cumulative_precip - strike) * contract['notional'],
            contract['cap']
        )

        for payout, results_list, contract_type in [(dri_payout, dri_results, 'DRI'),
                                                      (eri_payout, eri_results, 'ERI')]:
            expected_payout = np.mean(payout)
            prob_itm = np.mean(payout > 0)
            var_95 = np.percentile(payout, 95)
            var_99 = np.percentile(payout, 99)
            var_995 = np.percentile(payout, 99.5)

            tail_threshold = np.percentile(payout, 99.5)
            tvar_995 = np.mean(payout[payout >= tail_threshold]) if np.any(payout >= tail_threshold) else 0

            results_list.append({
                'strike': strike,
                'expected_payout': expected_payout,
                'prob_itm': prob_itm,
                'payout_std': np.std(payout),
                'var_95': var_95,
                'var_99': var_99,
                'var_995': var_995,
                'tvar_995': tvar_995,
            })

    dri_df = pd.DataFrame(dri_results)
    eri_df = pd.DataFrame(eri_results)

    # =========================================================================
    # SELECT OPTIMAL STRIKES
    # =========================================================================

    # For DRI: Find strike where P(ITM) ~ 30% (drought protection)
    dri_atm_idx = np.argmin(np.abs(dri_df['prob_itm'] - 0.30))
    dri_strike = dri_df.iloc[dri_atm_idx]['strike']

    # For ERI: Find strike where P(ITM) ~ 30% (flood protection)
    eri_atm_idx = np.argmin(np.abs(eri_df['prob_itm'] - 0.30))
    eri_strike = eri_df.iloc[eri_atm_idx]['strike']

    print(f"\n    Recommended Strikes:")
    print(f"    DRI (Drought): {dri_strike:.1f} inches (P(ITM) = {dri_df.iloc[dri_atm_idx]['prob_itm']*100:.1f}%)")
    print(f"    ERI (Excess):  {eri_strike:.1f} inches (P(ITM) = {eri_df.iloc[eri_atm_idx]['prob_itm']*100:.1f}%)")

    # =========================================================================
    # DETAILED PRICING FOR DRI CONTRACT
    # =========================================================================

    selected_strike = dri_strike

    buyer_payout = np.minimum(
        np.maximum(0, selected_strike - cumulative_precip) * contract['notional'],
        contract['cap']
    )

    expected_payout = np.mean(buyer_payout)
    prob_itm = np.mean(buyer_payout > 0)
    var_995 = np.percentile(buyer_payout, 99.5)
    tvar_995 = np.mean(buyer_payout[buyer_payout >= np.percentile(buyer_payout, 99.5)]) if np.any(buyer_payout > 0) else 0

    # Market maker pricing formula
    capital_required = max(var_995, 1000)  # Minimum capital
    capital_cost = capital_required * mm_params['cost_of_capital'] * (contract['period_days'] / 365)
    risk_margin = max(expected_payout, 100) * mm_params['target_margin']

    fair_premium = expected_payout + capital_cost + risk_margin

    half_spread = fair_premium * mm_params['bid_ask_spread'] / 2
    bid_price = fair_premium - half_spread
    ask_price = fair_premium + half_spread

    # Profitability metrics
    mm_profit_per_contract = ask_price - buyer_payout
    expected_profit = np.mean(mm_profit_per_contract)
    profit_std = np.std(mm_profit_per_contract)
    prob_profit = np.mean(mm_profit_per_contract > 0)

    roc_per_contract = expected_profit / capital_required if capital_required > 0 else 0
    roc_annualized = roc_per_contract * (365 / contract['period_days'])
    sharpe_ratio = (expected_profit / profit_std) * np.sqrt(365 / contract['period_days']) if profit_std > 0 else 0
    max_loss = np.min(mm_profit_per_contract)

    # =========================================================================
    # ALSO CALCULATE ERI PRICING
    # =========================================================================

    eri_buyer_payout = np.minimum(
        np.maximum(0, cumulative_precip - eri_strike) * contract['notional'],
        contract['cap']
    )

    eri_expected_payout = np.mean(eri_buyer_payout)
    eri_prob_itm = np.mean(eri_buyer_payout > 0)
    eri_var_995 = np.percentile(eri_buyer_payout, 99.5)

    eri_capital = max(eri_var_995, 1000)
    eri_capital_cost = eri_capital * mm_params['cost_of_capital'] * (contract['period_days'] / 365)
    eri_risk_margin = max(eri_expected_payout, 100) * mm_params['target_margin']
    eri_fair_premium = eri_expected_payout + eri_capital_cost + eri_risk_margin
    eri_ask = eri_fair_premium * (1 + mm_params['bid_ask_spread'] / 2)

    # =========================================================================
    # PRINT RESULTS
    # =========================================================================

    print("\n" + "=" * 70)
    print("MARKET MAKER PRICING SUMMARY")
    print("=" * 70)

    print(f"""
CONTRACT SPECIFICATIONS
-----------------------
Location:           {contract['location']}
Period:             {sim_start_date.strftime('%Y-%m-%d')} to {(sim_start_date + pd.Timedelta(days=contract['period_days']-1)).strftime('%Y-%m-%d')}
Duration:           {contract['period_days']} days
Notional:           ${contract['notional']:,} per inch
Cap:                ${contract['cap']:,}

PRECIPITATION STATISTICS
------------------------
Expected Precip:     {precip_mean:.2f} inches (mean of {n_sims:,} simulations)
Precip Std Dev:      {precip_std:.2f} inches
Range:               {precip_min:.2f} - {precip_max:.2f} inches

=======================================================================
                    DRI (DROUGHT INDEX) CONTRACT
=======================================================================
Strike:              {selected_strike:.1f} inches (pays if precip < strike)
P(In-the-money):     {prob_itm*100:.1f}%

PRICING BREAKDOWN
-----------------
Expected Payout:     ${expected_payout:,.2f}
+ Capital Cost:      ${capital_cost:,.2f}
+ Risk Margin:       ${risk_margin:,.2f}
= FAIR PREMIUM:      ${fair_premium:,.2f}

QUOTED PRICES
-------------
BID (you buy at):    ${bid_price:,.2f}
MID:                 ${fair_premium:,.2f}
ASK (you sell at):   ${ask_price:,.2f}

RISK METRICS
------------
VaR 99.5%:           ${var_995:,.2f}
Capital Required:    ${capital_required:,.2f}

PROFITABILITY
-------------
Expected Profit:     ${expected_profit:,.2f}
P(Profit > 0):       {prob_profit*100:.1f}%
ROC (annualized):    {roc_annualized*100:.1f}%
Sharpe Ratio:        {sharpe_ratio:.2f}

=======================================================================
                    ERI (EXCESS RAINFALL INDEX) CONTRACT
=======================================================================
Strike:              {eri_strike:.1f} inches (pays if precip > strike)
P(In-the-money):     {eri_prob_itm*100:.1f}%
Expected Payout:     ${eri_expected_payout:,.2f}
ASK Price:           ${eri_ask:,.2f}
VaR 99.5%:           ${eri_var_995:,.2f}
""")

    # =========================================================================
    # GENERATE PDF REPORT
    # =========================================================================
    print("\nGenerating PDF report...")

    pdf_path = "/home/gis/Sigma/weather_derivative_google_ai/precipitation/market_maker_report.pdf"
    pdf = PdfPages(pdf_path)

    # --- PAGE 1: Executive Summary ---
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle('Market Maker Pricing Report', fontsize=24, fontweight='bold', y=0.95)
    fig.text(0.5, 0.88, f'Houston Precipitation Derivatives - {sim_start_date.strftime("%B %Y")}',
             ha='center', fontsize=14, color='#2E86AB')

    summary_text = f"""
 EXECUTIVE SUMMARY
 =================

 MARKET CONDITIONS
 -----------------
 Location:           Houston, TX
 Period:             {contract['period_days']} days
 Expected Precip:    {precip_mean:.2f} inches
 Precip Std Dev:     {precip_std:.2f} inches

 DRI (DROUGHT) CONTRACT              ERI (EXCESS RAIN) CONTRACT
 ----------------------              -------------------------
 Strike:      {selected_strike:>6.1f} inches             Strike:      {eri_strike:>6.1f} inches
 P(ITM):      {prob_itm*100:>6.1f}%                   P(ITM):      {eri_prob_itm*100:>6.1f}%
 ASK Price:   {ask_price:>10,.2f} USD           ASK Price:   {eri_ask:>10,.2f} USD
 VaR 99.5%:   {var_995:>10,.2f} USD           VaR 99.5%:   {eri_var_995:>10,.2f} USD

 DRI PROFITABILITY (if sold at ASK)
 ----------------------------------
 Expected Profit:     {expected_profit:>10,.2f} USD
 P(Profit > 0):       {prob_profit*100:>10.1f}%
 ROC (annualized):    {roc_annualized*100:>10.1f}%
 Sharpe Ratio:        {sharpe_ratio:>10.2f}

 CAPITAL REQUIREMENT: {capital_required:>10,.2f} USD
    """

    fig.text(0.5, 0.42, summary_text, ha='center', va='center',
             fontsize=9, family='monospace',
             bbox=dict(boxstyle='round,pad=1', facecolor='#f8f9fa', edgecolor='#2E86AB', linewidth=2))

    plt.axis('off')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()

    # --- PAGE 2: Precipitation Distribution & Strike Analysis ---
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    fig.suptitle('Precipitation Distribution & Strike Analysis', fontsize=16, fontweight='bold', y=0.98)

    # Plot 1: Precipitation Distribution
    ax1 = axes[0, 0]
    ax1.hist(cumulative_precip, bins=60, density=True, color='#2E86AB', alpha=0.7, edgecolor='white')
    ax1.axvline(x=selected_strike, color='orange', linewidth=2.5, linestyle='--', label=f'DRI Strike: {selected_strike:.1f}"')
    ax1.axvline(x=eri_strike, color='red', linewidth=2.5, linestyle='--', label=f'ERI Strike: {eri_strike:.1f}"')
    ax1.axvline(x=precip_mean, color='green', linewidth=2, label=f'Mean: {precip_mean:.1f}"')
    ax1.set_xlabel('Cumulative Precipitation (inches)')
    ax1.set_ylabel('Density')
    ax1.set_title(f'Precipitation Distribution ({n_sims:,} simulations)')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Plot 2: DRI Payout Distribution
    ax2 = axes[0, 1]
    ax2.hist(buyer_payout[buyer_payout > 0], bins=50, density=True, color='#E94F37', alpha=0.7, edgecolor='white')
    ax2.axvline(x=expected_payout, color='green', linewidth=2.5, label=f'Expected: ${expected_payout:,.0f}')
    ax2.axvline(x=var_995, color='red', linewidth=2, linestyle='--', label=f'VaR 99.5%: ${var_995:,.0f}')
    ax2.set_xlabel('DRI Payout (USD)')
    ax2.set_ylabel('Density')
    ax2.set_title('DRI Payout Distribution (when ITM)')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Strike vs P(ITM) for both DRI and ERI
    ax3 = axes[1, 0]
    ax3.plot(dri_df['strike'], dri_df['prob_itm'] * 100, 'b-', linewidth=2, label='DRI P(ITM)')
    ax3.plot(eri_df['strike'], eri_df['prob_itm'] * 100, 'r-', linewidth=2, label='ERI P(ITM)')
    ax3.axhline(y=30, color='gray', linestyle=':', linewidth=1, label='30% ITM target')
    ax3.axvline(x=selected_strike, color='blue', linestyle='--', alpha=0.5)
    ax3.axvline(x=eri_strike, color='red', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Strike (inches)')
    ax3.set_ylabel('P(In-the-Money) %')
    ax3.set_title('Strike vs ITM Probability')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, 100)

    # Plot 4: Strike vs Expected Payout
    ax4 = axes[1, 1]
    ax4.plot(dri_df['strike'], dri_df['expected_payout'], 'b-', linewidth=2, label='DRI Expected Payout')
    ax4.plot(eri_df['strike'], eri_df['expected_payout'], 'r-', linewidth=2, label='ERI Expected Payout')
    ax4.axvline(x=selected_strike, color='blue', linestyle='--', alpha=0.5, label=f'DRI: {selected_strike:.1f}"')
    ax4.axvline(x=eri_strike, color='red', linestyle='--', alpha=0.5, label=f'ERI: {eri_strike:.1f}"')
    ax4.set_xlabel('Strike (inches)')
    ax4.set_ylabel('Expected Payout (USD)')
    ax4.set_title('Strike vs Expected Payout')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()

    # --- PAGE 3: DRI Profit Analysis ---
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    fig.suptitle('DRI Market Maker Profit Analysis', fontsize=16, fontweight='bold', y=0.98)

    # Plot 1: Profit Distribution
    ax1 = axes[0, 0]
    ax1.hist(mm_profit_per_contract, bins=60, density=True, color='#2E86AB', alpha=0.7, edgecolor='white')
    ax1.axvline(x=0, color='black', linewidth=2)
    ax1.axvline(x=expected_profit, color='green', linewidth=2.5, label=f'Expected: ${expected_profit:,.0f}')
    ax1.axvspan(mm_profit_per_contract.min(), 0, alpha=0.15, color='red', label='Loss Region')
    ax1.axvspan(0, mm_profit_per_contract.max(), alpha=0.15, color='green', label='Profit Region')
    ax1.set_xlabel('Profit/Loss (USD)')
    ax1.set_ylabel('Density')
    ax1.set_title('Market Maker Profit Distribution')
    ax1.legend(fontsize=7, loc='upper right')
    ax1.grid(True, alpha=0.3)

    # Plot 2: VaR by Strike
    ax2 = axes[0, 1]
    ax2.plot(dri_df['strike'], dri_df['var_95'], 'b-', linewidth=2, label='VaR 95%')
    ax2.plot(dri_df['strike'], dri_df['var_99'], 'orange', linewidth=2, label='VaR 99%')
    ax2.plot(dri_df['strike'], dri_df['var_995'], 'r-', linewidth=2, label='VaR 99.5%')
    ax2.axvline(x=selected_strike, color='green', linestyle='--', linewidth=2, label=f'Selected: {selected_strike:.1f}"')
    ax2.set_xlabel('Strike (inches)')
    ax2.set_ylabel('VaR (USD)')
    ax2.set_title('DRI Value at Risk by Strike')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Cumulative Profit Distribution
    ax3 = axes[1, 0]
    sorted_profits = np.sort(mm_profit_per_contract)
    cumulative = np.arange(1, len(sorted_profits) + 1) / len(sorted_profits)
    # Subsample for plotting efficiency
    step = max(1, len(sorted_profits) // 10000)
    ax3.plot(sorted_profits[::step], cumulative[::step] * 100, 'b-', linewidth=2)
    ax3.axhline(y=50, color='gray', linestyle=':', linewidth=1)
    ax3.axvline(x=0, color='black', linewidth=1.5)
    ax3.set_xlabel('Profit/Loss (USD)')
    ax3.set_ylabel('Cumulative Probability %')
    ax3.set_title('Cumulative Profit Distribution')
    ax3.grid(True, alpha=0.3)

    # Plot 4: Summary Table
    ax4 = axes[1, 1]
    ax4.axis('off')

    table_data = [
        ['DRI PRICING', ''],
        ['Strike', f'{selected_strike:.1f} inches'],
        ['ASK Price', f'${ask_price:,.2f}'],
        ['MID Price', f'${fair_premium:,.2f}'],
        ['BID Price', f'${bid_price:,.2f}'],
        ['', ''],
        ['COMPONENTS', ''],
        ['Expected Payout', f'${expected_payout:,.2f}'],
        ['Capital Cost', f'${capital_cost:,.2f}'],
        ['Risk Margin', f'${risk_margin:,.2f}'],
        ['', ''],
        ['RETURNS', ''],
        ['Expected Profit', f'${expected_profit:,.2f}'],
        ['ROC (annualized)', f'{roc_annualized*100:.1f}%'],
        ['Sharpe Ratio', f'{sharpe_ratio:.2f}'],
    ]

    table = ax4.table(cellText=table_data, loc='center', cellLoc='left', colWidths=[0.5, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.5)

    for i in [0, 6, 11]:
        for j in range(2):
            table[(i, j)].set_facecolor('#2E86AB')
            table[(i, j)].set_text_props(color='white', fontweight='bold')

    plt.tight_layout()
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()

    # --- PAGE 4: Contract Comparison ---
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle('Contract Type Comparison: DRI vs ERI', fontsize=16, fontweight='bold', y=0.95)

    comparison_text = f"""
 DRI vs ERI CONTRACT COMPARISON
 ==============================

                            DRI (Drought Index)      ERI (Excess Rainfall)
                            -------------------      ---------------------
 Pays when:                 Precip < Strike          Precip > Strike
 Hedges against:            Drought risk             Flood risk
 Typical buyers:            Farmers, hydro power     Construction, events

 PRICING COMPARISON
 ------------------
 Strike:                    {selected_strike:>8.1f} inches           {eri_strike:>8.1f} inches
 P(ITM):                    {prob_itm*100:>8.1f}%               {eri_prob_itm*100:>8.1f}%
 Expected Payout:           {expected_payout:>9,.2f} USD         {eri_expected_payout:>9,.2f} USD
 ASK Price:                 {ask_price:>9,.2f} USD         {eri_ask:>9,.2f} USD
 VaR 99.5%:                 {var_995:>9,.2f} USD         {eri_var_995:>9,.2f} USD

 HOUSTON PRECIPITATION PROFILE
 -----------------------------
 Annual Average:            ~52 inches/year
 Monthly Average:           ~4.3 inches/month
 Expected ({contract['period_days']} days):         {precip_mean:.1f} inches
 Std Deviation:             {precip_std:.1f} inches

 Houston has high precipitation variability with:
 - Hurricane season (Jun-Nov): High flood risk - ERI demand
 - Occasional droughts: Drought risk - DRI demand
 - Heavy thunderstorms: Unpredictable daily spikes

 MARKET MAKER RECOMMENDATIONS
 ----------------------------
 1. DRI contracts: Lower probability but higher margin opportunity
 2. ERI contracts: More frequent payouts in wet climate like Houston
 3. Consider seasonal timing - hurricane season affects ERI pricing
 4. Monitor La Nina/El Nino patterns for drought/flood probability shifts
    """

    fig.text(0.5, 0.45, comparison_text, ha='center', va='center',
             fontsize=9, family='monospace',
             bbox=dict(boxstyle='round,pad=1', facecolor='#fafafa', edgecolor='#cccccc'))

    plt.axis('off')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()

    pdf.close()

    print(f"\nPDF Report saved to: {pdf_path}")
    print("=" * 70)

    return {
        'dri_strike': selected_strike,
        'dri_ask': ask_price,
        'dri_expected_profit': expected_profit,
        'eri_strike': eri_strike,
        'eri_ask': eri_ask,
        'precip_mean': precip_mean,
        'precip_std': precip_std,
    }


if __name__ == "__main__":
    results = run_market_maker_analysis()
