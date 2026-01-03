"""
==============================================================================
PAYOFF AND RISK ESTIMATION - Precipitation Derivative Contract Analysis
==============================================================================

PURPOSE:
    This module calculates payoffs and risk metrics for precipitation derivative
    contracts based on Monte Carlo simulated precipitation paths.

WHAT ARE PRECIPITATION DERIVATIVES?
    Precipitation derivatives are financial instruments whose value depends on
    rainfall conditions. The main types are:

    1. CPI (Cumulative Precipitation Index) Contracts:
       - Based on total precipitation over a period
       - Can be structured as calls (pay if above) or puts (pay if below)

    2. DRI (Drought Index) Contracts:
       - Pays out when precipitation is BELOW a threshold
       - Used by farmers to hedge against drought
       - DRI = max(0, Threshold - Actual_Precip)

    3. ERI (Excess Rainfall Index) Contracts:
       - Pays out when precipitation EXCEEDS a threshold
       - Used for flood protection hedging
       - ERI = max(0, Actual_Precip - Threshold)

CONTRACT STRUCTURE:
    A typical precipitation derivative has:
    - Type: CPI_CALL, CPI_PUT, DRI, or ERI
    - Strike: The cumulative precipitation threshold (inches)
    - Notional Amount: $ per inch above/below strike
    - Cap: Maximum payout
    - Premium: Cost to buy the contract

RISK METRICS:
    1. Expected Profit: Average profit across all simulations
    2. VaR (Value at Risk): Worst loss at 95% confidence level
    3. T-VaR (Tail VaR / CVaR): Average loss in worst 5% of cases

==============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

import numpy as np


# =============================================================================
# MAIN CLASS: PayoffAnalyzer
# =============================================================================

class PayoffAnalyzer:
    """
    Calculates payoffs and risk metrics for precipitation derivative contracts.

    This class takes simulated precipitation paths and a contract specification,
    then calculates:
    - Individual payoffs for each simulation
    - Expected (average) profit
    - Risk metrics (VaR, T-VaR)

    Attributes:
        contract_specs (dict): Contract parameters

    Example Usage:
        >>> contract = {
        ...     'type': 'DRI',  # Drought index
        ...     'strike': 3.0,  # 3 inches threshold
        ...     'cap': 50000,
        ...     'notional_amount': 10000,  # $10,000 per inch
        ...     'premium': 2000
        ... }
        >>> analyzer = PayoffAnalyzer(contract)
        >>> results = analyzer.calculate_payoff(simulated_paths)
    """

    def __init__(self, contract_specs):
        """
        Initialize the payoff analyzer with contract specifications.

        Parameters:
            contract_specs (dict): Dictionary containing:
                - 'type': Contract type
                    'CPI_CALL': Pays if precip > strike (excess rain)
                    'CPI_PUT': Pays if precip < strike (drought)
                    'DRI': Drought index (same as CPI_PUT)
                    'ERI': Excess rainfall index (same as CPI_CALL)

                - 'strike': Precipitation threshold (inches)
                - 'cap': Maximum payout
                - 'notional_amount': $ per inch
                - 'premium': Contract cost
        """
        self.contract_specs = contract_specs


    def calculate_payoff(self, paths):
        """
        Calculate payoffs and risk metrics for all simulated paths.

        Parameters:
            paths (np.ndarray): Simulated precipitation paths
                Shape: (days, n_simulations)
                OR cumulative totals with shape (n_simulations,)

        Returns:
            dict: Dictionary containing payoffs and risk metrics
        """
        # Get cumulative precipitation
        if paths.ndim == 2:
            # Daily paths - calculate cumulative
            cumulative = np.sum(paths, axis=0)
        else:
            # Already cumulative totals
            cumulative = paths

        # Get contract type
        contract_type = self.contract_specs.get('type', 'DRI').upper()

        # Calculate index based on contract type
        if contract_type in ('CPI_CALL', 'ERI', 'EXCESS'):
            # Pays when precipitation EXCEEDS strike
            # Payoff = max(0, Actual - Strike)
            index_values = np.maximum(0, cumulative - self.contract_specs['strike'])

        elif contract_type in ('CPI_PUT', 'DRI', 'DROUGHT'):
            # Pays when precipitation is BELOW strike
            # Payoff = max(0, Strike - Actual)
            index_values = np.maximum(0, self.contract_specs['strike'] - cumulative)

        else:
            raise ValueError(f"Unknown contract type: {contract_type}")

        # Get payout rate
        payout_rate = self.contract_specs.get(
            'notional_amount',
            self.contract_specs.get('alpha', 10000)
        )

        # Calculate raw payoffs
        raw_payoffs = payout_rate * index_values

        # Apply cap
        capped_payoffs = np.minimum(raw_payoffs, self.contract_specs['cap'])

        # Calculate profits
        profits = capped_payoffs - self.contract_specs['premium']

        # Calculate risk metrics
        expected_profit = np.mean(profits)
        var_95 = np.percentile(profits, 5)

        tail_scenarios = profits[profits <= var_95]
        t_var = np.mean(tail_scenarios) if len(tail_scenarios) > 0 else var_95

        return {
            "Cumulative Precipitation": cumulative,
            "Index Values": index_values,
            "Payoffs": capped_payoffs,
            "Expected Profit": expected_profit,
            "T-VaR": t_var,
            "VaR 95%": var_95,
            "Min Profit": np.min(profits),
            "Max Profit": np.max(profits),
            "Probability of Payout": np.mean(capped_payoffs > 0),
            "Mean Cumulative Precip": np.mean(cumulative),
            "Std Cumulative Precip": np.std(cumulative)
        }


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def calculate_historical_index(historical_precip, contract_type, strike):
    """
    Calculate the index value from historical precipitation data.

    Parameters:
        historical_precip (float or np.ndarray): Cumulative precipitation
        contract_type (str): 'DRI' or 'ERI'
        strike (float): Strike precipitation level

    Returns:
        float or np.ndarray: Index value(s)
    """
    if contract_type.upper() in ('CPI_CALL', 'ERI', 'EXCESS'):
        return np.maximum(0, historical_precip - strike)
    else:  # DRI/CPI_PUT
        return np.maximum(0, strike - historical_precip)


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    print("Precipitation Payoff Analyzer")
    print("=" * 50)

    # Example: Create a drought contract
    drought_contract = {
        'type': 'DRI',
        'strike': 4.0,  # 4 inches expected
        'cap': 100000,
        'notional_amount': 25000,  # $25,000 per inch of deficit
        'premium': 5000
    }

    print("\nDrought Contract Example:")
    print(f"  Type: {drought_contract['type']}")
    print(f"  Strike: {drought_contract['strike']} inches")
    print(f"  Notional: ${drought_contract['notional_amount']:,} per inch")
    print(f"  Cap: ${drought_contract['cap']:,}")
    print(f"  Premium: ${drought_contract['premium']:,}")

    # Simulate some paths for demo
    np.random.seed(42)
    simulated_totals = np.random.gamma(4, 1, 10000)  # Gamma-distributed precip

    analyzer = PayoffAnalyzer(drought_contract)
    results = analyzer.calculate_payoff(simulated_totals)

    print(f"\nResults (10,000 simulations):")
    print(f"  Mean Cumulative Precip: {results['Mean Cumulative Precip']:.2f} inches")
    print(f"  Expected Profit: ${results['Expected Profit']:,.2f}")
    print(f"  VaR 95%: ${results['VaR 95%']:,.2f}")
    print(f"  Probability of Payout: {results['Probability of Payout']:.1%}")
