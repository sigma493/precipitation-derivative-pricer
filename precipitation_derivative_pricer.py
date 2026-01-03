"""
==============================================================================
PRECIPITATION DERIVATIVE PRICER - Monte Carlo Simulation Engine
==============================================================================

PURPOSE:
    This is the CORE simulation engine for precipitation derivative pricing.
    It generates thousands of possible future precipitation paths using Monte Carlo
    simulation based on the calibrated Ornstein-Uhlenbeck (OU) process.

WHAT IS MONTE CARLO SIMULATION?
    Monte Carlo simulation uses random sampling to obtain numerical results:
    1. Simulate many possible "futures" (e.g., 10000 precipitation scenarios)
    2. Each simulation uses random numbers but follows our calibrated model
    3. Calculate the payoff for each scenario
    4. Average the payoffs to get the "expected" value
    5. Analyze the distribution for risk metrics (VaR, T-VaR)

THE MODIFIED OU PROCESS:
    dP = κ(P̄(t) - P)dt + σ(t)dW + J

    Where:
    - dP = Change in precipitation residual
    - κ = Mean reversion speed (from OU calibrator)
    - P̄(t) = Seasonal mean precipitation at time t
    - σ(t) = Seasonal volatility at time t
    - dW = Random Brownian motion increment
    - J = Jump component (rare but large precipitation events)

NOTE ON PRECIPITATION:
    Precipitation is bounded at zero (non-negative). The simulation
    enforces this constraint by applying max(0, simulated_value).

==============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

import numpy as np
import pandas as pd


# =============================================================================
# MAIN CLASS: PrecipitationDerivativePricer
# =============================================================================

class PrecipitationDerivativePricer:
    """
    Monte Carlo simulation engine for precipitation derivative pricing.

    This class generates simulated precipitation paths using a modified
    Ornstein-Uhlenbeck process with:
    - Seasonal mean reversion targets
    - Time-varying volatility
    - Optional jump components for extreme events (storms)

    Attributes:
        kappa (float): Mean reversion speed from OU calibration
        ou_sigma (float): Base volatility from OU calibration
        vol_spline (callable): Spline function for seasonal volatility

    Example Usage:
        >>> pricer = PrecipitationDerivativePricer(ou_params, vol_spline)
        >>> paths = pricer.simulate_precipitation(
        ...     days=30,
        ...     n_simulations=10000,
        ...     start_precip=0.1,
        ...     seasonal_mean_func=seasonal_func,
        ...     start_date='2024-01-01'
        ... )
    """

    def __init__(self, ou_params, vol_spline, burn_in_period=0):
        """
        Initialize the Monte Carlo simulation engine.

        Parameters:
            ou_params (dict): OU process parameters from OUCalibrator
                Must contain 'kappa' and 'sigma'

            vol_spline (callable): Volatility spline from VolatilityModeling
                - Input: day of year (0-364)
                - Output: volatility in inches for that day

            burn_in_period (int): Number of initial days to discard (optional)
        """
        self.kappa = ou_params['kappa']
        self.ou_sigma = ou_params['sigma']
        self.vol_spline = vol_spline
        self.burn_in_period = burn_in_period


    def simulate_precipitation(self, days, n_simulations, start_precip,
                                seasonal_mean_func, start_date,
                                jump_prob=0.0, jump_mean=0.0, jump_std=0.0):
        """
        Generate Monte Carlo precipitation path simulations.

        Parameters:
            days (int): Number of days to simulate
            n_simulations (int): Number of Monte Carlo paths to generate
            start_precip (float): Starting precipitation value (inches)
            seasonal_mean_func (callable): Function returning seasonal mean
            start_date (str or datetime): Date when simulation starts
            jump_prob (float): Probability of a jump (storm) on any day
            jump_mean (float): Mean of jump sizes (inches)
            jump_std (float): Standard deviation of jump sizes

        Returns:
            np.ndarray: Precipitation paths with shape (days, n_simulations)
        """
        dt = 1  # Time step = 1 day

        # Initialize path array
        paths = np.zeros((days, n_simulations))
        paths[0] = start_precip

        # Pre-generate random shocks
        random_shocks = np.random.normal(
            0,
            np.sqrt(dt) * self.ou_sigma,
            size=(days, n_simulations)
        )

        # Generate jump components (for storm events)
        jump_occurrences = np.random.binomial(1, jump_prob, (days, n_simulations))
        jump_sizes = np.random.normal(jump_mean, jump_std, (days, n_simulations))
        jumps = jump_occurrences * np.abs(jump_sizes)  # Jumps are positive (storms add rain)

        # Create date range for day-of-year lookup
        sim_dates = pd.date_range(start=start_date, periods=days)

        # Simulate day by day
        for i in range(1, days):
            # Get seasonal mean
            p_bar = seasonal_mean_func(i)

            # Get daily volatility
            day_of_year = sim_dates[i].dayofyear - 1
            daily_sigma = self.vol_spline(day_of_year)

            # Previous day's value
            prev_precip = paths[i - 1]

            # Calculate drift (mean reversion)
            drift = self.kappa * (p_bar - prev_precip) * dt

            # Calculate diffusion (random component)
            diffusion = daily_sigma * random_shocks[i]

            # Update precipitation
            paths[i] = prev_precip + drift + diffusion + jumps[i]

            # Enforce non-negativity (precipitation can't be negative)
            paths[i] = np.maximum(paths[i], 0)

        return paths


    def simulate_cumulative(self, days, n_simulations, seasonal_mean_func,
                            start_date, jump_prob=0.0, jump_mean=0.5, jump_std=0.5):
        """
        Simulate cumulative precipitation over the contract period.

        This is a convenience method that:
        1. Simulates daily precipitation paths
        2. Calculates cumulative precipitation for each path

        Parameters:
            days (int): Number of days to simulate
            n_simulations (int): Number of Monte Carlo paths
            seasonal_mean_func (callable): Seasonal mean function
            start_date (str or datetime): Simulation start date
            jump_prob (float): Storm probability
            jump_mean (float): Mean storm precipitation
            jump_std (float): Storm precipitation std

        Returns:
            dict: Contains 'daily' paths and 'cumulative' paths
        """
        # Start from seasonal mean
        start_precip = seasonal_mean_func(0)

        # Simulate daily precipitation
        daily_paths = self.simulate_precipitation(
            days=days,
            n_simulations=n_simulations,
            start_precip=start_precip,
            seasonal_mean_func=seasonal_mean_func,
            start_date=start_date,
            jump_prob=jump_prob,
            jump_mean=jump_mean,
            jump_std=jump_std
        )

        # Calculate cumulative
        cumulative_paths = np.cumsum(daily_paths, axis=0)

        return {
            'daily': daily_paths,
            'cumulative': cumulative_paths,
            'total': cumulative_paths[-1, :]  # Final cumulative values
        }


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    print("Example usage of PrecipitationDerivativePricer")
    print("=" * 50)
    print("\nThis module provides Monte Carlo simulation for")
    print("precipitation derivative pricing.")
    print("\nKey method: simulate_precipitation()")
    print("  - Generates multiple precipitation scenarios")
    print("  - Uses calibrated OU process parameters")
    print("  - Includes optional jump/storm components")
    print("\nSee final_execution.py for complete usage example.")
