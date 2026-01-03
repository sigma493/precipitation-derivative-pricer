"""
==============================================================================
VOLATILITY MODELING - Seasonal Precipitation Volatility Estimation
==============================================================================

PURPOSE:
    This module models how precipitation volatility (day-to-day randomness)
    changes throughout the year using spline interpolation.

WHY IS THIS NEEDED?
    Precipitation volatility is NOT constant throughout the year:
    - Wet seasons often have MORE variable precipitation
    - Dry seasons may have LESS variable (often zero) precipitation
    - Storm seasons show higher volatility

    For accurate precipitation derivative pricing, we need to capture this
    "seasonal volatility" pattern.

THE APPROACH:
    1. Group residuals by day-of-year (1-365)
    2. Calculate standard deviation for each day-of-year
    3. Fit a smooth spline curve through these 365 volatility points
    4. Use the spline to get volatility for any day of the year

==============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

from scipy.interpolate import LSQUnivariateSpline
import numpy as np
import warnings
from data_cleaning import LivePrecipitationData
from seasonality_decompose import SeasonalityDecompose


# =============================================================================
# CONSTANTS
# =============================================================================

MIN_KNOTS = 5
MAX_KNOTS = 15
BASE_KNOTS = 5
YEARS_PER_EXTRA_KNOT = 5


# =============================================================================
# MAIN CLASS: VolatilityModeling
# =============================================================================

class VolatilityModeling:
    """
    Models seasonal volatility patterns for precipitation using spline interpolation.

    This class takes the residuals from seasonal decomposition and
    creates a smooth volatility function that varies by day of year.

    Attributes:
        series: The input residual series

    Example Usage:
        >>> vol_model = VolatilityModeling(residual_series)
        >>> vol_spline = vol_model.fit_volatility(residuals)
        >>> winter_volatility = vol_spline(15)   # Mid-January
        >>> summer_volatility = vol_spline(195)  # Mid-July
    """

    def __init__(self, series):
        """
        Initialize the volatility modeler.

        Parameters:
            series (pd.Series): The residual series from seasonal decomposition
                - Should have a DatetimeIndex
                - Values are precipitation residuals (inches)
        """
        self.series = series


    def fit_volatility(self, residuals, n_knots=None, min_volatility=0.001):
        """
        Fit a spline model to the seasonal volatility pattern.

        Parameters:
            residuals (pd.Series): Precipitation residuals indexed by date
            n_knots (int, optional): Number of interior knots for the spline
            min_volatility (float): Minimum volatility floor (prevents division by zero)

        Returns:
            LSQUnivariateSpline: A callable spline object
                - Input: day of year (0-364, zero-indexed)
                - Output: volatility (std dev) for that day
        """
        # Calculate volatility by day-of-year
        vol = residuals.groupby(residuals.index.dayofyear).std()
        vol = vol.ffill().bfill()

        # Apply minimum volatility floor
        vol = np.maximum(vol, min_volatility)

        # Prepare data for spline fitting
        days = np.arange(len(vol))

        # Adaptive knot selection
        if n_knots is None:
            n_years = len(residuals) / 365.25
            calculated_knots = BASE_KNOTS + int(n_years / YEARS_PER_EXTRA_KNOT)
            n_knots = max(MIN_KNOTS, min(MAX_KNOTS, calculated_knots))

        total_knots = n_knots + 2
        knots = np.linspace(days.min(), days.max(), total_knots)[1:-1]

        # Store diagnostic info
        self._n_knots = n_knots
        self._n_years = len(residuals) / 365.25

        # Fit the spline
        spline = LSQUnivariateSpline(days, vol.values, t=knots)

        return spline


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    print("Fetching precipitation data...")
    precip = LivePrecipitationData(lat=29.7604, lon=-95.3698)
    df = precip.get_data(start_date="1985-01-01", end_date="2024-12-31")
    series = df['DP']

    print("Decomposing time series...")
    decomposer = SeasonalityDecompose(series)
    residuals = decomposer.decompose()

    print("Fitting volatility model...")
    vol_model = VolatilityModeling(residuals)
    spline = vol_model.fit_volatility(residuals)

    days = np.arange(365)
    volatilities = spline(days)

    print(f"\nSeasonal Volatility Pattern:")
    print(f"  Minimum volatility: {volatilities.min():.4f} inches")
    print(f"  Maximum volatility: {volatilities.max():.4f} inches")
    print(f"  Average volatility: {volatilities.mean():.4f} inches")
    print(f"\nVolatility by Season:")
    print(f"  Winter (Jan 15): {spline(14):.4f} inches")
    print(f"  Spring (Apr 15): {spline(104):.4f} inches")
    print(f"  Summer (Jul 15): {spline(195):.4f} inches")
    print(f"  Fall (Oct 15): {spline(287):.4f} inches")
