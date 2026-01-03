"""
==============================================================================
SEASONALITY DECOMPOSITION - Precipitation Time Series Component Extraction
==============================================================================

PURPOSE:
    This module decomposes a precipitation time series into its fundamental
    components using classical seasonal decomposition:

    Original Series = Trend + Seasonal + Residual

WHY IS THIS NEEDED?
    Raw precipitation data contains multiple overlapping patterns:
    1. TREND: Long-term movement (climate change effects)
    2. SEASONAL: Regular yearly pattern (wet/dry seasons)
    3. RESIDUAL: Random day-to-day fluctuations (what we model!)

    For the precipitation modeling process, we need RESIDUALS because:
    - The stochastic process models random behavior
    - Seasonal patterns are predictable (not random)
    - Only residuals represent the "randomness" we need to model

NOTE ON PRECIPITATION:
    Unlike temperature, precipitation:
    - Is often zero (many days have no rain)
    - Has high variability and skewness
    - May require log-transformation for decomposition
    - Residuals may not be normally distributed

==============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

from statsmodels.tsa.seasonal import seasonal_decompose
import pandas as pd
import numpy as np
import warnings
from data_cleaning import LivePrecipitationData


# =============================================================================
# CONSTANTS
# =============================================================================

MIN_YEARS_REQUIRED = 2
MIN_YEARS_RECOMMENDED = 10
MIN_YEARS_OPTIMAL = 30


# =============================================================================
# MAIN CLASS: SeasonalityDecompose
# =============================================================================

class SeasonalityDecompose:
    """
    Decomposes a precipitation time series into trend, seasonal, and residual.

    This class handles the challenges specific to precipitation data:
    - Zero-inflation (many days with no precipitation)
    - Non-negative values
    - High variability and skewness

    Attributes:
        series (pd.Series): The input precipitation series
        trend (pd.Series): The trend component
        seasonal (pd.Series): The seasonal component
        residual (pd.Series): The residual component

    Example Usage:
        >>> decomposer = SeasonalityDecompose(precipitation_series)
        >>> residuals = decomposer.decompose()
        >>> print(f"Residual std dev: {residuals.std():.4f} inches")
    """

    def __init__(self, series, handle_leap_years=True, add_offset=True):
        """
        Initialize the decomposer with precipitation time series.

        Parameters:
            series (pd.Series): Pandas Series of daily precipitation
                - Must be indexed by date (DatetimeIndex)
                - Should contain at least 2 years of data
                - Values should be non-negative

            handle_leap_years (bool): If True, adjusts for leap years
                by averaging Feb 28 and Feb 29 in leap years.

            add_offset (bool): If True, adds a small offset to handle zeros
                in the decomposition. This helps with numerical stability
                when there are many zero-precipitation days.
        """
        # Validate data length
        n_days = len(series)
        n_years = n_days / 365.25

        if n_years < MIN_YEARS_REQUIRED:
            raise ValueError(
                f"Insufficient data: {n_days} days (~{n_years:.1f} years). "
                f"Need at least {MIN_YEARS_REQUIRED} years for decomposition."
            )

        if n_years < MIN_YEARS_RECOMMENDED:
            warnings.warn(
                f"Data length ({n_years:.1f} years) below recommended {MIN_YEARS_RECOMMENDED}.",
                UserWarning
            )

        if n_years < MIN_YEARS_OPTIMAL:
            warnings.warn(
                f"For robust analysis, {MIN_YEARS_OPTIMAL}+ years recommended. "
                f"Current: {n_years:.1f} years.",
                UserWarning
            )

        # Handle leap years if requested
        if handle_leap_years:
            self.series = self._normalize_leap_years(series)
            self._leap_years_handled = True
        else:
            self.series = series.copy()
            self._leap_years_handled = False

        # Add small offset to handle zeros (for numerical stability)
        self._offset = 0.001 if add_offset else 0
        if add_offset:
            self.series = self.series + self._offset

    def _normalize_leap_years(self, series):
        """
        Normalize leap years by combining Feb 28 and Feb 29.

        For precipitation, we sum the two days (total rainfall)
        rather than averaging (as we would for temperature).
        """
        adjusted = series.copy()

        leap_days = adjusted.index[
            (adjusted.index.month == 2) & (adjusted.index.day == 29)
        ]

        if len(leap_days) == 0:
            return adjusted

        for leap_day in leap_days:
            feb_28 = leap_day - pd.Timedelta(days=1)

            if feb_28 in adjusted.index:
                # Sum precipitation for the two days
                total_precip = adjusted.loc[feb_28] + adjusted.loc[leap_day]
                adjusted.loc[feb_28] = total_precip

            adjusted = adjusted.drop(leap_day)

        return adjusted

    def decompose(self, model='additive'):
        """
        Perform seasonal decomposition and return residuals.

        Parameters:
            model (str): 'additive' or 'multiplicative'
                - 'additive': Components are added (default, recommended)
                - 'multiplicative': Components are multiplied
                  (requires all positive values)

        Returns:
            pd.Series: The residual component (random fluctuations)
        """
        result = seasonal_decompose(
            self.series,
            model=model,
            period=365
        )

        self.trend = result.trend
        self.seasonal = result.seasonal
        self.residual = result.resid

        # Remove offset if it was added
        if self._offset > 0:
            self.residual = self.residual - self._offset

        return self.residual.dropna()

    def get_components(self):
        """
        Get all decomposition components.

        Returns:
            dict: Dictionary with 'trend', 'seasonal', 'residual' keys
        """
        return {
            'trend': self.trend,
            'seasonal': self.seasonal,
            'residual': self.residual
        }


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    print("Fetching precipitation data for Houston...")
    precip = LivePrecipitationData(lat=29.7604, lon=-95.3698)
    df = precip.get_data(start_date="1985-01-01", end_date="2024-12-31")
    series = df['DP']

    print(f"Loaded {len(series)} days")

    decomposer = SeasonalityDecompose(series)
    residuals = decomposer.decompose()

    print(f"\nDecomposition Results:")
    print(f"  Original length: {len(series)}")
    print(f"  Residuals length: {len(residuals)}")
    print(f"  Residual mean: {residuals.mean():.6f} (should be ~0)")
    print(f"  Residual std: {residuals.std():.4f} inches")
