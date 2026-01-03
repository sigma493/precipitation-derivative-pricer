"""
==============================================================================
SEASONAL TREND CALIBRATOR - Fitting Precipitation Seasonality Model
==============================================================================

PURPOSE:
    This module fits a seasonal model to historical precipitation data
    to capture the seasonal pattern of rainfall throughout the year.

WHY IS THIS NEEDED?
    Precipitation follows seasonal patterns that vary by location:
    - Some regions have wet/dry seasons
    - Others have more uniform rainfall throughout the year
    - Climate change may be altering precipitation patterns

    To price precipitation derivatives, we need to:
    1. Understand the "expected" precipitation for any given day/month
    2. Separate the predictable seasonal component from random fluctuations
    3. Generate future precipitation forecasts for Monte Carlo simulation

THE MATHEMATICAL MODEL:
    Unlike temperature (which follows a clean sinusoidal pattern), precipitation
    is more complex. We use a Fourier series approach:

    Linear Trend:
        P(t) = a + b*t + Σ[αₖ * sin(k*ω*t + φₖ)] for k=1,2

    Quadratic Trend (for long datasets):
        P(t) = a + b*t + c*t² + Σ[αₖ * sin(k*ω*t + φₖ)]

    Where:
    - P(t) = Expected precipitation at time t (in days from start)
    - a    = Mean daily precipitation
    - b    = Linear trend (climate change effect)
    - c    = Quadratic trend (for multi-decade data)
    - αₖ   = Amplitude of k-th harmonic
    - ω    = Angular frequency = 2π/365
    - φₖ   = Phase shift of k-th harmonic

    Using two harmonics captures both the primary seasonal cycle and
    sub-annual patterns (e.g., dual monsoon seasons).

NOTE ON PRECIPITATION MODELING:
    Precipitation is inherently non-negative and often zero-inflated.
    The seasonal model captures the EXPECTED value, while the actual
    daily precipitation follows a different distribution (often gamma
    or mixed zero-gamma).

==============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

import numpy as np
import warnings
from scipy.optimize import curve_fit
from data_cleaning import LivePrecipitationData


# =============================================================================
# CONSTANTS
# =============================================================================

MIN_YEARS_REQUIRED = 2
MIN_YEARS_RECOMMENDED = 10
MIN_YEARS_FOR_QUADRATIC = 20


# =============================================================================
# MAIN CLASS: SeasonalTrendCalibrator
# =============================================================================

class SeasonalTrendCalibrator:
    """
    Fits a seasonal trend model to historical precipitation data.

    This class uses non-linear least squares regression to fit a Fourier-based
    seasonal model that captures precipitation patterns throughout the year.

    Unlike temperature, precipitation:
    - Is non-negative (can't have negative rainfall)
    - Is often zero (many days have no precipitation)
    - Has higher variability and less smooth seasonal patterns
    - May have multiple seasonal peaks (dual monsoons, etc.)

    Attributes:
        precip (np.ndarray): Array of historical daily precipitation
        time_index (np.ndarray): Array of day indices [0, 1, 2, ..., N-1]
        params (np.ndarray): Fitted parameters after calibration
        cov (np.ndarray): Covariance matrix of fitted parameters

    Example Usage:
        >>> calibrator = SeasonalTrendCalibrator(precipitation_series)
        >>> params = calibrator.calibrate_trend()
        >>> seasonal_func = calibrator.get_prediction_function(start_day=1000)
        >>> future_precip = seasonal_func(np.arange(30))  # Next 30 days
    """

    def __init__(self, daily_precip, trend_model='auto', n_harmonics=2):
        """
        Initialize the calibrator with historical precipitation data.

        Parameters:
            daily_precip (pd.Series or array-like): Daily precipitation observations
                Should span at least 10+ years for reliable seasonal fitting.
                30-40 years recommended for robust climate trend analysis.

            trend_model (str): Type of trend to fit
                - 'linear': Linear trend with Fourier harmonics
                - 'quadratic': Quadratic trend with Fourier harmonics
                - 'auto' (default): Linear for <20 years, quadratic for ≥20 years

            n_harmonics (int): Number of Fourier harmonics to use (1 or 2)
                - 1: Single annual cycle
                - 2: Annual cycle + semi-annual (default, recommended)
        """
        # Validate data length
        n_days = len(daily_precip)
        n_years = n_days / 365.25

        if n_years < MIN_YEARS_REQUIRED:
            raise ValueError(
                f"Insufficient data: {n_days} days (~{n_years:.1f} years). "
                f"Need at least {MIN_YEARS_REQUIRED} years for calibration."
            )

        if n_years < MIN_YEARS_RECOMMENDED:
            warnings.warn(
                f"Data length ({n_years:.1f} years) is below recommended minimum of "
                f"{MIN_YEARS_RECOMMENDED} years. Seasonal estimates may be unreliable.",
                UserWarning
            )

        # Convert to numpy array
        self.precip = daily_precip.values if hasattr(daily_precip, 'values') else np.array(daily_precip)
        self.time_index = np.arange(len(daily_precip))
        self._n_years = n_years
        self._n_harmonics = n_harmonics

        # Determine trend model
        if trend_model == 'auto':
            self._trend_model = 'quadratic' if n_years >= MIN_YEARS_FOR_QUADRATIC else 'linear'
        else:
            self._trend_model = trend_model


    def _model_function_linear(self, t, a, b, alpha1, phi1, alpha2, phi2):
        """
        Linear trend model with two Fourier harmonics.

        Model: P(t) = a + b*t + α₁*sin(ω*t + φ₁) + α₂*sin(2ω*t + φ₂)

        Parameters:
            t: Time in days
            a: Mean precipitation
            b: Linear trend
            alpha1, phi1: First harmonic (annual cycle)
            alpha2, phi2: Second harmonic (semi-annual)

        Returns:
            Expected precipitation at time t
        """
        omega = 2 * np.pi / 365
        result = (a + b * t +
                  alpha1 * np.sin(omega * t + phi1) +
                  alpha2 * np.sin(2 * omega * t + phi2))
        # Ensure non-negative (precipitation can't be negative)
        return np.maximum(result, 0)

    def _model_function_quadratic(self, t, a, b, c, alpha1, phi1, alpha2, phi2):
        """
        Quadratic trend model with two Fourier harmonics.

        Model: P(t) = a + b*t + c*t² + α₁*sin(ω*t + φ₁) + α₂*sin(2ω*t + φ₂)
        """
        omega = 2 * np.pi / 365
        result = (a + b * t + c * t**2 +
                  alpha1 * np.sin(omega * t + phi1) +
                  alpha2 * np.sin(2 * omega * t + phi2))
        return np.maximum(result, 0)

    def _model_function(self, t, *params):
        """Dispatcher for model functions."""
        if self._trend_model == 'quadratic':
            return self._model_function_quadratic(t, *params)
        else:
            return self._model_function_linear(t, *params)


    def calibrate_trend(self):
        """
        Fit the seasonal model to historical precipitation data.

        Uses scipy's curve_fit with appropriate initial guesses and bounds
        to ensure physically meaningful parameters.

        Returns:
            np.ndarray: Fitted parameters
                Linear: [a, b, alpha1, phi1, alpha2, phi2]
                Quadratic: [a, b, c, alpha1, phi1, alpha2, phi2]
        """
        mean_precip = np.mean(self.precip)
        std_precip = np.std(self.precip)

        if self._trend_model == 'quadratic':
            # [a, b, c, alpha1, phi1, alpha2, phi2]
            guess = [mean_precip, 0, 0, std_precip * 0.5, 0, std_precip * 0.25, 0]
            bounds = (
                [0, -np.inf, -np.inf, 0, -2*np.pi, 0, -2*np.pi],  # Lower bounds
                [np.inf, np.inf, np.inf, np.inf, 2*np.pi, np.inf, 2*np.pi]  # Upper bounds
            )
            model_func = self._model_function_quadratic
        else:
            # [a, b, alpha1, phi1, alpha2, phi2]
            guess = [mean_precip, 0, std_precip * 0.5, 0, std_precip * 0.25, 0]
            bounds = (
                [0, -np.inf, 0, -2*np.pi, 0, -2*np.pi],
                [np.inf, np.inf, np.inf, 2*np.pi, np.inf, 2*np.pi]
            )
            model_func = self._model_function_linear

        try:
            self.params, self.cov = curve_fit(
                model_func,
                self.time_index,
                self.precip,
                p0=guess,
                bounds=bounds,
                maxfev=10000
            )
        except RuntimeError as e:
            warnings.warn(f"Curve fitting did not converge: {e}. Using initial guesses.")
            self.params = np.array(guess)
            self.cov = np.eye(len(guess))

        return self.params


    def get_prediction_function(self, start_day_of_simulation):
        """
        Create a function that predicts seasonal mean precipitation for future days.

        Parameters:
            start_day_of_simulation (int): Day number where simulation starts
                Typically len(historical_data).

        Returns:
            callable: Function that takes simulation steps and returns
                     expected precipitation values.
        """
        if self._trend_model == 'quadratic':
            a, b, c, alpha1, phi1, alpha2, phi2 = self.params
        else:
            a, b, alpha1, phi1, alpha2, phi2 = self.params
            c = 0

        def seasonal_mean_func(simulation_steps):
            t_actual = start_day_of_simulation + simulation_steps
            omega = 2 * np.pi / 365
            result = (a + b * t_actual + c * t_actual**2 +
                      alpha1 * np.sin(omega * t_actual + phi1) +
                      alpha2 * np.sin(2 * omega * t_actual + phi2))
            return np.maximum(result, 0)

        return seasonal_mean_func

    def get_trend_info(self):
        """
        Get diagnostic information about the fitted trend model.

        Returns:
            dict: Model information including type, parameters, and trend rate
        """
        if self._trend_model == 'quadratic':
            a, b, c, alpha1, phi1, alpha2, phi2 = self.params
            t_end = self.time_index[-1]
            trend_per_day = b + 2 * c * t_end
        else:
            a, b, alpha1, phi1, alpha2, phi2 = self.params
            c = None
            trend_per_day = b

        trend_per_decade = trend_per_day * 365.25 * 10

        return {
            'model_type': self._trend_model,
            'n_years': self._n_years,
            'params': {
                'a': self.params[0],
                'b': self.params[1],
                'c': c if self._trend_model == 'quadratic' else None,
                'alpha1': self.params[-4] if self._trend_model == 'linear' else self.params[-4],
                'phi1': self.params[-3] if self._trend_model == 'linear' else self.params[-3],
                'alpha2': self.params[-2],
                'phi2': self.params[-1]
            },
            'trend_rate_per_decade': trend_per_decade,
            'mean_daily_precip': self.params[0]
        }


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    # Fetch data for Houston (high precipitation)
    print("Fetching precipitation data for Houston...")
    precip = LivePrecipitationData(lat=29.7604, lon=-95.3698)
    df = precip.get_data(start_date="1985-01-01", end_date="2024-12-31")
    series = df['DP']

    print(f"Loaded {len(series)} days ({len(series)/365.25:.1f} years)")

    # Calibrate
    calibrator = SeasonalTrendCalibrator(series, trend_model='auto')
    params = calibrator.calibrate_trend()

    info = calibrator.get_trend_info()
    print(f"\nCalibrated Model ({info['model_type']} trend):")
    print(f"  Mean daily precip: {info['mean_daily_precip']:.4f} inches")
    print(f"  Trend per decade: {info['trend_rate_per_decade']:.4f} inches/day")

    # Get prediction function
    pred_func = calibrator.get_prediction_function(len(series))
    future = pred_func(np.arange(30))
    print(f"\nPredicted seasonal mean for next 30 days:")
    print(f"  Mean: {future.mean():.4f} inches/day")
    print(f"  Range: {future.min():.4f} - {future.max():.4f} inches/day")
