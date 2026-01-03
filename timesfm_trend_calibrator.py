"""
==============================================================================
TIMESFM TREND CALIBRATOR - Google AI Foundation Model for Precipitation
==============================================================================

PURPOSE:
    This module uses Google's TimesFM (Time Series Foundation Model) for
    precipitation forecasting, replacing the traditional Fourier approach
    with a state-of-the-art deep learning model.

WHY TIMESFM?
    TimesFM is a pretrained foundation model for time series forecasting
    developed by Google Research. Key advantages:

    1. Zero-shot forecasting: No task-specific training required
    2. Captures complex patterns: Non-linear relationships, regime changes
    3. Uncertainty quantification: Provides prediction intervals
    4. Long-horizon forecasting: Trained on diverse time series data
    5. Handles irregularities: Missing data, outliers, structural breaks

COMPARISON WITH FOURIER:
    ┌──────────────────────┬────────────────────┬────────────────────────┐
    │ Aspect               │ Fourier Model      │ TimesFM Model          │
    ├──────────────────────┼────────────────────┼────────────────────────┤
    │ Model Type           │ Parametric         │ Deep Learning          │
    │ Assumptions          │ Sinusoidal pattern │ None (data-driven)     │
    │ Training Required    │ Per-dataset fit    │ Pretrained (zero-shot) │
    │ Non-linear Patterns  │ Limited            │ Excellent              │
    │ Climate Shifts       │ Linear/Quadratic   │ Adaptive               │
    │ Uncertainty          │ Confidence bands   │ Quantile forecasts     │
    │ Interpretability     │ High               │ Medium                 │
    │ Computational Cost   │ Low                │ Higher (GPU optional)  │
    └──────────────────────┴────────────────────┴────────────────────────┘

INSTALLATION:
    # Requires Python 3.11+
    source venv311/bin/activate
    pip install git+https://github.com/google-research/timesfm.git

REFERENCE:
    Google Research TimesFM: https://github.com/google-research/timesfm

==============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

import numpy as np
import pandas as pd
import warnings
import time

try:
    from timesfm import TimesFM_2p5_200M_torch, ForecastConfig
    TIMESFM_AVAILABLE = True
except ImportError:
    TIMESFM_AVAILABLE = False
    warnings.warn(
        "TimesFM 2.5 not installed. Install with:\n"
        "  pip install git+https://github.com/google-research/timesfm.git\n"
        "Requires Python 3.11+. Falling back to Fourier model if TimesFM methods are called."
    )

from data_cleaning import LivePrecipitationData


# =============================================================================
# CONSTANTS
# =============================================================================

MIN_YEARS_REQUIRED = 2
MIN_YEARS_RECOMMENDED = 10
MAX_CONTEXT = 2048    # TimesFM 2.5 max context window
MAX_HORIZON = 128     # TimesFM 2.5 max forecast horizon


# =============================================================================
# MAIN CLASS: TimesFMTrendCalibrator
# =============================================================================

class TimesFMTrendCalibrator:
    """
    Uses Google's TimesFM foundation model for precipitation forecasting.

    TimesFM is a decoder-only transformer model pretrained on a large corpus
    of time series data from Google Trends and other sources. It can generate
    forecasts without task-specific fine-tuning.

    Key Features:
        - Zero-shot forecasting capability
        - Handles multiple forecast horizons
        - Provides point forecasts and quantile predictions
        - GPU acceleration when available

    Attributes:
        precip (np.ndarray): Historical daily precipitation data
        model: TimesFM model instance
        forecasts (np.ndarray): Generated forecasts after prediction

    Example Usage:
        >>> calibrator = TimesFMTrendCalibrator(precipitation_series)
        >>> calibrator.initialize_model()
        >>> forecasts = calibrator.generate_forecasts(horizon=30)
        >>> seasonal_func = calibrator.get_prediction_function()
    """

    def __init__(self, daily_precip, max_context=MAX_CONTEXT, max_horizon=MAX_HORIZON):
        """
        Initialize the TimesFM calibrator with historical data.

        Parameters:
            daily_precip (pd.Series or array-like): Daily precipitation
                Should have at least max_context observations.
            max_context (int): Maximum historical context length (default 2048)
            max_horizon (int): Maximum forecast horizon (default 128)
        """
        if not TIMESFM_AVAILABLE:
            raise ImportError(
                "TimesFM is not installed. Please install with:\n"
                "  pip install timesfm\n"
                "Or use SeasonalTrendCalibrator (Fourier) as fallback."
            )

        # Convert to numpy array
        if hasattr(daily_precip, 'values'):
            self.precip = daily_precip.values.astype(np.float32)
            self.index = daily_precip.index
        else:
            self.precip = np.array(daily_precip, dtype=np.float32)
            self.index = None

        self._n_days = len(self.precip)
        self._n_years = self._n_days / 365.25
        self._max_context = min(max_context, self._n_days)
        self._max_horizon = max_horizon

        # Validate data length
        if self._n_years < MIN_YEARS_REQUIRED:
            raise ValueError(
                f"Insufficient data: {self._n_days} days (~{self._n_years:.1f} years). "
                f"Need at least {MIN_YEARS_REQUIRED} years for calibration."
            )

        if self._n_years < MIN_YEARS_RECOMMENDED:
            warnings.warn(
                f"Data length ({self._n_years:.1f} years) is below recommended "
                f"minimum of {MIN_YEARS_RECOMMENDED} years.",
                UserWarning
            )

        self.model = None
        self.forecasts = None
        self._forecast_quantiles = None

    def initialize_model(self):
        """
        Load and compile the TimesFM 2.5 model.

        Returns:
            self: For method chaining
        """
        print("Loading TimesFM 2.5 (200M) from Hugging Face...")
        t0 = time.time()

        # Load pretrained model
        self.model = TimesFM_2p5_200M_torch.from_pretrained(
            "google/timesfm-2.5-200m-pytorch"
        )

        # Compile model with configuration
        print("Compiling model...")
        forecast_config = ForecastConfig(
            max_context=self._max_context,
            max_horizon=self._max_horizon,
        )
        self.model.compile(forecast_config)

        load_time = time.time() - t0
        print(f"  TimesFM loaded and compiled in {load_time:.2f}s")
        return self

    def generate_forecasts(self, horizon=30):
        """
        Generate precipitation forecasts using TimesFM 2.5.

        For horizons > max_horizon (128), uses iterative forecasting by
        appending predictions to context and re-forecasting.

        Parameters:
            horizon (int): Number of days to forecast

        Returns:
            dict: Contains 'mean', 'quantiles', and 'horizon'
        """
        if self.model is None:
            self.initialize_model()

        print(f"Generating {horizon}-day forecast from {len(self.precip)} days of history...")
        t0 = time.time()

        # For horizons within max_horizon, single forecast call
        if horizon <= self._max_horizon:
            point_forecast, quantile_forecast = self.model.forecast(
                horizon=horizon,
                inputs=[self.precip]
            )
            self.forecasts = np.maximum(point_forecast[0], 0)
            if quantile_forecast is not None:
                self._forecast_quantiles = np.maximum(quantile_forecast[0], 0)
        else:
            # Iterative forecasting for long horizons
            all_forecasts = []
            all_quantiles = []
            current_context = self.precip.copy()
            remaining = horizon

            while remaining > 0:
                # Forecast up to max_horizon
                forecast_len = min(self._max_horizon, remaining)
                point_forecast, quantile_forecast = self.model.forecast(
                    horizon=forecast_len,
                    inputs=[current_context[-self._max_context:]]
                )

                all_forecasts.append(point_forecast[0])
                if quantile_forecast is not None:
                    all_quantiles.append(quantile_forecast[0])

                # Append forecasts to context for next iteration
                current_context = np.concatenate([current_context, point_forecast[0]])
                remaining -= forecast_len

            # Combine all forecasts
            self.forecasts = np.maximum(np.concatenate(all_forecasts), 0)
            if all_quantiles:
                self._forecast_quantiles = np.maximum(np.concatenate(all_quantiles, axis=0), 0)

        forecast_time = time.time() - t0

        print(f"  Forecast generated in {forecast_time:.2f}s")
        print(f"  Forecast horizon: {horizon} days")
        print(f"  Mean predicted precip: {self.forecasts.mean():.4f} inches/day")

        return {
            'mean': self.forecasts,
            'quantiles': self._forecast_quantiles,
            'horizon': horizon
        }

    def get_prediction_function(self, horizon=365):
        """
        Create a prediction function compatible with the pricing pipeline.

        Unlike Fourier (which extrapolates analytically), TimesFM requires
        generating forecasts up to the desired horizon.

        Parameters:
            horizon (int): Maximum forecast horizon needed

        Returns:
            callable: Function that takes simulation steps and returns
                     expected precipitation values.
        """
        # Generate forecasts if not already done
        if self.forecasts is None or len(self.forecasts) < horizon:
            self.generate_forecasts(horizon=horizon)

        forecast_values = self.forecasts.copy()

        def seasonal_mean_func(simulation_steps):
            """
            Return forecasted precipitation for given simulation steps.

            If steps exceed forecast horizon, cycles back using modular indexing.
            """
            steps = np.atleast_1d(simulation_steps).astype(int)
            # Use modular indexing for steps beyond forecast horizon
            indices = steps % len(forecast_values)
            return np.maximum(forecast_values[indices], 0)

        return seasonal_mean_func

    def get_forecast_intervals(self, confidence=0.9):
        """
        Get prediction intervals from quantile forecasts.

        Parameters:
            confidence (float): Confidence level (0 to 1)

        Returns:
            dict: Lower and upper bounds
        """
        if self._forecast_quantiles is None:
            warnings.warn("No quantile forecasts available. Run generate_forecasts first.")
            return None

        alpha = (1 - confidence) / 2
        lower_idx = int(alpha * self._forecast_quantiles.shape[1])
        upper_idx = int((1 - alpha) * self._forecast_quantiles.shape[1])

        return {
            'lower': self._forecast_quantiles[:, lower_idx],
            'upper': self._forecast_quantiles[:, upper_idx],
            'confidence': confidence
        }

    def get_trend_info(self):
        """
        Get diagnostic information about the TimesFM model and forecasts.

        Returns:
            dict: Model information and forecast statistics
        """
        info = {
            'model_type': 'TimesFM (Google AI)',
            'model_version': '2.5-200m',
            'n_years': self._n_years,
            'max_context': self._max_context,
            'max_horizon': self._max_horizon,
            'backend': 'pytorch',
        }

        if self.forecasts is not None:
            info.update({
                'forecast_horizon': len(self.forecasts),
                'forecast_mean': float(self.forecasts.mean()),
                'forecast_std': float(self.forecasts.std()),
                'forecast_min': float(self.forecasts.min()),
                'forecast_max': float(self.forecasts.max()),
            })

        # Compare with historical
        info['historical_mean'] = float(self.precip.mean())
        info['historical_std'] = float(self.precip.std())

        return info


# =============================================================================
# HYBRID APPROACH: TimesFM + Fourier Ensemble
# =============================================================================

class HybridTrendCalibrator:
    """
    Combines TimesFM and Fourier predictions using ensemble averaging.

    This approach can provide more robust forecasts by combining:
    - TimesFM: Captures complex patterns and regime changes
    - Fourier: Provides stable, interpretable seasonal baseline

    The ensemble can use various weighting schemes:
    - Equal weights
    - Performance-based weights (from validation)
    - Adaptive weights based on forecast horizon
    """

    def __init__(self, daily_precip, weights=None):
        """
        Initialize hybrid calibrator.

        Parameters:
            daily_precip: Historical precipitation data
            weights (tuple): (timesfm_weight, fourier_weight)
                Default is (0.6, 0.4) - slight preference for TimesFM
        """
        from seasonal_trend_calibrator import SeasonalTrendCalibrator

        self.precip = daily_precip
        self.weights = weights or (0.6, 0.4)

        # Initialize both models
        self.timesfm_calibrator = TimesFMTrendCalibrator(daily_precip)
        self.fourier_calibrator = SeasonalTrendCalibrator(daily_precip)

    def calibrate(self):
        """Calibrate both models."""
        print("Calibrating Hybrid Model (TimesFM + Fourier)...")

        # Calibrate Fourier
        print("\n[1/2] Calibrating Fourier model...")
        self.fourier_calibrator.calibrate_trend()

        # Initialize and calibrate TimesFM
        print("\n[2/2] Initializing TimesFM model...")
        self.timesfm_calibrator.initialize_model()

        return self

    def get_prediction_function(self, start_day_of_simulation, horizon=365):
        """
        Get ensemble prediction function.

        Returns weighted average of TimesFM and Fourier predictions.
        """
        # Get individual prediction functions
        timesfm_func = self.timesfm_calibrator.get_prediction_function(horizon)
        fourier_func = self.fourier_calibrator.get_prediction_function(start_day_of_simulation)

        w_tfm, w_four = self.weights

        def ensemble_func(simulation_steps):
            tfm_pred = timesfm_func(simulation_steps)
            four_pred = fourier_func(simulation_steps)
            ensemble = w_tfm * tfm_pred + w_four * four_pred
            return np.maximum(ensemble, 0)

        return ensemble_func


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("TimesFM Trend Calibrator - Google AI Foundation Model")
    print("=" * 70)

    # Fetch data
    print("\nFetching precipitation data for Houston...")
    precip = LivePrecipitationData(lat=29.7604, lon=-95.3698)
    df = precip.get_data(start_date="1985-01-01", end_date="2024-12-31")
    series = df['DP']

    print(f"Loaded {len(series)} days ({len(series)/365.25:.1f} years)")
    print(f"Historical mean: {series.mean():.4f} inches/day")

    # Initialize TimesFM calibrator
    print("\n" + "-" * 50)
    calibrator = TimesFMTrendCalibrator(series)
    calibrator.initialize_model()

    # Generate 30-day forecast
    results = calibrator.generate_forecasts(horizon=30)

    # Get model info
    info = calibrator.get_trend_info()
    print(f"\nModel Info:")
    print(f"  Model: {info['model_type']}")
    print(f"  Context length: {info['context_length']} days")
    print(f"  Forecast mean: {info.get('forecast_mean', 'N/A'):.4f} inches/day")

    # Compare with historical
    print(f"\nComparison:")
    print(f"  Historical mean: {info['historical_mean']:.4f} inches/day")
    print(f"  Forecast mean:   {info.get('forecast_mean', 'N/A'):.4f} inches/day")

    print("\n" + "=" * 70)
    print("TimesFM Calibration Complete!")
    print("=" * 70)
