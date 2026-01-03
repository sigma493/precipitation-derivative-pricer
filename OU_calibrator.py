"""
==============================================================================
OU CALIBRATOR - Ornstein-Uhlenbeck Process Calibration for Precipitation
==============================================================================

PURPOSE:
    This module calibrates the Ornstein-Uhlenbeck (OU) process parameters
    from historical precipitation residuals.

WHAT IS AN ORNSTEIN-UHLENBECK PROCESS?
    The OU process is a mean-reverting stochastic process:
        dX = κ(μ - X)dt + σdW

    Where:
    - X = Current value (precipitation residual)
    - κ = Mean reversion speed (how fast X reverts to μ)
    - μ = Long-term mean (typically 0 for residuals)
    - σ = Volatility (size of random shocks)
    - dW = Brownian motion increment (random noise)

WHY USE OU FOR PRECIPITATION?
    While precipitation doesn't follow OU as cleanly as temperature, the
    residuals (after removing trend and seasonality) can be modeled with
    a mean-reverting process. This captures:
    - Short-term persistence (wet/dry spells)
    - Mean reversion (return to normal conditions)
    - Random fluctuations

CALIBRATION METHOD:
    We use the relationship between OU and AR(1):
    - κ = -ln(ρ) where ρ is the lag-1 autocorrelation
    - σ is estimated from the residual variance

==============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

import numpy as np
import warnings
from data_cleaning import LivePrecipitationData
from seasonality_decompose import SeasonalityDecompose
from volatility_modeling import VolatilityModeling


# =============================================================================
# CONSTANTS
# =============================================================================

MIN_KAPPA = 0.01  # Minimum mean reversion speed
MAX_KAPPA = 2.0   # Maximum mean reversion speed
DEFAULT_RECENT_WINDOW = 10  # Years for recent window calibration


# =============================================================================
# MAIN CLASS: OUCalibrator
# =============================================================================

class OUCalibrator:
    """
    Calibrates Ornstein-Uhlenbeck process parameters for precipitation.

    The OU process is characterized by:
    - κ (kappa): Mean reversion speed
    - σ (sigma): Volatility of residuals

    For standardized residuals, σ should be approximately 1.0.

    Attributes:
        residuals (pd.Series): Standardized precipitation residuals
        params (dict): Calibrated parameters after estimation

    Example Usage:
        >>> calibrator = OUCalibrator(standardized_residuals)
        >>> params = calibrator.estimate_parameters()
        >>> print(f"Kappa: {params['kappa']:.4f}")
    """

    def __init__(self, residuals, use_recent_window=None):
        """
        Initialize the OU calibrator with residual data.

        Parameters:
            residuals (pd.Series): Standardized residuals from decomposition
                Should have mean ~0 and std ~1 for proper calibration.

            use_recent_window (int, optional): If specified, only use the
                most recent N years for calibration. This provides
                regime-aware calibration for changing climate conditions.
        """
        self.residuals = residuals
        self._use_recent_window = use_recent_window

        # Apply recent window if specified
        if use_recent_window is not None:
            n_days_window = int(use_recent_window * 365.25)
            if len(residuals) > n_days_window:
                self._calibration_residuals = residuals.iloc[-n_days_window:]
            else:
                self._calibration_residuals = residuals
                warnings.warn(
                    f"Requested {use_recent_window} year window, but only "
                    f"{len(residuals)/365.25:.1f} years available. Using all data.",
                    UserWarning
                )
        else:
            self._calibration_residuals = residuals


    def estimate_parameters(self):
        """
        Estimate OU process parameters from the residuals.

        The estimation uses the discrete-time AR(1) representation of OU:
            X_{t+1} = e^{-κ}·X_t + ε_t

        From this:
            κ = -ln(ρ) where ρ = autocorrelation at lag 1

        Returns:
            dict: Dictionary containing:
                - 'kappa': Mean reversion speed
                - 'sigma': Volatility of standardized residuals
                - 'kappa_95_ci': 95% confidence interval for kappa
                - 'calibration_years': Years of data used
        """
        resid_values = self._calibration_residuals.values

        # Calculate lag-1 autocorrelation
        # ρ = Corr(X_t, X_{t-1})
        rho = np.corrcoef(resid_values[:-1], resid_values[1:])[0, 1]

        # Handle edge cases
        if rho <= 0:
            warnings.warn(
                f"Non-positive autocorrelation ({rho:.4f}). "
                "Setting kappa to maximum value.",
                UserWarning
            )
            kappa = MAX_KAPPA
        elif rho >= 1:
            warnings.warn(
                f"Autocorrelation >= 1 ({rho:.4f}). "
                "Setting kappa to minimum value.",
                UserWarning
            )
            kappa = MIN_KAPPA
        else:
            kappa = -np.log(rho)

        # Clamp kappa to valid range
        kappa = np.clip(kappa, MIN_KAPPA, MAX_KAPPA)

        # Estimate sigma (should be ~1.0 for standardized residuals)
        sigma = np.std(resid_values)

        # Calculate confidence interval for kappa using Fisher transformation
        n = len(resid_values)
        se_rho = 1 / np.sqrt(n - 3)  # Standard error of correlation
        z = 1.96  # 95% CI

        rho_lower = np.tanh(np.arctanh(rho) - z * se_rho)
        rho_upper = np.tanh(np.arctanh(rho) + z * se_rho)

        # Convert to kappa bounds
        kappa_lower = -np.log(min(max(rho_upper, 0.001), 0.999))
        kappa_upper = -np.log(min(max(rho_lower, 0.001), 0.999))

        self.params = {
            'kappa': kappa,
            'sigma': sigma,
            'kappa_95_ci': (kappa_lower, kappa_upper),
            'autocorrelation': rho,
            'calibration_years': len(self._calibration_residuals) / 365.25
        }

        return self.params


    def get_half_life(self):
        """
        Calculate the half-life of mean reversion.

        Half-life = ln(2) / κ

        This is the time it takes for a deviation from the mean
        to reduce by half.

        Returns:
            float: Half-life in days
        """
        if not hasattr(self, 'params'):
            raise ValueError("Must call estimate_parameters() first")

        return np.log(2) / self.params['kappa']


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    print("Fetching precipitation data...")
    precip = LivePrecipitationData(lat=29.7604, lon=-95.3698)
    df = precip.get_data(start_date="1985-01-01", end_date="2024-12-31")
    series = df['DP']

    print("Decomposing and modeling volatility...")
    decomposer = SeasonalityDecompose(series)
    residuals = decomposer.decompose()

    vol_model = VolatilityModeling(residuals)
    vol_spline = vol_model.fit_volatility(residuals)

    # Standardize residuals
    volatility = vol_spline(residuals.index.dayofyear - 1)
    standardized_residuals = residuals / volatility

    print("Calibrating OU parameters...")
    calibrator = OUCalibrator(standardized_residuals, use_recent_window=10)
    params = calibrator.estimate_parameters()

    print(f"\nOU Parameters:")
    print(f"  Kappa: {params['kappa']:.4f}")
    print(f"  Sigma: {params['sigma']:.4f}")
    print(f"  Autocorrelation: {params['autocorrelation']:.4f}")
    print(f"  Kappa 95% CI: [{params['kappa_95_ci'][0]:.4f}, {params['kappa_95_ci'][1]:.4f}]")
    print(f"  Half-life: {calibrator.get_half_life():.1f} days")
