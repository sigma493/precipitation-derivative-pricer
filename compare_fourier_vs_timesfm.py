"""
==============================================================================
COMPARISON: Traditional Fourier Model vs Google TimesFM
==============================================================================

PURPOSE:
    Compare the traditional Fourier-based seasonal trend calibration with
    Google's TimesFM foundation model for precipitation forecasting.

OUTPUT:
    - Side-by-side forecast comparison
    - Performance metrics (if validation data available)
    - Visualization comparing both methods
    - PNG comparison chart saved to file

==============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

from data_cleaning import LivePrecipitationData
from seasonal_trend_calibrator import SeasonalTrendCalibrator

# Try importing TimesFM (may not be installed)
try:
    from timesfm_trend_calibrator import TimesFMTrendCalibrator, TIMESFM_AVAILABLE
except ImportError:
    TIMESFM_AVAILABLE = False


# =============================================================================
# COMPARISON CLASS
# =============================================================================

class FourierVsTimesFMComparison:
    """
    Compare Fourier and TimesFM models for precipitation forecasting.

    Metrics compared:
    - Forecast values
    - Historical fit (in-sample)
    - Out-of-sample performance (if validation period specified)
    - Computational cost
    - Model complexity
    """

    def __init__(self, lat=29.7604, lon=-95.3698, location_name="Houston, TX"):
        """
        Initialize comparison with location.

        Parameters:
            lat, lon: Coordinates for data fetching
            location_name: Display name for reports
        """
        self.lat = lat
        self.lon = lon
        self.location_name = location_name
        self.results = {}

    def fetch_data(self, start_date="1985-01-01", end_date="2024-12-31",
                   validation_years=2):
        """
        Fetch precipitation data and split into train/validation.

        Parameters:
            start_date, end_date: Data range
            validation_years: Years to hold out for validation
        """
        print(f"Fetching precipitation data for {self.location_name}...")

        precip_data = LivePrecipitationData(lat=self.lat, lon=self.lon)
        df = precip_data.get_data(start_date=start_date, end_date=end_date)
        self.full_series = df['DP']

        # Split into training and validation
        val_days = int(validation_years * 365.25)
        self.train_series = self.full_series[:-val_days]
        self.val_series = self.full_series[-val_days:]

        print(f"  Total: {len(self.full_series):,} days ({len(self.full_series)/365.25:.1f} years)")
        print(f"  Training: {len(self.train_series):,} days")
        print(f"  Validation: {len(self.val_series):,} days ({validation_years} years)")

        return self

    def run_fourier(self):
        """Calibrate and forecast using Fourier model."""
        print("\n" + "=" * 60)
        print("FOURIER MODEL (Traditional)")
        print("=" * 60)

        import time
        start_time = time.time()

        # Calibrate
        self.fourier_calibrator = SeasonalTrendCalibrator(
            self.train_series,
            trend_model='auto'
        )
        self.fourier_calibrator.calibrate_trend()

        # Get prediction function
        fourier_func = self.fourier_calibrator.get_prediction_function(
            start_day_of_simulation=len(self.train_series)
        )

        # Generate forecasts for validation period
        horizon = len(self.val_series)
        self.fourier_forecasts = fourier_func(np.arange(horizon))

        elapsed = time.time() - start_time

        # Get model info
        info = self.fourier_calibrator.get_trend_info()

        self.results['fourier'] = {
            'model_type': info['model_type'],
            'forecasts': self.fourier_forecasts,
            'mean_forecast': float(self.fourier_forecasts.mean()),
            'computation_time': elapsed,
            'params': info['params'],
            'n_parameters': 6 if info['model_type'] == 'linear' else 7,
        }

        print(f"\n  Model Type: {info['model_type']}")
        print(f"  Parameters: {self.results['fourier']['n_parameters']}")
        print(f"  Mean Forecast: {self.fourier_forecasts.mean():.4f} inches/day")
        print(f"  Computation Time: {elapsed:.2f} seconds")

        return self

    def run_timesfm(self):
        """Calibrate and forecast using TimesFM model."""
        print("\n" + "=" * 60)
        print("TIMESFM MODEL (Google AI)")
        print("=" * 60)

        if not TIMESFM_AVAILABLE:
            print("\n  ⚠ TimesFM not installed!")
            print("  Install with: pip install timesfm")
            print("\n  Skipping TimesFM comparison...")

            # Create placeholder results
            self.results['timesfm'] = {
                'model_type': 'TimesFM (not installed)',
                'forecasts': None,
                'mean_forecast': None,
                'computation_time': None,
                'error': 'TimesFM not installed'
            }
            return self

        import time
        start_time = time.time()

        # Initialize and calibrate
        self.timesfm_calibrator = TimesFMTrendCalibrator(self.train_series)
        self.timesfm_calibrator.initialize_model()

        # Generate forecasts
        horizon = len(self.val_series)
        result = self.timesfm_calibrator.generate_forecasts(horizon=horizon)
        self.timesfm_forecasts = result['mean']

        elapsed = time.time() - start_time

        # Get model info
        info = self.timesfm_calibrator.get_trend_info()

        self.results['timesfm'] = {
            'model_type': info['model_type'],
            'forecasts': self.timesfm_forecasts,
            'mean_forecast': float(self.timesfm_forecasts.mean()),
            'computation_time': elapsed,
            'n_parameters': '200M (pretrained)',
            'max_context': info['max_context'],
        }

        print(f"\n  Model: {info['model_type']}")
        print(f"  Parameters: 200 Million (pretrained)")
        print(f"  Max Context: {info['max_context']} days")
        print(f"  Mean Forecast: {self.timesfm_forecasts.mean():.4f} inches/day")
        print(f"  Computation Time: {elapsed:.2f} seconds")

        return self

    def calculate_metrics(self):
        """Calculate comparison metrics on validation data."""
        print("\n" + "=" * 60)
        print("VALIDATION METRICS")
        print("=" * 60)

        actual = self.val_series.values
        metrics = {}

        for model_name in ['fourier', 'timesfm']:
            if self.results[model_name].get('forecasts') is None:
                continue

            forecasts = self.results[model_name]['forecasts']
            n = min(len(actual), len(forecasts))

            # Calculate metrics
            errors = actual[:n] - forecasts[:n]
            mae = np.mean(np.abs(errors))
            rmse = np.sqrt(np.mean(errors ** 2))
            mape = np.mean(np.abs(errors / (actual[:n] + 0.001))) * 100

            # Bias
            bias = np.mean(forecasts[:n]) - np.mean(actual[:n])

            # Correlation
            corr = np.corrcoef(actual[:n], forecasts[:n])[0, 1]

            metrics[model_name] = {
                'MAE': mae,
                'RMSE': rmse,
                'MAPE': mape,
                'Bias': bias,
                'Correlation': corr,
            }

            self.results[model_name]['metrics'] = metrics[model_name]

        # Print comparison table
        print(f"\n  Actual mean: {actual.mean():.4f} inches/day")
        print(f"\n  {'Metric':<15} {'Fourier':>12} {'TimesFM':>12} {'Winner':>10}")
        print("  " + "-" * 52)

        metric_names = ['MAE', 'RMSE', 'MAPE', 'Bias', 'Correlation']
        for metric in metric_names:
            fourier_val = metrics.get('fourier', {}).get(metric, float('nan'))
            timesfm_val = metrics.get('timesfm', {}).get(metric, float('nan'))

            if metric == 'Correlation':
                winner = 'TimesFM' if timesfm_val > fourier_val else 'Fourier'
            elif metric == 'Bias':
                winner = 'TimesFM' if abs(timesfm_val) < abs(fourier_val) else 'Fourier'
            else:
                winner = 'TimesFM' if timesfm_val < fourier_val else 'Fourier'

            if np.isnan(timesfm_val):
                winner = 'N/A'
                timesfm_str = 'N/A'
            else:
                timesfm_str = f"{timesfm_val:.4f}"

            print(f"  {metric:<15} {fourier_val:>12.4f} {timesfm_str:>12} {winner:>10}")

        self.metrics = metrics
        return self

    def generate_comparison_chart(self, output_path=None):
        """
        Generate visual comparison chart.

        Parameters:
            output_path: Path to save PNG (default: comparison_fourier_vs_timesfm.png)
        """
        if output_path is None:
            output_path = "/home/gis/Sigma/weather_derivative_google_ai/precipitation/comparison_fourier_vs_timesfm.png"

        print("\n" + "=" * 60)
        print("GENERATING COMPARISON CHART")
        print("=" * 60)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Fourier vs TimesFM Comparison - {self.location_name}',
                     fontsize=14, fontweight='bold')

        # Prepare data
        val_dates = self.val_series.index
        actual = self.val_series.values

        fourier_forecasts = self.results['fourier']['forecasts']
        timesfm_forecasts = self.results.get('timesfm', {}).get('forecasts')

        # Plot 1: Forecast Comparison (first 60 days)
        ax1 = axes[0, 0]
        days_to_plot = min(60, len(actual))

        ax1.plot(range(days_to_plot), actual[:days_to_plot],
                 'k-', alpha=0.7, label='Actual', linewidth=1)
        ax1.plot(range(days_to_plot), fourier_forecasts[:days_to_plot],
                 'b--', label='Fourier', linewidth=2)
        if timesfm_forecasts is not None:
            ax1.plot(range(days_to_plot), timesfm_forecasts[:days_to_plot],
                     'r--', label='TimesFM', linewidth=2)

        ax1.set_xlabel('Days')
        ax1.set_ylabel('Precipitation (inches)')
        ax1.set_title('Forecast Comparison (First 60 Days)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Cumulative Comparison
        ax2 = axes[0, 1]
        ax2.plot(np.cumsum(actual), 'k-', label='Actual', linewidth=2)
        ax2.plot(np.cumsum(fourier_forecasts[:len(actual)]), 'b--',
                 label='Fourier', linewidth=2)
        if timesfm_forecasts is not None:
            ax2.plot(np.cumsum(timesfm_forecasts[:len(actual)]), 'r--',
                     label='TimesFM', linewidth=2)

        ax2.set_xlabel('Days')
        ax2.set_ylabel('Cumulative Precipitation (inches)')
        ax2.set_title('Cumulative Precipitation')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Plot 3: Error Distribution
        ax3 = axes[1, 0]
        fourier_errors = actual[:len(fourier_forecasts)] - fourier_forecasts[:len(actual)]
        ax3.hist(fourier_errors, bins=50, alpha=0.6, label='Fourier', color='blue')
        if timesfm_forecasts is not None:
            timesfm_errors = actual[:len(timesfm_forecasts)] - timesfm_forecasts[:len(actual)]
            ax3.hist(timesfm_errors, bins=50, alpha=0.6, label='TimesFM', color='red')

        ax3.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax3.set_xlabel('Forecast Error (inches)')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Error Distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Plot 4: Model Comparison Summary
        ax4 = axes[1, 1]
        ax4.axis('off')

        # Create summary table
        summary_text = """
┌─────────────────────────────────────────────────────────────┐
│           MODEL COMPARISON SUMMARY                          │
├─────────────────────┬──────────────┬────────────────────────┤
│ Aspect              │ Fourier      │ TimesFM                │
├─────────────────────┼──────────────┼────────────────────────┤
│ Type                │ Parametric   │ Deep Learning          │
│ Parameters          │ 6-7          │ 200 Million            │
│ Training            │ Per-dataset  │ Pretrained (zero-shot) │
│ Interpretability    │ High         │ Medium                 │
│ Non-linear Patterns │ Limited      │ Excellent              │
│ Climate Adaptation  │ Linear trend │ Adaptive               │
│ Uncertainty         │ Asymptotic   │ Quantile forecasts     │
│ GPU Required        │ No           │ Optional               │
└─────────────────────┴──────────────┴────────────────────────┘
"""
        # Add metrics if available
        if hasattr(self, 'metrics'):
            f_mae = self.metrics.get('fourier', {}).get('MAE', 'N/A')
            t_mae = self.metrics.get('timesfm', {}).get('MAE', 'N/A')
            f_rmse = self.metrics.get('fourier', {}).get('RMSE', 'N/A')
            t_rmse = self.metrics.get('timesfm', {}).get('RMSE', 'N/A')

            if isinstance(t_mae, float):
                summary_text += f"""
VALIDATION METRICS ({len(self.val_series)} days):
  MAE:  Fourier={f_mae:.4f}  TimesFM={t_mae:.4f}
  RMSE: Fourier={f_rmse:.4f}  TimesFM={t_rmse:.4f}
"""
            else:
                summary_text += f"""
VALIDATION METRICS ({len(self.val_series)} days):
  MAE:  Fourier={f_mae:.4f}  TimesFM=N/A (not installed)
  RMSE: Fourier={f_rmse:.4f}  TimesFM=N/A
"""

        ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes,
                 fontsize=10, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"\n  Chart saved to: {output_path}")

        return output_path

    def print_summary(self):
        """Print final comparison summary."""
        print("\n" + "=" * 60)
        print("FINAL COMPARISON SUMMARY")
        print("=" * 60)

        print("""
┌──────────────────────────────────────────────────────────────────────┐
│                    FOURIER vs TIMESFM COMPARISON                     │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  FOURIER MODEL (Traditional)                                         │
│  ─────────────────────────────                                       │
│  ✓ Pros:                                                             │
│    • Fast computation (milliseconds)                                 │
│    • Highly interpretable parameters                                 │
│    • No external dependencies                                        │
│    • Works well for stable seasonal patterns                         │
│    • Low memory footprint                                            │
│                                                                      │
│  ✗ Cons:                                                             │
│    • Assumes sinusoidal seasonality                                  │
│    • Limited to linear/quadratic trends                              │
│    • Cannot capture regime changes                                   │
│    • No uncertainty quantification                                   │
│                                                                      │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  TIMESFM MODEL (Google AI)                                           │
│  ─────────────────────────────                                       │
│  ✓ Pros:                                                             │
│    • Captures complex non-linear patterns                            │
│    • Zero-shot forecasting (no training needed)                      │
│    • Handles regime changes and structural breaks                    │
│    • Provides uncertainty quantification                             │
│    • State-of-the-art accuracy on benchmarks                         │
│                                                                      │
│  ✗ Cons:                                                             │
│    • Slower inference (seconds)                                      │
│    • Requires additional dependency                                  │
│    • Less interpretable (black box)                                  │
│    • Higher memory requirements                                      │
│    • May overfit on small datasets                                   │
│                                                                      │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  RECOMMENDATION:                                                     │
│  ───────────────                                                     │
│  • Use FOURIER for: Quick analysis, interpretability needs,         │
│    stable climates, resource-constrained environments                │
│                                                                      │
│  • Use TIMESFM for: Production forecasting, complex patterns,       │
│    climate-change scenarios, uncertainty quantification              │
│                                                                      │
│  • Use HYBRID for: Best of both worlds - ensemble averaging         │
│    can reduce individual model weaknesses                            │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
""")

        return self


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Run full comparison between Fourier and TimesFM models."""

    print("=" * 70)
    print("PRECIPITATION FORECASTING: FOURIER vs TIMESFM COMPARISON")
    print("=" * 70)

    # Initialize comparison
    comparison = FourierVsTimesFMComparison(
        lat=29.7604,
        lon=-95.3698,
        location_name="Houston, TX"
    )

    # Fetch data with 2-year validation holdout
    comparison.fetch_data(
        start_date="1985-01-01",
        end_date="2024-12-31",
        validation_years=2
    )

    # Run both models
    comparison.run_fourier()
    comparison.run_timesfm()

    # Calculate validation metrics
    comparison.calculate_metrics()

    # Generate comparison chart
    comparison.generate_comparison_chart()

    # Print summary
    comparison.print_summary()

    print("\n" + "=" * 70)
    print("Comparison Complete!")
    print("=" * 70)

    return comparison


if __name__ == "__main__":
    main()
