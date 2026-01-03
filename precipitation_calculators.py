"""
==============================================================================
PRECIPITATION CALCULATORS - SOLID-Compliant Index Calculation System
==============================================================================

This module implements a SOLID-compliant system for calculating precipitation
indices (DRI/ERI) that properly handles:
- Historical periods (uses actual observed precipitation)
- Future periods (uses Monte Carlo simulated precipitation)
- Hybrid periods (combines both)

SOLID PRINCIPLES APPLIED:
-------------------------
S - Single Responsibility: Each calculator has ONE job
O - Open/Closed: New calculators can be added without modifying existing ones
L - Liskov Substitution: All calculators are interchangeable via base class
I - Interface Segregation: Simple, focused interface (calculate method)
D - Dependency Inversion: High-level modules depend on abstractions

PRECIPITATION INDEX TYPES:
--------------------------
- DRI (Drought Index): max(0, Strike - Actual) - pays when below normal
- ERI (Excess Rainfall Index): max(0, Actual - Strike) - pays when above normal
- CPI (Cumulative Precipitation Index): Total precipitation over period

==============================================================================
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import pandas as pd


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class ContractPeriod:
    """
    Immutable value object representing a contract's time period.

    Single Responsibility: Only holds contract period information.
    """
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    contract_type: str = 'DRI'  # 'DRI', 'ERI', or 'CPI'
    strike: float = 0.0  # Strike precipitation level (inches)

    def __post_init__(self):
        self.start_date = pd.Timestamp(self.start_date)
        self.end_date = pd.Timestamp(self.end_date)

        if self.end_date < self.start_date:
            raise ValueError("end_date must be >= start_date")

        valid_types = ('DRI', 'ERI', 'CPI', 'CPI_CALL', 'CPI_PUT', 'DROUGHT', 'EXCESS')
        if self.contract_type.upper() not in valid_types:
            raise ValueError(f"contract_type must be one of {valid_types}")

    @property
    def days(self) -> int:
        return (self.end_date - self.start_date).days + 1

    def split_at_date(self, split_date: pd.Timestamp) -> Tuple[Optional['ContractPeriod'], Optional['ContractPeriod']]:
        split_date = pd.Timestamp(split_date)

        if self.end_date < split_date:
            return (self, None)
        if self.start_date >= split_date:
            return (None, self)

        before = ContractPeriod(
            start_date=self.start_date,
            end_date=split_date - pd.Timedelta(days=1),
            contract_type=self.contract_type,
            strike=self.strike
        )
        after = ContractPeriod(
            start_date=split_date,
            end_date=self.end_date,
            contract_type=self.contract_type,
            strike=self.strike
        )
        return (before, after)


@dataclass
class PrecipitationResult:
    """
    Immutable value object containing precipitation calculation results.
    """
    daily_precip: np.ndarray  # Shape: (days,) or (days, n_simulations)
    cumulative_precip: np.ndarray
    total_precip: np.ndarray  # Shape: () for historical, (n_simulations,) for simulated
    index_values: np.ndarray  # DRI/ERI index values
    dates: pd.DatetimeIndex
    is_deterministic: bool

    @property
    def mean_total(self) -> float:
        return float(np.mean(self.total_precip))

    @property
    def std_total(self) -> float:
        if self.is_deterministic:
            return 0.0
        return float(np.std(self.total_precip))

    @property
    def mean_index(self) -> float:
        return float(np.mean(self.index_values))


# =============================================================================
# ABSTRACT BASE CLASS
# =============================================================================

class PrecipitationCalculatorBase(ABC):
    """
    Abstract base class for precipitation index calculators.

    Dependency Inversion: High-level modules depend on this abstraction.
    """

    @abstractmethod
    def calculate(self, contract: ContractPeriod) -> PrecipitationResult:
        """Calculate precipitation index for the given contract period."""
        pass

    def _calculate_index(self, cumulative: np.ndarray,
                         contract_type: str, strike: float) -> np.ndarray:
        """Calculate DRI/ERI index from cumulative precipitation."""
        contract_type = contract_type.upper()

        if contract_type in ('ERI', 'CPI_CALL', 'EXCESS'):
            return np.maximum(cumulative - strike, 0)
        else:  # DRI, CPI_PUT, DROUGHT, CPI
            return np.maximum(strike - cumulative, 0)


# =============================================================================
# HISTORICAL PRECIPITATION CALCULATOR
# =============================================================================

class HistoricalPrecipitationCalculator(PrecipitationCalculatorBase):
    """
    Calculates precipitation indices using actual historical data.

    Single Responsibility: Only handles historical (deterministic) calculations.
    """

    def __init__(self, historical_data: pd.Series):
        if not isinstance(historical_data.index, pd.DatetimeIndex):
            raise TypeError("historical_data must have DatetimeIndex")

        self._data = historical_data.copy()
        self._data.index = pd.to_datetime(self._data.index)

    @property
    def available_range(self) -> Tuple[pd.Timestamp, pd.Timestamp]:
        return (self._data.index.min(), self._data.index.max())

    def calculate(self, contract: ContractPeriod) -> PrecipitationResult:
        # Validate date range
        if contract.start_date < self._data.index.min():
            raise ValueError(
                f"Contract starts {contract.start_date.date()} but data begins "
                f"{self._data.index.min().date()}"
            )
        if contract.end_date > self._data.index.max():
            raise ValueError(
                f"Contract ends {contract.end_date.date()} but data ends "
                f"{self._data.index.max().date()}"
            )

        # Extract precipitation for contract period
        mask = (self._data.index >= contract.start_date) & \
               (self._data.index <= contract.end_date)
        precip = self._data[mask]

        daily_precip = precip.values
        cumulative = np.cumsum(daily_precip)
        total = cumulative[-1]

        # Calculate index
        index_values = self._calculate_index(
            np.array([total]), contract.contract_type, contract.strike
        )

        return PrecipitationResult(
            daily_precip=daily_precip,
            cumulative_precip=cumulative,
            total_precip=np.array(total),
            index_values=index_values,
            dates=precip.index,
            is_deterministic=True
        )


# =============================================================================
# SIMULATED PRECIPITATION CALCULATOR
# =============================================================================

class SimulatedPrecipitationCalculator(PrecipitationCalculatorBase):
    """
    Calculates precipitation indices using Monte Carlo simulation.

    Single Responsibility: Only handles simulated (stochastic) calculations.
    """

    def __init__(self, precip_pricer, seasonal_mean_func,
                 n_simulations: int = 10000,
                 jump_prob: float = 0.02,
                 jump_mean: float = 0.5,
                 jump_std: float = 0.5):
        self._pricer = precip_pricer
        self._seasonal_mean_func = seasonal_mean_func
        self._n_simulations = n_simulations
        self._jump_prob = jump_prob
        self._jump_mean = jump_mean
        self._jump_std = jump_std

    def calculate(self, contract: ContractPeriod) -> PrecipitationResult:
        # Run simulation
        result = self._pricer.simulate_cumulative(
            days=contract.days,
            n_simulations=self._n_simulations,
            seasonal_mean_func=self._seasonal_mean_func,
            start_date=contract.start_date,
            jump_prob=self._jump_prob,
            jump_mean=self._jump_mean,
            jump_std=self._jump_std
        )

        daily_precip = result['daily']
        cumulative = result['cumulative']
        total = result['total']

        # Calculate index for all simulations
        index_values = self._calculate_index(
            total, contract.contract_type, contract.strike
        )

        dates = pd.date_range(start=contract.start_date, periods=contract.days)

        return PrecipitationResult(
            daily_precip=daily_precip,
            cumulative_precip=cumulative,
            total_precip=total,
            index_values=index_values,
            dates=dates,
            is_deterministic=False
        )


# =============================================================================
# HYBRID PRECIPITATION CALCULATOR
# =============================================================================

class HybridPrecipitationCalculator(PrecipitationCalculatorBase):
    """
    Combines historical and simulated calculations for contracts spanning
    past and future dates.

    Open/Closed Principle: Extends functionality through composition.
    """

    def __init__(self,
                 historical_calculator: HistoricalPrecipitationCalculator,
                 simulated_calculator: SimulatedPrecipitationCalculator,
                 today: Optional[pd.Timestamp] = None):
        self._historical = historical_calculator
        self._simulated = simulated_calculator
        self._today = pd.Timestamp(today) if today else pd.Timestamp.now().normalize()

    @property
    def split_date(self) -> pd.Timestamp:
        return self._today

    def calculate(self, contract: ContractPeriod) -> PrecipitationResult:
        historical_period, future_period = contract.split_at_date(self._today)

        if future_period is None:
            return self._historical.calculate(contract)

        if historical_period is None:
            return self._simulated.calculate(contract)

        # Hybrid calculation
        hist_result = self._historical.calculate(historical_period)
        sim_result = self._simulated.calculate(future_period)

        return self._combine_results(hist_result, sim_result, contract)

    def _combine_results(self, hist: PrecipitationResult, sim: PrecipitationResult,
                         contract: ContractPeriod) -> PrecipitationResult:
        n_sims = sim.total_precip.shape[0]

        # Expand historical to match simulation shape
        hist_daily_expanded = np.tile(hist.daily_precip[:, np.newaxis], (1, n_sims))

        # Combine daily precipitation
        combined_daily = np.vstack([hist_daily_expanded, sim.daily_precip])
        combined_cumulative = np.cumsum(combined_daily, axis=0)
        combined_total = combined_cumulative[-1, :]

        # Calculate index on combined totals
        combined_index = self._calculate_index(
            combined_total, contract.contract_type, contract.strike
        )

        combined_dates = hist.dates.append(sim.dates)

        return PrecipitationResult(
            daily_precip=combined_daily,
            cumulative_precip=combined_cumulative,
            total_precip=combined_total,
            index_values=combined_index,
            dates=combined_dates,
            is_deterministic=False
        )


# =============================================================================
# FACTORY
# =============================================================================

class PrecipitationCalculatorFactory:
    """
    Factory for creating appropriate precipitation calculator.
    """

    def __init__(self,
                 historical_data: pd.Series,
                 precip_pricer,
                 seasonal_mean_func,
                 n_simulations: int = 10000,
                 jump_prob: float = 0.02,
                 jump_mean: float = 0.5,
                 jump_std: float = 0.5,
                 today: Optional[pd.Timestamp] = None):

        self._today = pd.Timestamp(today) if today else pd.Timestamp.now().normalize()

        self._historical = HistoricalPrecipitationCalculator(historical_data)
        self._simulated = SimulatedPrecipitationCalculator(
            precip_pricer=precip_pricer,
            seasonal_mean_func=seasonal_mean_func,
            n_simulations=n_simulations,
            jump_prob=jump_prob,
            jump_mean=jump_mean,
            jump_std=jump_std
        )
        self._hybrid = HybridPrecipitationCalculator(
            historical_calculator=self._historical,
            simulated_calculator=self._simulated,
            today=self._today
        )

    def get_calculator(self, contract: ContractPeriod) -> PrecipitationCalculatorBase:
        if contract.end_date < self._today:
            return self._historical
        elif contract.start_date >= self._today:
            return self._simulated
        else:
            return self._hybrid

    def calculate(self, contract: ContractPeriod) -> PrecipitationResult:
        calculator = self.get_calculator(contract)
        return calculator.calculate(contract)


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    print("Precipitation Calculators - SOLID Design")
    print("=" * 50)
    print("\nThis module provides:")
    print("  - HistoricalPrecipitationCalculator: For past dates")
    print("  - SimulatedPrecipitationCalculator: For future dates")
    print("  - HybridPrecipitationCalculator: For mixed periods")
    print("  - PrecipitationCalculatorFactory: Auto-selects calculator")
