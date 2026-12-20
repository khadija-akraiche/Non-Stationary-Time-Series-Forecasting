import numpy as np
import pandas as pd
from utils.stationarity_tests import check_stationarity

def generate_non_stationary_series(n_samples: int = 300, seed: int = 42) -> pd.Series:
    """
    Generates a synthetic non-stationary time series with a linear trend 
    and a sudden distribution shift (mean and variance shift).
    """
    np.random.seed(seed)
    time = np.arange(n_samples)
    
    # Linear trend + random noise
    series = 0.05 * time + np.random.normal(loc=0.0, scale=1.0, size=n_samples)
    
    # Introduce a distribution shift halfway through the series
    shift_point = n_samples // 2
    series[shift_point:] += 5.0 + np.random.normal(loc=0.0, scale=2.5, size=n_samples - shift_point)
    
    return pd.Series(series, name="Synthetic_NonStationary_Series")

if __name__ == "__main__":
    print("Initializing Non-Stationary Time Series Experiment...\n")
    
    # 1. Generate synthetic non-stationary data
    ts_data = generate_non_stationary_series()
    
    # 2. Evaluate stationarity using ADF and KPSS tests
    check_stationarity(ts_data)
    
    # 3. Apply first-order differencing and re-evaluate
    print("\nApplying First-Order Differencing...\n")
    ts_diff = ts_data.diff().dropna()
    check_stationarity(ts_diff)
