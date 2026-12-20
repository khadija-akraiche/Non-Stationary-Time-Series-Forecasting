import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

def check_stationarity(series: pd.Series, significance_level: float = 0.05):
    """
    Performs Augmented Dickey-Fuller (ADF) and KPSS tests to evaluate 
    the stationarity of a time series.
    """
    # 1. ADF Test (Null Hypothesis: Series has a unit root / is non-stationary)
    adf_result = adfuller(series.dropna(), autolag='AIC')
    adf_stat, adf_pvalue = adf_result[0], adf_result[1]
    
    # 2. KPSS Test (Null Hypothesis: Series is trend/level stationary)
    kpss_result = kpss(series.dropna(), regression='c', nlags='auto')
    kpss_stat, kpss_pvalue = kpss_result[0], kpss_result[1]
    
    print("--- Stationarity Test Results ---")
    print(f"ADF Statistic: {adf_stat:.4f} | p-value: {adf_pvalue:.4f}")
    print(f"KPSS Statistic: {kpss_stat:.4f} | p-value: {kpss_pvalue:.4f}")
    
    is_adf_stationary = adf_pvalue < significance_level
    is_kpss_stationary = kpss_pvalue >= significance_level
    
    if is_adf_stationary and is_kpss_stationary:
        print("Conclusion: The series is STATIONARY.")
    elif not is_adf_stationary and not is_kpss_stationary:
        print("Conclusion: The series is NON-STATIONARY.")
    else:
        print("Conclusion: Mixed results (Difference or Trend stationary; further differencing recommended).")
