"""
Data loader module for portfolio optimization.
Downloads historical data from Yahoo Finance and performs data cleaning.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Tuple, Optional


def download_data(
    tickers: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    years_history: int = 10
) -> pd.DataFrame:
    """
    Download historical price data from Yahoo Finance.

    Args:
        tickers: List of ticker symbols
        start_date: Start date string (YYYY-MM-DD). If None, calculated from years_history
        end_date: End date string (YYYY-MM-DD). If None, uses today
        years_history: Number of years of historical data to download

    Returns:
        DataFrame with adjusted close prices for all tickers
    """
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')

    if start_date is None:
        start_dt = datetime.now() - timedelta(days=years_history * 365)
        start_date = start_dt.strftime('%Y-%m-%d')

    print(f"Downloading data from {start_date} to {end_date}...")

    # Download data for all tickers
    data = yf.download(tickers, start=start_date, end=end_date, progress=True)

    # Extract adjusted close prices
    if 'Adj Close' in data.columns.get_level_values(0):
        prices = data['Adj Close']
    elif 'Close' in data.columns.get_level_values(0):
        prices = data['Close']
    else:
        prices = data

    # Ensure we have a DataFrame with tickers as columns
    if isinstance(prices, pd.Series):
        prices = prices.to_frame()

    return prices


def remove_missing_data(
    prices: pd.DataFrame,
    max_missing_pct: float = 0.1
) -> pd.DataFrame:
    """
    Remove assets with too much missing data and forward-fill remaining NAs.

    Args:
        prices: DataFrame of prices
        max_missing_pct: Maximum allowed percentage of missing data per asset

    Returns:
        Cleaned DataFrame
    """
    # Calculate missing percentage per column
    missing_pct = prices.isnull().sum() / len(prices)

    # Remove columns with too much missing data
    valid_columns = missing_pct[missing_pct <= max_missing_pct].index
    removed_columns = missing_pct[missing_pct > max_missing_pct].index

    if len(removed_columns) > 0:
        print(f"Removing assets with >{max_missing_pct*100}% missing data: {list(removed_columns)}")

    prices_filtered = prices[valid_columns].copy()

    # Forward fill then backward fill remaining NAs
    prices_filtered = prices_filtered.ffill().bfill()

    # Drop any remaining rows with NAs
    prices_filtered = prices_filtered.dropna()

    return prices_filtered


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate daily log returns from prices.

    Args:
        prices: DataFrame of prices

    Returns:
        DataFrame of daily log returns
    """
    returns = np.log(prices / prices.shift(1)).dropna()
    return returns


def remove_outliers(
    returns: pd.DataFrame,
    method: str = 'zscore',
    threshold: float = 4.0
) -> pd.DataFrame:
    """
    Remove outliers from returns data.

    Args:
        returns: DataFrame of returns
        method: Method for outlier detection ('zscore' or 'iqr')
        threshold: Threshold for outlier detection (z-score threshold or IQR multiplier)

    Returns:
        DataFrame with outliers replaced by NaN and then forward-filled
    """
    returns_clean = returns.copy()

    if method == 'zscore':
        # Z-score method
        z_scores = np.abs((returns - returns.mean()) / returns.std())
        outlier_mask = z_scores > threshold
    elif method == 'iqr':
        # IQR method
        Q1 = returns.quantile(0.25)
        Q3 = returns.quantile(0.75)
        IQR = Q3 - Q1
        outlier_mask = (returns < (Q1 - threshold * IQR)) | (returns > (Q3 + threshold * IQR))
    else:
        raise ValueError(f"Unknown outlier detection method: {method}")

    # Count outliers
    outlier_count = outlier_mask.sum().sum()
    if outlier_count > 0:
        print(f"Found {outlier_count} outliers using {method} method (threshold={threshold})")

    # Replace outliers with NaN and forward fill
    returns_clean[outlier_mask] = np.nan
    returns_clean = returns_clean.ffill().bfill()

    return returns_clean


def load_and_clean_data(
    tickers: List[str],
    years_history: int = 10,
    max_missing_pct: float = 0.1,
    outlier_method: str = 'zscore',
    outlier_threshold: float = 4.0
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Complete data loading and cleaning pipeline.

    Args:
        tickers: List of ticker symbols
        years_history: Number of years of historical data
        max_missing_pct: Maximum allowed percentage of missing data per asset
        outlier_method: Method for outlier detection
        outlier_threshold: Threshold for outlier detection

    Returns:
        Tuple of (cleaned prices DataFrame, cleaned returns DataFrame)
    """
    # Download data
    prices = download_data(tickers, years_history=years_history)

    # Remove assets with too much missing data
    prices_clean = remove_missing_data(prices, max_missing_pct)

    # Calculate returns
    returns = calculate_returns(prices_clean)

    # Remove outliers from returns
    returns_clean = remove_outliers(returns, method=outlier_method, threshold=outlier_threshold)

    # Recalculate prices from cleaned returns (for consistency)
    # Keep original first price
    first_prices = prices_clean.iloc[0]
    prices_reconstructed = (1 + returns_clean.apply(np.exp) - 1).cumprod() * first_prices
    prices_reconstructed = pd.concat([first_prices.to_frame().T, prices_reconstructed])

    print(f"\nData summary:")
    print(f"  Date range: {prices_clean.index[0]} to {prices_clean.index[-1]}")
    print(f"  Number of assets: {len(prices_clean.columns)}")
    print(f"  Number of observations: {len(returns_clean)}")
    print(f"  Assets: {list(prices_clean.columns)}")

    return prices_clean, returns_clean


def load_benchmark(
    benchmark_ticker: str = '^GSPC',
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    years_history: int = 10
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load benchmark data (default: S&P500).

    Args:
        benchmark_ticker: Ticker symbol for benchmark (default: ^GSPC for S&P500)
        start_date: Start date string (YYYY-MM-DD)
        end_date: End date string (YYYY-MM-DD)
        years_history: Number of years of historical data

    Returns:
        Tuple of (prices DataFrame, returns DataFrame)
    """
    print(f"Loading benchmark data ({benchmark_ticker})...")
    prices = download_data([benchmark_ticker], start_date=start_date,
                          end_date=end_date, years_history=years_history)

    # Handle MultiIndex columns from yfinance
    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(0)

    prices = remove_missing_data(prices)
    returns = calculate_returns(prices)
    returns = remove_outliers(returns)

    # Rename column for clarity
    if benchmark_ticker in prices.columns:
        prices = prices.rename(columns={benchmark_ticker: 'SP500'})
        returns = returns.rename(columns={benchmark_ticker: 'SP500'})
    elif len(prices.columns) == 1:
        prices.columns = ['SP500']
        returns.columns = ['SP500']

    return prices, returns


def align_data_with_benchmark(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    benchmark_prices: pd.DataFrame,
    benchmark_returns: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Align asset data with benchmark data on common dates.

    Args:
        prices: Asset prices DataFrame
        returns: Asset returns DataFrame
        benchmark_prices: Benchmark prices DataFrame
        benchmark_returns: Benchmark returns DataFrame

    Returns:
        Tuple of aligned (prices, returns, benchmark_prices, benchmark_returns)
    """
    # Find common dates
    common_dates = prices.index.intersection(benchmark_prices.index)

    prices_aligned = prices.loc[common_dates]
    benchmark_prices_aligned = benchmark_prices.loc[common_dates]

    # For returns, we need dates that exist in both
    common_return_dates = returns.index.intersection(benchmark_returns.index)
    returns_aligned = returns.loc[common_return_dates]
    benchmark_returns_aligned = benchmark_returns.loc[common_return_dates]

    print(f"Aligned data: {len(common_return_dates)} common trading days")

    return prices_aligned, returns_aligned, benchmark_prices_aligned, benchmark_returns_aligned


if __name__ == "__main__":
    # Test the data loader
    tickers = [
        # Thai Export
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        # Thai Domestic
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        # Global
        'WDC', 'THD',
        # Fixed Income
        'LEMB', 'VWOB', 'EMLC',
        # FX
        'THB=X'
    ]

    prices, returns = load_and_clean_data(tickers, years_history=10)
    print("\nFirst few rows of returns:")
    print(returns.head())
