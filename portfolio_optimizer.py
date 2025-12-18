"""
Portfolio optimization module.
Implements mean-variance optimization using scipy.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Dict, Tuple, Optional, List


def calculate_portfolio_stats(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    trading_days: int = 252
) -> Tuple[float, float, float]:
    """
    Calculate portfolio statistics.

    Args:
        weights: Portfolio weights
        mean_returns: Mean daily returns
        cov_matrix: Covariance matrix of returns
        trading_days: Number of trading days per year

    Returns:
        Tuple of (annualized return, annualized volatility, Sharpe ratio)
    """
    portfolio_return = np.sum(mean_returns * weights) * trading_days
    portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix * trading_days, weights)))
    sharpe_ratio = portfolio_return / portfolio_volatility if portfolio_volatility > 0 else 0

    return portfolio_return, portfolio_volatility, sharpe_ratio


def negative_sharpe(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    risk_free_rate: float = 0.0,
    trading_days: int = 252
) -> float:
    """
    Calculate negative Sharpe ratio (for minimization).

    Args:
        weights: Portfolio weights
        mean_returns: Mean daily returns
        cov_matrix: Covariance matrix of returns
        risk_free_rate: Annual risk-free rate
        trading_days: Number of trading days per year

    Returns:
        Negative Sharpe ratio
    """
    portfolio_return = np.sum(mean_returns * weights) * trading_days
    portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix * trading_days, weights)))

    sharpe = (portfolio_return - risk_free_rate) / portfolio_volatility if portfolio_volatility > 0 else 0
    return -sharpe


def portfolio_volatility(
    weights: np.ndarray,
    cov_matrix: np.ndarray,
    trading_days: int = 252
) -> float:
    """
    Calculate portfolio volatility.

    Args:
        weights: Portfolio weights
        cov_matrix: Covariance matrix of returns
        trading_days: Number of trading days per year

    Returns:
        Annualized portfolio volatility
    """
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix * trading_days, weights)))


def optimize_portfolio(
    returns: pd.DataFrame,
    objective: str = 'max_sharpe',
    risk_free_rate: float = 0.0,
    target_return: Optional[float] = None,
    trading_days: int = 252
) -> Dict:
    """
    Optimize portfolio using mean-variance optimization.

    Args:
        returns: DataFrame of daily returns
        objective: Optimization objective ('max_sharpe', 'min_volatility', 'target_return')
        risk_free_rate: Annual risk-free rate
        target_return: Target annual return (required if objective is 'target_return')
        trading_days: Number of trading days per year

    Returns:
        Dictionary with optimization results
    """
    mean_returns = returns.mean().values
    cov_matrix = returns.cov().values
    n_assets = len(returns.columns)
    asset_names = list(returns.columns)

    # Initial guess: equal weights
    init_weights = np.array([1.0 / n_assets] * n_assets)

    # Constraints
    constraints = [
        {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}  # Weights sum to 1
    ]

    # No shorting constraint: all weights >= 0
    bounds = tuple((0, 1) for _ in range(n_assets))

    if objective == 'max_sharpe':
        # Maximize Sharpe ratio
        result = minimize(
            negative_sharpe,
            init_weights,
            args=(mean_returns, cov_matrix, risk_free_rate, trading_days),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-9}
        )
    elif objective == 'min_volatility':
        # Minimize volatility
        result = minimize(
            portfolio_volatility,
            init_weights,
            args=(cov_matrix, trading_days),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-9}
        )
    elif objective == 'target_return':
        if target_return is None:
            raise ValueError("target_return must be specified for 'target_return' objective")

        # Add target return constraint
        constraints.append({
            'type': 'eq',
            'fun': lambda x: np.sum(mean_returns * x) * trading_days - target_return
        })

        result = minimize(
            portfolio_volatility,
            init_weights,
            args=(cov_matrix, trading_days),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-9}
        )
    else:
        raise ValueError(f"Unknown objective: {objective}")

    # Extract results
    optimal_weights = result.x
    port_return, port_vol, port_sharpe = calculate_portfolio_stats(
        optimal_weights, mean_returns, cov_matrix, trading_days
    )

    # Create weights dictionary
    weights_dict = {asset: float(weight) for asset, weight in zip(asset_names, optimal_weights)}

    return {
        'weights': weights_dict,
        'expected_return': float(port_return),
        'volatility': float(port_vol),
        'sharpe_ratio': float(port_sharpe),
        'optimization_success': result.success,
        'optimization_message': result.message
    }


def generate_efficient_frontier(
    returns: pd.DataFrame,
    n_points: int = 50,
    risk_free_rate: float = 0.0,
    trading_days: int = 252
) -> pd.DataFrame:
    """
    Generate the efficient frontier.

    Args:
        returns: DataFrame of daily returns
        n_points: Number of points on the frontier
        risk_free_rate: Annual risk-free rate
        trading_days: Number of trading days per year

    Returns:
        DataFrame with efficient frontier points
    """
    mean_returns = returns.mean().values
    cov_matrix = returns.cov().values
    n_assets = len(returns.columns)

    # Find min and max returns
    min_vol_result = optimize_portfolio(returns, objective='min_volatility')
    min_return = min_vol_result['expected_return']

    # Max return is the best single asset return
    max_return = float(np.max(mean_returns) * trading_days)

    # Generate target returns
    target_returns = np.linspace(min_return, max_return, n_points)

    frontier_points = []
    for target in target_returns:
        try:
            result = optimize_portfolio(
                returns,
                objective='target_return',
                target_return=target,
                trading_days=trading_days
            )
            if result['optimization_success']:
                frontier_points.append({
                    'return': result['expected_return'],
                    'volatility': result['volatility'],
                    'sharpe': result['sharpe_ratio']
                })
        except Exception:
            continue

    return pd.DataFrame(frontier_points)


def backtest_portfolio(
    returns: pd.DataFrame,
    weights: Dict[str, float],
    initial_value: float = 100.0
) -> pd.DataFrame:
    """
    Backtest a portfolio with given weights.

    Args:
        returns: DataFrame of daily returns
        weights: Dictionary of asset weights
        initial_value: Initial portfolio value

    Returns:
        DataFrame with portfolio performance
    """
    # Convert weights dict to array aligned with returns columns
    weight_array = np.array([weights.get(col, 0) for col in returns.columns])

    # Calculate portfolio daily returns
    portfolio_returns = (returns * weight_array).sum(axis=1)

    # Calculate cumulative returns
    cumulative_returns = (1 + portfolio_returns).cumprod()

    # Calculate portfolio value
    portfolio_value = initial_value * cumulative_returns

    # Calculate drawdown
    rolling_max = portfolio_value.cummax()
    drawdown = (portfolio_value - rolling_max) / rolling_max

    result = pd.DataFrame({
        'daily_return': portfolio_returns,
        'cumulative_return': cumulative_returns - 1,
        'portfolio_value': portfolio_value,
        'drawdown': drawdown
    })

    return result


def calculate_backtest_metrics(backtest_results: pd.DataFrame, trading_days: int = 252) -> Dict:
    """
    Calculate performance metrics from backtest results.

    Args:
        backtest_results: DataFrame from backtest_portfolio
        trading_days: Number of trading days per year

    Returns:
        Dictionary of performance metrics
    """
    daily_returns = backtest_results['daily_return']

    # Annualized return
    total_return = backtest_results['cumulative_return'].iloc[-1]
    n_days = len(daily_returns)
    annualized_return = (1 + total_return) ** (trading_days / n_days) - 1

    # Annualized volatility
    annualized_vol = daily_returns.std() * np.sqrt(trading_days)

    # Sharpe ratio
    sharpe = annualized_return / annualized_vol if annualized_vol > 0 else 0

    # Maximum drawdown
    max_drawdown = backtest_results['drawdown'].min()

    # Sortino ratio (downside deviation)
    downside_returns = daily_returns[daily_returns < 0]
    downside_std = downside_returns.std() * np.sqrt(trading_days) if len(downside_returns) > 0 else 0
    sortino = annualized_return / downside_std if downside_std > 0 else 0

    # Calmar ratio
    calmar = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0

    return {
        'total_return': float(total_return),
        'annualized_return': float(annualized_return),
        'annualized_volatility': float(annualized_vol),
        'sharpe_ratio': float(sharpe),
        'sortino_ratio': float(sortino),
        'max_drawdown': float(max_drawdown),
        'calmar_ratio': float(calmar),
        'start_date': str(backtest_results.index[0]),
        'end_date': str(backtest_results.index[-1]),
        'num_days': n_days
    }


if __name__ == "__main__":
    # Test the portfolio optimizer
    from data_loader import load_and_clean_data

    tickers = [
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        'WDC', 'THD',
        'LEMB', 'VWOB', 'EMLC',
        'THB=X'
    ]

    prices, returns = load_and_clean_data(tickers, years_history=10)

    # Optimize portfolio
    result = optimize_portfolio(returns, objective='max_sharpe')
    print("\nOptimal Portfolio (Max Sharpe):")
    print(f"  Expected Return: {result['expected_return']:.2%}")
    print(f"  Volatility: {result['volatility']:.2%}")
    print(f"  Sharpe Ratio: {result['sharpe_ratio']:.2f}")
    print("\n  Weights:")
    for asset, weight in sorted(result['weights'].items(), key=lambda x: -x[1]):
        if weight > 0.01:
            print(f"    {asset}: {weight:.2%}")

    # Backtest
    backtest = backtest_portfolio(returns, result['weights'])
    metrics = calculate_backtest_metrics(backtest)
    print("\nBacktest Metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
