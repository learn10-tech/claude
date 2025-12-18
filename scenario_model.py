"""
Scenario modeling module for stress testing.
Implements customizable stress scenarios using Geometric Brownian Motion (GBM).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta


@dataclass
class StressScenarioConfig:
    """Configuration for a stress scenario."""

    # Scenario identification
    name: str = "Trump Tariffs Stress Scenario"

    # Timing parameters
    start_date: Optional[str] = None  # If None, starts from last historical date
    duration_days: int = 252  # 1 year forward

    # Affected assets configuration
    affected_assets: List[str] = field(default_factory=list)

    # Shock parameters for affected assets
    expected_drop_pct: float = 0.10  # 10% drop
    drop_std_pct: float = 0.02  # ±2% standard deviation around drop
    volatility_increase_pct: float = 0.10  # 10% increase in volatility

    # Number of Monte Carlo simulations
    n_simulations: int = 1000

    # Random seed for reproducibility
    random_seed: Optional[int] = None


def get_default_thai_assets() -> List[str]:
    """Get the default list of Thai-related assets."""
    return [
        # Thai Export
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        # Thai Domestic
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        # Thailand ETF
        'THD',
        # Thai Baht
        'THB=X'
    ]


def simulate_gbm(
    S0: float,
    mu: float,
    sigma: float,
    T: float,
    dt: float,
    n_simulations: int,
    rng: np.random.Generator
) -> np.ndarray:
    """
    Simulate Geometric Brownian Motion paths.

    Args:
        S0: Initial price
        mu: Drift (annualized)
        sigma: Volatility (annualized)
        T: Time horizon in years
        dt: Time step in years
        n_simulations: Number of simulation paths
        rng: Random number generator

    Returns:
        Array of shape (n_steps + 1, n_simulations) with price paths
    """
    n_steps = int(T / dt)

    # Generate random increments
    dW = rng.normal(0, np.sqrt(dt), (n_steps, n_simulations))

    # GBM formula: S(t+dt) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*dW)
    drift = (mu - 0.5 * sigma ** 2) * dt
    diffusion = sigma * dW

    log_returns = drift + diffusion
    log_price_paths = np.cumsum(log_returns, axis=0)

    # Add initial price
    log_price_paths = np.vstack([np.zeros(n_simulations), log_price_paths])
    price_paths = S0 * np.exp(log_price_paths)

    return price_paths


def apply_initial_shock(
    initial_price: float,
    expected_drop_pct: float,
    drop_std_pct: float,
    n_simulations: int,
    rng: np.random.Generator
) -> np.ndarray:
    """
    Apply an initial shock to price with some randomness.

    Args:
        initial_price: Starting price before shock
        expected_drop_pct: Expected percentage drop
        drop_std_pct: Standard deviation of the drop
        n_simulations: Number of simulations
        rng: Random number generator

    Returns:
        Array of shocked initial prices
    """
    # Generate random drops around expected drop
    drops = rng.normal(expected_drop_pct, drop_std_pct, n_simulations)

    # Ensure drops are positive (actual price decrease)
    drops = np.clip(drops, 0, 0.99)

    # Apply shock
    shocked_prices = initial_price * (1 - drops)

    return shocked_prices


def simulate_stress_scenario(
    returns: pd.DataFrame,
    prices: pd.DataFrame,
    config: StressScenarioConfig
) -> Dict:
    """
    Simulate a stress scenario using GBM.

    Args:
        returns: Historical returns DataFrame
        prices: Historical prices DataFrame
        config: Stress scenario configuration

    Returns:
        Dictionary with simulation results
    """
    # Set random seed
    rng = np.random.default_rng(config.random_seed)

    # Get parameters from historical data
    mean_returns = returns.mean() * 252  # Annualized
    volatilities = returns.std() * np.sqrt(252)  # Annualized

    # Get last known prices
    last_prices = prices.iloc[-1]

    # Time parameters
    T = config.duration_days / 252  # Time horizon in years
    dt = 1 / 252  # Daily time step
    n_steps = config.duration_days

    # Initialize results storage
    all_simulations = {}

    for asset in returns.columns:
        is_affected = asset in config.affected_assets

        S0 = last_prices[asset]
        mu = mean_returns[asset]
        sigma = volatilities[asset]

        if is_affected:
            # Apply initial shock with randomness
            shocked_S0 = apply_initial_shock(
                S0,
                config.expected_drop_pct,
                config.drop_std_pct,
                config.n_simulations,
                rng
            )

            # Increase volatility for affected assets
            stressed_sigma = sigma * (1 + config.volatility_increase_pct)

            # Simulate paths for each shocked initial price
            paths = np.zeros((n_steps + 1, config.n_simulations))
            paths[0, :] = shocked_S0

            for sim in range(config.n_simulations):
                path = simulate_gbm(
                    shocked_S0[sim],
                    mu,
                    stressed_sigma,
                    T,
                    dt,
                    1,
                    rng
                )
                paths[:, sim] = path.flatten()

        else:
            # Normal GBM simulation for non-affected assets
            paths = simulate_gbm(S0, mu, sigma, T, dt, config.n_simulations, rng)

        all_simulations[asset] = paths

    # Generate date index for simulations
    last_date = prices.index[-1]
    if isinstance(last_date, str):
        last_date = pd.to_datetime(last_date)

    simulation_dates = pd.date_range(
        start=last_date + timedelta(days=1),
        periods=n_steps + 1,
        freq='B'  # Business days
    )[:n_steps + 1]

    return {
        'simulations': all_simulations,
        'dates': simulation_dates,
        'config': config,
        'last_historical_prices': last_prices.to_dict(),
        'n_steps': n_steps,
        'n_simulations': config.n_simulations
    }


def calculate_portfolio_stress_returns(
    simulation_results: Dict,
    weights: Dict[str, float],
    initial_value: float = 100.0
) -> Dict:
    """
    Calculate portfolio returns under stress scenario.

    Args:
        simulation_results: Results from simulate_stress_scenario
        weights: Portfolio weights dictionary
        initial_value: Initial portfolio value

    Returns:
        Dictionary with portfolio simulation results
    """
    simulations = simulation_results['simulations']
    n_steps = simulation_results['n_steps']
    n_simulations = simulation_results['n_simulations']
    dates = simulation_results['dates']

    # Calculate portfolio value for each simulation
    portfolio_values = np.zeros((n_steps + 1, n_simulations))

    # Calculate weighted sum of asset values
    for asset, weight in weights.items():
        if asset in simulations and weight > 0:
            # Normalize to initial value contribution
            initial_asset_price = simulations[asset][0, :]
            normalized_paths = simulations[asset] / initial_asset_price * weight * initial_value
            portfolio_values += normalized_paths

    # Calculate returns
    portfolio_returns = np.diff(portfolio_values, axis=0) / portfolio_values[:-1]

    # Calculate statistics across simulations
    mean_values = np.mean(portfolio_values, axis=1)
    median_values = np.median(portfolio_values, axis=1)
    percentile_5 = np.percentile(portfolio_values, 5, axis=1)
    percentile_25 = np.percentile(portfolio_values, 25, axis=1)
    percentile_75 = np.percentile(portfolio_values, 75, axis=1)
    percentile_95 = np.percentile(portfolio_values, 95, axis=1)

    # Final value statistics
    final_values = portfolio_values[-1, :]
    final_returns = (final_values - initial_value) / initial_value

    # Calculate VaR and CVaR
    var_95 = np.percentile(final_returns, 5)
    cvar_95 = final_returns[final_returns <= var_95].mean()

    return {
        'portfolio_values': portfolio_values,
        'mean_path': mean_values,
        'median_path': median_values,
        'percentile_5': percentile_5,
        'percentile_25': percentile_25,
        'percentile_75': percentile_75,
        'percentile_95': percentile_95,
        'dates': dates,
        'final_returns': final_returns,
        'statistics': {
            'mean_final_return': float(np.mean(final_returns)),
            'median_final_return': float(np.median(final_returns)),
            'std_final_return': float(np.std(final_returns)),
            'min_final_return': float(np.min(final_returns)),
            'max_final_return': float(np.max(final_returns)),
            'var_95': float(var_95),
            'cvar_95': float(cvar_95),
            'prob_loss': float(np.mean(final_returns < 0)),
            'prob_loss_10pct': float(np.mean(final_returns < -0.10)),
            'prob_loss_20pct': float(np.mean(final_returns < -0.20))
        }
    }


def generate_stress_scenario_summary(
    portfolio_stress_results: Dict,
    config: StressScenarioConfig
) -> Dict:
    """
    Generate a summary of stress scenario results.

    Args:
        portfolio_stress_results: Results from calculate_portfolio_stress_returns
        config: Stress scenario configuration

    Returns:
        Dictionary with summary statistics
    """
    stats = portfolio_stress_results['statistics']
    dates = portfolio_stress_results['dates']

    return {
        'scenario_name': config.name,
        'scenario_parameters': {
            'duration_days': config.duration_days,
            'affected_assets': config.affected_assets,
            'expected_drop_pct': config.expected_drop_pct,
            'drop_std_pct': config.drop_std_pct,
            'volatility_increase_pct': config.volatility_increase_pct,
            'n_simulations': config.n_simulations
        },
        'simulation_period': {
            'start_date': str(dates[0].date()) if hasattr(dates[0], 'date') else str(dates[0]),
            'end_date': str(dates[-1].date()) if hasattr(dates[-1], 'date') else str(dates[-1])
        },
        'return_statistics': stats,
        'percentile_paths': {
            'p5': portfolio_stress_results['percentile_5'].tolist(),
            'p25': portfolio_stress_results['percentile_25'].tolist(),
            'median': portfolio_stress_results['median_path'].tolist(),
            'p75': portfolio_stress_results['percentile_75'].tolist(),
            'p95': portfolio_stress_results['percentile_95'].tolist()
        }
    }


def calculate_individual_stock_stress(
    simulation_results: Dict,
    initial_value: float = 100.0
) -> Dict:
    """
    Calculate stress test results for individual stocks.

    Args:
        simulation_results: Results from simulate_stress_scenario
        initial_value: Initial investment value per stock

    Returns:
        Dictionary with individual stock simulation results
    """
    simulations = simulation_results['simulations']
    dates = simulation_results['dates']
    n_simulations = simulation_results['n_simulations']

    individual_results = {}

    for asset, paths in simulations.items():
        # Normalize to initial value
        initial_prices = paths[0, :]
        normalized_paths = paths / initial_prices * initial_value

        # Calculate statistics across simulations
        mean_values = np.mean(normalized_paths, axis=1)
        median_values = np.median(normalized_paths, axis=1)
        percentile_5 = np.percentile(normalized_paths, 5, axis=1)
        percentile_95 = np.percentile(normalized_paths, 95, axis=1)

        # Final returns
        final_values = normalized_paths[-1, :]
        final_returns = (final_values - initial_value) / initial_value

        individual_results[asset] = {
            'mean_path': mean_values.tolist(),
            'median_path': median_values.tolist(),
            'percentile_5': percentile_5.tolist(),
            'percentile_95': percentile_95.tolist(),
            'final_returns': {
                'mean': float(np.mean(final_returns)),
                'median': float(np.median(final_returns)),
                'std': float(np.std(final_returns)),
                'min': float(np.min(final_returns)),
                'max': float(np.max(final_returns)),
                'var_95': float(np.percentile(final_returns, 5)),
                'prob_loss': float(np.mean(final_returns < 0))
            }
        }

    return {
        'dates': [str(d.date()) if hasattr(d, 'date') else str(d) for d in dates],
        'individual_stocks': individual_results
    }


if __name__ == "__main__":
    # Test the scenario model
    from data_loader import load_and_clean_data
    from portfolio_optimizer import optimize_portfolio

    tickers = [
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        'WDC', 'THD',
        'LEMB', 'VWOB', 'EMLC',
        'THB=X'
    ]

    # Load data
    prices, returns = load_and_clean_data(tickers, years_history=10)

    # Optimize portfolio
    opt_result = optimize_portfolio(returns, objective='max_sharpe')

    # Configure stress scenario
    config = StressScenarioConfig(
        name="Trump Tariffs Stress Test",
        duration_days=252,
        affected_assets=get_default_thai_assets(),
        expected_drop_pct=0.10,
        drop_std_pct=0.02,
        volatility_increase_pct=0.10,
        n_simulations=1000,
        random_seed=42
    )

    # Run stress simulation
    sim_results = simulate_stress_scenario(returns, prices, config)

    # Calculate portfolio stress returns
    portfolio_stress = calculate_portfolio_stress_returns(
        sim_results,
        opt_result['weights']
    )

    # Generate summary
    summary = generate_stress_scenario_summary(portfolio_stress, config)

    print("\nStress Scenario Summary:")
    print(f"  Scenario: {summary['scenario_name']}")
    print(f"  Period: {summary['simulation_period']['start_date']} to {summary['simulation_period']['end_date']}")
    print("\n  Return Statistics:")
    for key, value in summary['return_statistics'].items():
        print(f"    {key}: {value:.4f}")
