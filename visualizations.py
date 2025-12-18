"""
Visualization module for portfolio optimization results.
Generates all required charts for the portfolio analysis.
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from pathlib import Path


# Set style for all plots
plt.style.use('seaborn-v0_8-whitegrid')


def create_weights_pie_chart(
    weights: Dict[str, float],
    output_path: str,
    title: str = "Optimal Portfolio Weights",
    min_weight_display: float = 0.01
) -> None:
    """
    Create a pie chart of portfolio weights.

    Args:
        weights: Dictionary of asset weights
        output_path: Path to save the chart
        title: Chart title
        min_weight_display: Minimum weight to display individually (others grouped as "Other")
    """
    # Filter and sort weights
    sorted_weights = sorted(weights.items(), key=lambda x: -x[1])

    # Separate significant weights from small ones
    labels = []
    sizes = []
    other_total = 0

    for asset, weight in sorted_weights:
        if weight >= min_weight_display:
            labels.append(f"{asset}\n({weight:.1%})")
            sizes.append(weight)
        else:
            other_total += weight

    if other_total > 0:
        labels.append(f"Other\n({other_total:.1%})")
        sizes.append(other_total)

    # Create pie chart
    fig, ax = plt.subplots(figsize=(12, 8))

    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
    explode = [0.02] * len(labels)  # Slight separation

    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        explode=explode,
        autopct='',
        startangle=90,
        pctdistance=0.85
    )

    # Improve label appearance
    for text in texts:
        text.set_fontsize(9)

    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def create_backtest_performance_chart(
    portfolio_values: List[float],
    benchmark_values: List[float],
    dates: List[str],
    output_path: str,
    title: str = "Portfolio vs Benchmark Performance"
) -> None:
    """
    Create a chart comparing portfolio and benchmark performance.

    Args:
        portfolio_values: List of portfolio values over time
        benchmark_values: List of benchmark values over time
        dates: List of date strings
        output_path: Path to save the chart
        title: Chart title
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    # Parse dates
    date_objs = pd.to_datetime(dates)

    ax.plot(date_objs, portfolio_values, label='Optimal Portfolio',
            linewidth=2, color='#2E86AB')
    ax.plot(date_objs, benchmark_values, label='S&P 500 Benchmark',
            linewidth=2, color='#A23B72', alpha=0.8)

    # Fill area between
    ax.fill_between(date_objs, portfolio_values, benchmark_values,
                    where=[p > b for p, b in zip(portfolio_values, benchmark_values)],
                    alpha=0.2, color='green', label='Outperformance')
    ax.fill_between(date_objs, portfolio_values, benchmark_values,
                    where=[p <= b for p, b in zip(portfolio_values, benchmark_values)],
                    alpha=0.2, color='red', label='Underperformance')

    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Portfolio Value ($)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)

    # Format x-axis
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.xticks(rotation=45)

    # Add grid
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def create_individual_stocks_backtest_chart(
    individual_backtests: Dict[str, Dict],
    dates: List[str],
    output_path: str,
    title: str = "Individual Stock Performance (Historical)",
    initial_value: float = 100.0
) -> None:
    """
    Create a chart showing individual stock performance during backtest.

    Args:
        individual_backtests: Dictionary with stock performance data
        dates: List of date strings
        output_path: Path to save the chart
        title: Chart title
        initial_value: Initial investment value
    """
    fig, ax = plt.subplots(figsize=(16, 9))

    date_objs = pd.to_datetime(dates)

    # Use a color map
    n_stocks = len(individual_backtests)
    colors = plt.cm.tab20(np.linspace(0, 1, n_stocks))

    for (ticker, data), color in zip(individual_backtests.items(), colors):
        values = data['portfolio_values']
        ax.plot(date_objs, values, label=ticker, linewidth=1.5, color=color, alpha=0.8)

    # Add horizontal line at initial value
    ax.axhline(y=initial_value, color='black', linestyle='--', alpha=0.5, label='Initial Value')

    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Value ($)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')

    # Place legend outside plot
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8, ncol=1)

    # Format x-axis
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.xticks(rotation=45)

    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def create_stress_simulation_chart(
    mean_path: List[float],
    percentile_5: List[float],
    percentile_95: List[float],
    dates: List[str],
    output_path: str,
    title: str = "Stress Test Simulation - Portfolio Performance",
    initial_value: float = 100.0
) -> None:
    """
    Create a chart showing stress test simulation results.

    Args:
        mean_path: Mean portfolio value path
        percentile_5: 5th percentile path
        percentile_95: 95th percentile path
        dates: List of date strings
        output_path: Path to save the chart
        title: Chart title
        initial_value: Initial portfolio value
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    date_objs = pd.to_datetime(dates)

    # Plot confidence interval
    ax.fill_between(date_objs, percentile_5, percentile_95,
                    alpha=0.3, color='#2E86AB', label='90% Confidence Interval')

    # Plot mean path
    ax.plot(date_objs, mean_path, label='Mean Path',
            linewidth=2.5, color='#2E86AB')

    # Plot percentiles
    ax.plot(date_objs, percentile_5, '--', linewidth=1, color='#A23B72',
            alpha=0.7, label='5th Percentile')
    ax.plot(date_objs, percentile_95, '--', linewidth=1, color='#27AE60',
            alpha=0.7, label='95th Percentile')

    # Add horizontal line at initial value
    ax.axhline(y=initial_value, color='black', linestyle='--',
               alpha=0.5, label='Initial Value')

    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Portfolio Value ($)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)

    # Format x-axis
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    plt.xticks(rotation=45)

    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def create_individual_stocks_stress_chart(
    individual_stress: Dict,
    output_path: str,
    title: str = "Individual Stock Stress Test Simulations",
    initial_value: float = 100.0
) -> None:
    """
    Create a chart showing individual stock stress test results.

    Args:
        individual_stress: Dictionary with individual stock stress results
        output_path: Path to save the chart
        title: Chart title
        initial_value: Initial investment value
    """
    dates = individual_stress['dates']
    stocks_data = individual_stress['individual_stocks']

    fig, ax = plt.subplots(figsize=(16, 9))

    date_objs = pd.to_datetime(dates)

    n_stocks = len(stocks_data)
    colors = plt.cm.tab20(np.linspace(0, 1, n_stocks))

    for (ticker, data), color in zip(stocks_data.items(), colors):
        mean_path = data['mean_path']
        ax.plot(date_objs, mean_path, label=ticker, linewidth=1.5, color=color, alpha=0.8)

    # Add horizontal line at initial value
    ax.axhline(y=initial_value, color='black', linestyle='--', alpha=0.5, label='Initial Value')

    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Value ($)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')

    # Place legend outside plot
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8, ncol=1)

    # Format x-axis
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    plt.xticks(rotation=45)

    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def create_returns_distribution_chart(
    historical_returns: Dict[str, List[float]],
    simulation_returns: Dict[str, Dict],
    portfolio_historical_returns: List[float],
    portfolio_simulation_returns: List[float],
    output_path: str,
    title: str = "Returns Distribution Comparison"
) -> None:
    """
    Create a chart comparing historical and simulated returns distributions.

    Args:
        historical_returns: Dictionary of historical returns by ticker
        simulation_returns: Dictionary of simulation final returns by ticker
        portfolio_historical_returns: Portfolio historical daily returns
        portfolio_simulation_returns: Portfolio simulation final returns
        output_path: Path to save the chart
        title: Chart title
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left plot: Historical vs Simulated Portfolio Returns Distribution
    ax1 = axes[0]

    # Historical daily returns (annualize for comparison)
    hist_returns = np.array(portfolio_historical_returns)
    ax1.hist(hist_returns, bins=50, alpha=0.6, color='#2E86AB',
             label='Historical Daily Returns', density=True)

    # Add vertical lines for key statistics
    ax1.axvline(np.mean(hist_returns), color='#2E86AB', linestyle='--',
                linewidth=2, label=f'Historical Mean: {np.mean(hist_returns):.4f}')

    ax1.set_xlabel('Daily Return', fontsize=12)
    ax1.set_ylabel('Density', fontsize=12)
    ax1.set_title('Historical Portfolio Daily Returns', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Right plot: Simulation Final Returns Distribution
    ax2 = axes[1]

    sim_returns = np.array(portfolio_simulation_returns)
    ax2.hist(sim_returns, bins=50, alpha=0.6, color='#A23B72',
             label='Simulation Final Returns', density=True)

    # Add vertical lines for key statistics
    mean_sim = np.mean(sim_returns)
    var_95 = np.percentile(sim_returns, 5)

    ax2.axvline(mean_sim, color='#A23B72', linestyle='--',
                linewidth=2, label=f'Mean: {mean_sim:.2%}')
    ax2.axvline(var_95, color='red', linestyle='-.',
                linewidth=2, label=f'VaR 95%: {var_95:.2%}')
    ax2.axvline(0, color='black', linestyle='-',
                linewidth=1, alpha=0.5)

    ax2.set_xlabel('Final Return (1 Year)', fontsize=12)
    ax2.set_ylabel('Density', fontsize=12)
    ax2.set_title('Stress Simulation Final Returns', fontsize=12, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def create_individual_returns_distribution_chart(
    individual_stress: Dict,
    output_path: str,
    title: str = "Individual Stock Stress Returns Distribution",
    top_n: int = 8
) -> None:
    """
    Create a chart showing returns distribution for individual stocks under stress.

    Args:
        individual_stress: Dictionary with individual stock stress results
        output_path: Path to save the chart
        title: Chart title
        top_n: Number of stocks to display (most volatile)
    """
    stocks_data = individual_stress['individual_stocks']

    # Sort stocks by volatility (std of returns)
    sorted_stocks = sorted(
        stocks_data.items(),
        key=lambda x: abs(x[1]['final_returns']['std']),
        reverse=True
    )[:top_n]

    n_stocks = len(sorted_stocks)
    ncols = min(4, n_stocks)
    nrows = (n_stocks + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 3.5*nrows))

    if nrows == 1:
        axes = [axes] if ncols == 1 else list(axes)
    else:
        axes = axes.flatten()

    for idx, (ticker, data) in enumerate(sorted_stocks):
        ax = axes[idx]

        # We don't have the full distribution, so create a normal approximation
        mean_ret = data['final_returns']['mean']
        std_ret = data['final_returns']['std']

        # Generate sample from normal distribution
        samples = np.random.normal(mean_ret, std_ret, 1000)

        ax.hist(samples, bins=30, alpha=0.6, color='#2E86AB', density=True)
        ax.axvline(mean_ret, color='red', linestyle='--', linewidth=2)
        ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)

        ax.set_title(f'{ticker}\nMean: {mean_ret:.1%}', fontsize=10, fontweight='bold')
        ax.set_xlabel('Final Return', fontsize=8)
        ax.tick_params(axis='both', labelsize=8)
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for idx in range(len(sorted_stocks), len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def generate_all_visualizations(
    results: Dict,
    output_dir: str
) -> None:
    """
    Generate all visualizations from portfolio results.

    Args:
        results: Complete results dictionary from main pipeline
        output_dir: Directory to save visualizations
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("\nGenerating visualizations...")

    # 1. Optimal portfolio weights pie chart
    create_weights_pie_chart(
        weights=results['optimal_weights'],
        output_path=str(output_path / 'portfolio_weights_pie.png'),
        title='Optimal Portfolio Weights (Max Sharpe)'
    )

    # 2. Backtest performance vs benchmark
    if 'benchmark_comparison' in results:
        comparison_data = results['benchmark_comparison']['comparison_data']
        create_backtest_performance_chart(
            portfolio_values=comparison_data['portfolio_values'],
            benchmark_values=comparison_data['benchmark_values'],
            dates=comparison_data['dates'],
            output_path=str(output_path / 'backtest_vs_benchmark.png'),
            title='Portfolio vs S&P 500 Benchmark (Historical)'
        )

    # 3. Individual stocks backtest performance
    if 'individual_backtest' in results:
        individual_data = results['individual_backtest']
        create_individual_stocks_backtest_chart(
            individual_backtests=individual_data['stocks'],
            dates=individual_data['dates'],
            output_path=str(output_path / 'individual_stocks_backtest.png'),
            title='Individual Stock Performance (Historical)'
        )

    # 4. Stress simulation portfolio performance
    stress_data = results['forward_looking_stress_simulation']
    sim_returns = stress_data['simulation_returns']
    create_stress_simulation_chart(
        mean_path=sim_returns['mean_path'],
        percentile_5=sim_returns['percentile_5'],
        percentile_95=sim_returns['percentile_95'],
        dates=sim_returns['dates'],
        output_path=str(output_path / 'stress_simulation_portfolio.png'),
        title='Stress Test Simulation - Portfolio Performance'
    )

    # 5. Individual stocks stress simulation
    if 'individual_stress' in results['forward_looking_stress_simulation']:
        individual_stress = results['forward_looking_stress_simulation']['individual_stress']
        create_individual_stocks_stress_chart(
            individual_stress=individual_stress,
            output_path=str(output_path / 'stress_simulation_individual.png'),
            title='Individual Stock Stress Test (Mean Paths)'
        )

        # 6. Individual stock returns distribution under stress
        create_individual_returns_distribution_chart(
            individual_stress=individual_stress,
            output_path=str(output_path / 'stress_returns_distribution_individual.png'),
            title='Individual Stock Stress Returns Distribution'
        )

    # 7. Returns distribution comparison
    backtest_returns = results['backward_looking_backtest']['returns']
    create_returns_distribution_chart(
        historical_returns={},  # Not needed for portfolio-level
        simulation_returns={},  # Not needed for portfolio-level
        portfolio_historical_returns=backtest_returns['daily_returns'],
        portfolio_simulation_returns=stress_data['simulation_returns']['final_returns_distribution'].get(
            'samples', np.random.normal(
                stress_data['simulation_returns']['final_returns_distribution']['mean'],
                stress_data['simulation_returns']['final_returns_distribution']['std'],
                1000
            ).tolist()
        ),
        output_path=str(output_path / 'returns_distribution_comparison.png'),
        title='Portfolio Returns Distribution'
    )

    print(f"\nAll visualizations saved to: {output_dir}")


if __name__ == "__main__":
    print("Visualization module - run from main.py to generate charts")
