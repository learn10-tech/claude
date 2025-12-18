"""
Main execution module for portfolio optimization with stress testing.
Runs the complete pipeline and generates JSON output and visualizations.
"""

import json
import os
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path

from data_loader import (
    load_and_clean_data,
    load_benchmark,
    align_data_with_benchmark
)
from portfolio_optimizer import (
    optimize_portfolio,
    backtest_portfolio,
    calculate_backtest_metrics,
    backtest_individual_stocks,
    compare_to_benchmark
)
from scenario_model import (
    StressScenarioConfig,
    get_default_thai_assets,
    simulate_stress_scenario,
    calculate_portfolio_stress_returns,
    generate_stress_scenario_summary,
    calculate_individual_stock_stress
)
from visualizations import generate_all_visualizations


def run_portfolio_optimization(
    tickers: List[str],
    years_history: int = 10,
    stress_config: Optional[StressScenarioConfig] = None,
    output_dir: str = "reports"
) -> Dict:
    """
    Run the complete portfolio optimization and stress testing pipeline.

    Args:
        tickers: List of ticker symbols
        years_history: Number of years of historical data
        stress_config: Stress scenario configuration (uses default if None)
        output_dir: Directory to save outputs

    Returns:
        Dictionary with all results
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PORTFOLIO OPTIMIZATION WITH STRESS TESTING")
    print("=" * 70)

    # Step 1: Load and clean data
    print("\n[1/6] Loading and cleaning asset data...")
    prices, returns = load_and_clean_data(tickers, years_history=years_history)

    # Step 2: Load benchmark data
    print("\n[2/6] Loading S&P 500 benchmark data...")
    benchmark_prices, benchmark_returns = load_benchmark(years_history=years_history)

    # Align data with benchmark
    prices, returns, benchmark_prices, benchmark_returns = align_data_with_benchmark(
        prices, returns, benchmark_prices, benchmark_returns
    )

    # Step 3: Optimize portfolio
    print("\n[3/6] Running portfolio optimization...")
    opt_result = optimize_portfolio(returns, objective='max_sharpe')

    print(f"\nOptimal Portfolio (Max Sharpe Ratio):")
    print(f"  Expected Annual Return: {opt_result['expected_return']:.2%}")
    print(f"  Annual Volatility: {opt_result['volatility']:.2%}")
    print(f"  Sharpe Ratio: {opt_result['sharpe_ratio']:.2f}")

    print("\n  Top Holdings:")
    sorted_weights = sorted(opt_result['weights'].items(), key=lambda x: -x[1])
    for asset, weight in sorted_weights[:10]:
        if weight > 0.001:
            print(f"    {asset}: {weight:.2%}")

    # Step 4: Backtest portfolio and compare to benchmark
    print("\n[4/6] Running historical backtest and benchmark comparison...")

    # Portfolio backtest
    backtest_results = backtest_portfolio(returns, opt_result['weights'])
    backtest_metrics = calculate_backtest_metrics(backtest_results)

    # Individual stock backtests
    individual_backtests = backtest_individual_stocks(returns)

    # Compare to benchmark
    benchmark_comparison = compare_to_benchmark(
        backtest_results,
        benchmark_returns
    )

    print(f"\nBacktest Performance:")
    print(f"  Portfolio Total Return: {backtest_metrics['total_return']:.2%}")
    print(f"  S&P 500 Total Return: {benchmark_comparison['metrics']['benchmark_total_return']:.2%}")
    print(f"  Outperformance: {benchmark_comparison['metrics']['outperformance']:.2%}")
    print(f"  Annualized Return: {backtest_metrics['annualized_return']:.2%}")
    print(f"  Annualized Volatility: {backtest_metrics['annualized_volatility']:.2%}")
    print(f"  Sharpe Ratio: {backtest_metrics['sharpe_ratio']:.2f}")
    print(f"  Max Drawdown: {backtest_metrics['max_drawdown']:.2%}")
    print(f"  Alpha: {benchmark_comparison['metrics']['alpha']:.2%}")
    print(f"  Beta: {benchmark_comparison['metrics']['beta']:.2f}")

    # Step 5: Run stress scenario
    print("\n[5/6] Running stress scenario simulation...")

    if stress_config is None:
        stress_config = StressScenarioConfig(
            name="Trump Tariffs Stress Scenario",
            duration_days=252,  # 1 year forward
            affected_assets=[a for a in get_default_thai_assets() if a in returns.columns],
            expected_drop_pct=0.10,
            drop_std_pct=0.02,
            volatility_increase_pct=0.10,
            n_simulations=1000,
            random_seed=42
        )

    sim_results = simulate_stress_scenario(returns, prices, stress_config)

    # Portfolio stress returns
    portfolio_stress = calculate_portfolio_stress_returns(
        sim_results,
        opt_result['weights']
    )
    stress_summary = generate_stress_scenario_summary(portfolio_stress, stress_config)

    # Individual stock stress results
    individual_stress = calculate_individual_stock_stress(sim_results)

    print(f"\nStress Scenario: {stress_config.name}")
    print(f"  Affected Assets: {len(stress_config.affected_assets)} assets")
    print(f"  Expected Drop: {stress_config.expected_drop_pct:.1%} +/- {stress_config.drop_std_pct:.1%}")
    print(f"  Volatility Increase: {stress_config.volatility_increase_pct:.1%}")
    print(f"\n  Stress Test Results:")
    print(f"    Mean Return: {stress_summary['return_statistics']['mean_final_return']:.2%}")
    print(f"    Median Return: {stress_summary['return_statistics']['median_final_return']:.2%}")
    print(f"    VaR (95%): {stress_summary['return_statistics']['var_95']:.2%}")
    print(f"    CVaR (95%): {stress_summary['return_statistics']['cvar_95']:.2%}")
    print(f"    Probability of Loss: {stress_summary['return_statistics']['prob_loss']:.1%}")
    print(f"    Probability of >10% Loss: {stress_summary['return_statistics']['prob_loss_10pct']:.1%}")

    # Prepare individual backtest data for JSON
    individual_backtest_data = {
        'dates': [str(d.date()) if hasattr(d, 'date') else str(d) for d in returns.index],
        'stocks': {}
    }
    for ticker, bt in individual_backtests.items():
        individual_backtest_data['stocks'][ticker] = {
            'portfolio_values': bt['portfolio_value'].tolist(),
            'cumulative_returns': bt['cumulative_return'].tolist(),
            'final_return': float(bt['cumulative_return'].iloc[-1])
        }

    # Prepare backtest returns data
    backtest_returns_data = {
        'dates': [str(d.date()) if hasattr(d, 'date') else str(d) for d in backtest_results.index],
        'daily_returns': backtest_results['daily_return'].tolist(),
        'cumulative_returns': backtest_results['cumulative_return'].tolist(),
        'portfolio_values': backtest_results['portfolio_value'].tolist()
    }

    # Prepare stress simulation returns data
    stress_returns_data = {
        'dates': [str(d.date()) if hasattr(d, 'date') else str(d) for d in portfolio_stress['dates']],
        'mean_path': portfolio_stress['mean_path'].tolist(),
        'median_path': portfolio_stress['median_path'].tolist(),
        'percentile_5': portfolio_stress['percentile_5'].tolist(),
        'percentile_95': portfolio_stress['percentile_95'].tolist(),
        'final_returns_distribution': {
            'mean': float(np.mean(portfolio_stress['final_returns'])),
            'std': float(np.std(portfolio_stress['final_returns'])),
            'min': float(np.min(portfolio_stress['final_returns'])),
            'max': float(np.max(portfolio_stress['final_returns'])),
            'percentiles': {
                'p1': float(np.percentile(portfolio_stress['final_returns'], 1)),
                'p5': float(np.percentile(portfolio_stress['final_returns'], 5)),
                'p10': float(np.percentile(portfolio_stress['final_returns'], 10)),
                'p25': float(np.percentile(portfolio_stress['final_returns'], 25)),
                'p50': float(np.percentile(portfolio_stress['final_returns'], 50)),
                'p75': float(np.percentile(portfolio_stress['final_returns'], 75)),
                'p90': float(np.percentile(portfolio_stress['final_returns'], 90)),
                'p95': float(np.percentile(portfolio_stress['final_returns'], 95)),
                'p99': float(np.percentile(portfolio_stress['final_returns'], 99))
            }
        }
    }

    # Compile final results
    results = {
        'metadata': {
            'generated_at': datetime.now().isoformat(),
            'historical_horizon_years': years_history,
            'forward_looking_horizon_days': stress_config.duration_days,
            'tickers_requested': tickers,
            'tickers_used': list(returns.columns),
            'benchmark': 'S&P 500 (^GSPC)',
            'data_start_date': str(returns.index[0].date()) if hasattr(returns.index[0], 'date') else str(returns.index[0]),
            'data_end_date': str(returns.index[-1].date()) if hasattr(returns.index[-1], 'date') else str(returns.index[-1])
        },
        'optimal_weights': opt_result['weights'],
        'optimization_results': {
            'expected_annual_return': opt_result['expected_return'],
            'annual_volatility': opt_result['volatility'],
            'sharpe_ratio': opt_result['sharpe_ratio'],
            'optimization_success': opt_result['optimization_success']
        },
        'backward_looking_backtest': {
            'metrics': backtest_metrics,
            'returns': backtest_returns_data,
            'benchmark_comparison': benchmark_comparison['metrics'],
            'comparison_data': benchmark_comparison['comparison_data']
        },
        'individual_backtest': individual_backtest_data,
        'benchmark_comparison': benchmark_comparison,
        'forward_looking_stress_simulation': {
            'scenario_config': {
                'name': stress_config.name,
                'duration_days': stress_config.duration_days,
                'affected_assets': stress_config.affected_assets,
                'expected_drop_pct': stress_config.expected_drop_pct,
                'drop_std_pct': stress_config.drop_std_pct,
                'volatility_increase_pct': stress_config.volatility_increase_pct,
                'n_simulations': stress_config.n_simulations
            },
            'statistics': stress_summary['return_statistics'],
            'simulation_returns': stress_returns_data,
            'individual_stress': individual_stress
        }
    }

    # Step 6: Save outputs and generate visualizations
    print("\n[6/6] Saving results and generating visualizations...")

    # Save to JSON
    json_output_path = output_path / "portfolio_results.json"
    print(f"\nSaving JSON results to {json_output_path}...")
    with open(json_output_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Generate visualizations
    generate_all_visualizations(results, str(output_path))

    print(f"\n{'=' * 70}")
    print("COMPLETED SUCCESSFULLY")
    print(f"{'=' * 70}")
    print(f"\nOutputs saved to: {output_path.absolute()}")
    print(f"  - portfolio_results.json (full data)")
    print(f"  - portfolio_weights_pie.png")
    print(f"  - backtest_vs_benchmark.png")
    print(f"  - individual_stocks_backtest.png")
    print(f"  - stress_simulation_portfolio.png")
    print(f"  - stress_simulation_individual.png")
    print(f"  - returns_distribution_comparison.png")
    print(f"  - stress_returns_distribution_individual.png")

    return results


def main():
    """Main entry point."""
    # Define universe of assets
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

    # Configure stress scenario (customizable parameters)
    stress_config = StressScenarioConfig(
        name="Trump Tariffs Stress Scenario",
        # Timing parameters
        start_date=None,  # Starts from last historical date
        duration_days=252,  # 1 year forward looking

        # Assets affected by Trump tariffs (Thai-related)
        affected_assets=[
            # Thai Export (most affected by tariffs)
            'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
            # Thai Domestic (secondary effects)
            'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
            # Thailand ETF and currency
            'THD', 'THB=X'
        ],

        # Shock parameters
        expected_drop_pct=0.10,  # 10% expected drop
        drop_std_pct=0.02,  # +/- 2% standard deviation
        volatility_increase_pct=0.10,  # 10% volatility increase

        # Monte Carlo settings
        n_simulations=1000,
        random_seed=42  # For reproducibility
    )

    # Run the pipeline
    results = run_portfolio_optimization(
        tickers=tickers,
        years_history=10,
        stress_config=stress_config,
        output_dir="reports"
    )

    return results


if __name__ == "__main__":
    main()
