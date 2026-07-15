"""Run a backtest over the cached NSE universe and print performance stats.

Usage:
    python scripts/run_backtest.py --strategy sma
    python scripts/run_backtest.py --strategy bollinger --plot
    python scripts/run_backtest.py --strategy rsi --symbols RELIANCE.NS TCS.NS
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtester import metrics
from backtester.engine import Backtest
from backtester.signals.bollinger_bands import BollingerBandsStrategy
from backtester.signals.rsi import RSIStrategy
from backtester.signals.sma_crossover import SMACrossoverStrategy
from scripts.download_data import NSE_UNIVERSE

STRATEGIES = {
    "sma": (SMACrossoverStrategy, {"short_window": 50, "long_window": 200}),
    "bollinger": (BollingerBandsStrategy, {"window": 20, "num_std": 2.0}),
    "rsi": (RSIStrategy, {"period": 14, "oversold": 30.0, "exit_level": 50.0}),
}


def run(strategy_name: str, symbols: list[str], initial_capital: float,
        position_size_pct: float, slippage_bps: float, plot: bool):
    strategy_cls, default_params = STRATEGIES[strategy_name]

    bt = Backtest(
        symbols=symbols,
        strategy_cls=strategy_cls,
        strategy_params=default_params,
        initial_capital=initial_capital,
        position_size_pct=position_size_pct,
        slippage_bps=slippage_bps,
    )
    equity_curve = bt.run()
    stats = metrics.summary_stats(equity_curve, bt.portfolio.closed_trades)

    print(f"\n=== {strategy_name.upper()} strategy | {len(symbols)} symbols | "
          f"{equity_curve.index.min().date()} -> {equity_curve.index.max().date()} ===")
    print(f"Initial capital     : Rs {initial_capital:,.0f}")
    print(f"Final equity         : Rs {initial_capital * equity_curve['equity_curve'].iloc[-1]:,.0f}")
    print(f"Total return         : {stats['total_return_pct']:.2f}%")
    print(f"CAGR                 : {stats['cagr_pct']:.2f}%")
    print(f"Annualized volatility: {stats['annual_volatility_pct']:.2f}%")
    print(f"Sharpe ratio         : {stats['sharpe_ratio']:.2f}")
    print(f"Sortino ratio        : {stats['sortino_ratio']:.2f}")
    print(f"Max drawdown         : {stats['max_drawdown_pct']:.2f}%")
    print(f"Calmar ratio         : {stats['calmar_ratio']:.2f}")
    print(f"Number of trades     : {stats['num_trades']}")
    print(f"Win rate             : {stats['win_rate'] * 100:.1f}%")
    print(f"Profit factor        : {stats['profit_factor']:.2f}")
    print(f"Avg P&L per trade    : Rs {stats['avg_pnl']:,.0f}")

    if plot:
        import matplotlib.pyplot as plt

        results_dir = Path(__file__).resolve().parents[1] / "results"
        results_dir.mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(equity_curve.index, equity_curve["equity_curve"])
        ax.set_title(f"{strategy_name.upper()} equity curve")
        ax.set_ylabel("Growth of Rs 1")
        fig.tight_layout()
        out_path = results_dir / f"{strategy_name}_equity_curve.png"
        fig.savefig(out_path, dpi=120)
        print(f"\nSaved equity curve plot to {out_path}")

    return stats, equity_curve, bt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES.keys(), default="sma")
    parser.add_argument("--symbols", nargs="+", default=NSE_UNIVERSE)
    parser.add_argument("--capital", type=float, default=1_000_000.0)
    parser.add_argument("--position-size", type=float, default=0.10)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    run(args.strategy, args.symbols, args.capital, args.position_size,
        args.slippage_bps, args.plot)


if __name__ == "__main__":
    main()
