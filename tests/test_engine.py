import numpy as np
import pandas as pd
import pytest

from backtester.engine import Backtest
from backtester.signals.sma_crossover import SMACrossoverStrategy


def _write_series(raw_dir, symbol: str, close: np.ndarray, start="2020-01-01"):
    raw_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range(start=start, periods=len(close))
    s = pd.Series(close, index=dates)
    df = pd.DataFrame({
        "Open": s.shift(1).fillna(s.iloc[0]), "High": s * 1.001, "Low": s * 0.999,
        "Close": s, "Volume": 1_000_000,
    })
    df.index.name = "Date"
    df.to_csv(raw_dir / f"{symbol.replace('.', '_')}.csv")
    return df


def test_engine_runs_end_to_end_and_produces_equity_curve(raw_dir):
    flat = np.full(60, 100.0)
    rally = 100 + np.linspace(0, 50, 40)
    decline = rally[-1] - np.linspace(0, 45, 40)
    close = np.concatenate([flat, rally, decline])
    _write_series(raw_dir, "AAA.NS", close)

    bt = Backtest(symbols=["AAA.NS"], strategy_cls=SMACrossoverStrategy,
                  strategy_params={"short_window": 10, "long_window": 30},
                  initial_capital=100_000, position_size_pct=0.5, slippage_bps=5.0,
                  raw_dir=raw_dir)
    equity_curve = bt.run()

    assert len(equity_curve) == len(close)
    assert "equity_curve" in equity_curve.columns
    assert bt.portfolio.cash >= -1e-6  # never overdrawn (float slack only)
    assert len(bt.portfolio.closed_trades) >= 1


def test_order_fills_at_next_bar_open_not_signal_bar_open(raw_dir):
    """The critical no-look-ahead property: a BUY triggered by day T's close
    crossover must fill at day T+1's open, never day T's own open."""
    flat = np.full(35, 100.0)
    # A sharp one-day jump right at the crossover point makes day T's open
    # and day T+1's open clearly distinguishable.
    jump = np.array([100.0, 160.0])
    tail = np.full(20, 160.0)
    close = np.concatenate([flat, jump, tail])
    _write_series(raw_dir, "AAA.NS", close)

    bt = Backtest(symbols=["AAA.NS"], strategy_cls=SMACrossoverStrategy,
                  strategy_params={"short_window": 5, "long_window": 20},
                  initial_capital=1_000_000, position_size_pct=0.5, slippage_bps=0.0,
                  raw_dir=raw_dir)
    bt.run()

    assert len(bt.portfolio.closed_trades) + len(bt.portfolio.open_trades) >= 1
    trade = (bt.portfolio.closed_trades + list(bt.portfolio.open_trades.values()))[0]
    # The crossover fires on the close of the jump bar (Open=100, the
    # pre-jump price). A same-bar fill would use that 100 open; the correct
    # next-bar fill must use the following day's Open of 160 instead.
    assert trade.entry_price == pytest.approx(160.0)
    assert trade.entry_price != pytest.approx(100.0)


def test_no_negative_cash_over_full_multi_symbol_run(raw_dir):
    rng = np.random.default_rng(42)
    for i in range(5):
        close = 100 + rng.normal(0, 1, 150).cumsum()
        close = np.clip(close, 10, None)
        _write_series(raw_dir, f"SYM{i}.NS", close)

    symbols = [f"SYM{i}.NS" for i in range(5)]
    bt = Backtest(symbols=symbols, strategy_cls=SMACrossoverStrategy,
                  strategy_params={"short_window": 10, "long_window": 30},
                  initial_capital=500_000, position_size_pct=0.15, slippage_bps=5.0,
                  raw_dir=raw_dir)
    equity_curve = bt.run()

    assert (equity_curve["total"] >= 0).all()
    assert bt.portfolio.cash >= -1e-6
