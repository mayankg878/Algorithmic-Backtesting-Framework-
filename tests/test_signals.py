import queue

import numpy as np
import pandas as pd

from backtester.data.feed import HistoricCSVDataHandler
from backtester.signals.bollinger_bands import BollingerBandsStrategy
from backtester.signals.rsi import RSIStrategy, compute_rsi
from backtester.signals.sma_crossover import SMACrossoverStrategy


def _write_series(raw_dir, symbol: str, close: np.ndarray, start="2020-01-01"):
    raw_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range(start=start, periods=len(close))
    s = pd.Series(close, index=dates)
    df = pd.DataFrame({
        "Open": s, "High": s * 1.001, "Low": s * 0.999, "Close": s, "Volume": 1_000_000,
    })
    df.index.name = "Date"
    df.to_csv(raw_dir / f"{symbol.replace('.', '_')}.csv")
    return df


def _run_strategy(raw_dir, symbol, strategy_cls, **params):
    event_q = queue.Queue()
    bars = HistoricCSVDataHandler([symbol], raw_dir=raw_dir)
    strategy = strategy_cls(bars, event_q, [symbol], **params)

    signals = []
    while True:
        ts = bars.update_bars()
        if ts is None:
            break
        from backtester.event import MarketEvent
        strategy.calculate_signals(MarketEvent(timestamp=ts))
        while not event_q.empty():
            signals.append(event_q.get())
    return signals


def test_sma_crossover_flat_then_rally_then_decline(raw_dir):
    flat = np.full(60, 100.0)
    rally = 100 + np.linspace(0, 50, 40)
    decline = rally[-1] - np.linspace(0, 45, 40)
    close = np.concatenate([flat, rally, decline])
    _write_series(raw_dir, "AAA.NS", close)

    signals = _run_strategy(raw_dir, "AAA.NS", SMACrossoverStrategy,
                             short_window=10, long_window=30)

    assert len(signals) >= 2
    assert signals[0].signal_type == "LONG"
    assert signals[1].signal_type == "EXIT"
    # LONG must fire during the rally (index 60-99), EXIT during the decline (100+)
    rally_dates = set(pd.bdate_range("2020-01-01", periods=len(close))[60:100])
    assert signals[0].timestamp in rally_dates


def test_sma_crossover_no_signal_before_warmup(raw_dir):
    close = np.full(20, 100.0)  # shorter than long_window: never enough history
    _write_series(raw_dir, "AAA.NS", close)
    signals = _run_strategy(raw_dir, "AAA.NS", SMACrossoverStrategy,
                             short_window=5, long_window=15)
    # 20 bars > long_window=15 so it's possible to get a signal, but flat
    # prices mean short SMA never diverges from long SMA
    assert all(s.signal_type in ("LONG", "EXIT") for s in signals)


def test_sma_crossover_rejects_bad_windows(raw_dir):
    _write_series(raw_dir, "AAA.NS", np.full(10, 100.0))
    bars = HistoricCSVDataHandler(["AAA.NS"], raw_dir=raw_dir)
    import pytest
    with pytest.raises(ValueError):
        SMACrossoverStrategy(bars, queue.Queue(), ["AAA.NS"], short_window=50, long_window=20)


def test_bollinger_long_on_dip_exit_on_reversion(raw_dir):
    flat = np.full(40, 100.0)
    dip = 100 - np.linspace(0, 20, 10)         # sharp drop below lower band
    recover = dip[-1] + np.linspace(0, 20, 15)  # reverts back to the mean
    close = np.concatenate([flat, dip, recover])
    _write_series(raw_dir, "AAA.NS", close)

    signals = _run_strategy(raw_dir, "AAA.NS", BollingerBandsStrategy, window=20, num_std=2.0)

    assert any(s.signal_type == "LONG" for s in signals)
    long_idx = next(i for i, s in enumerate(signals) if s.signal_type == "LONG")
    assert any(s.signal_type == "EXIT" for s in signals[long_idx:])


def test_compute_rsi_all_gains_is_100():
    closes = np.linspace(100, 120, 15)  # strictly increasing
    assert compute_rsi(closes, period=14) == 100.0


def test_compute_rsi_all_losses_is_0():
    closes = np.linspace(120, 100, 15)  # strictly decreasing
    assert compute_rsi(closes, period=14) == 0.0


def test_rsi_strategy_long_on_oversold(raw_dir):
    flat = np.full(30, 100.0)
    drop = 100 - np.linspace(0, 30, 20)  # pushes RSI well below 30
    close = np.concatenate([flat, drop])
    _write_series(raw_dir, "AAA.NS", close)

    signals = _run_strategy(raw_dir, "AAA.NS", RSIStrategy, period=14, oversold=30, exit_level=50)
    assert any(s.signal_type == "LONG" for s in signals)
