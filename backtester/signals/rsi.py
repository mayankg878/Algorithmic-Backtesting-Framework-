"""RSI (Relative Strength Index) mean-reversion strategy.

Wilder's RSI on a rolling window of closes. Goes long when RSI drops below
the oversold threshold and exits once it recovers above the exit threshold.
"""

from __future__ import annotations

import queue

import numpy as np

from backtester.data.feed import DataHandler
from backtester.event import MarketEvent, SignalEvent
from backtester.signals.base import Strategy


def compute_rsi(closes: np.ndarray, period: int) -> float:
    """Wilder's RSI over the last `period` price changes in `closes`."""
    deltas = np.diff(closes[-(period + 1):])
    gains = np.clip(deltas, 0, None)
    losses = np.clip(-deltas, 0, None)
    avg_gain = gains.mean()
    avg_loss = losses.mean()
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


class RSIStrategy(Strategy):
    def __init__(self, bars: DataHandler, event_q: queue.Queue, symbols: list[str],
                 period: int = 14, oversold: float = 30.0, exit_level: float = 50.0):
        super().__init__(bars, event_q, symbols)
        self.period = period
        self.oversold = oversold
        self.exit_level = exit_level

    def calculate_signals(self, event: MarketEvent) -> None:
        if event.type != "MARKET":
            return
        for s in self.symbols:
            closes = self.bars.get_latest_bars_values(s, "Close", n=self.period + 1)
            if len(closes) < self.period + 1:
                continue

            rsi = compute_rsi(closes, self.period)
            dt = self.bars.get_latest_bar_datetime(s)

            if rsi < self.oversold and self.current_position[s] == "OUT":
                self.event_q.put(SignalEvent(symbol=s, timestamp=dt, signal_type="LONG"))
                self.current_position[s] = "LONG"
            elif rsi > self.exit_level and self.current_position[s] == "LONG":
                self.event_q.put(SignalEvent(symbol=s, timestamp=dt, signal_type="EXIT"))
                self.current_position[s] = "OUT"
