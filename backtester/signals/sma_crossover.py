"""Classic dual moving-average crossover ("golden/death cross") strategy.

Goes long when the short SMA crosses above the long SMA (upward momentum),
and exits back to flat when it crosses back below. This is the textbook
trend-following / momentum strategy referenced by the project.
"""

from __future__ import annotations

import queue

from backtester.data.feed import DataHandler
from backtester.event import MarketEvent, SignalEvent
from backtester.signals.base import Strategy


class SMACrossoverStrategy(Strategy):
    def __init__(self, bars: DataHandler, event_q: queue.Queue, symbols: list[str],
                 short_window: int = 50, long_window: int = 200):
        super().__init__(bars, event_q, symbols)
        if short_window >= long_window:
            raise ValueError("short_window must be < long_window")
        self.short_window = short_window
        self.long_window = long_window

    def calculate_signals(self, event: MarketEvent) -> None:
        if event.type != "MARKET":
            return
        for s in self.symbols:
            bars = self.bars.get_latest_bars_values(s, "Close", n=self.long_window)
            if len(bars) < self.long_window:
                continue  # not enough history yet to form the long SMA

            short_sma = bars[-self.short_window:].mean()
            long_sma = bars.mean()
            dt = self.bars.get_latest_bar_datetime(s)

            if short_sma > long_sma and self.current_position[s] == "OUT":
                self.event_q.put(SignalEvent(symbol=s, timestamp=dt, signal_type="LONG"))
                self.current_position[s] = "LONG"
            elif short_sma < long_sma and self.current_position[s] == "LONG":
                self.event_q.put(SignalEvent(symbol=s, timestamp=dt, signal_type="EXIT"))
                self.current_position[s] = "OUT"
