"""Bollinger Bands mean-reversion strategy.

Bands are an SMA +/- k standard deviations. Goes long when price closes
below the lower band (statistically oversold) and exits when price closes
back at or above the middle band (reversion to the mean).
"""

from __future__ import annotations

import queue

from backtester.data.feed import DataHandler
from backtester.event import MarketEvent, SignalEvent
from backtester.signals.base import Strategy


class BollingerBandsStrategy(Strategy):
    def __init__(self, bars: DataHandler, event_q: queue.Queue, symbols: list[str],
                 window: int = 20, num_std: float = 2.0):
        super().__init__(bars, event_q, symbols)
        self.window = window
        self.num_std = num_std

    def calculate_signals(self, event: MarketEvent) -> None:
        if event.type != "MARKET":
            return
        for s in self.symbols:
            closes = self.bars.get_latest_bars_values(s, "Close", n=self.window)
            if len(closes) < self.window:
                continue

            sma = closes.mean()
            std = closes.std(ddof=0)
            lower_band = sma - self.num_std * std
            price = closes[-1]
            dt = self.bars.get_latest_bar_datetime(s)

            if price < lower_band and self.current_position[s] == "OUT":
                self.event_q.put(SignalEvent(symbol=s, timestamp=dt, signal_type="LONG"))
                self.current_position[s] = "LONG"
            elif price >= sma and self.current_position[s] == "LONG":
                self.event_q.put(SignalEvent(symbol=s, timestamp=dt, signal_type="EXIT"))
                self.current_position[s] = "OUT"
