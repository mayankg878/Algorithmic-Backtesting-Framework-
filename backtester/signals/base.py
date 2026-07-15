"""Base class all strategies implement."""

from __future__ import annotations

import queue
from abc import ABC, abstractmethod

from backtester.data.feed import DataHandler
from backtester.event import MarketEvent


class Strategy(ABC):
    """A strategy turns bars into SignalEvents. It never sees future bars."""

    def __init__(self, bars: DataHandler, event_q: queue.Queue, symbols: list[str]):
        self.bars = bars
        self.event_q = event_q
        self.symbols = symbols
        # 'OUT' = flat, 'LONG' = holding. Long-only: matches typical retail
        # NSE equity delivery trading, where uncovered short-selling isn't
        # available to retail participants.
        self.current_position = {s: "OUT" for s in symbols}

    @abstractmethod
    def calculate_signals(self, event: MarketEvent) -> None:
        raise NotImplementedError
