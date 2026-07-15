"""The event-driven backtest loop.

Per bar, the sequence is strictly:

1. Advance the data feed by one bar (new Open/High/Low/Close/Volume known).
2. Fill any orders queued from the *previous* bar's signals, at this bar's
   Open. This is the earliest a signal generated off a prior Close could
   actually have been executed.
3. Push a MarketEvent for this bar: the Portfolio marks positions to market
   (using this bar's Close) and the Strategy looks for new signals (also
   off this bar's Close). Any resulting orders are queued for step 2 of the
   *next* iteration, never filled instantly.

This ordering is what keeps the whole simulation free of look-ahead bias.
"""

from __future__ import annotations

import queue

from backtester.data.feed import HistoricCSVDataHandler
from backtester.event import MarketEvent
from backtester.execution import SimulatedExecutionHandler
from backtester.portfolio import Portfolio


class Backtest:
    def __init__(self, symbols: list[str], strategy_cls, strategy_params: dict | None = None,
                 initial_capital: float = 1_000_000.0, position_size_pct: float = 0.10,
                 slippage_bps: float = 5.0, raw_dir=None):
        self.symbols = symbols
        self.event_q: queue.Queue = queue.Queue()

        feed_kwargs = {} if raw_dir is None else {"raw_dir": raw_dir}
        self.bars = HistoricCSVDataHandler(symbols, **feed_kwargs)
        self.strategy = strategy_cls(self.bars, self.event_q, symbols, **(strategy_params or {}))
        self.portfolio = Portfolio(self.bars, self.event_q, symbols,
                                    initial_capital=initial_capital,
                                    position_size_pct=position_size_pct)
        self.execution_handler = SimulatedExecutionHandler(self.bars, self.event_q,
                                                             slippage_bps=slippage_bps)

    def run(self):
        while True:
            ts = self.bars.update_bars()
            if ts is None:
                break

            self.execution_handler.fill_pending_orders()
            self._drain_queue()

            self.event_q.put(MarketEvent(timestamp=ts))
            self._drain_queue()

        return self.portfolio.create_equity_curve_dataframe()

    def _drain_queue(self) -> None:
        while True:
            try:
                event = self.event_q.get(block=False)
            except queue.Empty:
                break

            if event.type == "MARKET":
                self.portfolio.update_timeindex(event)
                self.strategy.calculate_signals(event)
            elif event.type == "SIGNAL":
                self.portfolio.update_signal(event)
            elif event.type == "ORDER":
                self.execution_handler.queue_order(event)
            elif event.type == "FILL":
                self.portfolio.update_fill(event)
