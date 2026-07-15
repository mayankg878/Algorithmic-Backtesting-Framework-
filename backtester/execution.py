"""Turns OrderEvents into FillEvents by simulating a fill against market data.

An order generated off bar T's Close cannot possibly fill at bar T's Open
(that would mean trading at a price that occurred before the information
that triggered the trade even existed). So orders are queued here and only
filled against the *next* bar's Open once the engine has advanced the data
feed — see Backtest.run in engine.py for the exact sequencing. Slippage and
Indian delivery transaction costs are applied to every fill.
"""

from __future__ import annotations

import queue
from abc import ABC, abstractmethod

from backtester import costs
from backtester.data.feed import DataHandler
from backtester.event import FillEvent, OrderEvent


class ExecutionHandler(ABC):
    @abstractmethod
    def queue_order(self, event: OrderEvent) -> None:
        raise NotImplementedError

    @abstractmethod
    def fill_pending_orders(self) -> None:
        raise NotImplementedError


class SimulatedExecutionHandler(ExecutionHandler):
    def __init__(self, bars: DataHandler, event_q: queue.Queue, slippage_bps: float = 5.0):
        self.bars = bars
        self.event_q = event_q
        self.slippage_bps = slippage_bps
        self.pending_orders: list[OrderEvent] = []

    def queue_order(self, event: OrderEvent) -> None:
        if event.type != "ORDER":
            return
        self.pending_orders.append(event)

    def fill_pending_orders(self) -> None:
        """Fill every pending order at the *current* latest bar's Open.

        Must be called right after DataHandler.update_bars() advances the
        clock, and before the strategy reacts to the new bar's Close.
        """
        orders, self.pending_orders = self.pending_orders, []
        for order in orders:
            fill_dt = self.bars.get_latest_bar_datetime(order.symbol)
            raw_price = self.bars.get_latest_bar_value(order.symbol, "Open")
            fill_price = costs.slippage(raw_price, order.direction, self.slippage_bps)
            trade_value = fill_price * order.quantity
            commission = costs.commission(trade_value, order.direction)
            slippage_cost = abs(fill_price - raw_price) * order.quantity

            self.event_q.put(FillEvent(
                timestamp=fill_dt,
                symbol=order.symbol,
                quantity=order.quantity,
                direction=order.direction,
                fill_price=fill_price,
                commission=commission,
                slippage_cost=slippage_cost,
            ))
