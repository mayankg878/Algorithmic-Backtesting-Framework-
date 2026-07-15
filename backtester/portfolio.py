"""Tracks cash, positions, and mark-to-market equity as events arrive.

Position sizing is a fixed fraction of *current* total equity per symbol
(``position_size_pct``), which lets several signals be held concurrently
(e.g. 10% sizing supports up to 10 simultaneous positions) without ever
over-committing cash.
"""

from __future__ import annotations

import math
import queue
from dataclasses import dataclass

import pandas as pd

from backtester.data.feed import DataHandler
from backtester.event import FillEvent, MarketEvent, OrderEvent, SignalEvent


@dataclass
class Trade:
    symbol: str
    entry_time: object
    entry_price: float
    exit_time: object = None
    exit_price: float = None
    quantity: int = 0
    entry_commission: float = 0.0
    exit_commission: float = 0.0

    @property
    def pnl(self) -> float:
        if self.exit_price is None:
            return 0.0
        gross = (self.exit_price - self.entry_price) * self.quantity
        return gross - self.entry_commission - self.exit_commission


class Portfolio:
    def __init__(self, bars: DataHandler, event_q: queue.Queue, symbols: list[str],
                 initial_capital: float = 1_000_000.0, position_size_pct: float = 0.10):
        self.bars = bars
        self.event_q = event_q
        self.symbols = symbols
        self.initial_capital = initial_capital
        self.position_size_pct = position_size_pct

        self.cash = initial_capital
        self.positions: dict[str, int] = {s: 0 for s in symbols}
        self.open_trades: dict[str, Trade] = {}
        self.closed_trades: list[Trade] = []

        self.equity_curve: list[dict] = []

    # -- event handlers -------------------------------------------------

    def update_timeindex(self, event: MarketEvent) -> None:
        """Mark all open positions to market and record one equity-curve row."""
        holdings_value = 0.0
        for s in self.symbols:
            qty = self.positions[s]
            if qty:
                price = self.bars.get_latest_bar_value(s, "Close")
                holdings_value += qty * price

        total = self.cash + holdings_value
        self.equity_curve.append({
            "timestamp": event.timestamp,
            "cash": self.cash,
            "holdings_value": holdings_value,
            "total": total,
        })

    def update_signal(self, event: SignalEvent) -> None:
        if event.type != "SIGNAL":
            return

        if event.signal_type == "LONG":
            self._open_position(event)
        elif event.signal_type == "EXIT":
            self._close_position(event)

    def update_fill(self, event: FillEvent) -> None:
        if event.type != "FILL":
            return

        if event.direction == "BUY":
            self.positions[event.symbol] += event.quantity
            self.cash -= event.fill_price * event.quantity + event.commission
            trade = self.open_trades[event.symbol]
            trade.entry_price = event.fill_price
            trade.entry_commission = event.commission
        else:  # SELL
            self.positions[event.symbol] -= event.quantity
            self.cash += event.fill_price * event.quantity - event.commission
            trade = self.open_trades.pop(event.symbol)
            trade.exit_time = event.timestamp
            trade.exit_price = event.fill_price
            trade.exit_commission = event.commission
            self.closed_trades.append(trade)

    # -- sizing -----------------------------------------------------------

    def _open_position(self, event: SignalEvent) -> None:
        if self.positions[event.symbol] != 0 or event.symbol in self.open_trades:
            return  # already have a position; long-only, one position at a time per symbol

        total_equity = self._current_total_equity()
        price = self.bars.get_latest_bar_value(event.symbol, "Close")
        # Size off yesterday's close but the order only fills at tomorrow's
        # open, so hold back a small buffer for slippage/overnight gaps
        # rather than sizing to the exact last dollar of available cash.
        target_value = total_equity * self.position_size_pct
        quantity = math.floor(min(target_value, self.cash) * 0.98 / price)
        if quantity <= 0:
            return

        self.open_trades[event.symbol] = Trade(
            symbol=event.symbol, entry_time=event.timestamp,
            entry_price=price, quantity=quantity,
        )
        self.event_q.put(OrderEvent(symbol=event.symbol, order_type="MKT",
                                     quantity=quantity, direction="BUY"))

    def _close_position(self, event: SignalEvent) -> None:
        qty = self.positions[event.symbol]
        if qty <= 0:
            self.open_trades.pop(event.symbol, None)
            return
        self.event_q.put(OrderEvent(symbol=event.symbol, order_type="MKT",
                                     quantity=qty, direction="SELL"))

    def _current_total_equity(self) -> float:
        if not self.equity_curve:
            return self.initial_capital
        return self.equity_curve[-1]["total"]

    # -- output -------------------------------------------------------

    def create_equity_curve_dataframe(self) -> pd.DataFrame:
        curve = pd.DataFrame(self.equity_curve).set_index("timestamp")
        curve["returns"] = curve["total"].pct_change().fillna(0.0)
        curve["equity_curve"] = (1.0 + curve["returns"]).cumprod()
        return curve
