"""Event types that flow through the backtesting engine's event queue.

The engine is event-driven: a MarketEvent triggers strategies to look at
new price data and (maybe) emit SignalEvents, the Portfolio turns signals
into OrderEvents, and the ExecutionHandler turns orders into FillEvents
that the Portfolio uses to update cash/positions. This mirrors how a live
trading system is structured, which is the point of an event-driven
design: the same strategy/portfolio code could plug into a live feed.
"""

from dataclasses import dataclass
from datetime import datetime


class Event:
    """Base class for all events. Subclasses set `type`."""

    type = None


@dataclass
class MarketEvent(Event):
    """New market data (a bar) is available."""

    timestamp: datetime
    type: str = "MARKET"


@dataclass
class SignalEvent(Event):
    """A strategy has generated a trading signal."""

    symbol: str
    timestamp: datetime
    signal_type: str  # 'LONG', 'SHORT', 'EXIT'
    strength: float = 1.0
    type: str = "SIGNAL"


@dataclass
class OrderEvent(Event):
    """The portfolio has decided to send an order to the execution handler."""

    symbol: str
    order_type: str  # 'MKT'
    quantity: int
    direction: str  # 'BUY' or 'SELL'
    type: str = "ORDER"

    def __post_init__(self):
        if self.quantity <= 0:
            raise ValueError("Order quantity must be positive")
        if self.direction not in ("BUY", "SELL"):
            raise ValueError("direction must be 'BUY' or 'SELL'")


@dataclass
class FillEvent(Event):
    """An order has been filled by the execution handler."""

    timestamp: datetime
    symbol: str
    quantity: int
    direction: str  # 'BUY' or 'SELL'
    fill_price: float
    commission: float
    slippage_cost: float
    type: str = "FILL"
