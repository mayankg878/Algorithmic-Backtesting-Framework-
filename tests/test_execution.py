import queue

from backtester.event import OrderEvent
from backtester.execution import SimulatedExecutionHandler


class FakeBars:
    def __init__(self, opens: dict[str, float]):
        self.opens = opens

    def get_latest_bar_datetime(self, symbol):
        return "t1"

    def get_latest_bar_value(self, symbol, val_type):
        assert val_type == "Open"
        return self.opens[symbol]


def test_order_not_filled_until_fill_pending_orders_called():
    bars = FakeBars({"AAA.NS": 100.0})
    q = queue.Queue()
    handler = SimulatedExecutionHandler(bars, q, slippage_bps=0.0)

    handler.queue_order(OrderEvent(symbol="AAA.NS", order_type="MKT", quantity=10, direction="BUY"))
    assert q.empty()  # queuing the order must not fill it immediately


def test_fill_uses_current_latest_bar_open_with_slippage():
    bars = FakeBars({"AAA.NS": 100.0})
    q = queue.Queue()
    handler = SimulatedExecutionHandler(bars, q, slippage_bps=10.0)  # 0.1%

    handler.queue_order(OrderEvent(symbol="AAA.NS", order_type="MKT", quantity=10, direction="BUY"))
    handler.fill_pending_orders()

    fill = q.get()
    assert fill.type == "FILL"
    assert fill.fill_price == 100.0 * 1.001
    assert fill.commission > 0
    assert handler.pending_orders == []  # cleared after filling


def test_sell_fill_price_below_raw_price():
    bars = FakeBars({"AAA.NS": 100.0})
    q = queue.Queue()
    handler = SimulatedExecutionHandler(bars, q, slippage_bps=10.0)

    handler.queue_order(OrderEvent(symbol="AAA.NS", order_type="MKT", quantity=5, direction="SELL"))
    handler.fill_pending_orders()

    fill = q.get()
    assert fill.fill_price < 100.0


def test_fill_pending_orders_uses_the_bar_available_at_call_time():
    """Simulates the engine's real sequencing: an order queued off bar T's
    close must fill using bar T+1's open, which is whatever FakeBars
    reports at the moment fill_pending_orders() runs -- not bar T's open."""
    bars = FakeBars({"AAA.NS": 100.0})
    q = queue.Queue()
    handler = SimulatedExecutionHandler(bars, q, slippage_bps=0.0)

    handler.queue_order(OrderEvent(symbol="AAA.NS", order_type="MKT", quantity=1, direction="BUY"))
    bars.opens["AAA.NS"] = 105.0  # the "next bar" opens higher
    handler.fill_pending_orders()

    fill = q.get()
    assert fill.fill_price == 105.0
