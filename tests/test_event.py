import pytest

from backtester.event import OrderEvent


def test_order_event_rejects_nonpositive_quantity():
    with pytest.raises(ValueError):
        OrderEvent(symbol="TCS.NS", order_type="MKT", quantity=0, direction="BUY")


def test_order_event_rejects_bad_direction():
    with pytest.raises(ValueError):
        OrderEvent(symbol="TCS.NS", order_type="MKT", quantity=10, direction="HOLD")


def test_order_event_valid():
    order = OrderEvent(symbol="TCS.NS", order_type="MKT", quantity=10, direction="BUY")
    assert order.type == "ORDER"
    assert order.quantity == 10
