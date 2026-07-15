import queue

import pytest

from backtester.event import FillEvent, MarketEvent, SignalEvent
from backtester.portfolio import Portfolio


class FakeBars:
    """Minimal stand-in for DataHandler: lets tests set prices directly."""

    def __init__(self, prices: dict[str, float]):
        self.prices = prices

    def get_latest_bar_value(self, symbol, val_type):
        assert val_type == "Close"
        return self.prices[symbol]

    def get_latest_bar_datetime(self, symbol):
        return "2020-01-01"


def make_portfolio(prices, **kwargs):
    bars = FakeBars(prices)
    q = queue.Queue()
    symbols = list(prices.keys())
    portfolio = Portfolio(bars, q, symbols, **kwargs)
    return portfolio, q, bars


def test_long_signal_sizes_position_within_cash():
    portfolio, q, bars = make_portfolio({"AAA.NS": 100.0}, initial_capital=100_000,
                                         position_size_pct=0.10)
    portfolio.update_signal(SignalEvent(symbol="AAA.NS", timestamp="t0", signal_type="LONG"))

    order = q.get()
    assert order.type == "ORDER"
    assert order.direction == "BUY"
    # 10% of 100,000 = 10,000, minus 2% buffer, / price 100 = ~98 shares
    assert order.quantity == 98


def test_long_signal_ignored_if_already_in_open_trade():
    portfolio, q, bars = make_portfolio({"AAA.NS": 100.0}, initial_capital=100_000)
    portfolio.update_signal(SignalEvent(symbol="AAA.NS", timestamp="t0", signal_type="LONG"))
    q.get()  # drain the order
    portfolio.update_signal(SignalEvent(symbol="AAA.NS", timestamp="t1", signal_type="LONG"))
    assert q.empty()  # no duplicate order while a trade is already open


def test_fill_buy_updates_cash_and_position():
    portfolio, q, bars = make_portfolio({"AAA.NS": 100.0}, initial_capital=100_000)
    portfolio.update_signal(SignalEvent(symbol="AAA.NS", timestamp="t0", signal_type="LONG"))
    order = q.get()

    fill = FillEvent(timestamp="t1", symbol="AAA.NS", quantity=order.quantity,
                      direction="BUY", fill_price=101.0, commission=15.0, slippage_cost=5.0)
    portfolio.update_fill(fill)

    assert portfolio.positions["AAA.NS"] == order.quantity
    expected_cash = 100_000 - (101.0 * order.quantity + 15.0)
    assert portfolio.cash == pytest.approx(expected_cash)
    assert "AAA.NS" in portfolio.open_trades


def test_exit_signal_and_fill_closes_trade_and_records_pnl():
    portfolio, q, bars = make_portfolio({"AAA.NS": 100.0}, initial_capital=100_000)
    portfolio.update_signal(SignalEvent(symbol="AAA.NS", timestamp="t0", signal_type="LONG"))
    order = q.get()
    portfolio.update_fill(FillEvent(timestamp="t1", symbol="AAA.NS", quantity=order.quantity,
                                     direction="BUY", fill_price=100.0, commission=10.0,
                                     slippage_cost=0.0))

    bars.prices["AAA.NS"] = 120.0
    portfolio.update_signal(SignalEvent(symbol="AAA.NS", timestamp="t2", signal_type="EXIT"))
    sell_order = q.get()
    assert sell_order.direction == "SELL"
    assert sell_order.quantity == order.quantity

    portfolio.update_fill(FillEvent(timestamp="t3", symbol="AAA.NS", quantity=sell_order.quantity,
                                     direction="SELL", fill_price=120.0, commission=12.0,
                                     slippage_cost=0.0))

    assert portfolio.positions["AAA.NS"] == 0
    assert "AAA.NS" not in portfolio.open_trades
    assert len(portfolio.closed_trades) == 1
    trade = portfolio.closed_trades[0]
    expected_pnl = (120.0 - 100.0) * order.quantity - 10.0 - 12.0
    assert trade.pnl == pytest.approx(expected_pnl)


def test_exit_signal_with_no_position_is_noop():
    portfolio, q, bars = make_portfolio({"AAA.NS": 100.0}, initial_capital=100_000)
    portfolio.update_signal(SignalEvent(symbol="AAA.NS", timestamp="t0", signal_type="EXIT"))
    assert q.empty()


def test_update_timeindex_marks_to_market():
    portfolio, q, bars = make_portfolio({"AAA.NS": 100.0}, initial_capital=100_000)
    portfolio.update_signal(SignalEvent(symbol="AAA.NS", timestamp="t0", signal_type="LONG"))
    order = q.get()
    portfolio.update_fill(FillEvent(timestamp="t1", symbol="AAA.NS", quantity=order.quantity,
                                     direction="BUY", fill_price=100.0, commission=0.0,
                                     slippage_cost=0.0))

    bars.prices["AAA.NS"] = 110.0
    portfolio.update_timeindex(MarketEvent(timestamp="t2"))

    row = portfolio.equity_curve[-1]
    expected_holdings = order.quantity * 110.0
    assert row["holdings_value"] == pytest.approx(expected_holdings)
    assert row["total"] == pytest.approx(portfolio.cash + expected_holdings)


def test_position_sizing_never_overdraws_cash_across_many_symbols():
    prices = {f"SYM{i}.NS": 100.0 for i in range(20)}
    portfolio, q, bars = make_portfolio(prices, initial_capital=100_000, position_size_pct=0.20)

    for sym in prices:
        portfolio.update_signal(SignalEvent(symbol=sym, timestamp="t0", signal_type="LONG"))
        if q.empty():
            continue
        order = q.get()
        fill = FillEvent(timestamp="t1", symbol=sym, quantity=order.quantity, direction="BUY",
                          fill_price=100.0, commission=10.0, slippage_cost=0.0)
        portfolio.update_fill(fill)
        assert portfolio.cash >= 0
