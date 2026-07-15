from backtester import costs


def test_commission_buy_includes_stamp_duty_not_dp_charge():
    c = costs.commission(100_000, "BUY")
    assert c > 100_000 * costs.STT_RATE  # STT plus other charges
    # Stamp duty only on buy
    assert c >= 100_000 * (costs.STT_RATE + costs.STAMP_DUTY_RATE)


def test_commission_sell_includes_dp_charge_not_stamp_duty():
    c_sell = costs.commission(100_000, "SELL")
    c_buy = costs.commission(100_000, "BUY")
    # DP charge is flat and only on sell, stamp duty is only on buy
    assert c_sell != c_buy
    assert c_sell >= costs.DP_CHARGE


def test_commission_scales_with_trade_value():
    small = costs.commission(10_000, "BUY")
    large = costs.commission(1_000_000, "BUY")
    assert large > small


def test_slippage_always_unfavorable():
    buy_price = costs.slippage(100.0, "BUY", slippage_bps=10)
    sell_price = costs.slippage(100.0, "SELL", slippage_bps=10)
    assert buy_price > 100.0   # pay more when buying
    assert sell_price < 100.0  # receive less when selling


def test_zero_slippage_bps_is_noop():
    assert costs.slippage(123.45, "BUY", slippage_bps=0) == 123.45
    assert costs.slippage(123.45, "SELL", slippage_bps=0) == 123.45
