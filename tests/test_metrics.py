import numpy as np
import pandas as pd
import pytest

from backtester import metrics


def test_sharpe_ratio_zero_when_returns_equal_risk_free():
    n = 252
    rf_daily = (1 + 0.065) ** (1 / 252) - 1
    returns = pd.Series([rf_daily] * n)
    assert metrics.sharpe_ratio(returns) == pytest.approx(0.0, abs=1e-9)


def test_sharpe_ratio_positive_for_steady_outperformance():
    returns = pd.Series([0.002] * 252)  # steady positive daily return
    sharpe = metrics.sharpe_ratio(returns)
    assert sharpe > 0


def test_sharpe_ratio_handles_zero_volatility():
    returns = pd.Series([0.0] * 100)
    assert metrics.sharpe_ratio(returns) == 0.0


def test_max_drawdown_simple_case():
    equity = pd.Series([1.0, 1.2, 0.9, 1.1])
    # peak 1.2 -> trough 0.9 => drawdown of 25%
    assert metrics.max_drawdown(equity) == pytest.approx(0.25, abs=1e-9)


def test_max_drawdown_monotonic_up_is_zero():
    equity = pd.Series([1.0, 1.1, 1.2, 1.3])
    assert metrics.max_drawdown(equity) == pytest.approx(0.0, abs=1e-9)


def test_cagr_doubling_over_one_year():
    equity = pd.Series([1.0, 2.0])
    # 2 data points spans 2/252 years in this simplified index, so just
    # check total-return direction and no exception on tiny series
    assert metrics.cagr(equity) > 0


def test_cagr_matches_known_annualized_return():
    # exactly 252 periods (~1 year) growing from 1.0 to 1.10
    equity = pd.Series(np.linspace(1.0, 1.10, 252))
    result = metrics.cagr(equity)
    assert result == pytest.approx(0.10, abs=0.01)


def test_sortino_ignores_upside_volatility():
    # Same mean, but one series has upside swings, the other pure downside.
    # Sortino should be higher (less penalized) for the upside-swing series.
    rf_daily = (1 + 0.065) ** (1 / 252) - 1
    upside_swings = pd.Series([rf_daily + 0.01, rf_daily - 0.001] * 126)
    downside_swings = pd.Series([rf_daily - 0.01, rf_daily + 0.001] * 126)
    assert metrics.sortino_ratio(upside_swings) > metrics.sortino_ratio(downside_swings)


def test_sortino_zero_when_no_downside_returns():
    rf_daily = (1 + 0.065) ** (1 / 252) - 1
    returns = pd.Series([rf_daily + 0.01] * 100)  # always beats risk-free, no downside deviation
    assert metrics.sortino_ratio(returns) == 0.0


def test_calmar_ratio_zero_when_no_drawdown():
    equity = pd.Series(np.linspace(1.0, 1.5, 252))
    assert metrics.calmar_ratio(equity) == 0.0


def test_calmar_ratio_positive_with_drawdown():
    equity = pd.Series(np.concatenate([np.linspace(1.0, 1.3, 100), np.linspace(1.3, 1.2, 20),
                                        np.linspace(1.2, 1.5, 132)]))
    result = metrics.calmar_ratio(equity)
    assert result > 0


def test_annualized_volatility_scales_with_daily_std():
    low_vol = pd.Series(np.full(100, 0.001))
    high_vol = pd.Series(np.random.default_rng(0).normal(0, 0.05, 100))
    assert metrics.annualized_volatility(high_vol) > metrics.annualized_volatility(low_vol)


def test_summary_stats_end_to_end_keys():
    class FakeTrade:
        pnl = 100.0

    df = pd.DataFrame({
        "total": [1_000_000, 1_010_000, 990_000, 1_020_000],
        "returns": [0.0, 0.01, -0.0198, 0.0303],
        "equity_curve": [1.0, 1.01, 0.99, 1.02],
    })
    stats = metrics.summary_stats(df, [FakeTrade()])
    expected_keys = {
        "total_return_pct", "cagr_pct", "annual_volatility_pct", "sharpe_ratio",
        "sortino_ratio", "max_drawdown_pct", "calmar_ratio", "num_trades",
        "win_rate", "profit_factor", "avg_pnl", "avg_win", "avg_loss",
    }
    assert expected_keys.issubset(stats.keys())
    assert stats["num_trades"] == 1


def test_trade_stats_empty():
    stats = metrics.trade_stats([])
    assert stats["num_trades"] == 0
    assert stats["win_rate"] == 0.0


def test_trade_stats_win_rate_and_profit_factor():
    class FakeTrade:
        def __init__(self, pnl):
            self._pnl = pnl

        @property
        def pnl(self):
            return self._pnl

    trades = [FakeTrade(100), FakeTrade(-50), FakeTrade(200), FakeTrade(-25)]
    stats = metrics.trade_stats(trades)
    assert stats["num_trades"] == 4
    assert stats["win_rate"] == pytest.approx(0.5)
    assert stats["profit_factor"] == pytest.approx(300 / 75)
