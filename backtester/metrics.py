"""Performance statistics computed off a portfolio equity curve / trade log.

Sharpe/Sortino default to a ~6.5% annual risk-free rate, roughly the
long-run RBI repo rate / 10-year G-Sec yield used as the Indian risk-free
proxy. 252 trading days/year is used throughout (NSE trading calendar).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def sharpe_ratio(daily_returns: pd.Series, risk_free_annual: float = 0.065,
                  periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    rf_per_period = (1 + risk_free_annual) ** (1 / periods_per_year) - 1
    excess = daily_returns - rf_per_period
    std = excess.std(ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0
    return float(np.sqrt(periods_per_year) * excess.mean() / std)


def sortino_ratio(daily_returns: pd.Series, risk_free_annual: float = 0.065,
                   periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    rf_per_period = (1 + risk_free_annual) ** (1 / periods_per_year) - 1
    excess = daily_returns - rf_per_period
    downside = excess[excess < 0]
    downside_std = downside.std(ddof=1)
    if not downside_std or np.isnan(downside_std):
        return 0.0
    return float(np.sqrt(periods_per_year) * excess.mean() / downside_std)


def max_drawdown(equity_curve: pd.Series) -> float:
    """Largest peak-to-trough decline, returned as a positive fraction."""
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    return float(-drawdown.min())


def cagr(equity_curve: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    n_periods = len(equity_curve)
    if n_periods < 2:
        return 0.0
    total_return = equity_curve.iloc[-1] / equity_curve.iloc[0]
    years = n_periods / periods_per_year
    if years <= 0:
        return 0.0
    return float(total_return ** (1 / years) - 1)


def annualized_volatility(daily_returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    return float(daily_returns.std(ddof=1) * np.sqrt(periods_per_year))


def calmar_ratio(equity_curve: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    mdd = max_drawdown(equity_curve)
    if mdd == 0:
        return 0.0
    return float(cagr(equity_curve, periods_per_year) / mdd)


def trade_stats(closed_trades: list) -> dict:
    """Win rate / profit factor / average P&L off a Portfolio's closed trades."""
    if not closed_trades:
        return {
            "num_trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
            "avg_pnl": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
        }

    pnls = np.array([t.pnl for t in closed_trades])
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    gross_profit = wins.sum()
    gross_loss = -losses.sum()

    return {
        "num_trades": len(pnls),
        "win_rate": float(len(wins) / len(pnls)),
        "profit_factor": float(gross_profit / gross_loss) if gross_loss > 0 else float("inf"),
        "avg_pnl": float(pnls.mean()),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
    }


def summary_stats(equity_curve_df: pd.DataFrame, closed_trades: list,
                   risk_free_annual: float = 0.065) -> dict:
    equity = equity_curve_df["equity_curve"]
    returns = equity_curve_df["returns"]

    stats = {
        "total_return_pct": float((equity.iloc[-1] - 1.0) * 100),
        "cagr_pct": cagr(equity) * 100,
        "annual_volatility_pct": annualized_volatility(returns) * 100,
        "sharpe_ratio": sharpe_ratio(returns, risk_free_annual),
        "sortino_ratio": sortino_ratio(returns, risk_free_annual),
        "max_drawdown_pct": max_drawdown(equity) * 100,
        "calmar_ratio": calmar_ratio(equity),
    }
    stats.update(trade_stats(closed_trades))
    return stats
