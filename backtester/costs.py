"""Transaction cost model for NSE cash-market delivery (CNC) trades.

Approximates the charges an Indian retail trader pays a discount broker on
a delivery (multi-day holding, as opposed to intraday) equity trade as of
the mid-2020s:

- Brokerage: 0 (most discount brokers do not charge for delivery trades).
- STT (Securities Transaction Tax): 0.1% of trade value, charged on BOTH
  the buy and the sell leg for delivery trades.
- Exchange transaction charges (NSE): ~0.00297% of trade value.
- SEBI turnover fee: ~0.0001% of trade value.
- Stamp duty: 0.015% of trade value, buy side only (rate varies by state;
  0.015% is the commonly cited flat rate under the amended stamp act).
- GST: 18% on (brokerage + exchange transaction charges).
- DP (depository participant) charges: a flat fee per scrip on the day
  shares are sold out of the demat account (CDSL/NSDL + broker markup).

These are approximations for backtesting realism, not a substitute for a
real broker's contract note — exact values vary by broker and change with
regulation. See for_me_readme.md for sourcing notes.
"""

from __future__ import annotations

STT_RATE = 0.001
EXCHANGE_TXN_RATE = 0.0000297
SEBI_TURNOVER_RATE = 0.000001
STAMP_DUTY_RATE = 0.00015
GST_RATE = 0.18
DP_CHARGE = 15.93  # flat, ~Rs 13.5 + 18% GST, charged only on the sell leg
BROKERAGE_RATE = 0.0


def commission(trade_value: float, direction: str) -> float:
    """Total statutory + broker charges for one leg of a delivery trade."""
    brokerage = BROKERAGE_RATE * trade_value
    stt = STT_RATE * trade_value
    exchange_txn = EXCHANGE_TXN_RATE * trade_value
    sebi_fee = SEBI_TURNOVER_RATE * trade_value
    gst = GST_RATE * (brokerage + exchange_txn)
    stamp_duty = STAMP_DUTY_RATE * trade_value if direction == "BUY" else 0.0
    dp_charge = DP_CHARGE if direction == "SELL" else 0.0
    return brokerage + stt + exchange_txn + sebi_fee + gst + stamp_duty + dp_charge


def slippage(price: float, direction: str, slippage_bps: float) -> float:
    """Adjust a fill price for slippage, always unfavorable to the trader."""
    factor = slippage_bps / 10_000.0
    if direction == "BUY":
        return price * (1 + factor)
    return price * (1 - factor)
