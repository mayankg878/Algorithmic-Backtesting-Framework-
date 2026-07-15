# Algorithmic Backtesting Framework

An event-driven backtesting engine for equity trading strategies, built from
scratch in Python and tested end-to-end on 5 years of real NSE (National
Stock Exchange of India) daily price data.

It implements three classic strategies — SMA crossover (momentum), Bollinger
Bands and RSI (mean-reversion) — with realistic Indian delivery-trade
transaction costs and execution slippage baked into every simulated trade.

## What "event-driven" means here

Instead of vectorizing over a whole price history at once (which makes it
very easy to accidentally leak future information into a signal), the
engine processes the market one bar at a time through four decoupled
components that only ever see data "up to now":

```
DataFeed --MarketEvent--> Strategy --SignalEvent--> Portfolio --OrderEvent--> ExecutionHandler --FillEvent--> Portfolio
```

- **DataFeed** (`backtester/data/feed.py`) streams one day's OHLCV bar at a
  time for every symbol.
- **Strategy** (`backtester/signals/`) looks at the bars revealed so far and
  emits a `LONG` or `EXIT` signal.
- **Portfolio** (`backtester/portfolio.py`) sizes the signal into an order
  (a fixed % of current equity per position) and, once filled, tracks cash,
  positions and mark-to-market equity.
- **ExecutionHandler** (`backtester/execution.py`) simulates the fill.

The same interfaces would work against a live/broker data feed with no
changes to the Strategy or Portfolio code — only the DataFeed and
ExecutionHandler would need to be swapped for real ones.

### No look-ahead bias, by construction

A signal generated off day T's closing price cannot fill at day T's own
opening price — that price occurred *before* the close that triggered the
trade. This engine queues every order and only fills it at day **T+1**'s
open, once the data feed has actually advanced. See `backtester/engine.py`
and `tests/test_engine.py::test_order_fills_at_next_bar_open_not_signal_bar_open`
for the exact mechanics and a regression test that would fail if this
ever silently regressed to same-day fills.

## Strategies

| Strategy | File | Logic |
|---|---|---|
| SMA Crossover | `signals/sma_crossover.py` | Long when the short SMA crosses above the long SMA, exit on the reverse cross. Default 50/200. |
| Bollinger Bands | `signals/bollinger_bands.py` | Long when price closes below the lower band (mean SMA − k·σ), exit when it reverts to the mean. Default 20-day, k=2. |
| RSI | `signals/rsi.py` | Long when Wilder's RSI drops below 30 (oversold), exit above 50. Default 14-day. |

All three are **long-only**: retail NSE cash-market participants can't
uncovered-short equity delivery, so the strategies never take short
positions — a signal to go short with no open position is simply ignored.

## Transaction costs & slippage

Every fill goes through `backtester/costs.py`, which approximates what an
Indian discount broker actually charges on a delivery (multi-day) trade:
STT (0.1% both legs), NSE exchange transaction charges, SEBI turnover fee,
stamp duty (buy side only), GST on brokerage + exchange charges, and a flat
DP charge on the sell leg. Slippage is a configurable basis-point haircut
(5 bps by default) applied against the trader on every fill. See the
docstring at the top of `costs.py` for the exact rates and their sourcing
caveats — these are realistic approximations for backtesting, not a
substitute for a real contract note.

## Getting started

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Download 5 years of daily OHLCV for a 15-stock NSE large-cap basket
python scripts/download_data.py

# Run a backtest
python scripts/run_backtest.py --strategy sma --plot
python scripts/run_backtest.py --strategy bollinger --symbols RELIANCE.NS TCS.NS
python scripts/run_backtest.py --strategy rsi --capital 500000 --position-size 0.15
```

Run the test suite (49 tests covering event handling, transaction costs,
data alignment, signal generation, position sizing, fill timing and
performance metrics):

```bash
pytest tests/ -q
```

## Universe

15 liquid NIFTY50 large-caps spanning banking, IT, energy, FMCG, autos and
infrastructure (`scripts/download_data.py:NSE_UNIVERSE`): RELIANCE, TCS,
INFY, HDFCBANK, ICICIBANK, HINDUNILVR, ITC, SBIN, BHARTIARTL, KOTAKBANK, LT,
AXISBANK, MARUTI, ASIANPAINT, BAJFINANCE. Data comes from Yahoo Finance
(`.NS`-suffixed tickers), split/dividend adjusted.

## Results (5-year backtest, 2021–2026, Rs 10,00,000 capital, 15-stock basket)

These are the actual, reproducible numbers this engine produces on real
data as of this writing — run `python scripts/run_backtest.py --strategy
<name>` yourself to reproduce them (numbers will drift slightly as more
recent data becomes available on re-download).

| Strategy | CAGR | Volatility | Sharpe | Max Drawdown | Win Rate | Trades |
|---|---|---|---|---|---|---|
| SMA Crossover (50/200) | 6.2% | 9.5% | 0.02 | 13.3% | 46.3% | 41 |
| Bollinger Bands (20, 2σ) | 1.7% | 7.8% | -0.55 | 14.3% | 64.2% | 282 |
| RSI (14, 30/50) | 2.4% | 7.9% | -0.46 | 12.8% | 64.4% | 295 |
| *Equal-weight buy & hold (benchmark)* | *11.3%* | *13.7%* | *0.39* | *17.1%* | – | 0 |

Sharpe/Sortino use a 6.5% annual risk-free rate (approximate long-run RBI
repo rate), 252 trading days/year.

**Honest read of these numbers:** on this real, unfiltered 5-year window —
which includes the 2022 global rate-hike correction — none of the three
strategies as implemented beat a simple buy-and-hold of the same basket on
a risk-adjusted basis, though the SMA crossover meaningfully cuts
volatility and drawdown versus buy-and-hold by sitting in cash outside
uptrends. Simple technical strategies on liquid large-caps are a genuinely
hard place to generate consistent risk-adjusted alpha once realistic costs
are included — that's the actual finding here, not a bug to be tuned away.
Treat any specific Sharpe/CAGR number you see quoted for a strategy like
this (including elsewhere) with skepticism unless it's backed by a runnable
backtest against real data, out-of-sample, with costs.

Equity curve plots (growth of Rs 1 over the backtest window):

| SMA Crossover | Bollinger Bands | RSI |
|---|---|---|
| ![SMA equity curve](results/sma_equity_curve.png) | ![Bollinger equity curve](results/bollinger_equity_curve.png) | ![RSI equity curve](results/rsi_equity_curve.png) |

## Project layout

```
backtester/
  event.py              # MarketEvent, SignalEvent, OrderEvent, FillEvent
  data/
    loader.py            # yfinance download + CSV cache
    feed.py               # bar-by-bar historic data feed
  signals/
    base.py, sma_crossover.py, bollinger_bands.py, rsi.py
  portfolio.py            # position sizing, cash/positions, equity curve
  execution.py             # simulated fills (next-bar open + slippage)
  costs.py                  # Indian delivery-trade transaction cost model
  engine.py                  # the event loop
  metrics.py                  # Sharpe, Sortino, max drawdown, CAGR, Calmar, trade stats
scripts/
  download_data.py
  run_backtest.py
tests/                          # pytest suite, 49 tests
data/raw/                        # cached CSVs (gitignored, regenerate via download_data.py)
results/                          # equity curve plots
```

## Limitations

- Daily bars only — no intraday execution modeling.
- Position sizing is a fixed % of current equity per symbol; no volatility
  targeting, correlation-aware sizing, or explicit risk parity.
- No portfolio-level stop-loss or max-drawdown circuit breaker.
- Backtested on 15 large-caps only; results won't generalize to small/mid
  caps with wider spreads and higher real-world slippage.
- Past backtested performance, on any strategy, is not indicative of
  future results.
