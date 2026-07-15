"""Download 5 years of daily OHLCV history for a basket of liquid NSE
large-cap stocks and cache it under data/raw/.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --years 5 --force
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtester.data.loader import DEFAULT_RAW_DIR, download_universe

# 15 liquid NIFTY50 large-caps spanning banking, IT, energy, FMCG, autos
# and infra, so the momentum/mean-reversion strategies get sector spread
# rather than being a single-stock, single-regime backtest.
NSE_UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "MARUTI.NS", "ASIANPAINT.NS", "BAJFINANCE.NS",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    args = parser.parse_args()

    end = date.today()
    start = end.replace(year=end.year - args.years)

    print(f"Downloading {len(NSE_UNIVERSE)} symbols from {start} to {end} -> {args.raw_dir}")
    data = download_universe(NSE_UNIVERSE, str(start), str(end), args.raw_dir, force=args.force)
    for symbol, df in data.items():
        print(f"  {symbol:16s} {len(df):5d} rows  {df.index.min().date()} -> {df.index.max().date()}")


if __name__ == "__main__":
    main()
