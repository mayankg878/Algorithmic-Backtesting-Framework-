"""Downloads and caches historical NSE equity data via yfinance.

NSE tickers are addressed on Yahoo Finance with a ``.NS`` suffix (e.g.
``RELIANCE.NS``). Data is cached to CSV under ``data/raw`` so that
backtests are reproducible offline once downloaded once.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

DEFAULT_RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def _cache_path(symbol: str, raw_dir: Path) -> Path:
    return raw_dir / f"{symbol.replace('.', '_')}.csv"


def download_symbol(symbol: str, start: str, end: str, raw_dir: Path = DEFAULT_RAW_DIR,
                     retries: int = 3, pause: float = 2.0) -> pd.DataFrame:
    """Download one symbol's daily OHLCV history and cache it to CSV.

    Uses ``auto_adjust=True`` so Close is split/dividend adjusted, which is
    the correct basis for return calculations.
    """
    import yfinance as yf

    raw_dir.mkdir(parents=True, exist_ok=True)
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(
                symbol, start=start, end=end, auto_adjust=True,
                progress=False, multi_level_index=False,
            )
            if df is None or df.empty:
                raise ValueError(f"No data returned for {symbol}")
            df = df[OHLCV_COLUMNS].copy()
            df.index.name = "Date"
            df.to_csv(_cache_path(symbol, raw_dir))
            return df
        except Exception as exc:  # noqa: BLE001 - retry on any transient failure
            last_err = exc
            if attempt < retries:
                time.sleep(pause * attempt)
    raise RuntimeError(f"Failed to download {symbol} after {retries} attempts") from last_err


def load_symbol(symbol: str, raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Load a previously cached symbol from CSV."""
    path = _cache_path(symbol, raw_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"No cached data for {symbol} at {path}. Run scripts/download_data.py first."
        )
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    return df[OHLCV_COLUMNS]


def download_universe(symbols: list[str], start: str, end: str,
                       raw_dir: Path = DEFAULT_RAW_DIR, force: bool = False) -> dict[str, pd.DataFrame]:
    """Download (or load from cache) a list of NSE symbols."""
    out = {}
    for symbol in symbols:
        path = _cache_path(symbol, raw_dir)
        if path.exists() and not force:
            out[symbol] = load_symbol(symbol, raw_dir)
            continue
        out[symbol] = download_symbol(symbol, start, end, raw_dir)
    return out
