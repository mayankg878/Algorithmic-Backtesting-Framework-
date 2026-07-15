"""Historic data feed that streams bars to the event queue one at a time.

This is deliberately built so that swapping in a live feed later would not
require changing Strategy/Portfolio code: both implement the same
``DataHandler`` interface and only ever expose bars up to "now" so that
strategies cannot see future data (no look-ahead bias).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.loader import DEFAULT_RAW_DIR, load_symbol

Bar = namedtuple("Bar", ["Index", "Open", "High", "Low", "Close", "Volume"])


class DataHandler(ABC):
    """Interface for obtaining historical/live market data, bar by bar."""

    @abstractmethod
    def get_latest_bars(self, symbol: str, n: int = 1) -> list[tuple]:
        raise NotImplementedError

    @abstractmethod
    def get_latest_bar_datetime(self, symbol: str):
        raise NotImplementedError

    @abstractmethod
    def get_latest_bar_value(self, symbol: str, val_type: str) -> float:
        raise NotImplementedError

    @abstractmethod
    def get_latest_bars_values(self, symbol: str, val_type: str, n: int = 1) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def update_bars(self) -> None:
        raise NotImplementedError


class HistoricCSVDataHandler(DataHandler):
    """Streams cached NSE CSV data bar-by-bar into the event queue.

    All symbols are re-indexed onto the union of their trading dates
    (``comb_index``) so a single global clock drives the whole portfolio.
    A single pointer walks ``comb_index`` one date at a time; each symbol
    only gets a new bar appended on dates it actually has a (forward-filled)
    price for, so a symbol that IPO'd partway through the window is simply
    absent from the feed until its listing date instead of desyncing
    everyone else's calendar.

    Note this class only *reads* data — it deliberately knows nothing about
    the event queue. The Backtest engine decides when to turn an advanced
    bar into a MarketEvent, which keeps order-fill timing (next bar's Open)
    explicit and easy to reason about instead of implicit in this class.
    """

    def __init__(self, symbols: list[str], raw_dir: Path = DEFAULT_RAW_DIR):
        self.symbols = symbols
        self.raw_dir = raw_dir

        self.symbol_data: dict[str, pd.DataFrame] = {}
        self.latest_symbol_data: dict[str, list[Bar]] = {s: [] for s in symbols}
        self.continue_backtest = True

        self.comb_index = self._load_and_align()
        self._pointer = 0

    def _load_and_align(self) -> pd.DatetimeIndex:
        raw = {s: load_symbol(s, self.raw_dir) for s in self.symbols}

        comb_index = None
        for df in raw.values():
            comb_index = df.index if comb_index is None else comb_index.union(df.index)
        comb_index = comb_index.sort_values()

        for s, df in raw.items():
            last_valid_date = df.index.max()
            df = df.reindex(comb_index)
            df["Volume"] = df["Volume"].fillna(0)
            df[["Open", "High", "Low", "Close"]] = df[["Open", "High", "Low", "Close"]].ffill()
            # Only forward-fill gaps *within* the symbol's own real trading
            # range (e.g. a symbol-specific holiday other symbols didn't
            # share). Undo any fill that crept past its last real date, so
            # a symbol that stops reporting doesn't phantom-trade forever
            # at a stale price just because other symbols' history is longer.
            df.loc[df.index > last_valid_date, ["Open", "High", "Low", "Close", "Volume"]] = np.nan
            self.symbol_data[s] = df

        return comb_index

    def get_latest_bars(self, symbol: str, n: int = 1) -> list[Bar]:
        bars = self.latest_symbol_data[symbol]
        return bars[-n:]

    def get_latest_bar_datetime(self, symbol: str):
        return self.latest_symbol_data[symbol][-1].Index

    def get_latest_bar_value(self, symbol: str, val_type: str) -> float:
        return getattr(self.latest_symbol_data[symbol][-1], val_type)

    def get_latest_bars_values(self, symbol: str, val_type: str, n: int = 1) -> np.ndarray:
        bars = self.get_latest_bars(symbol, n)
        return np.array([getattr(b, val_type) for b in bars])

    def update_bars(self):
        """Advance the shared clock by one date. Returns the new timestamp,
        or None (and sets continue_backtest = False) once data is exhausted.
        """
        if self._pointer >= len(self.comb_index):
            self.continue_backtest = False
            return None

        ts = self.comb_index[self._pointer]
        self._pointer += 1

        for s in self.symbols:
            row = self.symbol_data[s].loc[ts]
            if pd.isna(row["Close"]):
                continue  # not yet listed on this date
            self.latest_symbol_data[s].append(Bar(
                Index=ts, Open=row["Open"], High=row["High"],
                Low=row["Low"], Close=row["Close"], Volume=row["Volume"],
            ))

        return ts
