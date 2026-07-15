from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _make_price_path(n: int, seed: int = 0) -> np.ndarray:
    """Flat/noisy for the first 60%, a clean rally, then a clean decline.

    Gives every strategy something unambiguous to react to (an uptrend to
    go long into, a downtrend to exit out of) while the initial stretch
    exercises the "not enough history yet" warm-up path.
    """
    rng = np.random.default_rng(seed)
    flat_len = int(n * 0.5)
    rally_len = int(n * 0.25)
    decline_len = n - flat_len - rally_len

    flat = 100 + rng.normal(0, 0.3, flat_len).cumsum() * 0.05
    flat -= flat[-1] - 100  # re-anchor so the rally starts near 100
    rally = 100 + np.linspace(0, 40, rally_len)
    decline = rally[-1] - np.linspace(0, 35, decline_len)

    return np.concatenate([flat, rally, decline])


def _ohlcv_from_close(close: np.ndarray, start: str) -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=len(close))
    close = pd.Series(close, index=dates)
    return pd.DataFrame({
        "Open": close.shift(1).fillna(close.iloc[0]),
        "High": close * 1.002,
        "Low": close * 0.998,
        "Close": close,
        "Volume": 1_000_000,
    })


@pytest.fixture
def raw_dir(tmp_path):
    return tmp_path / "raw"


@pytest.fixture
def make_symbol(raw_dir):
    """Writes a synthetic OHLCV CSV for `symbol` and returns its DataFrame."""
    def _make(symbol: str, n: int = 300, seed: int = 0, start: str = "2020-01-01") -> pd.DataFrame:
        raw_dir.mkdir(parents=True, exist_ok=True)
        close = _make_price_path(n, seed=seed)
        df = _ohlcv_from_close(close, start)
        df.index.name = "Date"
        df.to_csv(raw_dir / f"{symbol.replace('.', '_')}.csv")
        return df
    return _make
