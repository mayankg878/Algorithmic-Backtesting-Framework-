import pytest

from backtester.data.feed import HistoricCSVDataHandler


def test_single_symbol_streams_in_order(make_symbol, raw_dir):
    df = make_symbol("AAA.NS", n=50)
    handler = HistoricCSVDataHandler(["AAA.NS"], raw_dir=raw_dir)

    seen_dates = []
    while True:
        ts = handler.update_bars()
        if ts is None:
            break
        seen_dates.append(ts)

    assert seen_dates == list(df.index)
    assert len(handler.latest_symbol_data["AAA.NS"]) == len(df)


def test_no_lookahead_latest_bar_matches_pointer(make_symbol, raw_dir):
    df = make_symbol("AAA.NS", n=50)
    handler = HistoricCSVDataHandler(["AAA.NS"], raw_dir=raw_dir)

    for i in range(10):
        handler.update_bars()

    latest_close = handler.get_latest_bar_value("AAA.NS", "Close")
    expected_close = df["Close"].iloc[9]
    assert latest_close == pytest.approx(expected_close)
    # Only 10 bars have been revealed so far, not the whole series
    assert len(handler.latest_symbol_data["AAA.NS"]) == 10


def test_get_latest_bars_values_window(make_symbol, raw_dir):
    make_symbol("AAA.NS", n=50)
    handler = HistoricCSVDataHandler(["AAA.NS"], raw_dir=raw_dir)
    for _ in range(20):
        handler.update_bars()

    window = handler.get_latest_bars_values("AAA.NS", "Close", n=5)
    assert len(window) == 5
    # requesting more than available just returns what exists
    all_so_far = handler.get_latest_bars_values("AAA.NS", "Close", n=1000)
    assert len(all_so_far) == 20


def test_late_ipo_symbol_does_not_desync_calendar(make_symbol, raw_dir):
    """A symbol with a shorter (later-starting) history must not shift the
    calendar dates seen by a symbol with a full history."""
    df_full = make_symbol("FULL.NS", n=60, start="2020-01-01")
    # Starts later but still ends within FULL.NS's range, so this only
    # exercises the "late listing" alignment path, not the (separately
    # expected) forward-fill-to-the-union's-end behavior for a symbol
    # whose own data happens to end early.
    df_late = make_symbol("LATE.NS", n=15, start="2020-02-15")

    handler = HistoricCSVDataHandler(["FULL.NS", "LATE.NS"], raw_dir=raw_dir)
    while handler.update_bars() is not None:
        pass

    # FULL.NS should have a bar for every date in its own file
    assert len(handler.latest_symbol_data["FULL.NS"]) == len(df_full)
    # LATE.NS only gets bars from its actual listing date onward
    assert len(handler.latest_symbol_data["LATE.NS"]) == len(df_late)

    # And the dates recorded for LATE.NS must match its real calendar,
    # not be shifted to align with FULL.NS's row *positions*.
    recorded_dates = [b.Index for b in handler.latest_symbol_data["LATE.NS"]]
    assert recorded_dates == list(df_late.index)


def test_continue_backtest_flag(make_symbol, raw_dir):
    make_symbol("AAA.NS", n=5)
    handler = HistoricCSVDataHandler(["AAA.NS"], raw_dir=raw_dir)
    assert handler.continue_backtest is True
    for _ in range(5):
        handler.update_bars()
    assert handler.continue_backtest is True  # flips only on the call that finds nothing left
    handler.update_bars()
    assert handler.continue_backtest is False
