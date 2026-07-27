"""
data.py — gets price data for the strategy.

Two modes:
  1. get_data("ES=F")  -> downloads real daily futures data from Yahoo Finance
  2. make_demo_data()  -> generates fake-but-realistic data so you can test
                          the code without an internet connection

Yahoo continuous futures symbols you can use:
  ES=F  S&P 500 e-mini      NQ=F  Nasdaq e-mini
  GC=F  Gold                CL=F  Crude oil
  YM=F  Dow e-mini          RTY=F Russell 2000 e-mini
"""

import numpy as np
import pandas as pd


def get_data(symbol: str = "ES=F", start: str = "2015-01-01") -> pd.DataFrame:
    """Download daily OHLC data from Yahoo Finance."""
    import yfinance as yf  # imported here so demo mode works without it

    df = yf.download(symbol, start=start, auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):  # yfinance sometimes nests columns
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    return df


def make_demo_data(days: int = 2500, seed: int = 42) -> pd.DataFrame:
    """
    Build synthetic price data with trending and choppy regimes,
    so the backtest can be tested offline. NOT real market data.
    """
    rng = np.random.default_rng(seed)

    # Alternate between trending regimes (drift) and choppy ones (no drift)
    prices = [4000.0]
    regime_days_left = 0
    drift = 0.0
    for _ in range(days - 1):
        if regime_days_left == 0:
            regime_days_left = rng.integers(40, 120)
            drift = rng.choice([0.0006, -0.0004, 0.0])  # up / down / sideways
        regime_days_left -= 1
        ret = drift + rng.normal(0, 0.011)  # ~1.1% daily vol, similar to ES
        prices.append(prices[-1] * (1 + ret))

    close = np.array(prices)
    # Build plausible OHLC around the closes
    spread = np.abs(rng.normal(0, 0.004, days)) * close
    high = np.maximum(close, np.roll(close, 1)) + spread
    low = np.minimum(close, np.roll(close, 1)) - spread
    open_ = np.roll(close, 1) + rng.normal(0, 0.001, days) * close
    open_[0], high[0], low[0] = close[0], close[0] * 1.003, close[0] * 0.997

    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close}, index=idx
    ).round(2)
