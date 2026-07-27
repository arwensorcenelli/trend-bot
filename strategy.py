"""
strategy.py — the trading logic. This is the part to understand cold.

THE STRATEGY (explainable on a napkin):
  1. Compute two moving averages of the close: FAST (10-day) and SLOW (50-day).
  2. When the fast average is ABOVE the slow one, the market is trending up
     -> be LONG one contract.
     When the fast average is BELOW the slow one -> be SHORT one contract.
  3. Risk control: an ATR trailing stop. ATR (Average True Range) measures
     how much the market moves in a typical day. If price moves against the
     position by 3x ATR from its best point, exit and go flat until the
     averages cross again. This caps how bad any one trade can get.

WHY IT'S BUILT THIS WAY:
  - 10/50 crossover: classic trend filter — short enough to catch moves,
    long enough to ignore day-to-day noise.
  - ATR stop instead of a fixed dollar stop: the stop automatically widens
    in volatile markets and tightens in quiet ones.
  - Signals are shifted one day forward: we only trade on information we
    had YESTERDAY, at today's open. No lookahead bias.
"""

import numpy as np
import pandas as pd

# --- Strategy settings (change these to experiment) ---
FAST = 10        # fast moving average, in days
SLOW = 50        # slow moving average, in days
ATR_LEN = 14     # lookback for the ATR volatility measure
ATR_STOP = 3.0   # exit if price moves 3 ATRs against the position


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fast_ma"] = df["Close"].rolling(FAST).mean()
    df["slow_ma"] = df["Close"].rolling(SLOW).mean()

    # ATR: average of the "true range" (largest of the day's range,
    # or the gap from yesterday's close)
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.rolling(ATR_LEN).mean()
    return df


def generate_positions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Walk through the data day by day and decide the position:
      +1 = long one contract, -1 = short one contract, 0 = flat (stopped out)
    """
    df = add_indicators(df).dropna().copy()

    trend = np.where(df["fast_ma"] > df["slow_ma"], 1, -1)

    position = np.zeros(len(df), dtype=int)
    stop = np.nan          # current trailing stop price
    extreme = np.nan       # best price seen since entering the trade

    for i in range(1, len(df)):
        close = df["Close"].iloc[i]
        atr = df["atr"].iloc[i]
        prev_pos = position[i - 1]
        want = trend[i]  # what direction the crossover says to be

        if prev_pos == 0:
            # Flat. Enter (or re-enter) only when the trend flips to a NEW
            # direction — this stops us instantly re-entering a trade we
            # were just stopped out of.
            if want != trend[i - 1] or i == 1:
                position[i] = want
                extreme = close
                stop = close - want * ATR_STOP * atr
            else:
                position[i] = 0
        else:
            if want != prev_pos:
                # Trend flipped: reverse the position
                position[i] = want
                extreme = close
                stop = close - want * ATR_STOP * atr
            else:
                # Same trend: ratchet the trailing stop, check if hit
                if prev_pos == 1:
                    extreme = max(extreme, close)
                    stop = max(stop, extreme - ATR_STOP * atr)
                    position[i] = 0 if close <= stop else 1
                else:
                    extreme = min(extreme, close)
                    stop = min(stop, extreme + ATR_STOP * atr)
                    position[i] = 0 if close >= stop else -1

    df["position"] = position
    # CRITICAL: trade on yesterday's signal. Today's position can only be
    # based on data available through yesterday's close.
    df["position"] = df["position"].shift(1).fillna(0).astype(int)
    return df
