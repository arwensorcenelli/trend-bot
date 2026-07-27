# Trend-Following Futures Backtest

A momentum trading system for equity index futures, built in Python.
It trades one contract, long or short, based on a moving-average trend
signal, with an ATR-based trailing stop for risk control.

## The strategy in one paragraph

Compute a 10-day and a 50-day moving average of the closing price. When
the 10-day is above the 50-day, the market is in an uptrend — hold one
long contract. When it's below, hold one short contract. If price moves
against the position by 3x the Average True Range (a measure of typical
daily movement), exit and stay flat until the trend signals a fresh
direction. Signals are always acted on the *next* day, so the backtest
never uses information it wouldn't have had in real time.

## Setup

```
pip install pandas numpy matplotlib yfinance
```

## Run it

```
python backtest.py --demo             # synthetic data, no internet needed
python backtest.py                    # real S&P 500 futures (ES=F)
python backtest.py --symbol GC=F      # gold, or NQ=F, CL=F, YM=F, RTY=F
```

Outputs: performance stats in the terminal, `equity_curve.png`,
and `trades.csv` (every trade with dates, direction, and P&L).

## Files

- `strategy.py` — the trading rules (moving averages, ATR stop). Start here.
- `backtest.py` — simulates the strategy with commissions and slippage,
  computes Sharpe ratio, max drawdown, win rate.
- `data.py` — downloads real data from Yahoo Finance, or generates
  synthetic data for offline testing.

## Assumptions

- 1 micro contract (MES, $5/point), $25,000 starting capital
- $1.25 commission per side + 1 tick of slippage per trade
- Daily bars; fills at the close

## What I learned building this

Trend-following wins by losing often and small, and winning rarely but
big — the win rate is typically under 50%, and the edge comes from the
average win being much larger than the average loss. The ATR stop is
what enforces that asymmetry.

**Disclaimer:** educational project. Backtested performance does not
predict future results, and this is not investment advice.
