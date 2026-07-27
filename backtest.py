"""
backtest.py — runs the strategy over historical data and reports results.

Usage:
  python backtest.py --demo            # synthetic data, works offline
  python backtest.py                   # real ES futures data (needs internet)
  python backtest.py --symbol NQ=F     # a different futures market

Outputs:
  - performance stats printed to the terminal
  - equity_curve.png  (account value over time)
  - trades.csv        (every trade the strategy took)
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import get_data, make_demo_data
from strategy import generate_positions

# --- Account / cost assumptions (edit to match your setup) ---
START_CAPITAL = 25_000   # e.g., a 25K funded-account evaluation
POINT_VALUE = 5.0        # $ per point: MES micro = $5 (full ES = $50)
COMMISSION = 1.25        # $ per side per contract (typical micro all-in)
SLIPPAGE_PTS = 0.25      # assume we lose a tick to slippage on each trade


def run_backtest(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = generate_positions(df)

    # Daily P&L in dollars: position * daily price change * $ per point
    price_change = df["Close"].diff().fillna(0)
    df["pnl"] = df["position"] * price_change * POINT_VALUE

    # Charge costs whenever the position changes (entries, exits, reversals)
    trades_made = df["position"].diff().abs().fillna(0)
    df["pnl"] -= trades_made * (COMMISSION + SLIPPAGE_PTS * POINT_VALUE)

    df["equity"] = START_CAPITAL + df["pnl"].cumsum()

    # Build a per-trade log
    trades = []
    entry_idx = None
    direction = 0
    for i in range(len(df)):
        pos = df["position"].iloc[i]
        if pos != direction:
            if direction != 0 and entry_idx is not None:
                seg = df.iloc[entry_idx:i]
                trades.append(
                    {
                        "entry_date": df.index[entry_idx].date(),
                        "exit_date": df.index[i].date(),
                        "direction": "LONG" if direction == 1 else "SHORT",
                        "days_held": i - entry_idx,
                        "pnl": round(seg["pnl"].sum(), 2),
                    }
                )
            entry_idx = i if pos != 0 else None
            direction = pos
    trades = pd.DataFrame(trades)
    return df, trades


def print_stats(df: pd.DataFrame, trades: pd.DataFrame) -> None:
    equity = df["equity"]
    total_pnl = equity.iloc[-1] - START_CAPITAL
    years = len(df) / 252
    daily_ret = df["pnl"] / equity.shift(1).fillna(START_CAPITAL)
    sharpe = np.sqrt(252) * daily_ret.mean() / daily_ret.std() if daily_ret.std() > 0 else 0
    peak = equity.cummax()
    max_dd = (equity - peak).min()

    print("=" * 46)
    print(f"  Period            {df.index[0].date()} -> {df.index[-1].date()}")
    print(f"  Starting capital  ${START_CAPITAL:,.0f}")
    print(f"  Ending equity     ${equity.iloc[-1]:,.2f}")
    print(f"  Total P&L         ${total_pnl:,.2f}")
    print(f"  Avg P&L / year    ${total_pnl / years:,.2f}")
    print(f"  Sharpe ratio      {sharpe:.2f}")
    print(f"  Max drawdown      ${max_dd:,.2f}")
    if len(trades):
        wins = (trades["pnl"] > 0).mean()
        print(f"  Trades            {len(trades)}")
        print(f"  Win rate          {wins:.0%}")
        print(f"  Avg win           ${trades.loc[trades.pnl > 0, 'pnl'].mean():,.2f}")
        print(f"  Avg loss          ${trades.loc[trades.pnl <= 0, 'pnl'].mean():,.2f}")
    print("=" * 46)


def plot_equity(df: pd.DataFrame, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df.index, df["equity"], linewidth=1.4)
    ax.axhline(START_CAPITAL, linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_title(title)
    ax.set_ylabel("Account equity ($)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("equity_curve.png", dpi=130)
    print("Saved equity_curve.png and trades.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="use synthetic data (offline)")
    parser.add_argument("--symbol", default="ES=F", help="Yahoo futures symbol")
    parser.add_argument("--start", default="2015-01-01")
    args = parser.parse_args()

    if args.demo:
        raw = make_demo_data()
        label = "DEMO DATA (synthetic — not real market results)"
    else:
        raw = get_data(args.symbol, args.start)
        label = f"{args.symbol} — trend-following backtest"

    result, trades = run_backtest(raw)
    print_stats(result, trades)
    trades.to_csv("trades.csv", index=False)
    plot_equity(result, label)
