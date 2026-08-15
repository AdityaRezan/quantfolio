"""
backtest.py
Backtests two classic strategies against buy-and-hold on each ticker:

  1. SMA crossover  (50/200 golden cross, long/flat)
  2. RSI mean-reversion (buy RSI<30, exit RSI>55)

Includes transaction costs (0.1% per trade). Reports CAGR, Sharpe,
max drawdown and win rate; plots equity curves for the best ticker.

Usage:
    python src/backtest.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loader import load_prices, TICKERS

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
COST = 0.001  # 10 bps per position change


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def sma_crossover_signal(price, fast=50, slow=200):
    sig = (price.rolling(fast).mean() > price.rolling(slow).mean()).astype(int)
    return sig.shift(1).fillna(0)  # trade on next bar


def rsi_signal(price, low=30, high=55):
    r = rsi(price)
    sig = pd.Series(np.nan, index=price.index)
    sig[r < low] = 1
    sig[r > high] = 0
    return sig.ffill().fillna(0).shift(1).fillna(0)


def evaluate(price, signal):
    daily_ret = price.pct_change().fillna(0)
    trades = signal.diff().abs().fillna(0)
    strat_ret = signal * daily_ret - trades * COST
    equity = (1 + strat_ret).cumprod()

    n_years = len(price) / 252
    cagr = equity.iloc[-1] ** (1 / n_years) - 1
    sharpe = np.sqrt(252) * strat_ret.mean() / (strat_ret.std() + 1e-12)
    dd = (equity / equity.cummax() - 1).min()
    active = strat_ret[signal > 0]
    win = (active > 0).mean() if len(active) else 0.0
    return {"cagr": cagr, "sharpe": sharpe, "max_dd": dd,
            "win_rate": win, "n_trades": int(trades.sum()), "equity": equity}


def main():
    os.makedirs(RESULTS, exist_ok=True)
    prices = load_prices()

    rows = []
    equities = {}
    for t in TICKERS:
        p = prices[t]
        bh = evaluate(p, pd.Series(1.0, index=p.index))
        sma = evaluate(p, sma_crossover_signal(p))
        mr = evaluate(p, rsi_signal(p))
        equities[t] = {"Buy & Hold": bh["equity"], "SMA 50/200": sma["equity"],
                       "RSI mean-rev": mr["equity"]}
        for name, r in [("Buy&Hold", bh), ("SMA 50/200", sma), ("RSI MeanRev", mr)]:
            rows.append([t, name, r["cagr"] * 100, r["sharpe"],
                         r["max_dd"] * 100, r["win_rate"] * 100, r["n_trades"]])

    table = pd.DataFrame(rows, columns=["ticker", "strategy", "CAGR %",
                                        "Sharpe", "MaxDD %", "Win %", "Trades"])
    pd.set_option("display.float_format", "{:8.2f}".format)
    print("=" * 78)
    print("Backtest results (5y daily, 10 bps costs)")
    print("=" * 78)
    print(table.to_string(index=False))
    table.to_csv(os.path.join(RESULTS, "backtest_metrics.csv"), index=False)

    # plot equity curves for the ticker where SMA beat buy & hold the most
    sma_rows = table[table.strategy == "SMA 50/200"].set_index("ticker")
    bh_rows = table[table.strategy == "Buy&Hold"].set_index("ticker")
    best = (sma_rows["CAGR %"] - bh_rows["CAGR %"]).idxmax()

    fig, ax = plt.subplots(figsize=(12, 6))
    for name, eq in equities[best].items():
        ax.plot(eq.index, eq.values, lw=1.6, label=name)
    ax.set_yscale("log")
    ax.set_ylabel("equity (log scale, start = 1.0)")
    ax.set_title(f"Strategy Equity Curves — {best}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "equity_curves.png"), dpi=130)
    print(f"\nsaved results/equity_curves.png ({best})")
    print("saved results/backtest_metrics.csv")


if __name__ == "__main__":
    main()
