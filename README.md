# QuantFolio 📈 — Portfolio Optimisation, Strategy Backtesting & Risk Analytics

A quantitative finance toolkit built as a 3rd-year B.Tech project. It covers the three
pillars of quant work on a 6-stock Indian large-cap style universe (INFY, TCS,
HDFCBANK, RELIANCE, TATAMOTORS, SUNPHARMA):

1. **Portfolio optimisation** — Markowitz mean-variance via Monte Carlo (20,000 portfolios)
2. **Strategy backtesting** — SMA 50/200 crossover & RSI mean-reversion vs buy-and-hold,
   with 10 bps transaction costs
3. **Risk analytics** — historical & parametric VaR, CVaR, and 5,000-path Monte Carlo
   simulation of 1-year portfolio outcomes

Prices are generated offline with **correlated Geometric Brownian Motion** (sector-style
correlation matrix, Cholesky decomposition) so the repo runs with zero API keys.
Swapping in real data via `yfinance` requires changing only `data_loader.py`.

## Sample Results

### Max-Sharpe portfolio (vs equal weight)

| Portfolio      | Return p.a. | Volatility | Sharpe |
|----------------|-------------|------------|--------|
| **Max Sharpe** | 19.6%       | 18.4%      | **0.71** |
| Min Volatility | 14.6%       | 15.9%      | 0.51   |
| Equal Weight   | 13.9%       | 17.2%      | 0.43   |

### Risk metrics (max-Sharpe portfolio, 1-day horizon)

| Level | Historical VaR | Parametric VaR | CVaR  |
|-------|----------------|----------------|-------|
| 95%   | 1.85%          | 1.82%          | 2.32% |
| 99%   | 2.53%          | 2.61%          | 2.90% |

Monte Carlo (5,000 sims, 1 year): median outcome **1.22×**, 5th percentile 0.89×,
probability of loss ≈ 14.5%.

### Backtests

Full per-ticker metrics (CAGR, Sharpe, max drawdown, win rate, trade count) are written
to `results/backtest_metrics.csv`. A key takeaway visible in the results: after
transaction costs, simple technical strategies rarely beat buy-and-hold on trending
GBM-like series — but they consistently **cut max drawdown** (e.g. RSI mean-reversion
on HDFCBANK: −6.6% DD vs −22.9% for buy-and-hold).

Plots saved to `results/`: `efficient_frontier.png`, `equity_curves.png`, `monte_carlo.png`.

## Project Structure

```
quantfolio/
├── src/
│   ├── data_loader.py   # correlated GBM price generator (offline data)
│   ├── portfolio.py     # Monte Carlo mean-variance optimisation + frontier
│   ├── backtest.py      # SMA crossover & RSI strategies vs buy-and-hold
│   └── risk.py          # VaR / CVaR / Monte Carlo risk simulation
├── data/                # generated prices.csv
├── results/             # plots + metrics csv
└── requirements.txt
```

## How to Run

```bash
pip install -r requirements.txt
python src/portfolio.py    # efficient frontier + optimal weights
python src/backtest.py     # strategy backtests + metrics csv
python src/risk.py         # VaR/CVaR + Monte Carlo paths
```

## Concepts Used

Modern portfolio theory, Sharpe ratio, efficient frontier, Cholesky decomposition for
correlated returns, geometric Brownian motion, technical indicators (SMA, RSI),
transaction-cost modelling, Value-at-Risk / Conditional VaR, Monte Carlo simulation.

## Future Work

- Real market data via `yfinance` / NSE bhavcopy
- Convex optimisation (cvxpy) instead of random search for the exact frontier
- Walk-forward optimisation and parameter sensitivity analysis
- Fama-French factor attribution

## Disclaimer

Educational project only — not investment advice.

## License

MIT
