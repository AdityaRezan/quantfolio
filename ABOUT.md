# About QuantFolio

## What this project is

QuantFolio is a quantitative finance toolkit covering the three questions every investor —
from a mutual fund to an individual — faces:

1. **Allocation**: given a set of stocks, how much money goes into each? (portfolio
   optimisation)
2. **Timing**: do rule-based trading strategies actually beat simply buying and holding?
   (backtesting)
3. **Risk**: how much can I lose, and how likely is that? (VaR, CVaR, Monte Carlo)

It works on a 6-stock universe styled after Indian large-caps (INFY, TCS, HDFCBANK,
RELIANCE, TATAMOTORS, SUNPHARMA). Prices are generated offline with a statistically
realistic model so the whole repo runs with no API keys or internet; switching to real
market data only requires changing the loader.

## What each file does

### `src/data_loader.py` — correlated price generation
Generates ~5 years of daily prices using **Geometric Brownian Motion (GBM)** — the
standard stochastic model where returns are `(μ − σ²/2)dt + σ√dt·z`. The important
refinement: the six stocks are **correlated**. A hand-built correlation matrix encodes
sector structure (INFY–TCS at 0.78 since both are IT; banks/energy moderately linked;
pharma mostly independent). The **Cholesky decomposition** `L` of that matrix turns
independent random draws `z` into correlated ones via `z @ L.T`. Correlation is the
single most important input to portfolio theory — diversification only works because
assets don't move together — so generating it correctly is the core of this file.

### `src/portfolio.py` — Markowitz optimisation
Implements **mean-variance portfolio theory** by Monte Carlo search:
1. Compute each stock's mean daily log-return and the full covariance matrix
2. Draw 20,000 random weight vectors from a Dirichlet distribution (non-negative, sum to 1
   — i.e., long-only, fully invested)
3. For each portfolio compute annualised return, volatility `√(wᵀΣw)`, and **Sharpe ratio**
   `(return − risk-free) / volatility`, using 6.5% as the risk-free rate (≈ Indian 10-year
   G-Sec yield)
4. Plot all 20,000 in risk-return space — the upper-left edge of the cloud is the
   **efficient frontier** — and mark the max-Sharpe, min-volatility, and equal-weight
   portfolios

### `src/backtest.py` — strategy testing
Backtests two classic technical strategies per stock against buy-and-hold:

- **SMA 50/200 crossover** ("golden cross"): long when the 50-day average is above the
  200-day, in cash otherwise. A trend-following strategy.
- **RSI mean-reversion**: buy when RSI(14) drops below 30 (oversold), exit above 55.
  A contrarian strategy. RSI is computed with Wilder's exponential smoothing.

Two details that separate honest backtests from misleading ones:
- **Signals are shifted by one day** — you can only trade on information you had
  yesterday. Skipping this ("lookahead bias") silently inflates results.
- **Transaction costs of 0.1% per position change** are charged.

Metrics reported per stock/strategy: CAGR, Sharpe, maximum drawdown, win rate, trade count.

### `src/risk.py` — risk analytics
Takes the max-Sharpe portfolio and asks "how bad can it get?":

- **Value-at-Risk (VaR)**: the 1-day loss exceeded only 5% (or 1%) of the time. Computed
  two ways — historical (just the empirical quantile of past returns) and parametric
  (assume Gaussian, use mean + z·std) — and the two agree closely here, as expected for
  GBM data.
- **CVaR (expected shortfall)**: the *average* loss on the days worse than VaR — answers
  "when it's bad, how bad on average?" and is the regulator-preferred metric.
- **Monte Carlo**: simulates 5,000 possible one-year futures of the portfolio using the
  estimated means and covariance (again via Cholesky), and reports the distribution of
  outcomes: median, 5th/95th percentiles, probability of ending in loss.

## Results and what they mean

**Optimisation** — max-Sharpe portfolio: 19.6% expected return at 18.4% volatility
(Sharpe 0.71), vs equal-weight Sharpe 0.43. The optimiser concentrates in the stocks with
the best risk-adjusted profile and low mutual correlation.

**Backtesting** — the honest finding: after costs, neither technical strategy consistently
beats buy-and-hold on CAGR (expected on trending GBM-like data), **but they consistently
reduce maximum drawdown** — e.g., RSI mean-reversion on HDFCBANK: −6.6% max drawdown vs
−22.9% for buy-and-hold. Strategies here buy risk reduction, not extra return. A backtest
that shows a losing strategy honestly is more credible than one showing implausible wins.

**Risk** — 95% 1-day VaR ≈ 1.85%, 99% ≈ 2.5%, CVaR ≈ 2.9%. Monte Carlo over one year:
median outcome 1.22×, 5th percentile 0.89×, ~14.5% chance of ending in loss.

## Questions this project can answer

- Why `μ − σ²/2` in the GBM drift? (Itô correction — log of an exponential of noise)
- Why Cholesky decomposition, and what property must the correlation matrix have for it
  to exist? (positive definiteness)
- Why Dirichlet sampling for weights? (uniform over the long-only simplex)
- What is lookahead bias and where exactly does the one-day shift prevent it?
- Why does CVaR tell you something VaR doesn't?
- Why do historical and parametric VaR agree here but diverge on real market data?
  (real returns have fat tails; GBM is Gaussian)
- Why √252 in annualising Sharpe?
