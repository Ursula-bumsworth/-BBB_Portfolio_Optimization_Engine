# Portfolio Optimization Engine

A Python tool that allocates capital across a set of assets to maximize risk-adjusted return, using Modern Portfolio Theory (the Markowitz efficient frontier) on real historical stock price data.

## Overview

Given a set of assets, there is no single "optimal" portfolio, only a trade-off curve between risk and return known as the efficient frontier: a higher target return always comes at the cost of higher volatility. This project builds that frontier from real historical price data and identifies the portfolio that gets the best return per unit of risk taken, measured by the Sharpe ratio.

Key techniques used:

- **Mean-variance optimization** — uses `scipy`/`cvxpy` to solve for the asset weights that minimize portfolio variance for a given level of expected return, repeated across a range of target returns to trace out the efficient frontier.
- **Sharpe ratio maximization** — calculates the Sharpe ratio at every point on the frontier and flags the portfolio that maximizes it, giving a single defensible recommendation rather than just "highest return."
- **Real historical price data** — expected returns, volatility, and the correlation between assets are all estimated from actual historical stock price data rather than assumed inputs.

## Assets

The current version optimizes an allocation across 3 assets/tickers. *(Swap in the actual tickers here.)*

## Requirements

- pandas
- numpy
- scipy
- cvxpy
- matplotlib

## Usage

Open `BBB_Portfolio_Optimization_Engine.ipynb` in Jupyter and run all cells. The notebook walks through:

1. Loading and cleaning historical price data
2. Calculating expected returns, volatility, and the covariance matrix
3. Solving for the efficient frontier via mean-variance optimization
4. Calculating the Sharpe ratio across the frontier and identifying the optimal portfolio
5. Visualizing the efficient frontier and the optimal allocation

## Further Work

- Add support for a larger, user-defined set of assets
- Incorporate short-selling and position-size constraints
- Compare results against a naive equal-weighted portfolio benchmark
- Backtest the optimal allocation out-of-sample to see how well it holds up
