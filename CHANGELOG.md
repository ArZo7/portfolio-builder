# Changelog

## Unreleased

- Rebalancing now works for holdings outside the built-in candidate list: their prices are downloaded and they are sold.
- A missing or malformed holdings CSV stops with a clear message instead of a traceback.

## 1.0.0 (2026-12-12)

- Scores 31 large companies on momentum, risk-adjusted return, stability and quality (rank-based).
- Sector-capped selection with an uptrend preference; `--include` / `--exclude`; four scoring styles.
- Score-tilted risk budgeting for the stock sleeve; index-fund core; profile-specific bond ladder; gold.
- Stock share sized to a volatility target with Ledoit-Wolf covariance; per-company caps.
- Four risk profiles, from conservative to aggressive.
- Crisis replay (2018, COVID, 2022, 2025 tariffs), what-if shocks, fat-tailed Monte Carlo with contributions and a goal.
- Quarterly walk-forward backtest against an index-only version, 60/40 and the S&P 500, with costs.
- Safety checklist, whole-share order list that spends leftover cash, rebalance from current holdings.
- HTML report, CSV exports, `compare` across profiles, offline `--demo` mode, CI on Python 3.10-3.12.
