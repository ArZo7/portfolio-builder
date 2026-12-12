# portfolio-builder

[![CI](https://github.com/ArZo7/portfolio-builder/actions/workflows/ci.yml/badge.svg)](https://github.com/ArZo7/portfolio-builder/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Build a complete portfolio in one command:** the strongest large companies (NVIDIA, Microsoft, Lilly, Visa…),
broad index funds, a bond ladder and gold, sized to the amount of risk you choose, then stress-tested
against real crashes and simulated 15 years forward.

```bash
pip install -e .
portfolio-builder --profile growth --style growth --amount 100000 --monthly 1000 --goal 600000
```

![Report](docs/report.png)

## What it does

1. **Scores 31 large companies** across all sectors on four kinds of evidence:
   *momentum* (12-1 and 6-month return), *risk-adjusted return* (3-year Sharpe), *stability*
   (low volatility, shallow drawdowns) and *quality* (ROE, margins, revenue growth, low debt).
   Scores are ranks, so one extreme number cannot dominate.
2. **Picks the best 12**, at most 3 per sector, preferring companies above their 200-day average.
3. **Weights them by risk, not by hype.** Every pick gets a slice of the stock sleeve's *risk*, a bigger
   slice for a higher score (score-tilted risk budgeting). A calm company gets more money than a wild one
   with the same score.
4. **Adds the safety layers:** a core of total-market index funds (VTI 70% / VXUS 30%), a bond ladder
   chosen for the profile (T-bills to long Treasuries and TIPS), and gold.
5. **Sizes the stock share to a volatility target**, using a shrunk (Ledoit-Wolf) covariance of the last
   3 years, and caps every single company (2.5% to 8% depending on profile).
6. **Checks the result**: crisis replays, what-if shocks, a fat-tailed Monte Carlo, a quarterly
   walk-forward backtest and a pass/warn safety checklist.
7. **Writes the order list**: whole shares for your amount, with leftover cash spent on whatever is most
   underweight (or fractional shares with `--fractional`). Give it your current holdings and it writes a
   rebalance list instead.

## Risk profiles

| Profile | Target volatility | Stocks | In single companies | Max per company | Bonds | Built to tolerate |
|---|---|---|---|---|---|---|
| Conservative | 6.5% | 20–45% | 30% of stocks | 2.5% | T-bills, short Treasuries, TIPS | −12% |
| Balanced | 9.5% | 40–70% | 40% of stocks | 4% | short to long Treasuries, TIPS, aggregate | −25% |
| Growth | 13% | 60–85% | 50% of stocks | 6% | intermediate/long Treasuries, TIPS | −35% |
| Aggressive | 17% | 80–97% | 60% of stocks | 8% | 7-10y and 20y+ Treasuries | −45% |

Scoring styles (`--style`): **balanced** (default), **growth** (profits and revenue growth: the NVIDIA-type
names), **momentum** (recent winners) and **defensive** (low volatility).

![Profiles](docs/profiles.png)

## Live results (11 Dec 2026, $100k + $1k/month, 15 years, growth scoring)

| Profile | Stocks | Exp. volatility | Worst real crisis | Median end value | Bad case (1 in 20) | Chance of $600k | Backtest CAGR | Backtest max DD |
|---|---|---|---|---|---|---|---|---|
| Conservative | 39% | 6.5% | −13.2% | $472k | $347k | 11% | 6.3% | −14.2% |
| Balanced | 63% | 9.5% | −20.8% | $506k | $321k | 27% | 8.9% | −22.3% |
| Growth | 85% | 12.2% | −29.2% | $527k | $294k | 36% | 11.8% | −27.0% |
| Aggressive | 97% | 13.5% | −33.8% | $537k | $283k | 39% | 14.7% | −30.7% |

The growth plan passes all 9 safety checks. In the COVID crash it would have fallen 29% against 34% for the
S&P 500; in the 2022 stock-and-bond bear market 19% against 25%.

### Walk-forward test

![Backtest](docs/backtest.png)

> **Survivorship bias, read this.** The candidate list is today's giants, so a backtest already knows NVIDIA,
> Lilly and Broadcom became winners. The **core only** line runs the same stock/bond/gold mix with index funds
> instead of picks; the honest expectation for the future is much closer to that line. Company fundamentals
> are left out of the backtest because their history is not available.

### Monte Carlo

![Monte Carlo](docs/monte_carlo.png)

The projection assumes **no stock beats the market**: 7% a year for stocks, 3.5–4.6% for bonds, 4% for gold
(edit `ASSUMED_RETURN` in `universe.py` or pass `--equity-return`). Returns are Student-t with 5 degrees of
freedom, so crashes happen more often than a bell curve would allow.

## Commands

```bash
portfolio-builder                                   # balanced plan for $100k, full report
portfolio-builder -p conservative --amount 25000    # pick a profile and amount
portfolio-builder -p growth --style growth --allow-downtrend   # NVIDIA-type tilt
portfolio-builder --include NVDA,AMD --exclude TSLA # force names in or out (any Yahoo ticker works)
portfolio-builder --holdings examples/holdings.csv --amount 0  # rebalance what you already own
portfolio-builder --target-vol 0.11                 # your own volatility target
portfolio-builder compare --monthly 500 --goal 400000          # all four profiles side by side
portfolio-builder profiles | universe               # explain the profiles / list the candidates
portfolio-builder --demo                            # offline, synthetic data, no internet needed
```

Outputs (in `reports/`): `plan_<profile>.html` (the report), `weights_<profile>.csv`, `orders_<profile>.csv`,
`scores.csv`, and the PNG charts. Prices are cached for 12 hours and fundamentals for a day in
`~/.cache/portfolio-builder`.

## Safety checklist

Each plan is checked against these rules, and any breach is shown as **WARN**:

- no single company above the profile's cap
- individual stocks are a minority of the money
- individual companies cause well under half of the risk
- expected volatility on target
- a bonds, cash and gold cushion of at least 1 − max stock share
- no sector of picked stocks above 20% of the portfolio
- the worst real crisis, the walk-forward drawdown and a 1-in-20 bad first year all within the profile's pain limit

## Project layout

```
portfolio_builder/
  universe.py   candidates, funds, profiles, return assumptions (edit me)
  data.py       Yahoo Finance prices and fundamentals with caching; offline demo data
  scoring.py    factor metrics, rank scores, sector-capped selection, styles
  optimize.py   Ledoit-Wolf covariance, risk budgeting, weight caps
  builder.py    assembles the portfolio and the order list
  backtest.py   quarterly walk-forward test with costs
  risk.py       crisis replay, what-if shocks, Monte Carlo, checklist
  report.py     HTML report and charts
  cli.py        command line
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest -q        # 29 tests, fully offline
```

## Disclaimer

An educational tool, **not investment advice**. Every number comes from past data and fixed assumptions and
can be badly wrong. No portfolio is perfectly safe; this one is built to make the risks visible.

MIT © 2026 Arya
