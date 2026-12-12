"""How safe is the plan? Crisis replays, what-if shocks, a fat-tailed Monte Carlo and a pass/fail checklist."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .builder import Allocation
from .universe import BENCHMARK, BONDS, CORE, GOLD, STOCKS

CRISES = [
    ("2018 Q4 sell-off", "2018-09-20", "2018-12-24"),
    ("COVID crash", "2020-02-19", "2020-03-23"),
    ("2022 stocks + bonds bear", "2022-01-03", "2022-10-12"),
    ("2025 tariff shock", "2025-02-19", "2025-04-08"),
]


def _betas(prices: pd.DataFrame, tickers, days: int = 252) -> pd.Series:
    r = prices.pct_change().iloc[-days:]
    m = r[BENCHMARK] if BENCHMARK in r else r["VTI"]
    out = {}
    for t in tickers:
        pair = pd.concat([r[t], m], axis=1).dropna() if t in r else pd.DataFrame()
        out[t] = pair.cov().iloc[0, 1] / pair.iloc[:, 1].var() if len(pair) > 20 else 1.0
    return pd.Series(out)


def crisis_replay(alloc: Allocation, prices: pd.DataFrame) -> pd.DataFrame:
    """Peak-to-trough loss of today's weights through each real crisis.

    A holding that did not trade yet is stood in for by the market times its current beta.
    """
    w = alloc.weights
    betas = _betas(prices, w.index)
    m = prices[BENCHMARK] if BENCHMARK in prices else prices["VTI"]
    rows = []
    for name, start, end in CRISES:
        window = prices.loc[start:end]
        if len(window) < 5:
            continue
        r = window.pct_change().iloc[1:]
        mr = m.loc[start:end].pct_change().iloc[1:]
        cols = {}
        for t in w.index:
            s = r[t] if t in r else pd.Series(np.nan, index=r.index)
            cols[t] = s.fillna(mr * betas.get(t, 1.0))
        rr = pd.DataFrame(cols)
        value = (1 + rr).cumprod() @ w
        path = pd.concat([pd.Series([1.0]), value.reset_index(drop=True)])
        worst = float((path / path.cummax() - 1).min())
        spy = (1 + mr).cumprod()
        spy_path = pd.concat([pd.Series([1.0]), spy.reset_index(drop=True)])
        b6040 = ((1 + r[["VTI", "BND"]].fillna(0)).cumprod() @ pd.Series({"VTI": 0.6, "BND": 0.4})
                 if {"VTI", "BND"} <= set(r.columns) else pd.Series(dtype=float))
        b_path = pd.concat([pd.Series([1.0]), b6040.reset_index(drop=True)])
        rows.append({
            "Crisis": name, "From": start, "To": end, "Portfolio": worst,
            "S&P 500": float((spy_path / spy_path.cummax() - 1).min()),
            "60/40": float((b_path / b_path.cummax() - 1).min()) if len(b6040) else math.nan,
            "Approximated": ", ".join(t for t in w.index if t not in r or r[t].isna().any()),
        })
    return pd.DataFrame(rows)


def what_if(alloc: Allocation, prices: pd.DataFrame) -> pd.DataFrame:
    """Instant hypothetical shocks, translated to each holding through beta and bond duration."""
    w = alloc.weights
    betas = _betas(prices, w.index)

    def shock(equity: float, tech_extra: float = 0.0, rates_bp: float = 0.0, gold: float = 0.0) -> float:
        total = 0.0
        for t, wt in w.items():
            if t in BONDS:
                move = -BONDS[t][1] * rates_bp / 1e4
            elif t in GOLD:
                move = gold
            else:
                beta = betas.get(t, 1.0) if t not in CORE else (1.0 if t == "VTI" else 0.85)
                move = beta * equity
                if t in STOCKS and STOCKS[t][1] in ("Technology", "Communication"):
                    move += tech_extra
            total += wt * max(move, -1.0)
        return total

    cases = [
        ("Stock market −20%", shock(-0.20, rates_bp=-50, gold=0.03)),
        ("Crash −35%, flight to safety", shock(-0.35, rates_bp=-150, gold=0.10)),
        ("AI / tech bubble bursts", shock(-0.15, tech_extra=-0.35, rates_bp=-75, gold=0.05)),
        ("Rates +2% (inflation scare)", shock(-0.08, rates_bp=200, gold=0.02)),
        ("Stagflation: stocks −15%, rates +1.5%", shock(-0.15, rates_bp=150, gold=0.12)),
        ("Melt-up +25%", shock(0.25, rates_bp=25, gold=-0.05)),
    ]
    return pd.DataFrame(cases, columns=["Scenario", "Portfolio"])


@dataclass
class MonteCarlo:
    years: int
    months: np.ndarray
    bands: pd.DataFrame  # percentiles over time
    final: np.ndarray
    invested: float
    p_goal: float | None
    p_loss: float
    median_cagr: float
    bad_year: float  # 1-in-20 worst first-year return
    goal: float | None


def monte_carlo(exp_return: float, vol: float, years: int = 15, initial: float = 100_000, monthly: float = 0.0,
                goal: float | None = None, paths: int = 20_000, df: int = 5, seed: int = 7) -> MonteCarlo:
    """Monthly fat-tailed (Student-t) simulation of a rebalanced portfolio with regular contributions."""
    rng = np.random.default_rng(seed)
    n = years * 12
    drift = (math.log1p(exp_return) - 0.5 * vol**2) / 12
    shocks = rng.standard_t(df, size=(paths, n)) * math.sqrt((df - 2) / df) * vol / math.sqrt(12)
    logr = drift + shocks
    values = np.empty((paths, n + 1))
    values[:, 0] = initial
    growth = np.exp(logr)
    for m in range(n):
        values[:, m + 1] = values[:, m] * growth[:, m] + monthly
    pct = [5, 25, 50, 75, 95]
    bands = pd.DataFrame(np.percentile(values, pct, axis=0).T, columns=[f"p{p}" for p in pct])
    invested = initial + monthly * n
    final = values[:, -1]
    first_year = np.exp(logr[:, :12].sum(axis=1)) - 1
    med = float(np.median(final))
    return MonteCarlo(
        years=years, months=np.arange(n + 1), bands=bands, final=final, invested=invested,
        p_goal=float((final >= goal).mean()) if goal else None, p_loss=float((final < invested).mean()),
        median_cagr=(med / invested) ** (1 / years) - 1 if monthly == 0 and initial > 0 else _irr(initial, monthly, n, med),
        bad_year=float(np.percentile(first_year, 5)), goal=goal,
    )


def _irr(initial: float, monthly: float, n: int, final: float) -> float:
    """Annual money-weighted return that turns the contributions into `final` (bisection)."""
    lo, hi = -0.99, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        g = (1 + mid) ** (1 / 12)
        v = initial
        for _ in range(n):
            v = v * g + monthly
        lo, hi = (mid, hi) if v < final else (lo, mid)
    return (lo + hi) / 2


def checklist(alloc: Allocation, crises: pd.DataFrame, mc: MonteCarlo | None = None,
              backtest_dd: float | None = None) -> pd.DataFrame:
    """The plain-English safety review: each rule, the number, the limit, and pass/warn."""
    p = alloc.profile
    w = alloc.weights
    stocks = w[[t for t in alloc.stocks if t in w.index]]
    defensive = w[[t for t in w.index if t in BONDS or t in GOLD]].sum()
    rows = [
        ("No single company above the cap", stocks.max() if len(stocks) else 0.0, p.max_stock, "max"),
        ("Individual stocks are a minority of the money", stocks.sum(), 0.60, "max"),
        ("Individual companies cause well under half of the risk",
         float(alloc.risk.reindex(alloc.stocks).fillna(0).sum()), 0.45, "max"),
        ("Expected volatility on target", alloc.exp_vol, p.target_vol + 0.005, "max"),
        ("Bonds, cash and gold cushion", defensive, 1 - p.equity_max, "min"),
    ]
    sectors = w[[t for t in alloc.stocks if t in w.index]].groupby(lambda t: STOCKS.get(t, ("", "Other"))[1]).sum()
    if len(sectors):
        rows.append(("No sector of picked stocks above 20% of the portfolio", sectors.max(), 0.20, "max"))
    if len(crises):
        rows.append(("Worst real crisis within the profile's pain limit", crises["Portfolio"].min(), -p.max_drawdown, "min"))
    if backtest_dd is not None:
        rows.append(("Walk-forward max drawdown within the pain limit", backtest_dd, -p.max_drawdown, "min"))
    if mc is not None:
        rows.append(("1-in-20 bad first year within the pain limit", mc.bad_year, -p.max_drawdown, "min"))
    out = []
    for rule, value, limit, kind in rows:
        ok = value <= limit + 1e-9 if kind == "max" else value >= limit - 1e-9
        out.append({"Check": rule, "Value": value, "Limit": limit, "Kind": kind, "Status": "PASS" if ok else "WARN"})
    return pd.DataFrame(out)
