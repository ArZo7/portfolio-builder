"""Walk-forward test: rebuild the portfolio every quarter using only the data known at that date.

Honest caveat, printed in every report: the candidate list is today's large companies, so the test
knows which firms survived and grew (survivorship bias). The "core only" line removes the stock picks
and shows how much of the result came from them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .builder import build
from .scoring import MIN_HISTORY
from .universe import BENCHMARK, Profile

TD = 252


def rebalance_dates(index: pd.DatetimeIndex, start, freq: str = "QE") -> list[pd.Timestamp]:
    s = pd.Series(index, index=index)
    ends = s.resample(freq).last().dropna()
    return [pd.Timestamp(d) for d in ends if d >= pd.Timestamp(start) and d < index[-1]]


def simulate(prices: pd.DataFrame, schedule: dict[pd.Timestamp, pd.Series], cost_bps: float = 10) -> pd.Series:
    """Daily returns of a portfolio that resets to each scheduled weight set and drifts in between."""
    rets = prices.pct_change()
    dates = sorted(schedule)
    out, prev = [], None
    for i, d in enumerate(dates):
        end = dates[i + 1] if i + 1 < len(dates) else prices.index[-1]
        w = schedule[d]
        seg = rets.loc[(rets.index > d) & (rets.index <= end), w.index].fillna(0.0)
        if seg.empty:
            continue
        growth = (1 + seg).cumprod()
        value = growth.to_numpy() @ w.to_numpy()
        pr = pd.Series(value, index=seg.index).pct_change()
        pr.iloc[0] = value[0] - 1
        if prev is not None:
            turnover = (w.reindex(prev.index.union(w.index)).fillna(0)
                        - prev.reindex(prev.index.union(w.index)).fillna(0)).abs().sum()
            pr.iloc[0] -= turnover * cost_bps / 1e4
        prev = w * growth.iloc[-1] / value[-1]
        out.append(pr)
    return pd.concat(out) if out else pd.Series(dtype=float)


def metrics(r: pd.Series, rf: pd.Series | None = None) -> dict:
    r = r.dropna()
    if r.empty:
        return {}
    wealth = (1 + r).cumprod()
    years = len(r) / TD
    cagr = wealth.iloc[-1] ** (1 / years) - 1
    vol = r.std() * math.sqrt(TD)
    excess = r - (rf.reindex(r.index).fillna(0) if rf is not None else 0)
    dd = wealth / wealth.cummax() - 1
    under = (dd < 0).astype(int)
    longest = int(under.groupby((under == 0).cumsum()).sum().max()) if under.any() else 0
    yearly = (1 + r).groupby(r.index.year).prod() - 1
    down = r[r < 0].std() * math.sqrt(TD)
    return {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": excess.mean() / r.std() * math.sqrt(TD) if r.std() > 0 else 0.0,
        "Sortino": excess.mean() * TD / down if down > 0 else 0.0,
        "Max drawdown": dd.min(),
        "Worst year": yearly.min(),
        "Best year": yearly.max(),
        "Longest underwater (days)": longest,
        "Final multiple": wealth.iloc[-1],
    }


@dataclass
class BacktestResult:
    returns: pd.DataFrame  # one column per strategy
    weights: dict[pd.Timestamp, pd.Series]
    table: pd.DataFrame
    start: pd.Timestamp

    @property
    def wealth(self) -> pd.DataFrame:
        return (1 + self.returns).cumprod()

    @property
    def drawdown(self) -> pd.DataFrame:
        w = self.wealth
        return w / w.cummax() - 1


def walk_forward(prices: pd.DataFrame, profile: Profile, n_stocks: int = 12, cost_bps: float = 10,
                 min_history_days: int = 2 * TD, include: tuple[str, ...] = (), exclude: tuple[str, ...] = (),
                 label: str | None = None, style: str = "balanced") -> BacktestResult:
    """Quarterly rebuild with price-only scoring (company fundamentals have no history, so they are skipped)."""
    first = prices[["VTI"]].dropna().index[0]
    start = prices.index[prices.index.get_indexer([first], method="bfill")[0] + max(min_history_days, MIN_HISTORY)]
    dates = rebalance_dates(prices.index, start)
    if len(dates) < 2:
        raise ValueError("not enough history for a walk-forward test")
    picks, core = {}, {}
    for d in dates:
        picks[d] = build(prices, profile, n_stocks, asof=d, include=include, exclude=exclude, style=style).weights
        core[d] = build(prices, profile, 0, asof=d).weights
    fixed = {d: pd.Series({"VTI": 0.6, "BND": 0.4}) for d in dates}
    name = label or profile.label
    cols = {
        name: simulate(prices, picks, cost_bps),
        f"{name} (core only)": simulate(prices, core, cost_bps),
        "60/40 (VTI/BND)": simulate(prices, fixed, cost_bps),
    }
    if BENCHMARK in prices:
        cols["S&P 500 (SPY)"] = prices[BENCHMARK].pct_change().loc[lambda s: s.index > dates[0]]
    rets = pd.DataFrame(cols).dropna()
    rf = prices["BIL"].pct_change() if "BIL" in prices else None
    table = pd.DataFrame({k: metrics(rets[k], rf) for k in rets.columns}).T
    return BacktestResult(rets, picks, table, dates[0])


def turnover(weights: dict[pd.Timestamp, pd.Series]) -> float:
    """Average one-way turnover per rebalance (ignores drift, so it slightly understates)."""
    ds = sorted(weights)
    if len(ds) < 2:
        return 0.0
    vals = []
    for a, b in zip(ds[:-1], ds[1:], strict=True):
        idx = weights[a].index.union(weights[b].index)
        vals.append((weights[b].reindex(idx).fillna(0) - weights[a].reindex(idx).fillna(0)).abs().sum() / 2)
    return float(np.mean(vals))
