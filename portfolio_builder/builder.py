"""Assemble a core-satellite portfolio: index funds + top-scoring stocks + bonds + gold, sized to a risk level.

Steps
1. Score every candidate company and pick the best few, with a per-sector limit.
2. Weight those stocks by risk budget: each gets a slice of the sleeve's risk that grows with its score.
3. Mix stocks, the index core, gold and a profile-specific bond ladder.
4. Choose the stock share so the whole portfolio's expected volatility lands on the profile target.
5. Cap every single company so no one name can sink the plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import scoring
from .optimize import port_vol, risk_budget, risk_contributions, shrunk_cov
from .universe import BENCHMARK, CORE, GOLD, STOCKS, Profile, assumed_return, sector_of, sleeve_of

LOOKBACK = 3 * 252


@dataclass
class Allocation:
    profile: Profile
    asof: pd.Timestamp
    weights: pd.Series
    stocks: list[str]
    scores: pd.DataFrame
    cov: pd.DataFrame
    equity: float
    gold: float
    bonds: float
    exp_vol: float
    exp_return: float
    risk: pd.Series
    style: str = "balanced"
    notes: list[str] = field(default_factory=list)

    def by_sleeve(self) -> pd.Series:
        return self.weights.groupby(self.weights.index.map(sleeve_of)).sum().sort_values(ascending=False)

    def risk_by_sleeve(self) -> pd.Series:
        return self.risk.groupby(self.risk.index.map(sleeve_of)).sum().sort_values(ascending=False)

    def table(self) -> pd.DataFrame:
        from .universe import name_of

        df = pd.DataFrame({
            "name": [name_of(t) for t in self.weights.index],
            "sleeve": [sleeve_of(t) for t in self.weights.index],
            "sector": [sector_of(t) for t in self.weights.index],
            "weight": self.weights.values,
            "risk_share": self.risk.reindex(self.weights.index).fillna(0).values,
        }, index=self.weights.index)
        return df.sort_values("weight", ascending=False)


def _available(hist: pd.DataFrame, tickers, days: int) -> list[str]:
    return [t for t in tickers if t in hist.columns and hist[t].iloc[-days:].notna().all()]


def build(prices: pd.DataFrame, profile: Profile, n_stocks: int = 12, fundamentals: pd.DataFrame | None = None,
          asof=None, include: tuple[str, ...] = (), exclude: tuple[str, ...] = (), max_per_sector: int = 3,
          equity_return: float | None = None, target_vol: float | None = None, style: str = "balanced",
          require_uptrend: bool = True) -> Allocation:
    hist = prices.loc[:asof] if asof is not None else prices
    hist = hist.dropna(how="all")
    asof = hist.index[-1]
    notes: list[str] = []
    target = profile.target_vol if target_vol is None else target_vol

    # 1. score and select
    exclude = {t.upper() for t in exclude}
    candidates = [t for t in sorted(set(STOCKS) | set(include)) if t not in exclude]
    stock_cols = _available(hist, candidates, scoring.MIN_HISTORY)
    for t in include:
        if t not in stock_cols:
            notes.append(f"{t}: less than a year of prices, left out")
    bench = hist[BENCHMARK] if BENCHMARK in hist else None
    metrics = scoring.price_metrics(hist[stock_cols], bench) if stock_cols else pd.DataFrame()
    if metrics.empty:
        scored = pd.DataFrame(columns=["score"])
        picks: list[str] = []
    else:
        scored = scoring.score(metrics, fundamentals, scoring.STYLES[style])
        sectors = {t: sector_of(t) for t in scored.index}
        picks = scoring.select(scored, sectors, n_stocks, max_per_sector, require_uptrend,
                               forced=tuple(t for t in include if t in scored.index))

    # 2. pieces of the portfolio
    core = _available(hist, CORE, 60)
    core_w = pd.Series({t: CORE[t][1] for t in core})
    core_w = core_w / core_w.sum()
    bond_names = _available(hist, profile.bonds, 60)
    bond_w = pd.Series({t: profile.bonds[t] for t in bond_names})
    bond_w = bond_w / bond_w.sum()
    gold_names = _available(hist, GOLD, 60)
    gold = profile.gold if gold_names else 0.0
    if not core or not bond_names:
        raise ValueError("the index funds and bond ETFs need price history; check the data")

    universe = picks + core + bond_names + gold_names
    rets = hist[universe].pct_change().iloc[-LOOKBACK:].dropna()
    cov = shrunk_cov(rets)

    # 3. stock sleeve: score-tilted risk budgeting
    if picks:
        sat = risk_budget(cov.loc[picks, picks], scoring.score_budgets(scored.loc[picks, "score"]))
        share = profile.satellite
    else:
        sat, share = pd.Series(dtype=float), 0.0
    equity_sleeve = pd.concat([sat * share, core_w * (1 - share)])

    def mix(e: float) -> pd.Series:
        w = pd.concat([equity_sleeve * e, bond_w * (1 - e - gold), pd.Series({g: gold for g in gold_names})])
        w = w.groupby(level=0).sum()
        stocks = [t for t in picks if t in w.index]
        if stocks:  # 5. cap single companies; the excess goes back to the index core
            over = (w[stocks] - profile.max_stock).clip(lower=0)
            if over.sum() > 0:
                w[stocks] -= over
                w[core] += over.sum() * core_w
        return w[w > 1e-9]

    # 4. size the stock share to the volatility target
    grid = np.arange(profile.equity_min, profile.equity_max + 1e-9, 0.005)
    vols = np.array([port_vol(mix(e), cov) for e in grid])
    ok = grid[vols <= target + 1e-6]
    equity = float(ok.max()) if len(ok) else float(profile.equity_min)
    if not len(ok):
        notes.append(f"even the lowest stock share overshoots the {target:.1%} volatility target")
    elif equity >= profile.equity_max - 1e-9 and vols[-1] < target - 0.01:
        notes.append(f"volatility stays under target even at the {profile.equity_max:.0%} stock cap")
    w = mix(equity).sort_values(ascending=False)

    exp_ret = float(sum(w[t] * assumed_return(t, equity_return) for t in w.index))
    return Allocation(
        profile=profile, asof=asof, weights=w, stocks=[t for t in picks if t in w.index], scores=scored,
        cov=cov, equity=equity, gold=gold, bonds=1 - equity - gold, exp_vol=port_vol(w, cov),
        exp_return=exp_ret, risk=risk_contributions(w, cov), style=style, notes=notes,
    )


def orders(alloc: Allocation, last: pd.Series, amount: float, holdings: pd.Series | None = None,
           fractional: bool = False) -> pd.DataFrame:
    """Shares to buy (or sell) to reach the target. `holdings` maps ticker -> shares already owned."""
    holdings = holdings if holdings is not None else pd.Series(dtype=float)
    names = list(dict.fromkeys(list(alloc.weights.index) + list(holdings.index)))
    price = last.reindex(names)
    missing = price[price.isna()].index.tolist()
    if missing:
        raise ValueError(f"no price for {missing}")
    held = holdings.reindex(names).fillna(0.0)
    total = amount + float((held * price).sum())
    target_val = alloc.weights.reindex(names).fillna(0.0) * total
    raw = target_val / price
    shares = raw if fractional else np.floor(raw + 1e-9)
    if not fractional:  # spend the leftover on whichever target is furthest below its weight
        cash = total - float((shares * price).sum())
        for _ in range(10_000):
            gap = (target_val - shares * price) / total
            gap = gap[(price <= cash) & (target_val > 0)]
            if gap.empty or gap.max() <= 0:
                break
            t = gap.idxmax()
            shares[t] += 1
            cash -= price[t]
    df = pd.DataFrame({
        "price": price, "weight": alloc.weights.reindex(names).fillna(0.0), "target_value": target_val,
        "target_shares": shares, "current_shares": held,
    })
    df["trade_shares"] = df["target_shares"] - df["current_shares"]
    df["trade_value"] = df["trade_shares"] * df["price"]
    df["action"] = np.where(df["trade_shares"] > 1e-9, "BUY", np.where(df["trade_shares"] < -1e-9, "SELL", "HOLD"))
    df.attrs["cash_left"] = total - float((df["target_shares"] * df["price"]).sum())
    df.attrs["total"] = total
    return df.sort_values("target_value", ascending=False)


def summary_line(a: Allocation) -> str:
    s = a.by_sleeve()
    parts = " · ".join(f"{k} {v:.0%}" for k, v in s.items())
    return (f"{a.profile.label}: {parts} | expected volatility {a.exp_vol:.1%}, "
            f"long-run return assumption {a.exp_return:.1%}/yr")


def years_of(prices: pd.DataFrame) -> float:
    return (prices.index[-1] - prices.index[0]).days / 365.25 if len(prices) else math.nan
