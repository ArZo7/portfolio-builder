"""Score every candidate company on four families of evidence and pick the best, sector by sector.

All factors are ranked (not raw z-scores), so one extreme number such as a 150% ROE cannot dominate.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TD = 252
FACTOR_WEIGHTS = {"momentum": 0.35, "risk_adjusted": 0.25, "stability": 0.20, "quality": 0.20}
STYLES = {
    "balanced": FACTOR_WEIGHTS,
    "growth": {"momentum": 0.25, "risk_adjusted": 0.15, "stability": 0.05, "quality": 0.55},
    "momentum": {"momentum": 0.60, "risk_adjusted": 0.25, "stability": 0.05, "quality": 0.10},
    "defensive": {"momentum": 0.15, "risk_adjusted": 0.25, "stability": 0.45, "quality": 0.15},
}
FACTOR_LABELS = {
    "momentum": "strong momentum",
    "risk_adjusted": "high return per unit of risk",
    "stability": "low volatility and shallow drawdowns",
    "quality": "profitable and growing, with a solid balance sheet",
}
MIN_HISTORY = TD + 21  # a year of returns plus the skipped month


def price_metrics(prices: pd.DataFrame, bench: pd.Series | None = None) -> pd.DataFrame:
    """Momentum, trend, volatility, Sharpe and drawdown for each column with at least a year of history."""
    rows = {}
    b = bench.pct_change() if bench is not None else None
    for t in prices.columns:
        p = prices[t].dropna()
        if len(p) < MIN_HISTORY:
            continue
        r = p.pct_change().dropna()
        r1, r3 = r.iloc[-TD:], r.iloc[-3 * TD:]
        window = p.iloc[-3 * TD:]
        row = {
            "mom_12_1": p.iloc[-22] / p.iloc[-TD - 1] - 1,
            "mom_6": p.iloc[-1] / p.iloc[-127] - 1,
            "ret_1y": p.iloc[-1] / p.iloc[-TD - 1] - 1,
            "vol": r1.std() * math.sqrt(TD),
            "sharpe_3y": r3.mean() / r3.std() * math.sqrt(TD) if r3.std() > 0 else 0.0,
            "max_dd_3y": (window / window.cummax() - 1).min(),
            "trend": p.iloc[-1] / p.iloc[-200:].mean() - 1,
        }
        if b is not None:
            pair = pd.concat([r1, b.reindex(r1.index)], axis=1).dropna()
            var = pair.iloc[:, 1].var()
            row["beta"] = pair.cov().iloc[0, 1] / var if var > 0 else 1.0
        rows[t] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def rank_z(s: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Rank-based score with mean 0 and roughly unit spread; missing values score 0 (neutral)."""
    s = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() < 3:
        return pd.Series(0.0, index=s.index)
    z = ((s.rank() - 0.5) / s.notna().sum() - 0.5) * math.sqrt(12)  # mid-ranks, centered exactly on 0
    z = z if higher_is_better else -z
    return z.fillna(0.0)


def score(metrics: pd.DataFrame, fundamentals: pd.DataFrame | None = None,
          weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Return metrics plus one column per factor and a combined `score`, best first."""
    weights = dict(weights or FACTOR_WEIGHTS)
    out = metrics.copy()
    out["momentum"] = (rank_z(out["mom_12_1"]) + rank_z(out["mom_6"])) / 2
    out["risk_adjusted"] = rank_z(out["sharpe_3y"])
    out["stability"] = (rank_z(out["vol"], False) + rank_z(out["max_dd_3y"])) / 2
    fund = fundamentals.reindex(out.index) if fundamentals is not None else None
    if fund is not None and fund.notna().any().any():
        for c in fund.columns:
            out[c] = fund[c]
        out["quality"] = (rank_z(fund["roe"]) + rank_z(fund["margin"]) + 1.5 * rank_z(fund["growth"])
                          + 0.5 * rank_z(fund["debt_to_equity"], False)) / 4
    else:
        weights.pop("quality", None)
    total = sum(weights.values())
    out["score"] = sum(out[k] * w for k, w in weights.items()) / total
    return out.sort_values("score", ascending=False)


def reasons(row: pd.Series, threshold: float = 0.6) -> str:
    """Plain-English reasons a company scored well (or the honest caveat when it did not)."""
    good = [FACTOR_LABELS[k] for k in FACTOR_LABELS if k in row and row[k] >= threshold]
    if row.get("trend", 0) < 0:
        good.append("but trading below its 200-day average")
    return ", ".join(good) if good else "solid all-rounder"


def select(scored: pd.DataFrame, sectors: dict[str, str], n: int = 12, max_per_sector: int = 3,
           require_uptrend: bool = True, forced: tuple[str, ...] = ()) -> list[str]:
    """Best `n` names, at most `max_per_sector` from one sector, uptrend first; `forced` names always go in."""
    picks = [t for t in forced if t in scored.index]
    if n <= 0:
        return picks
    counts: dict[str, int] = {}
    for t in picks:
        counts[sectors.get(t, "Other")] = counts.get(sectors.get(t, "Other"), 0) + 1

    def take(rows: pd.DataFrame) -> None:
        for t in rows.index:
            if len(picks) >= n:
                return
            sec = sectors.get(t, "Other")
            if t in picks or counts.get(sec, 0) >= max_per_sector:
                continue
            picks.append(t)
            counts[sec] = counts.get(sec, 0) + 1

    trend = scored["trend"] if "trend" in scored else pd.Series(0.0, index=scored.index)
    take(scored[trend >= 0] if require_uptrend else scored)
    take(scored)  # fill up if too few names are in an uptrend
    return picks


def score_budgets(scores: pd.Series, tilt: float = 0.6) -> pd.Series:
    """Risk budgets that lean toward higher scores without ever going to zero."""
    b = np.exp(tilt * scores.clip(-2, 2))
    return b / b.sum()
