"""Small, dependable portfolio maths: shrunk covariance, risk budgeting and weight caps."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TD = 252


def shrunk_cov(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualised Ledoit-Wolf covariance, shrunk toward a constant-variance diagonal."""
    returns = returns.dropna()
    x = returns.to_numpy() - returns.to_numpy().mean(axis=0)
    t, n = x.shape
    if t < 2:
        raise ValueError("need at least two rows of returns")
    s = x.T @ x / t
    target = np.trace(s) / n * np.eye(n)
    d2 = np.linalg.norm(s - target, "fro") ** 2
    # sum over rows of ||r r' - S||^2 = sum ||r||^4 - t ||S||^2
    b2 = (np.sum(np.sum(x**2, axis=1) ** 2) - t * np.linalg.norm(s, "fro") ** 2) / t**2
    delta = min(max(b2, 0.0), d2) / d2 if d2 > 0 else 1.0
    cov = delta * target + (1 - delta) * s
    return pd.DataFrame(cov * TD, index=returns.columns, columns=returns.columns)


def risk_budget(cov: pd.DataFrame, budgets: pd.Series | None = None) -> pd.Series:
    """Long-only weights whose risk contributions match `budgets` (equal risk if None).

    Solves the convex problem  min ½ wᵀΣw − Σ bᵢ ln wᵢ  and normalises (Spinu, 2013).
    """
    n = len(cov)
    if n == 1:
        return pd.Series(1.0, index=cov.index)
    s = cov.to_numpy()
    b = np.full(n, 1 / n) if budgets is None else budgets.reindex(cov.index).to_numpy(float)
    b = b / b.sum()
    x0 = b / np.sqrt(np.diag(s))
    res = minimize(lambda w: 0.5 * w @ s @ w - b @ np.log(w), x0, jac=lambda w: s @ w - b / w,
                   method="L-BFGS-B", bounds=[(1e-10, None)] * n)
    w = res.x / res.x.sum()
    return pd.Series(w, index=cov.index)


def cap_weights(w: pd.Series, cap: float) -> pd.Series:
    """Clip weights at `cap` and hand the excess to the uncapped names in proportion."""
    w = w.astype(float).copy()
    if cap * len(w) < 1 - 1e-12:
        raise ValueError(f"cannot cap {len(w)} weights at {cap:.1%}: they could not sum to 1")
    for _ in range(100):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        free = w < cap - 1e-12
        w[free] += excess * w[free] / w[free].sum()
    return w


def port_vol(w: pd.Series, cov: pd.DataFrame) -> float:
    v = w.reindex(cov.index).fillna(0).to_numpy()
    return float(np.sqrt(max(v @ cov.to_numpy() @ v, 0.0)))


def risk_contributions(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Share of total variance each holding is responsible for (sums to 1)."""
    v = w.reindex(cov.index).fillna(0)
    marginal = cov.to_numpy() @ v.to_numpy()
    total = float(v.to_numpy() @ marginal)
    return pd.Series(v.to_numpy() * marginal / total if total > 0 else 0.0, index=cov.index)


def effective_holdings(w: pd.Series) -> float:
    """1 / Σw²: how many equally weighted positions the portfolio behaves like."""
    return float(1 / (w**2).sum())


def diversification_ratio(w: pd.Series, cov: pd.DataFrame) -> float:
    """Weighted average volatility divided by portfolio volatility (>1 means diversification is working)."""
    v = w.reindex(cov.index).fillna(0)
    return float((v * np.sqrt(np.diag(cov))).sum() / port_vol(v, cov))
