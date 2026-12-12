"""Prices and company fundamentals: live from Yahoo Finance (cached), or a deterministic offline demo."""

from __future__ import annotations

import hashlib
import json
import math
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .universe import BONDS, CORE, GOLD, STOCKS

CACHE = Path.home() / ".cache" / "portfolio-builder"
FUNDAMENTAL_FIELDS = {
    "returnOnEquity": "roe",
    "profitMargins": "margin",
    "revenueGrowth": "growth",
    "debtToEquity": "debt_to_equity",
    "forwardPE": "forward_pe",
    "marketCap": "market_cap",
}


def _key(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def fetch_prices(tickers: list[str], period: str = "15y", use_cache: bool = True, max_age_hours: float = 12) -> pd.DataFrame:
    """Adjusted daily closes. Each column keeps its own history (NaN before a ticker listed)."""
    want = sorted(set(tickers))
    path = CACHE / f"prices_{_key(period, *want)}.pkl"
    if use_cache and path.exists() and time.time() - path.stat().st_mtime < max_age_hours * 3600:
        try:
            return pd.read_pickle(path)
        except Exception:  # written by another pandas version, or truncated: just download again
            path.unlink(missing_ok=True)
    import yfinance as yf

    raw = yf.download(want, period=period, auto_adjust=True, progress=False, timeout=30, threads=True)
    if raw is None or raw.empty:
        raise SystemExit("No data from Yahoo Finance. Check your connection, or run with --demo.")
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].set_axis(want, axis=1)
    closes = closes.dropna(how="all")
    closes.index = pd.DatetimeIndex(closes.index).tz_localize(None)
    closes = closes.ffill().where(closes.bfill().notna())
    closes = closes.loc[:, closes.notna().sum() > 60]
    if use_cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        closes.to_pickle(path)
    return closes


def _one_fundamental(ticker: str) -> dict:
    import yfinance as yf

    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:  # network hiccups, delisted tickers, rate limits
        info = {}
    out = {v: info.get(k) for k, v in FUNDAMENTAL_FIELDS.items()}
    return {k: (float(v) if isinstance(v, (int, float)) else math.nan) for k, v in out.items()}


def fetch_fundamentals(tickers: list[str], use_cache: bool = True, max_age_hours: float = 24) -> pd.DataFrame:
    """Profitability, growth and leverage per company (cached for a day). Missing values are NaN."""
    path = CACHE / "fundamentals.json"
    cache: dict = {}
    if use_cache and path.exists():
        try:
            cache = json.loads(path.read_text())
        except ValueError:
            cache = {}
    now = time.time()
    stale = [t for t in tickers if t not in cache or now - cache[t]["ts"] > max_age_hours * 3600]
    if stale:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for t, row in zip(stale, pool.map(_one_fundamental, stale), strict=True):
                cache[t] = {"ts": now, **row}
        if use_cache:
            CACHE.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache))
    rows = {t: {k: cache[t].get(k, math.nan) for k in FUNDAMENTAL_FIELDS.values()} for t in tickers}
    df = pd.DataFrame.from_dict(rows, orient="index").astype(float)
    if "debt_to_equity" in df:  # Yahoo reports it in percent
        df["debt_to_equity"] = df["debt_to_equity"] / 100
    return df


# ---------- offline demo ----------

# Real market episodes, baked into the demo so the stress tests have something to show.
_EPISODES = [  # start, end, daily market drift, daily rates-factor drift (positive = bonds rally)
    ("2018-10-01", "2018-12-24", -0.0030, 0.0002),
    ("2020-02-20", "2020-03-23", -0.0140, 0.0010),
    ("2020-03-24", "2020-08-31", 0.0030, 0.0000),
    ("2022-01-03", "2022-10-12", -0.0012, -0.0006),
    ("2025-02-19", "2025-04-08", -0.0050, 0.0001),
]


def _rng(name: str, seed: int) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(name.encode()) + seed)


def demo_prices(tickers: list[str], years: int = 15, end: str = "2026-12-11", seed: int = 11) -> pd.DataFrame:
    """Deterministic synthetic prices with a market, a rates and a gold factor plus crisis episodes."""
    idx = pd.bdate_range(end=end, periods=252 * years)
    n = len(idx)
    base = np.random.default_rng(seed)
    mkt = 0.00045 + 0.0095 * base.standard_t(5, n) * math.sqrt(3 / 5)
    rates = 0.00005 + 0.0030 * base.standard_normal(n)
    gold = 0.00025 + 0.0090 * base.standard_normal(n)
    for start, stop, m, r in _EPISODES:
        sel = (idx >= start) & (idx <= stop)
        mkt[sel] += m
        rates[sel] += r
    out = {}
    for t in tickers:
        g = _rng(t, seed)
        if t in ("SPY", "VTI"):
            r = mkt + (0.0004 * g.standard_normal(n) if t == "VTI" else 0)
        elif t == "VXUS":
            r = -0.00005 + 0.85 * mkt + 0.005 * g.standard_normal(n)
        elif t in BONDS:
            dur = BONDS[t][1]
            r = 0.00014 + dur / 7 * rates + 0.00005 * dur * g.standard_normal(n) + (0.04 * mkt if t == "BND" else 0)
        elif t in GOLD:
            r = gold - 0.05 * mkt
        else:
            beta = g.uniform(0.7, 1.6)
            alpha = g.normal(0.0002, 0.00035)
            idio = g.uniform(0.010, 0.024)
            r = alpha + beta * mkt + idio * g.standard_t(4, n) * math.sqrt(2 / 4)
        out[t] = 50 * np.exp(np.cumsum(np.log1p(np.clip(r, -0.5, 0.5))))
    df = pd.DataFrame(out, index=idx)
    for t in df.columns:  # a few companies listed partway through the window
        if t in ("META", "ABBV"):
            df.loc[: idx[252 * 2], t] = np.nan
    return df


def demo_fundamentals(tickers: list[str], seed: int = 11) -> pd.DataFrame:
    rows = {}
    for t in tickers:
        g = _rng(t, seed + 1)
        rows[t] = {
            "roe": g.uniform(0.05, 0.6),
            "margin": g.uniform(0.03, 0.45),
            "growth": g.normal(0.08, 0.10),
            "debt_to_equity": g.uniform(0.0, 2.5),
            "forward_pe": g.uniform(12, 45),
            "market_cap": g.uniform(1e11, 3e12),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def all_demo_tickers() -> list[str]:
    return sorted(set(STOCKS) | set(CORE) | set(BONDS) | set(GOLD) | {"SPY"})
