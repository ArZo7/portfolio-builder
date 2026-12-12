"""The investable universe, the risk profiles and the long-run return assumptions.

Everything a user might want to tweak lives here, in plain data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Large, liquid, profitable companies across every sector: the "satellite" candidates.
STOCKS: dict[str, tuple[str, str]] = {
    "NVDA": ("NVIDIA", "Technology"),
    "MSFT": ("Microsoft", "Technology"),
    "AAPL": ("Apple", "Technology"),
    "AVGO": ("Broadcom", "Technology"),
    "TSM": ("Taiwan Semiconductor", "Technology"),
    "ASML": ("ASML", "Technology"),
    "ORCL": ("Oracle", "Technology"),
    "GOOGL": ("Alphabet", "Communication"),
    "META": ("Meta Platforms", "Communication"),
    "NFLX": ("Netflix", "Communication"),
    "AMZN": ("Amazon", "Consumer"),
    "TSLA": ("Tesla", "Consumer"),
    "HD": ("Home Depot", "Consumer"),
    "COST": ("Costco", "Staples"),
    "WMT": ("Walmart", "Staples"),
    "PG": ("Procter & Gamble", "Staples"),
    "KO": ("Coca-Cola", "Staples"),
    "LLY": ("Eli Lilly", "Health Care"),
    "UNH": ("UnitedHealth", "Health Care"),
    "JNJ": ("Johnson & Johnson", "Health Care"),
    "ABBV": ("AbbVie", "Health Care"),
    "ISRG": ("Intuitive Surgical", "Health Care"),
    "JPM": ("JPMorgan Chase", "Financials"),
    "V": ("Visa", "Financials"),
    "MA": ("Mastercard", "Financials"),
    "BRK-B": ("Berkshire Hathaway", "Financials"),
    "XOM": ("Exxon Mobil", "Energy"),
    "CAT": ("Caterpillar", "Industrials"),
    "GE": ("GE Aerospace", "Industrials"),
    "LIN": ("Linde", "Materials"),
    "NEE": ("NextEra Energy", "Utilities"),
}

# Broad index funds: the "core" that carries most of the stock exposure.
CORE: dict[str, tuple[str, float]] = {
    "VTI": ("Vanguard Total US Stock Market", 0.70),
    "VXUS": ("Vanguard Total International Stock", 0.30),
}

# Bond and cash ETFs with their approximate duration (years), used for rate shocks.
BONDS: dict[str, tuple[str, float]] = {
    "BIL": ("1-3 Month Treasury Bills", 0.1),
    "SHY": ("1-3 Year Treasuries", 1.9),
    "TIP": ("Inflation-Protected Treasuries", 6.7),
    "IEF": ("7-10 Year Treasuries", 7.3),
    "BND": ("Total US Bond Market", 5.9),
    "TLT": ("20+ Year Treasuries", 16.5),
}

GOLD = {"GLD": "SPDR Gold Shares"}
BENCHMARK = "SPY"

# Long-run expected annual returns (nominal, before fees). Deliberately boring:
# no stock is assumed to beat the market, because nobody can promise that.
ASSUMED_RETURN = {
    "equity": 0.070,
    "VXUS": 0.075,
    "BIL": 0.035,
    "SHY": 0.038,
    "TIP": 0.042,
    "IEF": 0.042,
    "BND": 0.045,
    "TLT": 0.046,
    "GLD": 0.040,
}


@dataclass(frozen=True)
class Profile:
    name: str
    label: str
    target_vol: float  # yearly volatility the mix is sized to
    equity_min: float
    equity_max: float
    satellite: float  # share of the stock money that goes into individual stocks
    max_stock: float  # cap on any single company, as a share of the whole portfolio
    gold: float
    bonds: dict[str, float] = field(default_factory=dict)
    max_drawdown: float = 0.20  # the fall this profile is built to tolerate
    blurb: str = ""


PROFILES: dict[str, Profile] = {
    p.name: p
    for p in (
        Profile(
            "conservative", "Conservative", 0.065, 0.20, 0.45, 0.30, 0.025, 0.05,
            {"BIL": 0.25, "SHY": 0.30, "TIP": 0.20, "IEF": 0.25}, 0.12,
            "Capital preservation first. Mostly short bonds and T-bills, a modest slice of stocks.",
        ),
        Profile(
            "balanced", "Balanced", 0.095, 0.40, 0.70, 0.40, 0.04, 0.05,
            {"SHY": 0.20, "TIP": 0.20, "IEF": 0.30, "BND": 0.20, "TLT": 0.10}, 0.25,
            "The classic middle road: growth from stocks, a real bond cushion underneath.",
        ),
        Profile(
            "growth", "Growth", 0.13, 0.60, 0.85, 0.50, 0.06, 0.05,
            {"TIP": 0.20, "IEF": 0.35, "BND": 0.25, "TLT": 0.20}, 0.35,
            "Long horizon, willing to sit through a 30% fall for higher expected growth.",
        ),
        Profile(
            "aggressive", "Aggressive", 0.17, 0.80, 0.97, 0.60, 0.08, 0.03,
            {"IEF": 0.50, "TLT": 0.50}, 0.45,
            "Nearly all stocks, a heavy tilt to the top-scoring companies. Expect deep drawdowns.",
        ),
    )
}


def sector_of(ticker: str) -> str:
    if ticker in STOCKS:
        return STOCKS[ticker][1]
    if ticker in CORE:
        return "Index fund"
    if ticker in BONDS:
        return "Bonds" if ticker != "BIL" else "Cash"
    if ticker in GOLD:
        return "Gold"
    return "Other"


def name_of(ticker: str) -> str:
    for table in (STOCKS, CORE, BONDS):
        if ticker in table:
            return table[ticker][0]
    return GOLD.get(ticker, ticker)


def sleeve_of(ticker: str) -> str:
    if ticker in CORE:
        return "Core index"
    if ticker in BONDS:
        return "Bonds & cash"
    if ticker in GOLD:
        return "Gold"
    return "Top stocks"


def assumed_return(ticker: str, equity: float | None = None) -> float:
    eq = ASSUMED_RETURN["equity"] if equity is None else equity
    if ticker == "VXUS":
        return eq + (ASSUMED_RETURN["VXUS"] - ASSUMED_RETURN["equity"])
    return ASSUMED_RETURN.get(ticker, eq)


def all_tickers(extra: tuple[str, ...] = ()) -> list[str]:
    return sorted(set(STOCKS) | set(CORE) | set(BONDS) | set(GOLD) | {BENCHMARK} | set(extra))
