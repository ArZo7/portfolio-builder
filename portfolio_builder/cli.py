"""portfolio-builder: build a diversified portfolio of top companies, index funds, bonds and gold."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

import pandas as pd

from . import __version__, backtest, builder, data, risk
from .report import compare_chart, export_csv, render
from .universe import BONDS, CORE, GOLD, PROFILES, STOCKS, all_tickers, name_of

COMMANDS = ("build", "compare", "universe", "profiles")


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--amount", type=float, default=100_000, help="money to invest now (default 100000)")
    p.add_argument("--monthly", type=float, default=0, help="monthly contribution for the projection")
    p.add_argument("--years", type=int, default=15, help="projection horizon in years (default 15)")
    p.add_argument("--goal", type=float, help="target value for the projection, e.g. 500000")
    p.add_argument("--stocks", type=int, default=12, help="how many individual companies to hold (default 12)")
    p.add_argument("--include", default="", help="companies that must be in, comma separated (e.g. NVDA,AMD)")
    p.add_argument("--exclude", default="", help="companies to leave out, comma separated")
    p.add_argument("--equity-return", type=float, help="long-run stock return assumption, e.g. 0.06")
    p.add_argument("--demo", action="store_true", help="offline synthetic data (no internet needed)")
    p.add_argument("--no-fundamentals", action="store_true", help="score on prices only (faster)")
    p.add_argument("--style", choices=["balanced", "growth", "momentum", "defensive"], default="balanced",
                   help="how companies are scored: growth leans on profits and revenue growth (NVIDIA-type names)")
    p.add_argument("--allow-downtrend", action="store_true", help="do not prefer companies above their 200-day average")
    p.add_argument("--no-backtest", action="store_true", help="skip the walk-forward test")
    p.add_argument("--out", default="reports", help="output folder (default reports)")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="portfolio-builder", description=__doc__)
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build", help="build one portfolio with a full report (default command)")
    b.add_argument("--profile", "-p", choices=list(PROFILES), default="balanced")
    b.add_argument("--target-vol", type=float, help="override the profile's volatility target, e.g. 0.11")
    b.add_argument("--holdings", help="CSV of what you own now (ticker,shares) to get a rebalance list")
    b.add_argument("--fractional", action="store_true", help="allow fractional shares in the order list")
    b.add_argument("--open", action="store_true", help="open the report in your browser")
    _common(b)
    c = sub.add_parser("compare", help="build every risk profile side by side")
    _common(c)
    sub.add_parser("universe", help="list the candidate companies and funds")
    sub.add_parser("profiles", help="describe the four risk profiles")
    return ap


def _split(s: str) -> tuple[str, ...]:
    return tuple(t.strip().upper() for t in s.split(",") if t.strip())


def _load(args, held: tuple[str, ...] = ()) -> tuple[pd.DataFrame, pd.DataFrame | None, str]:
    """Prices for the universe, --include and anything already held (so it can be sold), plus fundamentals."""
    extra = _split(args.include)
    if args.demo:
        tickers = all_tickers(extra + held)
        prices = data.demo_prices(tickers)
        fund = None if args.no_fundamentals else data.demo_fundamentals([t for t in tickers if t in STOCKS or t in extra])
        return prices, fund, "synthetic demo"
    print("Downloading 15 years of prices…", file=sys.stderr)
    prices = data.fetch_prices(all_tickers(extra + held))
    fund = None
    if not args.no_fundamentals:
        print("Fetching company fundamentals…", file=sys.stderr)
        fund = data.fetch_fundamentals(sorted(set(STOCKS) | set(extra)))
    return prices, fund, "Yahoo Finance"


def _read_holdings(path: str) -> pd.Series:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise SystemExit(f"holdings file not found: {path}") from None
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        raise SystemExit(f"could not read holdings file {path}: {e}") from None
    df.columns = [str(c).strip().lower() for c in df.columns]
    if not {"ticker", "shares"} <= set(df.columns):
        raise SystemExit("holdings CSV needs the columns ticker,shares")
    df = df.dropna(subset=["ticker"])
    shares = pd.to_numeric(df["shares"], errors="coerce")
    bad = df.loc[shares.isna(), "ticker"].astype(str).tolist()
    if bad:
        raise SystemExit(f"holdings CSV has a missing or non-numeric share count for {', '.join(bad)}")
    return shares.groupby(df["ticker"].astype(str).str.upper().str.strip()).sum()


def _print_plan(a: builder.Allocation, orders: pd.DataFrame, checks: pd.DataFrame, crises: pd.DataFrame,
                mc: risk.MonteCarlo | None, bt: backtest.BacktestResult | None) -> None:
    print()
    print(builder.summary_line(a))
    print()
    t = a.table()
    print(f"  {'Ticker':<7}{'Name':<36}{'Sleeve':<14}{'Weight':>7}{'Risk':>7}")
    for tk, r in t.iterrows():
        print(f"  {tk:<7}{r['name'][:34]:<36}{r.sleeve:<14}{r.weight:>7.1%}{r.risk_share:>7.1%}")
    print()
    print("Safety checklist")
    for _, r in checks.iterrows():
        mark = "PASS" if r["Status"] == "PASS" else "WARN"
        v = f"{r['Value']:.1%}"
        print(f"  [{mark}] {r['Check']}: {v}")
    if len(crises):
        print()
        print("Crisis replay (peak to trough)")
        for _, r in crises.iterrows():
            print(f"  {r['Crisis']:<26} portfolio {r['Portfolio']:>7.1%}   60/40 {r['60/40']:>7.1%}   S&P 500 {r['S&P 500']:>7.1%}")
    if bt is not None:
        print()
        print(f"Walk-forward since {bt.start:%b %Y} (rebuilt quarterly, 10 bp costs)")
        print(bt.table[["CAGR", "Volatility", "Sharpe", "Max drawdown", "Worst year"]].to_string(
            float_format=lambda x: f"{x:.2f}", formatters={c: "{:.1%}".format for c in
                                                         ("CAGR", "Volatility", "Max drawdown", "Worst year")}))
        print("  (Survivorship bias: the candidate list is today's winners. Trust the 'core only' line more.)")
    if mc is not None:
        print()
        import numpy as np

        line = (f"Projection over {mc.years}y: median ${np.median(mc.final):,.0f}, bad case (1 in 20) "
                f"${np.percentile(mc.final, 5):,.0f}, put in ${mc.invested:,.0f}")
        if mc.p_goal is not None:
            line += f", chance of reaching ${mc.goal:,.0f}: {mc.p_goal:.0%}"
        print(line)
    buys = orders[orders["action"] != "HOLD"]
    if len(buys):
        print()
        print(f"Orders for ${orders.attrs['total']:,.0f}")
        for tk, r in buys.iterrows():
            print(f"  {r.action:<4} {abs(r.trade_shares):>9,.4g} {tk:<6} @ ${r.price:>9,.2f}  = ${abs(r.trade_value):>10,.0f}")
        print(f"  cash left ${orders.attrs['cash_left']:,.0f}")
    for n in a.notes:
        print(f"note: {n}")


def cmd_build(args) -> int:
    holdings = _read_holdings(args.holdings) if args.holdings else None
    prices, fund, source = _load(args, tuple(holdings.index) if holdings is not None else ())
    profile = PROFILES[args.profile]
    a = builder.build(prices, profile, args.stocks, fund, include=_split(args.include), exclude=_split(args.exclude),
                      equity_return=args.equity_return, target_vol=args.target_vol, style=args.style,
                      require_uptrend=not args.allow_downtrend)
    last = prices.ffill().iloc[-1]
    if holdings is not None:
        unpriced = [t for t in holdings.index if pd.isna(last.get(t))]
        if unpriced:
            raise SystemExit(f"no price found for {', '.join(unpriced)} in your holdings; check the tickers")
    orders = builder.orders(a, last, args.amount, holdings, args.fractional)
    crises = risk.crisis_replay(a, prices)
    shocks = risk.what_if(a, prices)
    mc = risk.monte_carlo(a.exp_return, a.exp_vol, args.years, orders.attrs["total"], args.monthly, args.goal)
    bt = None
    if not args.no_backtest:
        print("Running the walk-forward test…", file=sys.stderr)
        bt = backtest.walk_forward(prices, profile, args.stocks, include=_split(args.include), exclude=_split(args.exclude),
                                      style=args.style)
    checks = risk.checklist(a, crises, mc, bt.table.iloc[0]["Max drawdown"] if bt is not None else None)
    _print_plan(a, orders, checks, crises, mc, bt)
    out = Path(args.out)
    path = render(a, out, crises=crises, shocks=shocks, checks=checks, orders=orders, mc=mc, bt=bt, source=source,
                  amount=args.amount, monthly=args.monthly)
    export_csv(a, orders, out)
    print()
    print(f"Report: {path.resolve()}")
    print("Educational tool, not investment advice.")
    if args.open:
        webbrowser.open(path.resolve().as_uri())
    return 0


def cmd_compare(args) -> int:
    prices, fund, source = _load(args)
    rows, stats = {}, {}
    for prof in PROFILES.values():
        a = builder.build(prices, prof, args.stocks, fund, include=_split(args.include),
                          exclude=_split(args.exclude), equity_return=args.equity_return, style=args.style,
                      require_uptrend=not args.allow_downtrend)
        crises = risk.crisis_replay(a, prices)
        mc = risk.monte_carlo(a.exp_return, a.exp_vol, args.years, args.amount, args.monthly, args.goal)
        rows[prof.label] = a.by_sleeve()
        s = {"Stocks": a.equity, "Exp. vol": a.exp_vol, "Return assumption": a.exp_return,
             "Worst crisis": crises["Portfolio"].min() if len(crises) else float("nan"),
             "Median end value": float(pd.Series(mc.final).median()), "Bad case (5%)": float(pd.Series(mc.final).quantile(0.05)),
             "P(loss)": mc.p_loss}
        if mc.p_goal is not None:
            s["P(goal)"] = mc.p_goal
        if not args.no_backtest:
            bt = backtest.walk_forward(prices, prof, args.stocks, style=args.style)
            s["Backtest CAGR"] = bt.table.iloc[0]["CAGR"]
            s["Backtest max DD"] = bt.table.iloc[0]["Max drawdown"]
        stats[prof.label] = s
    table = pd.DataFrame(stats).T
    money = {"Median end value", "Bad case (5%)"}
    print(f"\nAll profiles · {source} · ${args.amount:,.0f} + ${args.monthly:,.0f}/month over {args.years} years\n")
    print(table.to_string(formatters={c: ("${:,.0f}".format if c in money else "{:.1%}".format) for c in table.columns}))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    compare_chart(pd.DataFrame(rows).T.fillna(0), out / "profiles.png")
    table.to_csv(out / "profiles.csv", float_format="%.6f")
    print(f"\nChart: {(out / 'profiles.png').resolve()}")
    return 0


def cmd_universe(_args) -> int:
    print("Candidate companies")
    for t, (n, s) in STOCKS.items():
        print(f"  {t:<7}{n:<26}{s}")
    print("\nIndex core")
    for t, (n, w) in CORE.items():
        print(f"  {t:<7}{n:<40}{w:.0%} of the core")
    print("\nBonds and cash")
    for t, (n, d) in BONDS.items():
        print(f"  {t:<7}{n:<40}duration ~{d:g}y")
    print("\nGold")
    for t in GOLD:
        print(f"  {t:<7}{name_of(t)}")
    return 0


def cmd_profiles(_args) -> int:
    for p in PROFILES.values():
        bonds = ", ".join(f"{t} {w:.0%}" for t, w in p.bonds.items())
        print(f"{p.label}  (target volatility {p.target_vol:.1%}, built to tolerate a {p.max_drawdown:.0%} fall)")
        print(f"  {p.blurb}")
        print(f"  stocks {p.equity_min:.0%}–{p.equity_max:.0%}, of which {p.satellite:.0%} in individual companies"
              f" (max {p.max_stock:.1%} each) · gold {p.gold:.0%} · bonds: {bonds}\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0] not in COMMANDS and argv[0] not in ("-h", "--help", "--version")):
        argv = ["build", *argv]
    args = parser().parse_args(argv)
    return {"build": cmd_build, "compare": cmd_compare, "universe": cmd_universe, "profiles": cmd_profiles}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
