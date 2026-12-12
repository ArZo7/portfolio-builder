"""Self-contained HTML report (charts embedded as PNG) plus CSV exports."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import BacktestResult
from .builder import Allocation
from .risk import MonteCarlo
from .scoring import reasons
from .universe import name_of, sector_of

# Validated categorical palette, fixed order (blue, orange, aqua, yellow).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SLEEVE_COLOR = {"Top stocks": SERIES[0], "Core index": SERIES[1], "Bonds & cash": SERIES[2], "Gold": SERIES[3]}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "axes.titlesize": 11, "axes.titlecolor": INK, "legend.frameon": False,
    })
    return plt


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=144, bbox_inches="tight", facecolor="white")
    fig.clf()
    return base64.b64encode(buf.getvalue()).decode()


def allocation_chart(a: Allocation, path: Path | None = None) -> str:
    plt = _setup()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
    s = a.by_sleeve()
    ax1.pie(s.values, colors=[SLEEVE_COLOR[k] for k in s.index], startangle=90, counterclock=False,
            wedgeprops={"width": 0.38, "edgecolor": "white", "linewidth": 2})
    ax1.text(0, 0.08, f"{a.exp_vol:.1%}", ha="center", va="center", fontsize=18, fontweight="bold", color=INK)
    ax1.text(0, -0.16, "expected volatility", ha="center", va="center", fontsize=9, color=INK2)
    ax1.legend([f"{k}  {v:.0%}" for k, v in s.items()], loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax1.set_title("Where the money goes")
    w = a.weights.sort_values()
    ax2.barh(range(len(w)), w.values, color=[SLEEVE_COLOR[_sleeve(t)] for t in w.index], height=0.72,
             edgecolor="white", linewidth=1)
    ax2.set_yticks(range(len(w)), w.index, fontsize=8)
    ax2.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax2.grid(axis="y", visible=False)
    for i, v in enumerate(w.values):
        ax2.text(v + w.max() * 0.01, i, f"{v:.1%}", va="center", fontsize=7, color=INK2)
    ax2.set_title("Every holding")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=144, bbox_inches="tight", facecolor="white")
    return _png(fig)


def _sleeve(t: str) -> str:
    from .universe import sleeve_of

    return sleeve_of(t)


def backtest_chart(bt: BacktestResult, path: Path | None = None) -> str:
    plt = _setup()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    wealth, dd = bt.wealth, bt.drawdown
    for i, col in enumerate(wealth.columns):
        lw = 2.2 if i == 0 else 1.6
        ax1.plot(wealth.index, wealth[col], color=SERIES[i % 4], lw=lw, label=col)
        ax2.plot(dd.index, dd[col], color=SERIES[i % 4], lw=1.2 if i else 1.6)
    ax1.set_yscale("log")
    lo, hi = float(wealth.min().min()), float(wealth.max().max())
    ticks = [t for t in (0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20) if lo * 0.95 <= t <= hi * 1.05]
    ax1.set_yticks(ticks, [f"{t:g}×" for t in ticks])
    ax1.yaxis.set_minor_formatter(lambda x, _: "")
    ax1.legend(loc="upper left")
    ax1.set_title(f"Walk-forward test, rebuilt every quarter since {bt.start:%b %Y}  (growth of $1, log scale)")
    ax2.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax2.set_title("Drawdown from the previous peak")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=144, bbox_inches="tight", facecolor="white")
    return _png(fig)


def monte_carlo_chart(mc: MonteCarlo, path: Path | None = None) -> str:
    plt = _setup()
    fig, ax = plt.subplots(figsize=(11, 4.4))
    yrs = mc.months / 12
    b = mc.bands
    ax.fill_between(yrs, b.p5, b.p95, color=SERIES[0], alpha=0.14, lw=0, label="90% of outcomes")
    ax.fill_between(yrs, b.p25, b.p75, color=SERIES[0], alpha=0.28, lw=0, label="middle 50%")
    ax.plot(yrs, b.p50, color=SERIES[0], lw=2.2, label="median")
    invested = mc.bands.p50.iloc[0] + (mc.invested - mc.bands.p50.iloc[0]) * mc.months / mc.months[-1]
    ax.plot(yrs, invested, color=INK2, lw=1.2, ls="--", label="money put in")
    if mc.goal:
        ax.axhline(mc.goal, color=SERIES[1], lw=1.4, ls=":", label=f"goal ${mc.goal:,.0f}")
    for col in ("p5", "p50", "p95"):
        ax.annotate(f"${b[col].iloc[-1]:,.0f}", (yrs[-1], b[col].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.yaxis.set_major_formatter(lambda x, _: f"${x / 1e3:,.0f}k")
    ax.set_xlabel("years")
    ax.set_xlim(0, yrs[-1] * 1.08)
    ax.legend(loc="upper left")
    ax.set_title(f"{len(mc.final):,} simulated futures over {mc.years} years (fat-tailed, long-run assumptions)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=144, bbox_inches="tight", facecolor="white")
    return _png(fig)


def compare_chart(rows: pd.DataFrame, path: Path | None = None) -> str:
    """Capital vs risk by sleeve for each profile, side by side."""
    plt = _setup()
    fig, ax = plt.subplots(figsize=(11, 3.8))
    sleeves = list(SLEEVE_COLOR)
    left = np.zeros(len(rows))
    for s in sleeves:
        vals = rows.get(s, pd.Series(0.0, index=rows.index)).fillna(0).to_numpy()
        ax.barh(rows.index, vals, left=left, color=SLEEVE_COLOR[s], edgecolor="white", linewidth=2, label=s, height=0.6)
        for i, v in enumerate(vals):
            if v >= 0.06:
                ax.text(left[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white")
        left += vals
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    ax.set_title("How each profile splits the money")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=144, bbox_inches="tight", facecolor="white")
    return _png(fig)


# ---------- HTML ----------

CSS = """
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;color:#191919;background:#f6f7f9;margin:0}
main{max-width:1120px;margin:0 auto;padding:28px 22px 60px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:19px;margin:34px 0 10px}
.sub{color:#666;margin:0 0 20px}.card{background:#fff;border-radius:12px;padding:18px 20px;margin:14px 0;
box-shadow:0 1px 3px rgba(0,0,0,.06)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}
.kpi{background:#fff;border-radius:12px;padding:14px 16px;box-shadow:0 1px 3px rgba(0,0,0,.06)}
.kpi b{display:block;font-size:24px;margin-top:4px}.kpi span{color:#666;font-size:12.5px}
img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:7px 9px;border-bottom:1px solid #eee;text-align:right}th{color:#666;font-weight:600;background:#fafafa}
td:first-child,th:first-child,td.l,th.l{text-align:left}
.pass{color:#0a7d1d;font-weight:700}.warn{color:#b54708;font-weight:700}
.chip{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.note{background:#fff8e6;border-left:4px solid #f2a600;padding:12px 16px;border-radius:8px;color:#4d3b00;font-size:13.5px}
.muted{color:#666;font-size:12.5px}code{background:#eef1f5;padding:1px 5px;border-radius:4px}
"""


def _pct(x, digits=1, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:+.{digits}%}" if sign else f"{x:.{digits}%}"


def _table(df: pd.DataFrame, fmt: dict | None = None, left: tuple = ()) -> str:
    fmt = fmt or {}
    head = "".join(f"<th class='{'l' if c in left else ''}'>{html.escape(str(c))}</th>" for c in [""] + list(df.columns))
    rows = []
    for idx, r in df.iterrows():
        cells = [f"<td>{html.escape(str(idx))}</td>"]
        for c in df.columns:
            v = r[c]
            s = fmt[c](v) if c in fmt else (f"{v:,.2f}" if isinstance(v, float) else html.escape(str(v)))
            cells.append(f"<td class='{'l' if c in left else ''}'>{s}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>"


def render(a: Allocation, out_dir: Path, *, crises: pd.DataFrame, shocks: pd.DataFrame, checks: pd.DataFrame,
           orders: pd.DataFrame, mc: MonteCarlo | None = None, bt: BacktestResult | None = None,
           source: str = "Yahoo Finance", amount: float = 0, monthly: float = 0) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = a.profile
    passed = int((checks["Status"] == "PASS").sum())
    k = [
        ("Profile", p.label, p.blurb.split(".")[0]),
        ("Stocks · bonds · gold", f"{a.equity:.0%}·{a.bonds:.0%}·{a.gold:.0%}", "share of the money"),
        ("Expected volatility", _pct(a.exp_vol), f"target {p.target_vol:.1%}"),
        ("Return assumption", _pct(a.exp_return), "long-run, per year, not a forecast"),
        ("Safety checks", f"{passed}/{len(checks)}", "passed"),
    ]
    if bt is not None:
        m = bt.table.iloc[0]
        k.append(("Walk-forward CAGR", _pct(m["CAGR"]), f"max drawdown {_pct(m['Max drawdown'])}"))
    if mc is not None and mc.p_goal is not None:
        k.append(("Chance of reaching goal", f"{mc.p_goal:.0%}", f"${mc.goal:,.0f} in {mc.years} years"))
    kpis = "".join(f"<div class='kpi'><span>{a_}</span><b>{b_}</b><span>{c_}</span></div>" for a_, b_, c_ in k)

    parts = [f"<h1>Portfolio plan: {p.label}</h1>",
             f"<p class='sub'>Built {a.asof:%d %b %Y} from {html.escape(source)} data · "
             f"{len(a.weights)} holdings · {len(a.stocks)} hand-picked companies</p>",
             f"<div class='kpis'>{kpis}</div>",
             f"<div class='card'><img src='data:image/png;base64,{allocation_chart(a, out_dir / 'allocation.png')}'></div>"]

    # holdings
    t = a.table()
    t["weight_s"] = t["weight"].map(_pct)
    t["risk_s"] = t["risk_share"].map(_pct)
    rows = "".join(
        f"<tr><td><span class='chip' style='background:{SLEEVE_COLOR[r.sleeve]}'></span>{tk}</td>"
        f"<td class='l'>{html.escape(r['name'])}</td><td class='l'>{r.sleeve}</td><td class='l'>{r.sector}</td>"
        f"<td>{r.weight_s}</td><td>{r.risk_s}</td></tr>" for tk, r in t.iterrows())
    parts.append("<h2>Holdings</h2><div class='card'><table><tr><th>Ticker</th><th class='l'>Name</th>"
                 "<th class='l'>Sleeve</th><th class='l'>Sector</th><th>Weight</th><th>Share of risk</th></tr>"
                 f"{rows}</table><p class='muted'>Share of risk: how much of the portfolio's ups and downs each "
                 "holding causes. Stocks carry far more risk than their weight; bonds far less.</p></div>")
    rs = a.risk_by_sleeve()
    parts.append("<div class='card'><b>Money vs risk by sleeve</b><table><tr><th>Sleeve</th><th>Money</th>"
                 "<th>Risk</th></tr>" + "".join(
                     f"<tr><td><span class='chip' style='background:{SLEEVE_COLOR[s]}'></span>{s}</td>"
                     f"<td>{_pct(v)}</td><td>{_pct(rs.get(s, 0))}</td></tr>" for s, v in a.by_sleeve().items())
                 + "</table></div>")

    # stock picks
    sc = a.scores
    if len(a.stocks):
        cols = [c for c in ("score", "momentum", "risk_adjusted", "stability", "quality") if c in sc]
        body = []
        for tk in a.stocks:
            r = sc.loc[tk]
            body.append(
                f"<tr><td>{tk}</td><td class='l'>{html.escape(name_of(tk))}</td><td class='l'>{sector_of(tk)}</td>"
                + "".join(f"<td>{r[c]:+.2f}</td>" for c in cols)
                + f"<td>{_pct(r['ret_1y'], 0, True)}</td><td>{_pct(r['vol'], 0)}</td><td>{_pct(r['max_dd_3y'], 0)}</td>"
                f"<td class='l'>{html.escape(reasons(r))}</td></tr>")
        head = "".join(f"<th>{c.replace('_', ' ')}</th>" for c in cols)
        parts.append(
            "<h2>Why these companies</h2><div class='card'><table><tr><th>Ticker</th><th class='l'>Name</th>"
            f"<th class='l'>Sector</th>{head}<th>1y</th><th>Vol</th><th>3y max DD</th><th class='l'>Reason</th></tr>"
            f"{''.join(body)}</table><p class='muted'>Scores are ranks scaled to about −1.7…+1.7 within "
            f"{len(sc)} candidates. Momentum = 12-1 and 6-month return; risk-adjusted = 3-year Sharpe; stability = low "
            "volatility and shallow drawdowns; quality = ROE, margins, growth, low debt. At most 3 per sector, "
            "companies in an uptrend first.</p></div>")
        rest = [x for x in sc.index if x not in a.stocks][:10]
        if rest:
            parts.append("<div class='card'><b>Next in line</b> (scored, not picked): "
                         + ", ".join(f"{x} ({sc.loc[x, 'score']:+.2f})" for x in rest) + "</div>")

    # orders
    if amount > 0 or orders["current_shares"].abs().sum() > 0:
        o = orders[orders["action"] != "HOLD"]
        body = "".join(
            f"<tr><td>{tk}</td><td class='l'>{r.action}</td><td>{abs(r.trade_shares):,.4g}</td><td>${r.price:,.2f}</td>"
            f"<td>${abs(r.trade_value):,.0f}</td><td>{_pct(r.weight)}</td></tr>" for tk, r in o.iterrows())
        parts.append(f"<h2>Order list for ${orders.attrs['total']:,.0f}</h2><div class='card'><table><tr><th>Ticker</th>"
                     "<th class='l'>Action</th><th>Shares</th><th>Price</th><th>Amount</th><th>Target</th></tr>"
                     f"{body}</table><p class='muted'>Cash left over after whole shares: "
                     f"${orders.attrs['cash_left']:,.0f}. Prices are the last close; check live quotes before trading.</p></div>")

    # safety
    rows = []
    for _, r in checks.iterrows():
        is_pct = True
        v = _pct(r["Value"]) if is_pct else f"{r['Value']:.1f}"
        lim = ("≤ " if r["Kind"] == "max" else "≥ ") + (_pct(r["Limit"]) if is_pct else f"{r['Limit']:.0f}")
        cls = "pass" if r["Status"] == "PASS" else "warn"
        rows.append(f"<tr><td>{html.escape(r['Check'])}</td><td>{v}</td><td>{lim}</td>"
                    f"<td class='{cls}'>{'✓ PASS' if cls == 'pass' else '! WARN'}</td></tr>")
    parts.append("<h2>Safety checklist</h2><div class='card'><table><tr><th>Check</th><th>Value</th><th>Limit</th>"
                 f"<th>Status</th></tr>{''.join(rows)}</table><p class='muted'>Pain limit for this profile: a "
                 f"{p.max_drawdown:.0%} fall from peak.</p></div>")

    # stress
    cr = crises.copy()
    parts.append("<h2>Crisis replay: today's weights through real crashes</h2><div class='card'>" + _table(
        cr.set_index("Crisis")[["From", "To", "Portfolio", "60/40", "S&P 500"]],
        {"Portfolio": _pct, "60/40": _pct, "S&P 500": _pct}, left=("From", "To"))
        + "<p class='muted'>Peak-to-trough loss inside each window. Holdings that were not trading yet are "
          "approximated with the market times their beta.</p></div>")
    parts.append("<h2>What-if shocks</h2><div class='card'>" + _table(
        shocks.set_index("Scenario"), {"Portfolio": lambda v: _pct(v, 1, True)}) + "</div>")

    if mc is not None:
        lines = [f"Money put in: <b>${mc.invested:,.0f}</b>",
                 f"Median outcome: <b>${np.median(mc.final):,.0f}</b> (about {_pct(mc.median_cagr)}/yr)",
                 f"Bad case (1 in 20): <b>${np.percentile(mc.final, 5):,.0f}</b>",
                 f"Chance of ending below what you put in: <b>{mc.p_loss:.0%}</b>",
                 f"1-in-20 worst first year: <b>{_pct(mc.bad_year, 1, True)}</b>"]
        if mc.p_goal is not None:
            lines.insert(0, f"Chance of reaching ${mc.goal:,.0f}: <b>{mc.p_goal:.0%}</b>")
        parts.append("<h2>The next years, simulated</h2><div class='card'>"
                     f"<img src='data:image/png;base64,{monte_carlo_chart(mc, out_dir / 'monte_carlo.png')}'>"
                     f"<p>{' · '.join(lines)}</p><p class='muted'>Uses the long-run return assumptions and today's "
                     "volatility, with fat tails (Student-t, 5 degrees of freedom). Past winners are not assumed to "
                     "keep winning.</p></div>")

    if bt is not None:
        fmts = {c: _pct for c in ("CAGR", "Volatility", "Max drawdown", "Worst year", "Best year")}
        fmts["Final multiple"] = lambda v: f"{v:.2f}×"
        fmts["Longest underwater (days)"] = lambda v: f"{v:,.0f}"
        parts.append("<h2>Walk-forward test</h2><div class='card'>"
                     f"<img src='data:image/png;base64,{backtest_chart(bt, out_dir / 'backtest.png')}'>"
                     + _table(bt.table, fmts) +
                     "</div><div class='note'><b>Read this before trusting the backtest.</b> The candidate list is "
                     "today's giants, so the test already knows NVIDIA, Lilly and Broadcom became winners "
                     "(survivorship bias). The <i>core only</i> line uses the same stock/bond/gold mix with index "
                     "funds instead of picks; the honest expectation for the future sits much closer to it. "
                     "Company fundamentals are not used in the test because their history is not available.</div>")
    if a.notes:
        parts.append("<div class='note'>" + "<br>".join(html.escape(n) for n in a.notes) + "</div>")
    parts.append("<p class='muted' style='margin-top:30px'>Educational tool, not investment advice. Estimates come "
                 "from past data and fixed assumptions and can be badly wrong. Made with portfolio-builder.</p>")
    doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Portfolio plan: {p.label}</title>"
           f"<meta name='viewport' content='width=device-width,initial-scale=1'><style>{CSS}</style></head>"
           f"<body><main>{''.join(parts)}</main></body></html>")
    path = out_dir / f"plan_{p.name}.html"
    path.write_text(doc, encoding="utf-8")
    return path


def export_csv(a: Allocation, orders: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = out_dir / f"weights_{a.profile.name}.csv"
    a.table().to_csv(p1, float_format="%.6f")
    p2 = out_dir / f"orders_{a.profile.name}.csv"
    orders.to_csv(p2, float_format="%.4f")
    p3 = out_dir / "scores.csv"
    a.scores.to_csv(p3, float_format="%.4f")
    return [p1, p2, p3]
