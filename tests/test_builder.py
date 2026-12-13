import numpy as np
import pandas as pd
import pytest

from portfolio_builder import backtest, builder, data, risk, scoring
from portfolio_builder.cli import main
from portfolio_builder.optimize import cap_weights, port_vol, risk_budget, risk_contributions, shrunk_cov
from portfolio_builder.universe import BONDS, GOLD, PROFILES, STOCKS


@pytest.fixture(scope="module")
def prices():
    return data.demo_prices(data.all_demo_tickers())


@pytest.fixture(scope="module")
def fund(prices):
    return data.demo_fundamentals([t for t in prices.columns if t in STOCKS])


@pytest.fixture(scope="module")
def balanced(prices, fund):
    return builder.build(prices, PROFILES["balanced"], fundamentals=fund)


# ---------- maths ----------

def test_shrunk_cov_is_symmetric_positive_definite(prices):
    cov = shrunk_cov(prices[["VTI", "IEF", "GLD", "NVDA"]].pct_change().dropna())
    assert np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_risk_budget_equalises_risk():
    cov = pd.DataFrame([[0.04, 0.006, 0], [0.006, 0.01, 0], [0, 0, 0.0025]], index=list("abc"), columns=list("abc"))
    w = risk_budget(cov)
    assert w.sum() == pytest.approx(1)
    assert np.allclose(risk_contributions(w, cov), 1 / 3, atol=1e-4)


def test_risk_budget_follows_custom_budgets():
    cov = pd.DataFrame(np.diag([0.04, 0.04]), index=["a", "b"], columns=["a", "b"])
    rc = risk_contributions(risk_budget(cov, pd.Series({"a": 0.8, "b": 0.2})), cov)
    assert rc["a"] == pytest.approx(0.8, abs=1e-4)


def test_cap_weights_respects_cap_and_sum():
    w = cap_weights(pd.Series([0.7, 0.2, 0.1]), 0.4)
    assert w.max() <= 0.4 + 1e-12
    assert w.sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        cap_weights(pd.Series([0.5, 0.5]), 0.3)


# ---------- scoring ----------

def test_rank_z_is_centered_and_neutral_for_missing():
    z = scoring.rank_z(pd.Series([1, 2, 3, 4, np.nan]))
    assert z.iloc[:4].mean() == pytest.approx(0, abs=1e-9)
    assert z.iloc[4] == 0
    assert (scoring.rank_z(pd.Series([1, 2, 3]), higher_is_better=False).diff().dropna() < 0).all()


def test_scores_sorted_and_quality_optional(prices, fund):
    m = scoring.price_metrics(prices[list(STOCKS)], prices["SPY"])
    with_q = scoring.score(m, fund)
    without = scoring.score(m)
    assert with_q["score"].is_monotonic_decreasing
    assert "quality" in with_q and "quality" not in without
    assert {"momentum", "risk_adjusted", "stability", "beta"} <= set(without.columns)


def test_select_respects_sector_cap_and_forced():
    scored = pd.DataFrame({"score": [5, 4, 3, 2, 1], "trend": [0.1, 0.1, 0.1, -0.1, 0.1]}, index=list("ABCDE"))
    sectors = {"A": "x", "B": "x", "C": "x", "D": "y", "E": "z"}
    picks = scoring.select(scored, sectors, n=3, max_per_sector=2, forced=("E",))
    assert picks[0] == "E" and picks == ["E", "A", "B"]
    picks = scoring.select(scored, sectors, n=4, max_per_sector=2)
    assert picks == ["A", "B", "E", "D"]  # downtrend name only used to fill up


def test_styles_change_the_ranking(prices, fund):
    m = scoring.price_metrics(prices[list(STOCKS)], prices["SPY"])
    a = scoring.score(m, fund, scoring.STYLES["growth"]).index[:5].tolist()
    b = scoring.score(m, fund, scoring.STYLES["defensive"]).index[:5].tolist()
    assert a != b


# ---------- builder ----------

def test_weights_sum_to_one_and_are_long_only(balanced):
    assert balanced.weights.sum() == pytest.approx(1)
    assert (balanced.weights > 0).all()


@pytest.mark.parametrize("name", list(PROFILES))
def test_every_profile_hits_its_rules(prices, fund, name):
    p = PROFILES[name]
    a = builder.build(prices, p, fundamentals=fund)
    stocks = a.weights[a.stocks]
    assert stocks.max() <= p.max_stock + 1e-9
    assert p.equity_min - 1e-9 <= a.equity <= p.equity_max + 1e-9
    assert a.exp_vol <= p.target_vol + 1e-3 or a.equity == pytest.approx(p.equity_min)
    assert a.weights[[t for t in a.weights.index if t in GOLD]].sum() == pytest.approx(a.gold)
    assert port_vol(a.weights, a.cov) == pytest.approx(a.exp_vol)


def test_riskier_profiles_hold_more_stocks(prices):
    eq = [builder.build(prices, p).equity for p in PROFILES.values()]
    assert eq == sorted(eq)


def test_include_and_exclude(prices):
    a = builder.build(prices, PROFILES["growth"], include=("NVDA",), exclude=("LLY", "AAPL"))
    assert "NVDA" in a.stocks
    assert "LLY" not in a.weights and "AAPL" not in a.weights


def test_no_lookahead(prices):
    cut = prices.index[-400]
    a = builder.build(prices, PROFILES["balanced"], asof=cut)
    b = builder.build(prices.loc[:cut], PROFILES["balanced"])
    assert a.asof == cut
    pd.testing.assert_series_equal(a.weights, b.weights)


def test_zero_stocks_puts_equity_in_index_funds(prices):
    a = builder.build(prices, PROFILES["balanced"], n_stocks=0)
    assert a.stocks == []
    assert set(a.weights.index) <= {"VTI", "VXUS", "GLD", *BONDS}


def test_orders_whole_shares_spend_the_money(balanced, prices):
    last = prices.iloc[-1]
    o = builder.orders(balanced, last, 50_000)
    assert (o["target_shares"] == np.floor(o["target_shares"])).all()
    assert 0 <= o.attrs["cash_left"] < last[balanced.weights.index].max()
    assert set(o["action"]) <= {"BUY", "HOLD"}  # a pricey share can round to zero


def test_orders_rebalance_existing_holdings(balanced, prices):
    held = pd.Series({"VTI": 100.0, "TSLA": 20.0})
    o = builder.orders(balanced, prices.iloc[-1], 0, held, fractional=True)
    assert o.loc["TSLA", "action"] == "SELL" and o.loc["TSLA", "target_shares"] == 0
    assert o.attrs["total"] == pytest.approx(float((held * prices.iloc[-1][held.index]).sum()))
    assert o["trade_value"].sum() == pytest.approx(0, abs=1e-6)


# ---------- backtest ----------

def test_simulate_matches_buy_and_hold():
    idx = pd.bdate_range("2024-01-01", periods=5)
    px = pd.DataFrame({"A": [100, 110, 121, 121, 133.1], "B": [100, 100, 100, 100, 100]}, index=idx, dtype=float)
    r = backtest.simulate(px, {idx[0]: pd.Series({"A": 0.5, "B": 0.5})}, cost_bps=0)
    end = (1 + r).prod()
    assert end == pytest.approx(0.5 * 1.331 + 0.5)


def test_metrics_known_values():
    r = pd.Series([0.01] * 252, index=pd.bdate_range("2020-01-01", periods=252))
    m = backtest.metrics(r)
    assert m["CAGR"] == pytest.approx(1.01**252 - 1)
    assert m["Max drawdown"] == 0


def test_walk_forward_runs_and_reports(prices):
    bt = backtest.walk_forward(prices, PROFILES["balanced"], n_stocks=6)
    assert len(bt.returns.columns) == 4
    assert bt.returns.index[0] > bt.start
    assert (bt.drawdown <= 0).all().all()
    assert 0 <= backtest.turnover(bt.weights) <= 1


# ---------- risk ----------

def test_crisis_replay_and_what_if(balanced, prices):
    c = risk.crisis_replay(balanced, prices)
    assert len(c) == len(risk.CRISES)
    assert (c["Portfolio"] <= 0).all()
    covid = c.set_index("Crisis").loc["COVID crash"]
    assert covid["Portfolio"] > covid["S&P 500"]  # the cushion works
    w = risk.what_if(balanced, prices).set_index("Scenario")["Portfolio"]
    assert w["Crash −35%, flight to safety"] < w["Stock market −20%"] < 0 < w["Melt-up +25%"]


def test_monte_carlo_basic_properties():
    mc = risk.monte_carlo(0.06, 0.10, years=10, initial=100_000, monthly=500, goal=250_000, paths=4000)
    assert mc.invested == 100_000 + 500 * 120
    b = mc.bands.iloc[-1]
    assert b.p5 < b.p25 < b.p50 < b.p75 < b.p95
    assert 0 < mc.p_goal < 1 and 0 <= mc.p_loss < 0.5
    assert 0.02 < mc.median_cagr < 0.08


def test_monte_carlo_zero_vol_is_deterministic():
    mc = risk.monte_carlo(0.05, 1e-9, years=2, initial=1000, paths=50)
    assert np.median(mc.final) == pytest.approx(1000 * 1.05**2, rel=1e-6)
    assert mc.median_cagr == pytest.approx(0.05, abs=1e-6)


def test_checklist_flags_breaches(balanced, prices):
    crises = risk.crisis_replay(balanced, prices)
    ok = risk.checklist(balanced, crises)
    assert set(ok["Status"]) <= {"PASS", "WARN"}
    bad = risk.checklist(balanced, crises, backtest_dd=-0.9)
    assert bad.iloc[-1]["Status"] == "WARN"


# ---------- CLI ----------

def test_cli_build_and_compare(tmp_path, capsys):
    assert main(["--demo", "-p", "growth", "--stocks", "8", "--goal", "300000", "--out", str(tmp_path)]) == 0
    html = (tmp_path / "plan_growth.html").read_text()
    assert "Safety checklist" in html and "survivorship" in html.lower()
    assert (tmp_path / "orders_growth.csv").exists() and (tmp_path / "scores.csv").exists()
    assert main(["compare", "--demo", "--no-backtest", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Conservative" in out and "Aggressive" in out
    assert (tmp_path / "profiles.png").exists()


def test_cli_holdings_file(tmp_path, capsys):
    f = tmp_path / "h.csv"
    f.write_text("ticker,shares\nvti,50\nTSLA,10\n")
    assert main(["build", "--demo", "--no-backtest", "--amount", "0", "--holdings", str(f), "--out", str(tmp_path)]) == 0
    assert "SELL" in capsys.readouterr().out



def test_cli_holdings_outside_the_universe_are_sold(tmp_path, capsys):
    f = tmp_path / "h.csv"
    f.write_text("ticker,shares\nVTI,10\nARKK,5\n")  # ARKK is not one of the built-in candidates
    assert main(["build", "--demo", "--no-backtest", "--holdings", str(f), "--out", str(tmp_path)]) == 0
    assert any(line.split()[:3] == ["SELL", "5", "ARKK"] for line in capsys.readouterr().out.splitlines())


@pytest.mark.parametrize("content, message", [
    (None, "not found"),
    ("ticker,shares\nVTI,ten\n", "non-numeric share count for VTI"),
    ("symbol,qty\nVTI,1\n", "needs the columns"),
])
def test_cli_bad_holdings_file_gives_a_clear_message(tmp_path, content, message):
    f = tmp_path / "h.csv"
    if content is not None:
        f.write_text(content)
    with pytest.raises(SystemExit, match=message):
        main(["build", "--demo", "--no-backtest", "--holdings", str(f), "--out", str(tmp_path)])

def test_unreadable_price_cache_is_downloaded_again(tmp_path, monkeypatch):
    import sys
    import types

    idx = pd.bdate_range("2024-01-01", periods=100)
    fake = types.SimpleNamespace(download=lambda *a, **k: pd.DataFrame({"Close": np.linspace(10, 20, 100)}, index=idx))
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    monkeypatch.setattr(data, "CACHE", tmp_path)
    path = tmp_path / f"prices_{data._key('1y', 'SPY')}.pkl"
    path.write_bytes(b"not a pickle")
    out = data.fetch_prices(["SPY"], period="1y")
    assert list(out.columns) == ["SPY"] and len(out) == 100
    assert pd.read_pickle(path).equals(out)  # cache rewritten
