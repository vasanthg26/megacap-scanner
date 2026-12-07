"""Tests for the dynamic multi-factor agent: universe, alpha engine, optimizer, runner.

Synthetic prices in in-memory DuckDB only — no network calls.
"""

import numpy as np
import pandas as pd
import pytest
import duckdb

from scanner.ingest.universe import (
    DynamicUniverseSelector, ensure_universe_schema, load_panel, compute_addv, SECTOR_ETFS,
)
from scanner.signals.alpha_engine import (
    AlphaConfig, AlphaEngine, rank_demean, factor_residual_momentum,
)
from scanner.portfolio.optimizer import (
    OptimizerConfig, optimize, calibrate_zeta, linear_tcost, effective_returns,
)
from scanner.backtest.agent_runner import AgentConfig, run_agent_backtest


def _synthetic_conn(n_tickers=80, n_days=420, seed=0, planted=0.0):
    """Pool of random-walk stocks + SPY + sector ETFs.

    planted > 0 adds next-day drift proportional to the sign of each stock's
    trailing 20d residual return, so a momentum-type alpha has real IC."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    m = rng.normal(0.0003, 0.01, n_days)
    tickers = [f"T{i:03d}" for i in range(n_tickers)]
    rows = []
    for t in tickers + ["SPY"] + SECTOR_ETFS:
        if t == "SPY":
            r = m.copy()
        else:
            b = rng.uniform(0.6, 1.4)
            eps = rng.normal(0, 0.015, n_days)
            if planted and t.startswith("T"):
                csum = np.cumsum(eps)
                mom = np.zeros(n_days)
                mom[21:] = np.sign(csum[20:-1] - csum[:-21])
                eps = eps + planted * mom
            r = b * m + eps
        p = 40 * np.exp(np.cumsum(r))
        o = p * np.exp(rng.normal(0, 0.002, n_days))
        v = rng.integers(200_000, 5_000_000) * np.exp(rng.normal(0, 0.2, n_days))
        rows += [(t, d.date(), oo, pp, pp, pp, int(vv), pp, "massive")
                 for d, pp, oo, vv in zip(dates, p, o, v)]
    conn = duckdb.connect(":memory:")
    ensure_universe_schema(conn)
    df = pd.DataFrame(rows, columns=["ticker", "date", "open", "high", "low", "close",
                                     "volume", "adj_close", "source"])
    conn.register("_rows", df)
    conn.execute("INSERT INTO universe_prices SELECT * FROM _rows")
    conn.unregister("_rows")
    return conn


# ── Universe ────────────────────────────────────────────────────────────────

def test_universe_size_and_rebalance_cadence():
    conn = _synthetic_conn()
    panel = load_panel(conn)
    sel = DynamicUniverseSelector(n_addv=20, d_addv=20, d_r=20)
    member = sel.select(panel)
    counts = member.sum(axis=1)
    assert set(counts[counts > 0].unique()) == {20}
    # membership only changes on rebalance days
    changes = member.ne(member.shift()).any(axis=1)
    rebal = set(sel.rebalance_dates(panel.dates))
    assert all(d in rebal for d in changes[changes].index[1:])
    assert not member[["SPY"] + SECTOR_ETFS].any().any()


def test_universe_has_no_lookahead():
    """Changing prices/volume on day t and later must not change membership on day t."""
    conn = _synthetic_conn()
    panel = load_panel(conn)
    sel = DynamicUniverseSelector(n_addv=20, d_addv=20, d_r=20)
    base = sel.select(panel)
    t = sel.rebalance_dates(panel.dates)[3]
    # Blow up the dollar volume of the smallest name from day t onward.
    smallest = compute_addv(panel).shift(1).loc[t].drop(["SPY"] + SECTOR_ETFS).idxmin()
    panel.volume.loc[t:, smallest] *= 1e6
    after = sel.select(panel)
    pd.testing.assert_series_equal(base.loc[t], after.loc[t])


# ── Alpha engine ─────────────────────────────────────────────────────────────

def test_rank_demean_sums_to_zero_over_members():
    raw = pd.DataFrame([[3.0, 1.0, np.nan, 2.0], [1.0, 2.0, 3.0, 4.0]], columns=list("ABCD"))
    member = pd.DataFrame([[True, True, True, False], [True, True, True, True]], columns=list("ABCD"))
    s = rank_demean(raw, member)
    assert s.loc[0, "C"] == 0.0          # member, missing data -> neutral
    assert np.isnan(s.loc[0, "D"])        # non-member -> NaN
    np.testing.assert_allclose(s.sum(axis=1).to_numpy(), 0.0, atol=1e-12)
    assert s.loc[1].abs().max() <= 0.5


def test_alpha_engine_no_lookahead():
    conn = _synthetic_conn()
    panel = load_panel(conn)
    member = DynamicUniverseSelector(n_addv=20).select(panel)
    eng = AlphaEngine(AlphaConfig(factors=("relative_strength", "residual_momentum", "divergence", "rotation")))
    a1 = eng.run(panel, member)
    t = panel.dates[350]
    panel.close.loc[panel.dates[351]:] *= 1.5 + np.random.default_rng(1).random(panel.close.shape[1])
    a2 = eng.run(panel, member)
    pd.testing.assert_series_equal(a1.composite.loc[t], a2.composite.loc[t])


def test_residual_momentum_ranks_planted_winner_high():
    conn = _synthetic_conn(n_tickers=10, n_days=400, seed=3)
    panel = load_panel(conn)
    # Give T000 a strong idiosyncratic drift in the momentum window (not the skip month).
    r = panel.close.pct_change()
    r.iloc[100:370, r.columns.get_loc("T000")] += 0.004
    panel.close = 40 * (1 + r.fillna(0)).cumprod()
    f = factor_residual_momentum(panel)
    stocks = [c for c in panel.close.columns if c.startswith("T")]
    assert f.loc[panel.dates[-1], stocks].idxmax() == "T000"


# ── Optimizer ────────────────────────────────────────────────────────────────

def test_zeta_calibrates_to_target_mean_cost():
    sigma = pd.Series([0.01, 0.02, 0.03])
    addv = pd.Series([1e8, 5e7, 2e8])
    z = calibrate_zeta(sigma, addv, 10.0)
    assert linear_tcost(sigma, addv, z).mean() == pytest.approx(0.001)


def test_effective_return_filter():
    E = pd.Series({"A": 0.003, "B": -0.0005, "C": -0.004})
    tau = pd.Series({"A": 0.001, "B": 0.001, "C": 0.001})
    eff = effective_returns(E, tau)
    assert eff["A"] == pytest.approx(0.002)
    assert eff["B"] == 0.0
    assert eff["C"] == pytest.approx(-0.003)


@pytest.mark.parametrize("cov", ["diagonal", "factor"])
def test_optimizer_neutral_gross_and_bounds(cov):
    rng = np.random.default_rng(5)
    idx = [f"S{i}" for i in range(40)]
    E = pd.Series(rng.normal(0, 0.01, 40), index=idx)
    sigma = pd.Series(rng.uniform(0.01, 0.03, 40), index=idx)
    addv = pd.Series(rng.uniform(5e7, 5e8, 40), index=idx)
    beta = pd.Series(rng.uniform(0.5, 1.5, 40), index=idx)
    cfg = OptimizerConfig(covariance=cov, book_size=1e6, max_adv_frac=0.0005)
    res = optimize(E, sigma, addv, cfg, beta=beta, var_m=1e-4)
    w = res.weights
    assert abs(w.sum()) < 1e-9
    assert w.abs().sum() <= 1.0 + 1e-9
    cap = cfg.max_adv_frac * addv / cfg.book_size
    assert (w.abs() <= cap + 1e-9).all()
    # cost-filtered names hold nothing
    assert (w[res.e_eff == 0] == 0).all()


def test_optimizer_zero_when_alpha_below_cost():
    idx = list("ABCD")
    E = pd.Series([1e-5, -1e-5, 2e-5, -2e-5], index=idx)
    res = optimize(E, pd.Series(0.02, index=idx), pd.Series(1e8, index=idx),
                   OptimizerConfig(target_cost_bps=10))
    assert (res.weights == 0).all()
    assert res.n_filtered == 4


# ── Runner ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("delay", [0, 1])
def test_backtest_runs_and_is_dollar_neutral(delay):
    conn = _synthetic_conn()
    res = run_agent_backtest(conn, AgentConfig(delay=delay, n_addv=30, stocks_only=False))
    d = res.daily
    assert len(d) > 50
    np.testing.assert_allclose(d["long_dollars"], d["short_dollars"], rtol=1e-6, atol=1.0)
    assert (d["long_dollars"] + d["short_dollars"] <= res.config.opt.book_size * 1.0001).all()
    m = res.metrics
    assert m.cps == pytest.approx(100 * d["pnl"].sum() / d["shares_traded"].sum())
    assert conn.execute("SELECT COUNT(*) FROM agent_backtest_daily WHERE run_id = ?",
                        [res.run_id]).fetchone()[0] == len(d)


def test_backtest_finds_planted_momentum():
    conn = _synthetic_conn(planted=0.004, seed=11)
    cfg = AgentConfig(delay=1, n_addv=40, stocks_only=False,
                      alpha=AlphaConfig(factors=("relative_strength",)))
    res = run_agent_backtest(conn, cfg, persist=False)
    assert res.metrics.ic_mean > 0.05
    assert res.metrics.ic_h1 > 0 and res.metrics.ic_h2 > 0


def test_backtest_pnl_has_no_lookahead():
    """Shocking prices from day X on must not change any P&L row before X-1
    (row k marks fill k -> fill k+1, so row X-1 legitimately sees day X)."""
    conn = _synthetic_conn()
    panel = load_panel(conn)
    cfg = AgentConfig(delay=1, n_addv=25, stocks_only=False)
    base = run_agent_backtest(conn, cfg, panel=panel, persist=False).daily
    x = panel.dates[360]
    for frame in (panel.open, panel.close, panel.volume):
        frame.loc[x:] *= 1.0 + np.random.default_rng(2).random(frame.shape[1])
    shocked = run_agent_backtest(conn, cfg, panel=panel, persist=False).daily
    cutoff = panel.dates[359].date()
    a = base[base["date"] < cutoff].reset_index(drop=True)
    b = shocked[shocked["date"] < cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_stocks_only_filter():
    conn = _synthetic_conn()
    panel = load_panel(conn)
    allowed = frozenset(f"T{i:03d}" for i in range(0, 80, 2))      # even tickers are "stocks"
    member = DynamicUniverseSelector(n_addv=20, allowed=allowed).select(panel)
    held = set(member.columns[member.any()])
    assert held and held <= allowed
    with pytest.raises(RuntimeError, match="ticker_reference is empty"):
        run_agent_backtest(conn, AgentConfig(stocks_only=True), persist=False)


def test_horizon_ic_reported():
    conn = _synthetic_conn(planted=0.004, seed=11)
    cfg = AgentConfig(delay=1, n_addv=40, stocks_only=False, ic_horizons=(1, 5),
                      alpha=AlphaConfig(factors=("relative_strength",)))
    m = run_agent_backtest(conn, cfg, persist=False).metrics
    assert set(m.horizon_ic) == {1, 5}
    one, five = m.horizon_ic[1], m.horizon_ic[5]
    assert one["n"] > five["n"] > 0
    assert one["ic"] == pytest.approx(m.ic_mean, abs=0.02)   # same quantity, sampled slightly differently
    assert one["t"] > 2
