"""Backtest + live target generation for the dynamic multi-factor agent.

Pipeline per trading day k (execution day):

    universe(k)  <- DynamicUniverseSelector   (ADDV ranked on data through k-1)
    signal date  s = k - delay
    E(s)         <- AlphaEngine               (data through close s)
    w            <- optimizer.optimize        (cost filter, dollar-neutral MV, bounds)
    trade        target - drifted holdings, charged tau_i per dollar

Execution models
    Delay-1  signal on close s = k-1, fill at OPEN k, mark open k -> open k+1.
    Delay-0  signal on close s = k,   fill at CLOSE k, mark close k -> close k+1.
             (The standard Delay-0 definition: an idealised same-bar fill.  A
             fill at the open using only yesterday's data is Delay-1.)

Metrics (on a fixed dollar book, no compounding)
    annualised return  mean(daily pnl / book) * 252
    Sharpe             mean / stdev * sqrt(252)
    max drawdown       of cumulative pnl / book
    turnover           mean daily dollars traded / book
    CPS                100 * total pnl / total shares traded
    IC                 daily Spearman of composite E vs next-period return,
                       full sample and H1/H2 halves (the project's headline
                       metric — same bar: IC > 0.05 in both halves).

No parameter is fitted on the evaluation window (zeta is a same-day
cross-sectional calibration; inverse-vol factor weights use trailing data only),
so every reported number is out-of-sample in the walk-forward sense.
"""

from __future__ import annotations

import json
import logging
import math
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scanner.ingest.universe import (
    ALWAYS_KEEP, BENCHMARK, DynamicUniverseSelector, PricePanel, compute_addv,
    ensure_universe_schema, load_panel, load_stock_tickers,
)
from scanner.portfolio.optimizer import OptimizerConfig, optimize
from scanner.signals.alpha_engine import AlphaConfig, AlphaEngine, _rolling_beta

logger = logging.getLogger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS agent_backtest_runs (
    run_id      VARCHAR   NOT NULL,
    created_at  TIMESTAMP NOT NULL,
    config_json TEXT      NOT NULL,
    metrics_json TEXT     NOT NULL,
    PRIMARY KEY (run_id)
);
CREATE TABLE IF NOT EXISTS agent_backtest_daily (
    run_id         VARCHAR NOT NULL,
    date           DATE    NOT NULL,
    pnl            DOUBLE,
    cost           DOUBLE,
    long_dollars   DOUBLE,
    short_dollars  DOUBLE,
    traded_dollars DOUBLE,
    shares_traded  DOUBLE,
    n_long         INTEGER,
    n_short        INTEGER,
    n_universe     INTEGER,
    n_cost_filtered INTEGER,
    ic             DOUBLE,
    PRIMARY KEY (run_id, date)
);
CREATE TABLE IF NOT EXISTS agent_targets (
    as_of        DATE    NOT NULL,
    trade_date   DATE,
    ticker       VARCHAR NOT NULL,
    weight       DOUBLE  NOT NULL,
    target_dollars DOUBLE NOT NULL,
    expected_return DOUBLE,
    tcost        DOUBLE,
    composite    DOUBLE,
    computed_at  TIMESTAMP NOT NULL,
    PRIMARY KEY (as_of, ticker)
);
"""


def ensure_agent_schema(conn) -> None:
    ensure_universe_schema(conn)
    conn.execute(_DDL)


@dataclass
class AgentConfig:
    start: str | None = None          # first execution day (default: first day with full warm-up)
    end: str | None = None
    delay: int = 1                    # 0 or 1
    n_addv: int = 50
    d_addv: int = 20
    d_r: int = 20
    min_price: float = 5.0
    stocks_only: bool = True          # drop ETFs/funds via ticker_reference (if populated)
    trade_every: int = 1              # re-optimise every N days (holdings drift between)
    ic_horizons: tuple[int, ...] = (1, 5, 20)  # extra IC report on non-overlapping h-day holds
    alpha: AlphaConfig = field(default_factory=AlphaConfig)
    opt: OptimizerConfig = field(default_factory=OptimizerConfig)
    beta_window: int = 60


@dataclass
class AgentMetrics:
    n_days: int
    annual_return: float
    sharpe: float
    max_drawdown: float
    turnover: float
    cps: float
    total_pnl: float
    total_cost: float
    avg_gross: float
    ic_mean: float
    ic_ir: float
    ic_h1: float
    ic_h2: float
    split_date: str | None
    horizon_ic: dict = field(default_factory=dict)   # {h: {n, ic, h1, h2, t}}
    survivorship_warning: bool = False
    sources: list[str] = field(default_factory=list)


@dataclass
class AgentResult:
    run_id: str
    config: AgentConfig
    metrics: AgentMetrics
    daily: pd.DataFrame
    last_weights: pd.Series


def horizon_ic(composite: pd.DataFrame, member: pd.DataFrame, px: pd.DataFrame,
               delay: int, horizons, first: pd.Timestamp, last: pd.Timestamp) -> dict:
    """IC of the composite vs the return from the fill (signal + delay) over the next
    h days, sampled every h days so periods don't overlap.  `t` is
    mean / stdev * sqrt(n); |t| < 2 means indistinguishable from noise."""
    out = {}
    dates = composite.index
    for h in horizons:
        fwd = px.shift(-delay - h) / px.shift(-delay) - 1.0
        ics = []
        sig_dates = dates[(dates >= first) & (dates <= last)]
        for s in sig_dates[::h]:
            k = dates.get_loc(s) + delay
            if k + h >= len(dates):
                break
            univ = member.columns[member.iloc[k].to_numpy()]
            ics.append(_ic(composite.loc[s, univ], fwd.loc[s, univ]))
        ic = pd.Series(ics, dtype=float).dropna()
        n, half = len(ic), len(ic) // 2
        sd = ic.std()
        out[int(h)] = {
            "n": n,
            "ic": float(ic.mean()) if n else float("nan"),
            "h1": float(ic.iloc[:half].mean()) if half else float("nan"),
            "h2": float(ic.iloc[half:].mean()) if half else float("nan"),
            "t": float(ic.mean() / sd * math.sqrt(n)) if n > 1 and sd > 0 else float("nan"),
        }
    return out


def _cfg_json(cfg: AgentConfig) -> str:
    return json.dumps(asdict(cfg), default=str)


def _ic(score: pd.Series, ret: pd.Series) -> float:
    d = pd.concat([score, ret], axis=1).dropna()
    if len(d) < 5 or d.iloc[:, 0].nunique() < 2 or d.iloc[:, 1].nunique() < 2:
        return float("nan")
    return float(spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0])


def _selector(conn, cfg: AgentConfig) -> DynamicUniverseSelector:
    allowed = None
    if cfg.stocks_only:
        allowed = load_stock_tickers(conn)
        if allowed is None:
            raise RuntimeError(
                "stocks_only is on but ticker_reference is empty — run "
                "`scanner ingest-universe --reference` (or pass --include-etfs)."
            )
    return DynamicUniverseSelector(cfg.n_addv, cfg.d_addv, cfg.d_r, cfg.min_price,
                                   allowed=frozenset(allowed) if allowed else None)


def _prepare(conn, cfg: AgentConfig, panel: PricePanel | None):
    if panel is None:
        panel = load_panel(conn, end=cfg.end)
    if panel.close.empty or BENCHMARK not in panel.close.columns:
        raise RuntimeError(
            "No pool data (or SPY missing). Run `scanner ingest-universe` first."
        )
    sel = _selector(conn, cfg)
    member = sel.select(panel)
    ever = member.columns[member.any()]
    keep = list(dict.fromkeys(list(ever) + [c for c in ALWAYS_KEEP if c in panel.close.columns]))
    panel = PricePanel(*(getattr(panel, a)[keep] for a in ("open", "high", "low", "close", "volume")),
                       sources=panel.sources)
    member = member[keep]
    return panel, sel, member


def run_agent_backtest(conn, cfg: AgentConfig | None = None, panel: PricePanel | None = None,
                       persist: bool = True) -> AgentResult:
    cfg = cfg or AgentConfig()
    if cfg.delay not in (0, 1):
        raise ValueError("delay must be 0 or 1")
    panel, sel, member = _prepare(conn, cfg, panel)
    dates = panel.dates

    # Membership the signal on date s must be ranked against = universe of the
    # execution day s + delay (that universe uses data <= s + delay - 1 <= s).
    member_sig = member.shift(-cfg.delay, fill_value=False) if cfg.delay else member
    engine = AlphaEngine(cfg.alpha, conn)
    alpha = engine.run(panel, member_sig.astype(bool))

    addv = compute_addv(panel, cfg.d_addv)
    rets = panel.returns
    beta, m_var = _rolling_beta(rets, rets[BENCHMARK], cfg.beta_window)

    px = panel.open if cfg.delay == 1 else panel.close
    period_ret = (px.shift(-1) / px - 1.0)     # return from fill k to fill k+1

    # Evaluation window: first day where the alpha has any non-NaN value.
    has_alpha = alpha.expected_return.notna().sum(axis=1) >= 2
    first_sig = has_alpha.idxmax() if has_alpha.any() else None
    if first_sig is None:
        raise RuntimeError("Not enough history to compute alphas (need ~1y+ for residual momentum).")
    k0 = dates.get_loc(first_sig) + cfg.delay
    if cfg.start:
        k0 = max(k0, int(dates.searchsorted(pd.Timestamp(cfg.start))))
    k_end = len(dates) - 1                    # last day needs a k+1 price to mark
    if cfg.end:
        k_end = min(k_end, int(dates.searchsorted(pd.Timestamp(cfg.end), side="right")) - 1)

    book = cfg.opt.book_size
    holdings = pd.Series(0.0, index=panel.close.columns)
    rows = []
    w = pd.Series(dtype=float)
    for n, k in enumerate(range(k0, k_end)):
        day, s = dates[k], dates[k - cfg.delay]
        univ = member.columns[member.iloc[k].to_numpy()]
        fill = px.iloc[k]

        if n % cfg.trade_every == 0:
            E = alpha.expected_return.loc[s, univ]
            res = optimize(E, alpha.sigma.loc[s, univ], addv.loc[s, univ], cfg.opt,
                           beta=beta.loc[s, univ], var_m=float(m_var.loc[s]))
            w = res.weights
            target = pd.Series(0.0, index=holdings.index)
            if len(w):
                target.loc[w.index] = w * book
            target[fill.isna()] = holdings[fill.isna()]   # can't trade without a price
            tau = res.tau.reindex(holdings.index).fillna(res.tau.mean() if len(res.tau) else 0.0)
            n_filt = res.n_filtered
        else:
            target = holdings.copy()
            tau = pd.Series(0.0, index=holdings.index)
            n_filt = 0

        trade = (target - holdings).fillna(0.0)
        traded = trade.abs()
        cost = float((traded * tau).sum())
        shares = float((traded / fill).replace([np.inf, -np.inf], np.nan).fillna(0.0).sum())
        r = period_ret.iloc[k].reindex(holdings.index).fillna(0.0)
        pnl = float((target * r).sum()) - cost
        holdings = target * (1.0 + r)

        ic = _ic(alpha.composite.loc[s, univ], period_ret.iloc[k][univ])
        rows.append({
            "date": day.date(), "pnl": pnl, "cost": cost,
            "long_dollars": float(target[target > 0].sum()),
            "short_dollars": float(-target[target < 0].sum()),
            "traded_dollars": float(traded.sum()), "shares_traded": shares,
            "n_long": int((target > 0).sum()), "n_short": int((target < 0).sum()),
            "n_universe": len(univ), "n_cost_filtered": n_filt, "ic": ic,
        })

    daily = pd.DataFrame(rows)
    metrics = _metrics(daily, book, panel.sources)
    if not daily.empty and cfg.ic_horizons:
        metrics.horizon_ic = horizon_ic(
            alpha.composite, member, px, cfg.delay, cfg.ic_horizons,
            dates[k0 - cfg.delay], dates[k_end - 1 - cfg.delay])
    run_id = uuid.uuid4().hex[:12]
    if persist and not daily.empty:
        ensure_agent_schema(conn)
        conn.execute("INSERT INTO agent_backtest_runs VALUES (?,?,?,?)",
                     [run_id, datetime.now(timezone.utc).replace(tzinfo=None), _cfg_json(cfg), json.dumps(asdict(metrics))])
        d = daily.copy()
        d.insert(0, "run_id", run_id)
        conn.register("_agent_daily", d)
        conn.execute("INSERT INTO agent_backtest_daily SELECT * FROM _agent_daily")
        conn.unregister("_agent_daily")
    return AgentResult(run_id, cfg, metrics, daily, w)


def _metrics(daily: pd.DataFrame, book: float, sources: set[str]) -> AgentMetrics:
    nan = float("nan")
    if daily.empty:
        return AgentMetrics(0, nan, nan, nan, nan, nan, 0.0, 0.0, nan, nan, nan, nan, nan,
                            None, {}, "yfinance" in sources, sorted(sources))
    r = daily["pnl"] / book
    sd = r.std()
    cum = r.cumsum()
    mdd = float((cum - cum.cummax()).min())
    shares = daily["shares_traded"].sum()
    ic = daily["ic"].dropna()
    half = len(daily) // 2
    split = str(daily["date"].iloc[half]) if half else None
    ic1 = daily["ic"].iloc[:half].mean()
    ic2 = daily["ic"].iloc[half:].mean()
    return AgentMetrics(
        n_days=len(daily),
        annual_return=float(r.mean() * 252),
        sharpe=float(r.mean() / sd * math.sqrt(252)) if sd > 0 else nan,
        max_drawdown=mdd,
        turnover=float(daily["traded_dollars"].mean() / book),
        cps=float(100 * daily["pnl"].sum() / shares) if shares > 0 else nan,
        total_pnl=float(daily["pnl"].sum()),
        total_cost=float(daily["cost"].sum()),
        avg_gross=float((daily["long_dollars"] + daily["short_dollars"]).mean() / book),
        ic_mean=float(ic.mean()) if len(ic) else nan,
        ic_ir=float(ic.mean() / ic.std()) if len(ic) > 1 and ic.std() > 0 else nan,
        ic_h1=float(ic1), ic_h2=float(ic2), split_date=split,
        survivorship_warning=("yfinance" in sources) or sources <= {"prices"},
        sources=sorted(sources),
    )


def compute_targets(conn, cfg: AgentConfig | None = None, persist: bool = True,
                    use_earnings_damper: bool = True) -> pd.DataFrame:
    """Live: target weights for the next trading day (Delay-1 — signal on the
    latest close in the pool, fill at the next open).  Writes agent_targets."""
    from scanner.signals.alpha_engine import earnings_damper
    cfg = cfg or AgentConfig()
    panel = load_panel(conn, end=cfg.end)
    if panel.close.empty or BENCHMARK not in panel.close.columns:
        raise RuntimeError("No pool data (or SPY missing). Run `scanner ingest-universe` first.")
    sel = _selector(conn, cfg)
    univ = sel.current(panel)
    tickers = list(univ.index)
    keep = list(dict.fromkeys(tickers + [c for c in ALWAYS_KEEP if c in panel.close.columns]))
    panel = PricePanel(*(getattr(panel, a)[keep] for a in ("open", "high", "low", "close", "volume")),
                       sources=panel.sources)
    member = pd.DataFrame(False, index=panel.dates, columns=keep)
    member.loc[:, tickers] = True
    alpha = AlphaEngine(cfg.alpha, conn).run(panel, member)
    s = panel.dates[-1]
    E = alpha.expected_return.loc[s, tickers]
    if use_earnings_damper:
        E = E * earnings_damper(tickers, s.date(), conn).reindex(tickers).fillna(1.0)
    rets = panel.returns
    beta, m_var = _rolling_beta(rets, rets[BENCHMARK], cfg.beta_window)
    addv = compute_addv(panel, cfg.d_addv)
    res = optimize(E, alpha.sigma.loc[s, tickers], addv.loc[s, tickers], cfg.opt,
                   beta=beta.loc[s, tickers], var_m=float(m_var.loc[s]))
    out = pd.DataFrame({
        "weight": res.weights.reindex(tickers).fillna(0.0),
        "expected_return": E, "tcost": res.tau.reindex(tickers),
        "composite": alpha.composite.loc[s, tickers],
        "addv": univ,
    })
    out["target_dollars"] = out["weight"] * cfg.opt.book_size
    out = out.sort_values("weight", ascending=False)
    if persist:
        ensure_agent_schema(conn)
        trade_date = _next_trading_day(s.date())
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        conn.execute("DELETE FROM agent_targets WHERE as_of = ?", [s.date()])
        conn.executemany(
            "INSERT INTO agent_targets VALUES (?,?,?,?,?,?,?,?,?)",
            [(s.date(), trade_date, t, float(r.weight), float(r.target_dollars),
              None if pd.isna(r.expected_return) else float(r.expected_return),
              None if pd.isna(r.tcost) else float(r.tcost),
              None if pd.isna(r.composite) else float(r.composite), now)
             for t, r in out.iterrows()],
        )
    out.attrs["as_of"] = s.date()
    return out


def _next_trading_day(d: date) -> date:
    try:
        import pandas_market_calendars as pmc
        sched = pmc.get_calendar("NYSE").schedule(start_date=d + timedelta(days=1),
                                                  end_date=d + timedelta(days=10))
        return sched.index[0].date()
    except Exception:
        nd = d + timedelta(days=1)
        while nd.weekday() >= 5:
            nd += timedelta(days=1)
        return nd
