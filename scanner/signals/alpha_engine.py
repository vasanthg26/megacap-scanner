"""Continuous cross-sectional alpha engine (Kakushadze & Serur, Sec. 3.7 / App. A).

Each factor A produces a raw value f_Ai(t) for every ticker using data through
close t only.  For the active universe on day t:

    s_Ai = rank(f_Ai)/N - mean_j(rank(f_Aj)/N)          (demeaned, in [-0.5, 0.5])
    E_i  = sum_A w_A * s_Ai                              (equal or inverse-vol w_A)

E is then standardised cross-sectionally (z_i) and mapped into expected-return
units with Grinold's rule  alpha_i = IC * sigma_i * sqrt(h) * z_i,  so it can be
compared with a transaction cost in the optimizer.

Factors (continuous versions of the existing scanner modules — the existing
modules are NOT modified; scan, regime gate and action labels behave exactly
as before):

    relative_strength  Beta-adjusted 20d RS vs SPY (the validated rs_adj formula
                       from signals/beta_rs.py, made cross-sectional).
    residual_momentum  Sec. 3.7: residual of returns on SPY over T days, summed
                       over the window excluding the last `skip` days, divided by
                       residual volatility.
    divergence         Mean residual return on SPY-down days over the last 10
                       days (continuous form of the divergence flags).
    rotation           20d+60d composite return of each ticker's most-correlated
                       SPDR sector ETF (continuous form of signals/rotation.py).
    insiders           Net open-market insider buying (P minus S, last 90 days,
                       by SEC filed_date) scaled by ADDV.  Research-only: this is
                       a separate agent; the scan keeps insiders as enrichment.

Earnings proximity is not a return forecast and `earnings_dates` only stores the
NEXT date (no history), so it cannot be backtested without lookahead.  It is
offered as a live-only risk damper: `earnings_damper()`.

Lookahead contract: factor frames are indexed by the date whose close they use.
The backtest decides how that maps to execution (Delay-0 / Delay-1).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from scanner.ingest.universe import BENCHMARK, SECTOR_ETFS, PricePanel, compute_addv

logger = logging.getLogger(__name__)

ALL_FACTORS = ("relative_strength", "residual_momentum", "divergence", "rotation", "insiders")
DEFAULT_FACTORS = ("relative_strength", "residual_momentum", "divergence", "rotation")


# ─────────────────────────────────────────────────────────────────────────────
# Rolling helpers
# ─────────────────────────────────────────────────────────────────────────────

def _rolling_beta(r: pd.DataFrame, m: pd.Series, window: int, min_periods: int | None = None):
    mp = min_periods or int(window * 0.8)
    m_mean = m.rolling(window, min_periods=mp).mean()
    m_var = m.rolling(window, min_periods=mp).var()
    rm = r.mul(m, axis=0)
    cov = (rm.rolling(window, min_periods=mp).mean()
           - r.rolling(window, min_periods=mp).mean().mul(m_mean, axis=0)) \
        * (window / (window - 1))
    return cov.div(m_var, axis=0), m_var


# ─────────────────────────────────────────────────────────────────────────────
# Raw factors  f_Ai(t)
# ─────────────────────────────────────────────────────────────────────────────

def factor_relative_strength(panel: PricePanel, lookback: int = 20, beta_window: int = 60) -> pd.DataFrame:
    """Beta-adjusted RS vs SPY:  ret_i(L) - beta_i * ret_SPY(L)."""
    r = panel.returns
    m = r[BENCHMARK]
    beta, _ = _rolling_beta(r, m, beta_window)
    ret_l = panel.close.pct_change(lookback, fill_method=None)
    return ret_l.sub(beta.mul(ret_l[BENCHMARK], axis=0))


def factor_residual_momentum(panel: PricePanel, reg_window: int = 252,
                             mom_window: int = 231, skip: int = 21) -> pd.DataFrame:
    """Residual momentum (Sec. 3.7).

    beta_i from a `reg_window`-day regression of r_i on r_SPY.  Residuals
    e = r_i - beta_i * r_SPY are summed over the `mom_window` days ending
    `skip` days ago (skips the short-term reversal month) and divided by their
    standard deviation over the same span.  Computed in closed form from rolling
    moments, so the whole panel is vectorised.
    """
    r = panel.returns
    m = r[BENCHMARK]
    beta, _ = _rolling_beta(r, m, reg_window, min_periods=int(reg_window * 0.6))
    rs, ms = r.shift(skip), m.shift(skip)
    w, mp = mom_window, int(mom_window * 0.6)
    sum_r = rs.rolling(w, min_periods=mp).sum()
    sum_m = ms.rolling(w, min_periods=mp).sum()
    var_r = rs.rolling(w, min_periods=mp).var()
    var_m = ms.rolling(w, min_periods=mp).var()
    m_mean = ms.rolling(w, min_periods=mp).mean()
    cov = (rs.mul(ms, axis=0).rolling(w, min_periods=mp).mean()
           - rs.rolling(w, min_periods=mp).mean().mul(m_mean, axis=0)) * (w / (w - 1))
    resid_sum = sum_r - beta.mul(sum_m, axis=0)
    resid_var = var_r + beta.pow(2).mul(var_m, axis=0) - 2 * beta * cov
    resid_sd = np.sqrt(resid_var.clip(lower=1e-12))
    return resid_sum / resid_sd


def factor_divergence(panel: PricePanel, window: int = 10, beta_window: int = 60) -> pd.DataFrame:
    """Average residual return on days SPY closed down, last `window` days.

    Tickers with no SPY-down day in the window get 0 (neutral)."""
    r = panel.returns
    m = r[BENCHMARK]
    beta, _ = _rolling_beta(r, m, beta_window)
    resid = r - beta.mul(m, axis=0)
    down = (m <= 0).astype(float)
    num = resid.mul(down, axis=0).rolling(window, min_periods=window).sum()
    den = down.rolling(window, min_periods=window).sum()
    out = num.div(den.replace(0, np.nan), axis=0)
    no_down_day = den.eq(0).to_numpy()[:, None] & r.notna().to_numpy()
    return out.mask(no_down_day, 0.0)


def factor_rotation(panel: PricePanel, corr_window: int = 120, remap_every: int = 20) -> pd.DataFrame:
    """Sector-rotation score of each ticker's most-correlated sector ETF.

    Sector map: argmax correlation of daily returns with the SPDR sector ETFs
    over the trailing `corr_window` days, re-estimated every `remap_every` days.
    Sector score: (20d return + 60d return) / 2 of that ETF.
    """
    etfs = [e for e in SECTOR_ETFS if e in panel.close.columns]
    if not etfs:
        return pd.DataFrame(np.nan, index=panel.dates, columns=panel.close.columns)
    r = panel.returns
    etf_score = (panel.close[etfs].pct_change(20, fill_method=None)
                 + panel.close[etfs].pct_change(60, fill_method=None)) / 2

    # mapping holds the index (0..len(etfs)-1) of each ticker's sector ETF.
    mapping = pd.DataFrame(np.nan, index=panel.dates, columns=panel.close.columns)
    for k in range(corr_window, len(panel.dates), remap_every):
        win = r.iloc[k - corr_window + 1: k + 1]
        er = win[etfs]
        x = (win - win.mean()) / win.std()
        y = (er - er.mean()) / er.std()
        corr = (x.fillna(0).T @ y.fillna(0)) / (corr_window - 1)  # ticker x etf
        valid = win.notna().sum() >= corr_window * 0.8
        best = pd.Series(corr.to_numpy().argmax(axis=1), index=corr.index, dtype=float)
        mapping.iloc[k] = best.where(valid)
    mapping = mapping.ffill()

    out = pd.DataFrame(np.nan, index=panel.dates, columns=panel.close.columns)
    for j, e in enumerate(etfs):
        mask = mapping.eq(j)
        out = out.mask(mask, etf_score[e].values[:, None] * np.ones((1, out.shape[1])))
    return out


def factor_insiders(panel: PricePanel, conn, window_days: int = 90, d_addv: int = 20) -> pd.DataFrame:
    """Net open-market insider buying / ADDV.  Uses filed_date (the day the
    market could see it).  A filing on day d counts from day d's close on."""
    out = pd.DataFrame(0.0, index=panel.dates, columns=panel.close.columns)
    if conn is None or panel.close.empty:
        return out
    try:
        tx = conn.execute(
            """
            SELECT ticker, filed_date,
                   SUM(CASE WHEN transaction_code = 'P' AND is_open_market THEN total_value ELSE 0 END)
                 - SUM(CASE WHEN transaction_code = 'S' THEN total_value ELSE 0 END) AS net
            FROM insider_transactions
            WHERE filed_date <= ?
            GROUP BY ticker, filed_date
            """, [str(panel.dates[-1].date())]
        ).df()
    except Exception as exc:
        logger.warning("insider factor unavailable: %s", exc)
        return out
    if tx.empty:
        return out
    tx["filed_date"] = pd.to_datetime(tx["filed_date"])
    flows = tx.pivot_table(index="filed_date", columns="ticker", values="net", aggfunc="sum")
    flows = flows.reindex(columns=out.columns).dropna(axis=1, how="all")
    if flows.empty:
        return out
    # Align filings on non-trading days to the next trading day.
    idx = panel.dates.searchsorted(flows.index)
    flows = flows[idx < len(panel.dates)]
    flows.index = panel.dates[idx[idx < len(panel.dates)]]
    flows = flows.groupby(level=0).sum().reindex(panel.dates).fillna(0.0)
    rolling = flows.rolling(f"{window_days}D").sum()
    addv = compute_addv(panel, d_addv)[rolling.columns]
    out[rolling.columns] = (rolling / addv).fillna(0.0)
    return out


def earnings_damper(tickers: list[str], as_of: date, conn, full_at: int = 7,
                    floor: float = 0.25) -> pd.Series:
    """Live-only multiplier in [floor, 1] that shrinks |E| for names reporting
    within `full_at` calendar days (binary-event risk the factors can't see)."""
    from scanner.signals.earnings import days_to_earnings
    vals = {}
    for t in tickers:
        d = days_to_earnings(t, as_of, conn)
        vals[t] = 1.0 if d is None or d > full_at else floor + (1 - floor) * d / full_at
    return pd.Series(vals)


# ─────────────────────────────────────────────────────────────────────────────
# Cross-sectional normalisation and combination
# ─────────────────────────────────────────────────────────────────────────────

def rank_demean(raw: pd.DataFrame, member: pd.DataFrame) -> pd.DataFrame:
    """s_Ai = rank(f_Ai)/N - mean(rank/N) over active members with data.

    Members with missing data get 0 (neutral).  Non-members are NaN.
    Rows sum to zero across members."""
    f = raw.reindex_like(member).where(member)
    pct = f.rank(axis=1, method="average")
    n = pct.notna().sum(axis=1).replace(0, np.nan)
    pct = pct.div(n, axis=0)
    s = pct.sub(pct.mean(axis=1), axis=0)
    s = s.where(~(member & s.isna()), 0.0)
    return s.where(member)


def factor_returns(score: pd.DataFrame, fwd_ret: pd.DataFrame) -> pd.Series:
    """Daily long-short return of a score frame: sum(s * r) / sum|s|,
    where fwd_ret[t] is the return earned AFTER the score at t."""
    num = (score * fwd_ret).sum(axis=1, min_count=1)
    den = score.abs().sum(axis=1).replace(0, np.nan)
    return num / den


def combine(scores: dict[str, pd.DataFrame], member: pd.DataFrame, method: str = "equal",
            fwd_ret: pd.DataFrame | None = None, vol_window: int = 126,
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Composite E_i = sum_A w_A s_Ai.  Returns (E, weights[date x factor]).

    inverse_vol: w_A(t) proportional to 1 / stdev of factor A's long-short
    returns realised over the `vol_window` days BEFORE t (strictly past)."""
    names = list(scores)
    if method == "equal" or fwd_ret is None:
        w = pd.DataFrame(1.0 / len(names), index=member.index, columns=names)
    elif method == "inverse_vol":
        fr = pd.DataFrame({a: factor_returns(scores[a], fwd_ret) for a in names})
        # fr[t] is realised at t+1, so shift(1) more before it may inform day t.
        vol = fr.shift(1).rolling(vol_window, min_periods=vol_window // 2).std()
        inv = 1.0 / vol.replace(0, np.nan)
        w = inv.div(inv.sum(axis=1), axis=0)
        w = w.fillna(1.0 / len(names))
    else:
        raise ValueError(f"unknown combine method {method!r}")
    E = sum(scores[a].mul(w[a], axis=0) for a in names)
    # Round off float noise (~1e-17) so tied ranks stay tied whatever the column order.
    return E.round(12).where(member), w


@dataclass
class AlphaConfig:
    factors: tuple[str, ...] = DEFAULT_FACTORS
    combine: str = "equal"        # "equal" | "inverse_vol"
    ic: float = 0.05              # assumed information coefficient for alpha scaling
    horizon: int = 5              # holding horizon (days) the alpha is expressed over
    vol_window: int = 20          # sigma_i for alpha scaling and t-cost
    rs_lookback: int = 20
    resmom_reg_window: int = 252
    resmom_window: int = 231
    resmom_skip: int = 21
    factor_kwargs: dict = field(default_factory=dict)


@dataclass
class AlphaResult:
    raw: dict[str, pd.DataFrame]
    scores: dict[str, pd.DataFrame]
    composite: pd.DataFrame       # E_i (demeaned rank units)
    zscore: pd.DataFrame          # E standardised cross-sectionally
    expected_return: pd.DataFrame  # alpha_i in return units over `horizon`
    sigma: pd.DataFrame           # daily return vol (vol_window)
    factor_weights: pd.DataFrame


class AlphaEngine:
    def __init__(self, config: AlphaConfig | None = None, conn=None):
        self.cfg = config or AlphaConfig()
        self.conn = conn
        bad = set(self.cfg.factors) - set(ALL_FACTORS)
        if bad:
            raise ValueError(f"unknown factors: {sorted(bad)}")

    def raw_factors(self, panel: PricePanel) -> dict[str, pd.DataFrame]:
        c, kw = self.cfg, self.cfg.factor_kwargs
        builders = {
            "relative_strength": lambda: factor_relative_strength(
                panel, c.rs_lookback, **kw.get("relative_strength", {})),
            "residual_momentum": lambda: factor_residual_momentum(
                panel, c.resmom_reg_window, c.resmom_window, c.resmom_skip),
            "divergence": lambda: factor_divergence(panel, **kw.get("divergence", {})),
            "rotation": lambda: factor_rotation(panel, **kw.get("rotation", {})),
            "insiders": lambda: factor_insiders(panel, self.conn, **kw.get("insiders", {})),
        }
        return {a: builders[a]() for a in c.factors}

    def run(self, panel: PricePanel, member: pd.DataFrame) -> AlphaResult:
        raw = self.raw_factors(panel)
        scores = {a: rank_demean(f, member) for a, f in raw.items()}
        fwd = panel.returns.shift(-1)
        E, w = combine(scores, member, self.cfg.combine, fwd)
        sd = E.std(axis=1).replace(0, np.nan)
        z = E.sub(E.mean(axis=1), axis=0).div(sd, axis=0)
        sigma = panel.returns.rolling(self.cfg.vol_window, min_periods=self.cfg.vol_window).std()
        alpha = self.cfg.ic * z * sigma * np.sqrt(self.cfg.horizon)
        return AlphaResult(raw, scores, E, z, alpha.where(member), sigma, w)
