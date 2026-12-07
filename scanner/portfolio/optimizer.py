"""Dollar-neutral mean-variance optimizer with a linear transaction-cost filter.

Kakushadze & Serur, Sec. 3.18 and Appendix A.

Steps for one rebalance (all inputs as of the signal date):

1. Linear cost per dollar traded   tau_i = zeta * sigma_i / A_i
   (sigma_i = 20d daily return vol, A_i = ADDV).  zeta is calibrated each day
   so the cross-sectional mean of tau equals `target_cost_bps` (default 10 bps).
2. Effective alpha   E_eff_i = sign(E_i) * max(|E_i| - tau_i, 0)
   Names whose alpha does not cover their cost get zero weight.
3. Mean-variance weights   w = Sigma^-1 (E_eff - mu 1),  mu chosen so sum(w) = 0.
   Sigma is either diagonal (sigma_i^2 — "volatility-adjusted" weights, the
   App. A default) or a one-factor market model (beta beta' var_m + diag(spec^2))
   inverted with Woodbury so it stays well-conditioned for N up to a few hundred.
4. Scale to gross leverage  sum|w| = 1.
5. Liquidity bounds  |H_i| = |w_i| * book <= B_i * A_i ; clipped iteratively
   while re-imposing dollar neutrality on the unclipped names.  If the bounds
   bind so hard that gross 1.0 is impossible, the book runs below 1.0 gross
   rather than levering the remaining names past their bounds.

E must be in return units (see AlphaEngine.expected_return), otherwise the
comparison with tau in step 2 is meaningless.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class OptimizerConfig:
    target_cost_bps: float = 10.0     # mean linear cost per dollar traded
    covariance: str = "diagonal"      # "diagonal" | "factor"
    max_adv_frac: float = 0.01        # B_i: max position as a fraction of ADDV
    book_size: float = 1_000_000.0    # dollars of gross exposure at gross leverage 1.0
    max_weight: float | None = None   # optional hard cap on |w_i| (fraction of gross)
    bound_iters: int = 50


def calibrate_zeta(sigma: pd.Series, addv: pd.Series, target_bps: float = 10.0) -> float:
    ratio = (sigma / addv).replace([np.inf, -np.inf], np.nan).dropna()
    if ratio.empty or ratio.mean() <= 0:
        return 0.0
    return (target_bps / 1e4) / ratio.mean()


def linear_tcost(sigma: pd.Series, addv: pd.Series, zeta: float) -> pd.Series:
    """tau_i = zeta * sigma_i / A_i   (cost per dollar traded, as a return)."""
    return (zeta * sigma / addv).replace([np.inf, -np.inf], np.nan)


def effective_returns(E: pd.Series, tau: pd.Series) -> pd.Series:
    """E_eff = sign(E) * max(|E| - tau, 0)."""
    tau = tau.reindex(E.index)
    return np.sign(E) * (E.abs() - tau).clip(lower=0.0)


def _inv_cov_times(x: np.ndarray, sigma: np.ndarray, beta: np.ndarray | None,
                   var_m: float | None) -> np.ndarray:
    """Return Sigma^-1 x for diagonal or one-factor covariance (Woodbury)."""
    if beta is None or var_m is None or not np.isfinite(var_m) or var_m <= 0:
        return x / sigma**2
    spec = np.clip(sigma**2 - beta**2 * var_m, 0.1 * sigma**2, None)  # specific variance
    d_inv = 1.0 / spec
    # (D + v b b')^-1 = D^-1 - D^-1 b b' D^-1 / (1/v + b' D^-1 b)
    dib = d_inv * beta
    denom = 1.0 / var_m + beta @ dib
    if x.ndim == 1:
        return d_inv * x - dib * (dib @ x) / denom
    return d_inv[:, None] * x - np.outer(dib, dib @ x) / denom


def mean_variance_neutral(E: np.ndarray, sigma: np.ndarray, beta: np.ndarray | None = None,
                          var_m: float | None = None) -> np.ndarray:
    """argmax E'w - k w'Sigma w  s.t. 1'w = 0  (scale fixed later by gross)."""
    ones = np.ones_like(E)
    si_e = _inv_cov_times(E, sigma, beta, var_m)
    si_1 = _inv_cov_times(ones, sigma, beta, var_m)
    mu = si_e.sum() / si_1.sum()
    return si_e - mu * si_1


def _apply_bounds(w: np.ndarray, cap: np.ndarray, iters: int) -> np.ndarray:
    """Clip |w_i| <= cap_i and keep sum(w)=0 by shifting unclipped names."""
    w = w.copy()
    for _ in range(iters):
        over = np.abs(w) > cap + 1e-15
        w = np.clip(w, -cap, cap)
        imbalance = w.sum()
        free = (~over) & (np.abs(w) < cap - 1e-15) & (w != 0)
        if abs(imbalance) < 1e-12:
            if not over.any():
                break
            continue
        if not free.any():
            # Nothing left to absorb the imbalance — shrink the heavier side.
            side = np.sign(w) == np.sign(imbalance)
            tot = np.abs(w[side]).sum()
            if tot > 0:
                w[side] *= (tot - abs(imbalance)) / tot
            break
        w[free] -= imbalance / free.sum()
    return w


@dataclass
class OptimizeResult:
    weights: pd.Series         # fraction of book, sum ~ 0, sum|w| <= 1
    tau: pd.Series             # cost per dollar traded
    e_eff: pd.Series           # cost-filtered alpha
    zeta: float
    n_filtered: int            # names zeroed by the cost filter
    n_bound: int               # names at their liquidity bound


def optimize(E: pd.Series, sigma: pd.Series, addv: pd.Series, cfg: OptimizerConfig | None = None,
             beta: pd.Series | None = None, var_m: float | None = None,
             zeta: float | None = None) -> OptimizeResult:
    cfg = cfg or OptimizerConfig()
    df = pd.DataFrame({"E": E, "sigma": sigma, "addv": addv})
    if beta is not None:
        df["beta"] = beta
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["E", "sigma", "addv"])
    df = df[(df["sigma"] > 0) & (df["addv"] > 0)]
    empty = pd.Series(dtype=float)
    if len(df) < 2:
        return OptimizeResult(empty, empty, empty, 0.0, 0, 0)

    if zeta is None:
        zeta = calibrate_zeta(df["sigma"], df["addv"], cfg.target_cost_bps)
    tau = linear_tcost(df["sigma"], df["addv"], zeta)
    e_eff = effective_returns(df["E"], tau)
    n_filtered = int(((e_eff == 0) & (df["E"].abs() > 1e-12)).sum())

    active = e_eff != 0
    w = pd.Series(0.0, index=df.index)
    n_bound = 0
    if active.sum() >= 2:
        sub = df[active]
        b = sub["beta"].fillna(1.0).to_numpy() if (cfg.covariance == "factor" and "beta" in sub) else None
        raw = mean_variance_neutral(e_eff[active].to_numpy(), sub["sigma"].to_numpy(),
                                    b, var_m if b is not None else None)
        gross = np.abs(raw).sum()
        if gross > 0:
            raw = raw / gross
            cap = (cfg.max_adv_frac * sub["addv"].to_numpy()) / cfg.book_size
            if cfg.max_weight is not None:
                cap = np.minimum(cap, cfg.max_weight)
            raw = _apply_bounds(raw, cap, cfg.bound_iters)
            n_bound = int((np.abs(raw) >= cap - 1e-12).sum())
            g = np.abs(raw).sum()
            if g > 1.0:
                raw = raw / g
            w[sub.index] = raw
    return OptimizeResult(w, tau, e_eff, zeta, n_filtered, n_bound)
