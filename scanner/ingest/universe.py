"""Dynamic, out-of-sample trading universe (Kakushadze & Serur, Appendix A).

Two parts:

1. Pool ingest — daily adjusted OHLCV for a broad pool of liquid US stocks/ETFs,
   written to the `universe_prices` table (same columns as `prices`, kept separate
   so the validated scanner never sees the ~1,000-ticker pool).

   * Massive (primary): the grouped-daily endpoint returns EVERY US ticker for one
     day in a single call, so a 2-year backfill is ~500 calls (~50 min at the
     starter-plan rate limit) and each daily update is 1 call.  Grouped daily
     includes tickers that later delisted, so the pool is point-in-time and
     largely free of survivorship bias.
   * yfinance (fallback): batch download for an explicit ticker list
     (config/universe_pool.txt).  Currently-listed tickers only — survivorship
     bias applies; results are flagged in the backtest report.

2. DynamicUniverseSelector — every `d_r` trading days, take the top `n_addv`
   tickers by Average Daily Dollar Volume
       ADDV_i(t) = mean(close * volume over the d_addv days ending t-1)
   The ranking for rebalance day t uses data up to t-1 only (zero lookahead).
   Membership holds from that rebalance day until the next one.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

_MASSIVE_BASE = "https://api.massive.com"
_RATE_SLEEP = 12.5  # observed limit on this plan: 5 req/min (6 s spacing gave 429s)
_MAX_429_RETRIES = 4
_POOL_FILE = Path(__file__).resolve().parent.parent.parent / "config" / "universe_pool.txt"

# Common shares and ETFs: 1-5 capital letters, optional class suffix (BRK.B).
# Drops warrants (W), units (U suffix after a dot), rights and preferreds (p / -P).
_TICKER_RE = re.compile(r"^[A-Z]{1,5}(\.[A-B])?$")

# Benchmark + SPDR sector ETFs — always kept in the pool (needed by alpha factors).
BENCHMARK = "SPY"
SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]
ALWAYS_KEEP = [BENCHMARK] + SECTOR_ETFS

_DDL = """
CREATE TABLE IF NOT EXISTS universe_prices (
    ticker    VARCHAR NOT NULL,
    date      DATE    NOT NULL,
    open      DOUBLE,
    high      DOUBLE,
    low       DOUBLE,
    close     DOUBLE NOT NULL,
    volume    BIGINT,
    adj_close DOUBLE NOT NULL,
    source    VARCHAR,
    PRIMARY KEY (ticker, date)
);

CREATE TABLE IF NOT EXISTS ticker_reference (
    ticker     VARCHAR NOT NULL,
    type       VARCHAR,
    name       VARCHAR,
    active     BOOLEAN,
    updated_at TIMESTAMP NOT NULL,
    PRIMARY KEY (ticker)
);

CREATE TABLE IF NOT EXISTS universe_membership (
    rebalance_date DATE    NOT NULL,
    ticker         VARCHAR NOT NULL,
    addv           DOUBLE  NOT NULL,
    addv_rank      INTEGER NOT NULL,
    n_addv         INTEGER NOT NULL,
    d_addv         INTEGER NOT NULL,
    d_r            INTEGER NOT NULL,
    computed_at    TIMESTAMP NOT NULL,
    PRIMARY KEY (rebalance_date, ticker, n_addv, d_addv, d_r)
);
"""


def ensure_universe_schema(conn) -> None:
    conn.execute(_DDL)


# ─────────────────────────────────────────────────────────────────────────────
# Pool ingest
# ─────────────────────────────────────────────────────────────────────────────

def _redact(exc) -> str:
    return re.sub(r"apiKey=[^&\s'\")]+", "apiKey=***", str(exc))


def _trading_days(start: date, end: date) -> list[date]:
    try:
        import pandas_market_calendars as pmc
        sched = pmc.get_calendar("NYSE").schedule(start_date=start, end_date=end)
        return [d.date() for d in sched.index]
    except Exception:
        return [d.date() for d in pd.bdate_range(start, end)]


class MassiveForbidden(Exception):
    """403 from Massive: date outside the plan's history window, or endpoint not in plan."""


def _fetch_grouped_daily(day: date, api_key: str) -> pd.DataFrame:
    url = f"{_MASSIVE_BASE}/v2/aggs/grouped/locale/us/market/stocks/{day.isoformat()}"
    params = {"adjusted": "true", "include_otc": "false", "apiKey": api_key}
    try:
        for attempt in range(_MAX_429_RETRIES + 1):
            resp = requests.get(url, params=params, timeout=60)
            if resp.status_code != 429 or attempt == _MAX_429_RETRIES:
                break
            wait = float(resp.headers.get("Retry-After") or 0) or 60.0
            logger.warning("429 for %s — waiting %.0f s then retrying (%d/%d)",
                           day, wait, attempt + 1, _MAX_429_RETRIES)
            time.sleep(wait)
        if resp.status_code == 403:
            raise MassiveForbidden(day.isoformat())
        resp.raise_for_status()
        results = resp.json().get("results") or []
    except MassiveForbidden:
        raise
    except Exception as exc:
        logger.error("Massive grouped-daily failed for %s: %s", day, _redact(exc))
        return pd.DataFrame()
    if not results:
        return pd.DataFrame()
    df = pd.DataFrame(results).rename(columns={
        "T": "ticker", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume",
    })
    df["date"] = day
    df["adj_close"] = df["close"]  # adjusted=true: close is split-adjusted
    return df[["ticker", "date", "open", "high", "low", "close", "volume", "adj_close"]]


def _first_allowed_index(days: list[date], api_key: str) -> int:
    """Binary-search the oldest day the plan allows (403 before it, 200 after).
    Returns len(days) if even the newest day is forbidden."""
    def ok(i):
        try:
            _fetch_grouped_daily(days[i], api_key)
            return True
        except MassiveForbidden:
            return False
        finally:
            time.sleep(_RATE_SLEEP)
    if not days or not ok(len(days) - 1):
        return len(days)
    lo, hi = 0, len(days) - 1          # hi is known-allowed
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _filter_pool_rows(df: pd.DataFrame, min_dollar_volume: float) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.dropna(subset=["close", "volume"])
    df = df[df["ticker"].astype(str).str.match(_TICKER_RE)]
    dv = df["close"] * df["volume"]
    keep = (dv >= min_dollar_volume) | df["ticker"].isin(ALWAYS_KEEP)
    return df[keep]


def _upsert(conn, df: pd.DataFrame, source: str) -> int:
    if df.empty:
        return 0
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["volume"] = df["volume"].round().astype("int64")
    df["source"] = source
    df = df[["ticker", "date", "open", "high", "low", "close", "volume", "adj_close", "source"]]
    conn.register("_univ_staging", df)
    conn.execute("INSERT OR REPLACE INTO universe_prices SELECT * FROM _univ_staging")
    conn.unregister("_univ_staging")
    return len(df)


def ingest_pool_massive(conn, start: date, end: date, api_key: str,
                        min_dollar_volume: float = 5e6, skip_existing: bool = True) -> dict:
    """Backfill / update the pool with one grouped-daily call per trading day.

    Rows with close*volume below `min_dollar_volume` are dropped at ingest (they
    could never reach a top-100 ADDV universe) — this keeps the table to a few
    thousand tickers per day instead of ~10,000.
    """
    ensure_universe_schema(conn)
    have = set()
    if skip_existing:
        have = {r[0] for r in conn.execute(
            "SELECT DISTINCT date FROM universe_prices WHERE source = 'massive'"
        ).fetchall()}
    days = [d for d in _trading_days(start, end) if d not in have]
    written, failed, forbidden = 0, 0, 0
    if days:
        try:
            _fetch_grouped_daily(days[0], api_key)
            time.sleep(_RATE_SLEEP)
        except MassiveForbidden:
            time.sleep(_RATE_SLEEP)
            first = _first_allowed_index(days, api_key)
            if first == len(days):
                raise RuntimeError(
                    "Massive returned 403 even for the most recent trading day — the "
                    "grouped-daily endpoint is not included in this plan. Use "
                    "--source yfinance with config/universe_pool.txt instead."
                )
            forbidden = first
            logger.warning("Massive plan history starts at %s — skipping %d older days",
                           days[first], first)
            days = days[first:]
    for i, day in enumerate(days):
        try:
            df = _filter_pool_rows(_fetch_grouped_daily(day, api_key), min_dollar_volume)
        except MassiveForbidden:
            logger.warning("403 for %s — skipped", day)
            df, forbidden = pd.DataFrame(), forbidden + 1
        if df.empty:
            failed += 1
        else:
            written += _upsert(conn, df, "massive")
        logger.info("pool %s  rows=%d  (%d/%d)", day, len(df), i + 1, len(days))
        if i < len(days) - 1:
            time.sleep(_RATE_SLEEP)
    return {"days_fetched": len(days), "days_empty": failed,
            "days_forbidden": forbidden, "rows_written": written}


def load_pool_list(path: Path = _POOL_FILE) -> list[str]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        t = line.split("#", 1)[0].strip().upper()
        if t:
            out.append(t)
    return list(dict.fromkeys(out + ALWAYS_KEEP))


def ingest_pool_yfinance(conn, tickers: list[str], start: date, end: date,
                         chunk: int = 100) -> dict:
    """Fallback: batch-download an explicit pool list from yfinance."""
    ensure_universe_schema(conn)
    try:
        import yfinance as yf
    except ImportError:
        logger.error("yfinance not installed — cannot ingest pool")
        return {"rows_written": 0, "tickers_empty": len(tickers)}
    written, empty = 0, 0
    tickers = list(dict.fromkeys(tickers + ALWAYS_KEEP))
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        try:
            raw = yf.download(batch, start=start.isoformat(),
                              end=(end + timedelta(days=1)).isoformat(),
                              auto_adjust=False, group_by="ticker",
                              progress=False, threads=True)
        except Exception as exc:
            logger.error("yfinance batch %d failed: %s", i // chunk, exc)
            empty += len(batch)
            continue
        for t in batch:
            try:
                sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                sub = sub.dropna(subset=["Close"])
            except Exception:
                sub = pd.DataFrame()
            if sub.empty:
                empty += 1
                continue
            # Back out a consistent adjustment for OHLC from Adj Close / Close.
            f = (sub["Adj Close"] / sub["Close"]).fillna(1.0)
            df = pd.DataFrame({
                "ticker": t,
                "date": pd.to_datetime(sub.index).tz_localize(None).date,
                "open": sub["Open"] * f, "high": sub["High"] * f, "low": sub["Low"] * f,
                "close": sub["Adj Close"], "volume": (sub["Volume"] / f).fillna(0),
                "adj_close": sub["Adj Close"],
            })
            written += _upsert(conn, df, "yfinance")
    return {"rows_written": written, "tickers_empty": empty}


# Massive security types kept by the stocks-only filter: common stock and
# ADRs (TSM, ASML, ...).  ETFs, ETNs, funds, warrants, preferreds etc. are dropped.
STOCK_TYPES = ("CS", "ADRC")


def ingest_ticker_reference(conn, api_key: str, types: tuple[str, ...] = STOCK_TYPES) -> dict:
    """Fill ticker_reference from Massive /v3/reference/tickers (active AND delisted,
    so tickers that left the market during the backtest window are classified too)."""
    ensure_universe_schema(conn)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    counts: dict[str, int] = {}
    for typ in types:
        for active in ("true", "false"):
            url = f"{_MASSIVE_BASE}/v3/reference/tickers"
            params = {"market": "stocks", "type": typ, "active": active,
                      "limit": 1000, "apiKey": api_key}
            n = 0
            while url:
                resp = None
                for attempt in range(_MAX_429_RETRIES + 1):
                    resp = requests.get(url, params=params, timeout=60)
                    if resp.status_code != 429 or attempt == _MAX_429_RETRIES:
                        break
                    time.sleep(float(resp.headers.get("Retry-After") or 0) or 60.0)
                try:
                    resp.raise_for_status()
                except Exception as exc:
                    logger.error("reference tickers %s active=%s failed: %s", typ, active, _redact(exc))
                    break
                data = resp.json()
                rows = [(r["ticker"], r.get("type"), r.get("name"), r.get("active"), now)
                        for r in data.get("results") or [] if r.get("ticker")]
                if rows:
                    # Active listing wins over an old delisted record with the same symbol.
                    verb = "INSERT OR REPLACE" if active == "true" else "INSERT OR IGNORE"
                    conn.executemany(f"{verb} INTO ticker_reference VALUES (?,?,?,?,?)", rows)
                n += len(rows)
                nxt = data.get("next_url")
                url, params = (nxt, {"apiKey": api_key}) if nxt else (None, None)
                logger.info("reference %s active=%s  %d tickers so far", typ, active, n)
                time.sleep(_RATE_SLEEP)
            counts[f"{typ}/{'active' if active == 'true' else 'delisted'}"] = n
    return counts


def load_stock_tickers(conn, types: tuple[str, ...] = STOCK_TYPES) -> set[str] | None:
    """Tickers classified as common stock / ADR, or None if the table is empty."""
    try:
        rows = conn.execute(
            f"SELECT ticker FROM ticker_reference WHERE type IN ({','.join('?' * len(types))})",
            list(types)).fetchall()
    except Exception:
        return None
    return {r[0] for r in rows} or None


# ─────────────────────────────────────────────────────────────────────────────
# Panel loading
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PricePanel:
    """Wide (date x ticker) frames. All prices are split/dividend adjusted."""
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    sources: set[str]

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def returns(self) -> pd.DataFrame:
        return self.close.pct_change(fill_method=None)


def load_panel(conn, start: str | date | None = None, end: str | date | None = None,
               tickers: list[str] | None = None, table: str = "universe_prices") -> PricePanel:
    """Load OHLCV into wide frames.  Falls back to the scanner's `prices` table
    for SPY / sector ETFs if they are missing from `universe_prices`."""
    if table not in ("universe_prices", "prices"):
        raise ValueError("table must be universe_prices or prices")
    where, params = ["1=1"], []
    if start:
        where.append("date >= ?"); params.append(str(start))
    if end:
        where.append("date <= ?"); params.append(str(end))
    if tickers:
        where.append(f"ticker IN ({','.join('?' * len(tickers))})"); params += tickers
    src_col = "source" if table == "universe_prices" else "'prices' AS source"
    df = conn.execute(
        f"SELECT ticker, date, open, high, low, close, volume, adj_close, {src_col} "
        f"FROM {table} WHERE {' AND '.join(where)}", params
    ).df()

    if table == "universe_prices":
        missing = [t for t in ALWAYS_KEEP if t not in set(df["ticker"])]
        if missing:
            try:
                p2 = params[: len(params) - (len(tickers) if tickers else 0)]
                w2 = [w for w in where if not w.startswith("ticker IN")]
                w2.append(f"ticker IN ({','.join('?' * len(missing))})")
                extra = conn.execute(
                    "SELECT ticker, date, open, high, low, close, volume, adj_close, "
                    f"'prices' AS source FROM prices WHERE {' AND '.join(w2)}", p2 + missing
                ).df()
                df = pd.concat([df, extra], ignore_index=True)
            except Exception:
                pass

    if df.empty:
        empty = pd.DataFrame()
        return PricePanel(empty, empty, empty, empty, empty, set())

    df["date"] = pd.to_datetime(df["date"])
    # Adjustment factor so open/high/low line up with adj_close (no-op for Massive).
    f = (df["adj_close"] / df["close"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    df["o"] = df["open"] * f
    df["h"] = df["high"] * f
    df["l"] = df["low"] * f
    df["v"] = df["volume"] / f

    def wide(col):
        return df.pivot_table(index="date", columns="ticker", values=col, aggfunc="last").sort_index()

    return PricePanel(open=wide("o"), high=wide("h"), low=wide("l"),
                      close=wide("adj_close"), volume=wide("v"),
                      sources=set(df["source"].dropna().unique()))


# ─────────────────────────────────────────────────────────────────────────────
# Universe selection
# ─────────────────────────────────────────────────────────────────────────────

def compute_addv(panel: PricePanel, d_addv: int = 20, min_periods: int | None = None) -> pd.DataFrame:
    """ADDV_i(t) = rolling mean of close*volume over the d_addv days ending at t.

    NOTE: this value uses day t's data.  Selection for day t must read it at
    t-1 — DynamicUniverseSelector does the shift; don't use this raw for selection.
    """
    dollar_vol = panel.close * panel.volume
    return dollar_vol.rolling(d_addv, min_periods=min_periods or d_addv).mean()


@dataclass
class DynamicUniverseSelector:
    n_addv: int = 50
    d_addv: int = 20
    d_r: int = 20
    min_price: float = 5.0
    min_history: int = 60          # trading days of prices required before eligibility
    exclude: tuple[str, ...] = tuple(ALWAYS_KEEP)  # benchmark / sector ETFs aren't traded
    allowed: frozenset[str] | None = None          # e.g. load_stock_tickers(); None = no filter

    def _tradeable(self, columns) -> list[str]:
        return [c for c in columns if c not in self.exclude
                and (self.allowed is None or c in self.allowed)]

    def rebalance_dates(self, dates: pd.DatetimeIndex, first: int | None = None) -> pd.DatetimeIndex:
        """Every d_r-th trading day, starting once d_addv + 1 days of history exist."""
        start = first if first is not None else max(self.d_addv, self.min_history)
        return dates[start::self.d_r]

    def select(self, panel: PricePanel, start: str | None = None) -> pd.DataFrame:
        """Return a boolean membership frame (date x ticker).

        For each rebalance day t the ranking uses ADDV, price and history as of
        t-1 (`.shift(1)`), so nothing from day t or later enters the decision.
        """
        dates = panel.dates
        addv_prev = compute_addv(panel, self.d_addv).shift(1)
        price_prev = panel.close.shift(1)
        hist_prev = panel.close.notna().cumsum().shift(1)

        rebal = self.rebalance_dates(dates)
        if start is not None:
            rebal = rebal[rebal >= pd.Timestamp(start)]
        member = pd.DataFrame(False, index=dates, columns=panel.close.columns)
        self.last_ranks_: dict[pd.Timestamp, pd.Series] = {}

        cols = self._tradeable(panel.close.columns)
        for i, t in enumerate(rebal):
            a = addv_prev.loc[t, cols]
            ok = a.notna() & (price_prev.loc[t, cols] >= self.min_price) & \
                 (hist_prev.loc[t, cols] >= self.min_history)
            top = a[ok].sort_values(ascending=False).head(self.n_addv)
            self.last_ranks_[t] = top
            end = rebal[i + 1] if i + 1 < len(rebal) else None
            span = dates[(dates >= t) & ((dates < end) if end is not None else True)]
            member.loc[span, top.index] = True
        if len(rebal):
            member.loc[member.index < rebal[0]] = False
        return member

    def persist(self, conn) -> int:
        """Write the most recent select() run's rankings to universe_membership."""
        ensure_universe_schema(conn)
        rows = []
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        for t, top in getattr(self, "last_ranks_", {}).items():
            for rank, (tkr, addv) in enumerate(top.items(), start=1):
                rows.append((t.date(), tkr, float(addv), rank, self.n_addv,
                             self.d_addv, self.d_r, now))
        if rows:
            conn.executemany(
                "INSERT OR REPLACE INTO universe_membership VALUES (?,?,?,?,?,?,?,?)", rows
            )
        return len(rows)

    def current(self, panel: PricePanel) -> pd.Series:
        """The universe for the NEXT trading day, ranked on data through the last
        loaded date (what the live agent would trade tomorrow)."""
        addv = compute_addv(panel, self.d_addv).iloc[-1]
        price = panel.close.iloc[-1]
        hist = panel.close.notna().sum()
        cols = self._tradeable(panel.close.columns)
        ok = addv[cols].notna() & (price[cols] >= self.min_price) & (hist[cols] >= self.min_history)
        return addv[cols][ok].sort_values(ascending=False).head(self.n_addv)
