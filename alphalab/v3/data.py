"""V3 data: point-in-time S&P 500 membership and daily prices.

Sources (downloaded in GitHub Actions; raw files are cached there, never committed):
* Membership: github.com/fja05680/sp500, "S&P 500 Historical Components & Changes (Updated).csv",
  one row per change date with the full constituent list.
* Prices: Yahoo Finance daily closes adjusted for splits and dividends (yfinance). Delisted tickers are
  usually missing, which leaves some survivorship bias in early years; `coverage()` measures it.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parents[2] / 'cache'
MEMBERS_FILE = 'S&P 500 Historical Components & Changes (Updated).csv'
START = '1999-01-01'


def yahoo(t: str) -> str:
    return t.replace('.', '-')


def load_membership(path: Path | None = None) -> pd.DataFrame:
    """Return a DataFrame indexed by change date with a 'tickers' column of frozensets."""
    if path is None:
        repo = CACHE / 'sp500'
        if not repo.exists():
            CACHE.mkdir(exist_ok=True)
            subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/fja05680/sp500', str(repo)], check=True)
        path = repo / MEMBERS_FILE
    raw = pd.read_csv(path)
    raw['date'] = pd.to_datetime(raw['date'])
    raw = raw.sort_values('date').set_index('date')
    return pd.DataFrame({'tickers': raw['tickers'].map(lambda s: frozenset(x.strip() for x in str(s).split(',') if x.strip()))})


def monthly_members(changes: pd.DataFrame, months: pd.DatetimeIndex) -> dict[pd.Timestamp, frozenset]:
    """Constituents in force at each month end (the last change on or before it)."""
    out = {}
    idx = changes.index
    for m in months:
        pos = idx.searchsorted(m, side='right') - 1
        if pos >= 0:
            out[m] = changes['tickers'].iloc[pos]
    return out


def all_tickers(changes: pd.DataFrame, since: str = START) -> list[str]:
    s = set()
    for t in changes.loc[since:, 'tickers']:
        s |= set(t)
    pos = changes.index.searchsorted(pd.Timestamp(since)) - 1
    if pos >= 0:
        s |= set(changes['tickers'].iloc[pos])
    return sorted(s)


def download_prices(tickers: list[str], batch: int = 100) -> pd.DataFrame:
    """Daily closes adjusted for splits and dividends, one column per original ticker; cached as parquet.
    Stock splits are saved alongside (splits.parquet), because reported share counts are not split-adjusted."""
    import yfinance as yf
    CACHE.mkdir(exist_ok=True)
    f, fs = CACHE / 'prices.parquet', CACHE / 'splits.parquet'
    if f.exists() and fs.exists():
        return pd.read_parquet(f)
    cols, spl = {}, {}
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        raw = yf.download([yahoo(t) for t in chunk], start=START, auto_adjust=True, actions=True, progress=False, threads=True)
        df, sp = raw['Close'], raw['Stock Splits']
        if isinstance(df, pd.Series):
            df, sp = df.to_frame(yahoo(chunk[0])), sp.to_frame(yahoo(chunk[0]))
        for t in chunk:
            c = yahoo(t)
            if c in df and df[c].notna().sum() > 20:
                cols[t] = df[c]
                spl[t] = sp[c].fillna(0.0)
        print(f'prices {i + len(chunk)}/{len(tickers)}: {len(cols)} with data')
    px = pd.DataFrame(cols).sort_index()
    px.to_parquet(f)
    pd.DataFrame(spl).sort_index().to_parquet(fs)
    return px


def split_factor_after(splits: pd.DataFrame) -> pd.DataFrame:
    """F(t) = product of split ratios strictly after day t. Reported shares x F(t) = shares on today's basis,
    which matches split-adjusted prices: market cap at t = adjusted price(t) x shares reported at e x F(e)."""
    r = splits.where(splits > 0, 1.0)
    # product of ratios on days > t: reverse cumulative product, shifted by one day
    rev = r.iloc[::-1].cumprod().iloc[::-1]
    return (rev.shift(-1).fillna(1.0))


def market_index() -> pd.Series:
    import yfinance as yf
    f = CACHE / 'gspc.parquet'
    if f.exists():
        return pd.read_parquet(f)['Close']
    s = yf.download('^GSPC', start=START, auto_adjust=True, progress=False)['Close'].squeeze()
    s.to_frame('Close').to_parquet(f)
    return s


def coverage(members: dict, px: pd.DataFrame) -> pd.Series:
    """Share of point-in-time members with a price at each month end."""
    have = set(px.columns)
    return pd.Series({m: len(set(t) & have) / max(len(t), 1) for m, t in members.items()})
