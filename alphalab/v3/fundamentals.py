"""Point-in-time fundamentals from SEC XBRL frames, and the value / profitability / investment / size scores.

Frames give one value per company per calendar period. A value is treated as known only 120 days after its
period end (10-K deadlines are 60 to 90 days; 10-Q 40 to 45), so no score uses data the market had not seen.
Tickers are mapped to SEC CIKs with SEC's current ticker file; firms whose ticker changed or that no longer
file get no fundamentals (reported as coverage). Requires the SEC_USER_AGENT environment variable
("Name email", as SEC asks) for the ticker file; frames work without it.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CACHE
from .factors import zscore

LAG_DAYS = 120
YEARS = range(2008, 2027)
INSTANT = {'BE': ('us-gaap', 'StockholdersEquity', 'USD'), 'AT': ('us-gaap', 'Assets', 'USD'),
           'SH': ('dei', 'EntityCommonStockSharesOutstanding', 'shares')}
ANNUAL = {'GP': ('us-gaap', 'GrossProfit', 'USD'), 'NI': ('us-gaap', 'NetIncomeLoss', 'USD')}
FUND_FACTORS = ['VALUE', 'PROFIT', 'INVEST']


def _get(url: str) -> bytes:
    ua = os.environ.get('SEC_USER_AGENT') or 'AlphaLab research project'
    for attempt in range(3):
        try:
            time.sleep(0.15)
            return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': ua}), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b'{"data": []}'
            if attempt == 2:
                raise
            time.sleep(2)
    raise RuntimeError(url)


def cached_json(name: str, url: str):
    d = CACHE / 'sec'
    d.mkdir(parents=True, exist_ok=True)
    f = d / name
    if not f.exists():
        f.write_bytes(_get(url))
    return json.loads(f.read_text())


def ticker_cik() -> dict[str, int] | None:
    try:
        d = cached_json('company_tickers.json', 'https://www.sec.gov/files/company_tickers.json')
    except Exception as e:  # 403 without a proper User-Agent
        print('ticker file unavailable:', e)
        return None
    return {v['ticker'].upper().replace('-', '.'): int(v['cik_str']) for v in d.values()}


def frames() -> pd.DataFrame:
    """Long table: cik, item, end, val, known (date the value counts as public)."""
    rows = []
    for item, (tax, tag, unit) in INSTANT.items():
        for y in YEARS:
            for q in range(1, 5):
                d = cached_json(f'{tag}_{y}Q{q}I.json', f'https://data.sec.gov/api/xbrl/frames/{tax}/{tag}/{unit}/CY{y}Q{q}I.json')
                rows += [(r['cik'], item, r['end'], r['val']) for r in d.get('data', [])]
    for item, (tax, tag, unit) in ANNUAL.items():
        for y in YEARS:
            d = cached_json(f'{tag}_{y}.json', f'https://data.sec.gov/api/xbrl/frames/{tax}/{tag}/{unit}/CY{y}.json')
            rows += [(r['cik'], item, r['end'], r['val']) for r in d.get('data', [])]
    f = pd.DataFrame(rows, columns=['cik', 'item', 'end', 'val'])
    f['end'] = pd.to_datetime(f['end'])
    f['known'] = f['end'] + pd.Timedelta(days=LAG_DAYS)
    return f.drop_duplicates(['cik', 'item', 'end']).sort_values('known')


def latest_known(f: pd.DataFrame, item: str, date: pd.Timestamp, ago_days: int = 0) -> pd.Series:
    """Most recent value per CIK known on `date` (optionally the one known about `ago_days` earlier)."""
    g = f[(f.item == item) & (f.known <= date - pd.Timedelta(days=ago_days))]
    return g.groupby('cik')['val'].last()


def add_fundamental_scores(panel: pd.DataFrame, px_month: pd.DataFrame, f: pd.DataFrame, cik: dict) -> pd.DataFrame:
    """VALUE = book / market, PROFIT = gross profit / assets, INVEST = minus one-year asset growth,
    SIZE = log market cap (risk factor). Market cap = latest known shares x month-end price."""
    out = []
    for t, g in panel.groupby('date'):
        g = g.copy()
        c = g['ticker'].map(cik)
        be, at, sh = (latest_known(f, k, t) for k in ('BE', 'AT', 'SH'))
        at_lag = latest_known(f, 'AT', t, 365)
        gp = latest_known(f, 'GP', t)
        price = px_month.loc[t, g['ticker']].to_numpy() if t in px_month.index else np.nan
        mcap = c.map(sh).to_numpy(float) * price
        g['mcap'] = mcap
        g['VALUE'] = c.map(be).to_numpy(float) / mcap
        g['PROFIT'] = c.map(gp).to_numpy(float) / c.map(at).to_numpy(float)
        g['INVEST'] = -(c.map(at).to_numpy(float) / c.map(at_lag).to_numpy(float) - 1)
        g['SIZE'] = np.log(mcap)
        g.loc[g['VALUE'] <= 0, 'VALUE'] = np.nan          # negative book equity: not meaningful
        g.loc[~np.isfinite(g['SIZE']), 'SIZE'] = np.nan
        for k in FUND_FACTORS + ['SIZE']:
            g[k] = zscore(g[k].replace([np.inf, -np.inf], np.nan)).reindex(g.index)
        out.append(g)
    return pd.concat(out)


def sic_map(ciks) -> dict[int, int]:
    """SIC industry code per CIK from SEC submissions (current classification)."""
    out = {}
    for c in sorted(set(int(x) for x in ciks)):
        try:
            d = cached_json(f'sub_{c}.json', f'https://data.sec.gov/submissions/CIK{c:010d}.json')
            if d.get('sic'):
                out[c] = int(d['sic'])
        except Exception as e:
            print('sic fail', c, e)
    return out
