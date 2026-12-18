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

from .data import CACHE, split_factor_after
from .factors import zscore

LAG_DAYS = 120
YEARS = range(2008, 2027)
INSTANT = {'BE': ('us-gaap', 'StockholdersEquity', 'USD'), 'AT': ('us-gaap', 'Assets', 'USD'),
           'SH': ('dei', 'EntityCommonStockSharesOutstanding', 'shares')}
# Diluted weighted-average shares: one total across share classes, quarter-end aligned. Used when larger than
# the cover-page count, which multi-class firms report per class (left out of the frames API) and some firms
# date too far from the quarter end (Correction 4: GOOGL, META, XOM, DIS, BLK and others had no market cap).
QUARTERLY = {'SHW': ('us-gaap', 'WeightedAverageNumberOfDilutedSharesOutstanding', 'shares')}
ANNUAL = {'GP': ('us-gaap', 'GrossProfit', 'USD'), 'NI': ('us-gaap', 'NetIncomeLoss', 'USD')}
# Many filers never tag GrossProfit. For them, gross profit = revenue - cost of revenue, using the first tag
# present in each list (Correction 3, found by the Ken French validation: PROFIT coverage was 42%).
REV_TAGS = ['Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax', 'SalesRevenueNet']
COGS_TAGS = ['CostOfRevenue', 'CostOfGoodsAndServicesSold', 'CostOfGoodsSold']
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
    out = {v['ticker'].upper().replace('-', '.'): int(v['cik_str']) for v in d.values()}
    from .data import RENAMES
    for old, new in RENAMES.items():
        if old not in out and new in out:
            out[old] = out[new]
    return out


def frames() -> pd.DataFrame:
    """Long table: cik, item, end, val, known (date the value counts as public)."""
    rows = []
    for item, (tax, tag, unit) in INSTANT.items():
        for y in YEARS:
            for q in range(1, 5):
                d = cached_json(f'{tag}_{y}Q{q}I.json', f'https://data.sec.gov/api/xbrl/frames/{tax}/{tag}/{unit}/CY{y}Q{q}I.json')
                rows += [(r['cik'], item, r['end'], r['val']) for r in d.get('data', [])]
    for item, (tax, tag, unit) in QUARTERLY.items():
        for y in YEARS:
            for q in range(1, 5):
                d = cached_json(f'{tag}_{y}Q{q}.json', f'https://data.sec.gov/api/xbrl/frames/{tax}/{tag}/{unit}/CY{y}Q{q}.json')
                rows += [(r['cik'], item, r['end'], r['val']) for r in d.get('data', [])]
    for item, (tax, tag, unit) in ANNUAL.items():
        for y in YEARS:
            d = cached_json(f'{tag}_{y}.json', f'https://data.sec.gov/api/xbrl/frames/{tax}/{tag}/{unit}/CY{y}.json')
            rows += [(r['cik'], item, r['end'], r['val']) for r in d.get('data', [])]
    alt = []
    for item, tags in (('REV', REV_TAGS), ('COGS', COGS_TAGS)):
        for prio, tag in enumerate(tags):
            for y in YEARS:
                d = cached_json(f'{tag}_{y}.json', f'https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/CY{y}.json')
                alt += [(r['cik'], item, r['end'], r['val'], prio) for r in d.get('data', [])]
    rows += gross_profit_fill(rows, alt)
    f = pd.DataFrame(rows, columns=['cik', 'item', 'end', 'val'])
    f['end'] = pd.to_datetime(f['end'])
    f['known'] = f['end'] + pd.Timedelta(days=LAG_DAYS)
    return f.drop_duplicates(['cik', 'item', 'end']).sort_values('known')


SHARE_TAGS = {('dei', 'EntityCommonStockSharesOutstanding'): 'SH',
              ('us-gaap', 'WeightedAverageNumberOfDilutedSharesOutstanding'): 'SHW',
              ('us-gaap', 'WeightedAverageNumberOfSharesOutstandingBasic'): 'SHB',
              ('us-gaap', 'CommonStockSharesOutstanding'): 'SHC'}
SHARE_ITEMS = list(SHARE_TAGS.values())


def company_shares(ciks: list[int]) -> pd.DataFrame:
    """Share counts from each company's full XBRL history (companyfacts), all dates, four tags.

    The frames API keeps only values dated close to a calendar quarter end, which misses cover-page counts
    dated a month later (XOM, DIS, BLK had none). Only the compact table is cached, not the raw files."""
    f = CACHE / 'sec' / 'shares.parquet'
    if f.exists():
        return pd.read_parquet(f)
    rows = []
    for i, c in enumerate(sorted(set(ciks))):
        try:
            d = json.loads(_get(f'https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json'))
        except Exception as e:
            print('companyfacts failed', c, e)
            continue
        facts = d.get('facts', {})
        for (tax, tag), item in SHARE_TAGS.items():
            for u in facts.get(tax, {}).get(tag, {}).get('units', {}).get('shares', []):
                rows.append((c, item, u['end'], float(u['val'])))
        if i % 100 == 0:
            print(f'companyfacts {i}/{len(set(ciks))}')
    out = pd.DataFrame(rows, columns=['cik', 'item', 'end', 'val']).drop_duplicates(['cik', 'item', 'end'], keep='last')
    out['end'] = pd.to_datetime(out['end'])
    out['known'] = out['end'] + pd.Timedelta(days=LAG_DAYS)
    out.to_parquet(f)
    return out


def share_count(src: pd.DataFrame) -> pd.Series:
    """One count per company from up to four sources: the largest, because a cover page or balance sheet may
    show one share class only; but with three or more sources, a value over 1.5x their median is dropped first
    as a tagging error."""
    med = src.median(axis=1)
    n = src.notna().sum(axis=1)
    bad = src.gt(1.5 * med, axis=0) & (n >= 3).to_numpy()[:, None]
    return src.mask(bad).max(axis=1)


def add_company_shares(f: pd.DataFrame, ciks: list[int]) -> pd.DataFrame:
    s = company_shares(ciks)
    allf = pd.concat([f, s], ignore_index=True)
    return allf.drop_duplicates(['cik', 'item', 'end'], keep='last').sort_values('known')


# Holding-company reorganizations give a company a new CIK; its earlier filings stay under the old one, and
# SEC's ticker file only knows the new one (Correction 4c: XOM, DIS, BLK, GOOGL had no history before the
# change). Known cases are listed; others are found by identical entity names in adjacent periods.
PREDECESSORS = {'GOOGL': [1288776], 'GOOG': [1288776], 'BLK': [1364742], 'XOM': [34088], 'DIS': [1001039]}
_DROP = {'inc', 'corp', 'corporation', 'co', 'company', 'plc', 'the', 'ltd', 'limited', 'holdings', 'holding',
         'holdco', 'group', 'new', 'nv', 'sa', 'llc', 'lp', 'de'}


def norm_name(n: str) -> str:
    t = ''.join(ch if ch.isalnum() else ' ' for ch in str(n).lower()).split()
    return ' '.join(w for w in t if w not in _DROP)


def entity_names() -> dict[int, str]:
    """CIK -> entity name, from the cached Assets frames (nearly every filer reports total assets)."""
    out = {}
    for y in YEARS:
        for q in range(1, 5):
            d = cached_json(f'Assets_{y}Q{q}I.json', f'https://data.sec.gov/api/xbrl/frames/us-gaap/Assets/USD/CY{y}Q{q}I.json')
            out.update({r['cik']: r.get('entityName', '') for r in d.get('data', [])})
    return out


def predecessors(f: pd.DataFrame, ticker_ciks: dict[str, int], names: dict[int, str]) -> dict[int, int]:
    """old CIK -> current CIK. Name rule: same normalized name, the old CIK is not any current ticker's CIK,
    and its filings stop within 400 days after (and at most 3 years before) the new CIK's first filing."""
    out = {old: ticker_ciks[t] for t, olds in PREDECESSORS.items() if t in ticker_ciks for old in olds}
    span = f.groupby('cik')['end'].agg(['min', 'max'])
    current = set(ticker_ciks.values())
    by = {}
    for c, n in names.items():
        if n:
            by.setdefault(norm_name(n), []).append(c)
    for new in current:
        if new not in names or new not in span.index or not norm_name(names[new]):
            continue
        for old in by.get(norm_name(names[new]), []):
            if old == new or old in current or old not in span.index or old in out:
                continue
            gap = span.loc[old, 'max'] - span.loc[new, 'min']
            if pd.Timedelta(days=-3 * 365) <= gap <= pd.Timedelta(days=400):
                out[old] = new
    return out


def merge_predecessors(f: pd.DataFrame, pred: dict[int, int]) -> pd.DataFrame:
    """Relabel old-CIK facts with the current CIK; where both report the same item and period, keep the new."""
    if not pred:
        return f
    g = f.copy()
    g['_old'] = g['cik'].isin(pred)
    g['cik'] = g['cik'].map(lambda c: pred.get(c, c))
    g = g.sort_values('_old', ascending=False).drop_duplicates(['cik', 'item', 'end'], keep='last')
    return g.drop(columns='_old').sort_values('known')


def gross_profit_fill(rows: list, alt: list) -> list:
    """GP rows for (cik, end) pairs with no GrossProfit tag: best-priority revenue minus best-priority cost."""
    if not alt:
        return []
    a = pd.DataFrame(alt, columns=['cik', 'item', 'end', 'val', 'prio']).sort_values('prio')
    a = a.drop_duplicates(['cik', 'item', 'end']).pivot_table(index=['cik', 'end'], columns='item', values='val', aggfunc='first')
    if not {'REV', 'COGS'} <= set(a.columns):
        return []
    gp = (a['REV'] - a['COGS']).dropna()
    gp = gp[a.loc[gp.index, 'REV'] > 0]
    have = {(c, e) for c, i, e, _ in rows if i == 'GP'}
    return [(c, 'GP', e, float(v)) for (c, e), v in gp.items() if (c, e) not in have]


def latest_known(f: pd.DataFrame, item: str, date: pd.Timestamp, ago_days: int = 0) -> pd.Series:
    """Most recent value per CIK known on `date` (optionally the one known about `ago_days` earlier)."""
    g = f[(f.item == item) & (f.known <= date - pd.Timedelta(days=ago_days))]
    return g.groupby('cik')['val'].last()


def clean_shares(f: pd.DataFrame, cik: dict, splits: pd.DataFrame) -> pd.DataFrame:
    """Put reported share counts on today's split basis and drop gross errors.

    Each share count reported for period end e is multiplied by the product of the company's stock splits
    after e (so it matches split-adjusted prices). Observations more than 3x away from that company's
    median count are dropped as reporting errors (units, a single share class, typos)."""
    fac = split_factor_after(splits)
    tick_of = {}
    for t, c in cik.items():
        if t in fac.columns:
            tick_of.setdefault(c, t)
    sh = f[f.item.isin(SHARE_ITEMS)].copy()
    sh = sh[sh.cik.isin(tick_of)]
    vals = []
    for (c, _), g in sh.groupby(['cik', 'item']):
        col = fac[tick_of[c]]
        pos = col.index.searchsorted(g['end'].to_numpy())
        pos = np.clip(pos, 0, len(col) - 1)
        adj = g['val'].to_numpy(float) * col.to_numpy()[pos]
        med = np.median(adj)
        keep = (adj > med / 3) & (adj < med * 3)
        g = g.assign(val=adj)[keep]
        vals.append(g)
    clean = pd.concat(vals) if vals else sh
    print(f'share counts: {len(sh)} observations, {len(clean)} kept after split adjustment and the 3x filter')
    return pd.concat([f[~f.item.isin(SHARE_ITEMS)], clean]).sort_values('known')


def add_fundamental_scores(panel: pd.DataFrame, px_month: pd.DataFrame, f: pd.DataFrame, cik: dict) -> pd.DataFrame:
    """VALUE = book / market, PROFIT = gross profit / assets, INVEST = minus one-year asset growth,
    SIZE = log market cap (risk factor). Market cap = latest known split-adjusted shares (see clean_shares)
    x month-end split-adjusted price."""
    out = []
    for t, g in panel.groupby('date'):
        g = g.sort_values('ticker').copy()
        c = g['ticker'].map(cik)
        be, at = (latest_known(f, k, t) for k in ('BE', 'AT'))
        sh = share_count(pd.concat([latest_known(f, k, t) for k in SHARE_ITEMS], axis=1))
        at_lag = latest_known(f, 'AT', t, 365)
        gp = latest_known(f, 'GP', t)
        price = px_month.loc[t, g['ticker']].to_numpy() if t in px_month.index else np.nan
        mcap = c.map(sh).to_numpy(float) * price
        # share classes of one company (GOOG and GOOGL, NWS and NWSA): total shares belong to the company once.
        # Keep the first ticker alphabetically, drop the others from the cap-weighted universe.
        mcap[c.duplicated(keep='first').to_numpy() & c.notna().to_numpy()] = np.nan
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
