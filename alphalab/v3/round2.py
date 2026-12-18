"""Round-2 signals (docs/v3_protocol_round2.md): industry-relative value, intangible-adjusted value,
residual momentum, quality and earnings surprise. Everything is known at the month end it is used."""
from __future__ import annotations

import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from . import fundamentals as F
from .data import CACHE
from .factors import zscore

EXTRA_INSTANT = {'LT': ('us-gaap', 'Liabilities', 'USD')}
EXTRA_ANNUAL = {'RD': ('us-gaap', 'ResearchAndDevelopmentExpense', 'USD'),
                'SGA': ('us-gaap', 'SellingGeneralAndAdministrativeExpense', 'USD')}
EPS = ('us-gaap', 'EarningsPerShareDiluted', 'USD-per-shares')
EPS_LAG_DAYS = 75
SIGNALS = ['IND_VALUE', 'INT_VALUE', 'RESMOM', 'QUALITY', 'SUE']


def extra_frames() -> pd.DataFrame:
    rows = []
    for item, (tax, tag, unit) in EXTRA_INSTANT.items():
        for y in F.YEARS:
            for q in range(1, 5):
                d = F.cached_json(f'{tag}_{y}Q{q}I.json', f'https://data.sec.gov/api/xbrl/frames/{tax}/{tag}/{unit}/CY{y}Q{q}I.json')
                rows += [(r['cik'], item, r['end'], r['val'], F.LAG_DAYS) for r in d.get('data', [])]
    for item, (tax, tag, unit) in EXTRA_ANNUAL.items():
        for y in F.YEARS:
            d = F.cached_json(f'{tag}_{y}.json', f'https://data.sec.gov/api/xbrl/frames/{tax}/{tag}/{unit}/CY{y}.json')
            rows += [(r['cik'], item, r['end'], r['val'], F.LAG_DAYS) for r in d.get('data', [])]
    tax, tag, unit = EPS
    for y in F.YEARS:
        for q in range(1, 5):
            d = F.cached_json(f'{tag}_{y}Q{q}.json', f'https://data.sec.gov/api/xbrl/frames/{tax}/{tag}/{unit}/CY{y}Q{q}.json')
            rows += [(r['cik'], 'EPS', r['end'], r['val'], EPS_LAG_DAYS) for r in d.get('data', [])]
    f = pd.DataFrame(rows, columns=['cik', 'item', 'end', 'val', 'lag'])
    f['end'] = pd.to_datetime(f['end'])
    f['known'] = f['end'] + pd.to_timedelta(f['lag'], unit='D')
    return f.drop(columns='lag').drop_duplicates(['cik', 'item', 'end']).sort_values('known')


def intangible_capital(f: pd.DataFrame) -> pd.DataFrame:
    """Knowledge capital (R&D, 15% depreciation) + organisation capital (30% of SG&A, 20% depreciation),
    by CIK and fiscal year end, known 120 days later. First year: flow / (depreciation + 10% growth)."""
    out = []
    for (item, share, dep) in (('RD', 1.0, 0.15), ('SGA', 0.3, 0.20)):
        g = f[f.item == item].sort_values(['cik', 'end'])
        for c, h in g.groupby('cik'):
            k = None
            for _, row in h.iterrows():
                flow = share * row['val']
                k = flow / (dep + 0.10) if k is None else (1 - dep) * k + flow
                out.append((c, row['end'], item, k))
    cap = pd.DataFrame(out, columns=['cik', 'end', 'kind', 'val'])
    cap = cap.pivot_table(index=['cik', 'end'], columns='kind', values='val', aggfunc='last').fillna(0.0)
    cap['INTANG'] = cap.sum(axis=1)
    cap = cap.reset_index()[['cik', 'end', 'INTANG']]
    cap['item'] = 'INTANG'
    cap = cap.rename(columns={'INTANG': 'val'})
    cap['known'] = cap['end'] + pd.Timedelta(days=F.LAG_DAYS)
    return cap


def sue_table(f: pd.DataFrame) -> pd.DataFrame:
    """Standardised unexpected earnings per CIK and quarter end, with the date it is known."""
    e = f[f.item == 'EPS'].sort_values(['cik', 'end'])
    out = []
    for c, h in e.groupby('cik'):
        s = h.set_index('end')['val']
        diffs = []
        for end, v in s.items():
            prev = s[(s.index > end - pd.Timedelta(days=380)) & (s.index < end - pd.Timedelta(days=350))]
            if len(prev) == 0:
                continue
            d = v - prev.iloc[-1]
            if len(diffs) >= 4:
                sd = np.std(diffs[-8:], ddof=1)
                if sd > 1e-6:
                    out.append((c, end, d / sd))
            diffs.append(d)
    t = pd.DataFrame(out, columns=['cik', 'end', 'val'])
    t['item'] = 'SUE'
    t['known'] = t['end'] + pd.Timedelta(days=EPS_LAG_DAYS)
    return t.sort_values('known')


def ff3() -> pd.DataFrame:
    f = CACHE / 'ff3.csv'
    if not f.exists():
        url = 'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip'
        raw = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'AlphaLab research project'}), timeout=60).read()
        txt = zipfile.ZipFile(io.BytesIO(raw)).read(zipfile.ZipFile(io.BytesIO(raw)).namelist()[0]).decode('latin-1')
        lines = txt.splitlines()
        start = next(i for i, l in enumerate(lines) if l.strip().startswith(',Mkt-RF'))
        rows = []
        for l in lines[start + 1:]:
            p = [x.strip() for x in l.split(',')]
            if len(p) < 5 or not p[0].isdigit() or len(p[0]) != 6:
                break
            rows.append(p[:5])
        df = pd.DataFrame(rows, columns=['ym', 'MKT', 'SMB', 'HML', 'RF'])
        df.to_csv(f, index=False)
    df = pd.read_csv(f, dtype={'ym': str})
    df.index = pd.to_datetime(df['ym'], format='%Y%m') + pd.offsets.MonthEnd(0)
    return df[['MKT', 'SMB', 'HML', 'RF']].astype(float) / 100


def residual_momentum(mret: pd.DataFrame, fac: pd.DataFrame, window: int = 36) -> pd.DataFrame:
    """RESMOM at month end t: residuals of a 36-month FF3 regression ending at t, summed over t-11..t-1
    and divided by their standard deviation (Blitz, Huij and Martens 2011)."""
    # monthly returns are stamped on the last trading day, French factors on the calendar month end
    fac = fac.copy()
    fac.index = fac.index.to_period('M')
    fac = fac.reindex(mret.index.to_period('M'))
    X = np.c_[np.ones(len(fac)), fac[['MKT', 'SMB', 'HML']].to_numpy()]
    rf = fac['RF'].to_numpy()
    out = pd.DataFrame(np.nan, index=mret.index, columns=mret.columns)
    R = mret.to_numpy() - rf[:, None]
    for i in range(window - 1, len(mret)):
        sl = slice(i - window + 1, i + 1)
        x = X[sl]
        if np.isnan(x).any():
            continue
        y = R[sl]
        ok = ~np.isnan(y).any(axis=0)
        if not ok.any():
            continue
        beta, *_ = np.linalg.lstsq(x, y[:, ok], rcond=None)
        e = y[:, ok] - x @ beta
        part = e[-12:-1]
        sd = part.std(axis=0, ddof=1)
        val = np.where(sd > 1e-10, part.sum(axis=0) / np.where(sd > 1e-10, sd, 1.0), np.nan)
        out.iloc[i, np.flatnonzero(ok)] = val
    return out


def add_signals(p: pd.DataFrame, mret: pd.DataFrame, fr: pd.DataFrame, ex: pd.DataFrame, cik: dict) -> pd.DataFrame:
    """p: round-1 panel with VALUE, PROFIT, mcap and industry. Adds the five round-2 signals (z-scored)."""
    fac = ff3()
    rm = residual_momentum(mret, fac)
    rm_long = rm.stack()
    rm_long.index.names = ['date', 'ticker']
    p = p.copy()
    p['RESMOM'] = pd.Series(list(zip(p.date, p.ticker))).map(rm_long.to_dict()).to_numpy()
    intang = intangible_capital(ex)
    sue = sue_table(ex)
    allf = pd.concat([fr, ex, intang, sue], ignore_index=True).sort_values('known')
    out = []
    for t, g in p.groupby('date'):
        g = g.copy()
        c = g['ticker'].map(cik)
        be, at, lt, ni, gp = (F.latest_known(allf, k, t) for k in ('BE', 'AT', 'LT', 'NI', 'GP'))
        ia, su = F.latest_known(allf, 'INTANG', t), F.latest_known(allf, 'SUE', t)
        be_c, at_c = c.map(be).to_numpy(float), c.map(at).to_numpy(float)
        mcap = g['mcap'].to_numpy(float)
        ia_c = np.nan_to_num(c.map(ia).to_numpy(float))
        intv = (be_c + ia_c) / mcap
        g['INT_VALUE'] = np.where(be_c + ia_c > 0, intv, np.nan)
        with np.errstate(divide='ignore', invalid='ignore'):
            roe = c.map(ni).to_numpy(float) / be_c
        roe[be_c <= 0] = np.nan
        q_parts = [zscore(pd.Series(c.map(gp).to_numpy(float) / at_c, index=g.index)),
                   zscore(pd.Series(roe, index=g.index)),
                   zscore(pd.Series(-c.map(lt).to_numpy(float) / at_c, index=g.index))]
        g['QUALITY'] = pd.concat(q_parts, axis=1).reindex(g.index).mean(axis=1)
        g['SUE'] = c.map(su).to_numpy(float)
        # industry-relative value: z-score of VALUE within each industry (needs 5+ names)
        g['IND_VALUE'] = g.groupby('industry')['VALUE'].transform(
            lambda s: (s - s.mean()) / s.std() if s.notna().sum() >= 5 and s.std() > 0 else s * np.nan)
        for k in SIGNALS:
            g[k] = zscore(g[k].replace([np.inf, -np.inf], np.nan)).reindex(g.index)
        out.append(g)
    return pd.concat(out)
