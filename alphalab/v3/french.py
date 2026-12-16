"""Ken French data library: download a file once, parse its first monthly table (value-weighted returns)."""
from __future__ import annotations

import io
import urllib.request
import zipfile

import pandas as pd

from .data import CACHE

BASE = 'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/'


def parse_first_monthly(txt: str) -> pd.DataFrame:
    lines = txt.splitlines()
    for i in range(len(lines) - 1):
        nxt = lines[i + 1].split(',')[0].strip()
        if lines[i].strip().startswith(',') and nxt.isdigit() and len(nxt) == 6:
            cols = [c.strip() for c in lines[i].split(',')[1:]]
            rows = []
            for l in lines[i + 1:]:
                p = [x.strip() for x in l.split(',')]
                if not p[0].isdigit() or len(p[0]) != 6:
                    break
                rows.append(p[:len(cols) + 1])
            df = pd.DataFrame(rows, columns=['ym'] + cols)
            df.index = pd.PeriodIndex(df.pop('ym'), freq='M')
            df = df.astype(float)
            return df.mask(df <= -99.99) / 100
    raise ValueError('no monthly table found')


def table(name: str) -> pd.DataFrame:
    d = CACHE / 'french'
    d.mkdir(parents=True, exist_ok=True)
    f = d / f'{name}.csv'
    if not f.exists():
        raw = urllib.request.urlopen(urllib.request.Request(BASE + f'{name}_CSV.zip', headers={'User-Agent': 'AlphaLab research project'}), timeout=60).read()
        z = zipfile.ZipFile(io.BytesIO(raw))
        df = parse_first_monthly(z.read(z.namelist()[0]).decode('latin-1'))
        df.to_csv(f, index_label='ym')
    df = pd.read_csv(f, index_col='ym')
    df.index = pd.PeriodIndex(df.index, freq='M')
    return df


def big_spread(name: str, long_hi: bool = True) -> pd.Series:
    """Big-cap long-short from a 2x3 file: BIG Hi minus BIG Lo (or the reverse)."""
    t = table(name)
    hi = next(c for c in t.columns if c.upper().startswith('BIG HI'))
    lo = next(c for c in t.columns if c.upper().startswith('BIG LO'))
    return (t[hi] - t[lo]) if long_hi else (t[lo] - t[hi])


# our factor -> (French 2x3 file, long the high group?)  Big-cap side only, to match an S&P 500 universe.
BIG = {'VALUE': ('6_Portfolios_2x3', True),            # big HML
       'MOM': ('6_Portfolios_ME_Prior_12_2', True),    # big UMD
       'STR': ('6_Portfolios_ME_Prior_1_0', False),    # big short-term reversal
       'PROFIT': ('6_Portfolios_ME_OP_2x3', True),     # big RMW (operating profitability; ours is gross profit)
       'INVEST': ('6_Portfolios_ME_INV_2x3', False)}   # big CMA (conservative minus aggressive)
