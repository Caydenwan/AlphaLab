"""Monthly stock panel and price-based factor scores (all known at the month end).

Scores, each oriented so that a higher score means a higher expected return in the literature:
* MOM:    return from month t-12 to t-1 (skips the latest month; Jegadeesh and Titman 1993)
* STR:    minus last month's return (short-term reversal; Jegadeesh 1990)
* LOWVOL: minus the standard deviation of daily returns over the past 252 days (Ang et al. 2006)
* LOWBETA: minus the 252-day beta to the S&P 500 (Frazzini and Pedersen 2014)

Scores are cross-sectionally winsorised at the 1st and 99th percentiles and z-scored each month.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FACTORS = ['MOM', 'STR', 'LOWVOL', 'LOWBETA']


def month_ends(daily: pd.DataFrame) -> pd.DatetimeIndex:
    """Last trading day of each month; the current, unfinished month is dropped."""
    ends = daily.groupby(daily.index.to_period('M')).tail(1).index
    if len(ends) and ends[-1].to_period('M') == pd.Timestamp.now().to_period('M'):
        ends = ends[:-1]
    return ends


def zscore(x: pd.Series) -> pd.Series:
    x = x.dropna()
    if len(x) < 5:
        return x * np.nan
    lo, hi = x.quantile(0.01, interpolation='higher'), x.quantile(0.99, interpolation='lower')
    x = x.clip(lo, hi)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x * 0


def build_panel(px: pd.DataFrame, index: pd.Series, members: dict) -> pd.DataFrame:
    """Long panel: one row per (month end, member with data); scores at t, return over month t+1."""
    px = px.sort_index()
    ends = month_ends(px)
    mpx = px.loc[ends]
    mret = mpx.pct_change(fill_method=None)
    daily = px.pct_change(fill_method=None)
    idx_d = index.reindex(px.index).pct_change(fill_method=None)
    rows = []
    for i, t in enumerate(ends):
        if i < 13 or t not in members:          # the latest month has no forward return yet (fwd = NaN)
            continue
        names = [n for n in members[t] if n in px.columns]
        if not names:
            continue
        window = daily.loc[:t].iloc[-252:][names]
        mkt = idx_d.loc[window.index]
        ok = window.notna().sum() >= 200
        names = [n for n in names if ok.get(n, False)]
        if not names:
            continue
        w = window[names]
        vol = w.std()
        cov = w.apply(lambda c: c.cov(mkt))
        beta = cov / mkt.var()
        p = mpx[names]
        mom = p.iloc[i - 1] / p.iloc[i - 12] - 1
        last = mret[names].iloc[i]
        fwd = mret[names].iloc[i + 1] if i + 1 < len(ends) else mret[names].iloc[i] * np.nan
        df = pd.DataFrame({'date': t, 'ticker': names, 'MOM': mom.values, 'STR': -last.values,
                           'LOWVOL': -vol.values, 'LOWBETA': -beta.values, 'fwd': fwd.values,
                           'vol': vol.values * np.sqrt(252)})
        rows.append(df)
    panel = pd.concat(rows, ignore_index=True)
    for f in FACTORS:
        panel[f] = panel.groupby('date')[f].transform(zscore)
    return panel
