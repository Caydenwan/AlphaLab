"""Data audit: who is missing from the universe, and how much does it matter?

1. Members with no Yahoo prices (dead firms, but also renamed tickers such as FB -> META).
2. Members with prices but no market cap (no SEC CIK for the old ticker, or no share count in the frames API,
   which leaves out facts reported per share class, e.g. multi-class firms).
3. Survivorship: equal-weighted return of the members we can price vs RSP (S&P 500 equal weight ETF).
4. Benchmark weights at the latest month.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphalab.v3 import data, factors  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'results' / 'v3'


def main() -> None:
    changes = data.load_membership()
    px = pd.read_parquet(data.CACHE / 'prices.parquet')
    ends = factors.month_ends(px)
    members = data.monthly_members(changes, ends)
    fund = pd.read_parquet(data.CACHE / 'fund_scores.parquet')
    have = set(px.columns)
    res = {'no_prices': {}, 'no_mcap': {}}
    for d in ['2012-12', '2017-12', '2021-12', str(ends[-1].to_period('M'))]:
        t = ends[ends.to_period('M') == pd.Period(d, 'M')][0]
        m = members[t]
        miss = sorted(set(m) - have)
        f = fund[fund.date == t]
        nomc = sorted(set(f.loc[f.mcap.isna(), 'ticker']) | ((set(m) & have) - set(f.ticker)))
        res['no_prices'][d] = {'n_members': len(m), 'n_missing': len(miss), 'tickers': miss}
        res['no_mcap'][d] = {'n': len(nomc), 'tickers': nomc}
        print(d, f'members {len(m)}, no prices {len(miss)}, priced but no mcap {len(nomc)}')
        print('  no prices:', ' '.join(miss))
        print('  no mcap  :', ' '.join(nomc))
    # why do some large names still lack a market cap?
    from alphalab.v3 import fundamentals as F
    cik = F.ticker_cik() or {}
    panel = pd.read_parquet(data.CACHE / 'panel.parquet')
    shares = pd.read_parquet(data.CACHE / 'sec' / 'shares.parquet') if (data.CACHE / 'sec' / 'shares.parquet').exists() else None
    dbg = {}
    for tk in ['XOM', 'BLK', 'DIS', 'GOOGL', 'GOOG', 'STZ', 'AAPL']:
        c = cik.get(tk)
        row = {'cik': c, 'panel_rows_2012_2021': int(((panel.ticker == tk) & (panel.date >= '2012-01-01') & (panel.date <= '2021-12-31')).sum()),
               'fund_rows': int((fund.ticker == tk).sum()), 'fund_mcap_rows': int(fund.loc[fund.ticker == tk, 'mcap'].notna().sum())}
        if shares is not None and c is not None:
            g = shares[shares.cik == c]
            row['companyfacts'] = {k: [int(len(v)), str(v.end.min().date()), str(v.end.max().date()), float(v.val.median())] for k, v in g.groupby('item')}
        dbg[tk] = row
        print('debug', tk, row)
    res['mcap_debug'] = dbg
    # renamed tickers: share of each old ticker's member months that now have a price
    ren = {}
    for old, new in data.RENAMES.items():
        months = [t for t in ends if old in members[t]]
        if months:
            ok = px[old].reindex(months).notna().mean() if old in px else 0.0
            ren[old] = {'new': new, 'member_months': len(months), 'priced_share': float(ok)}
    res['renames'] = ren
    print('renames', {k: f"{v['new']} {v['priced_share']:.0%}" for k, v in ren.items()})
    # survivorship: equal-weighted members we can price vs RSP
    mret = px.loc[ends].pct_change(fill_method=None)
    ew = {}
    for i in range(1, len(ends)):
        names = [x for x in members[ends[i - 1]] if x in have]
        ew[ends[i]] = mret.loc[ends[i], names].mean()
    ew = pd.Series(ew)
    import yfinance as yf
    rsp = yf.download('RSP', start='2003-01-01', auto_adjust=True, progress=False)['Close'].squeeze()
    rsp_m = rsp.groupby(rsp.index.to_period('M')).last().pct_change()
    both = pd.concat({'ours': ew.set_axis(ew.index.to_period('M')), 'rsp': rsp_m}, axis=1).dropna()
    res['survivorship'] = {}
    for k, (a, b) in {'2004-2009': ('2004-01', '2009-12'), '2010-2017': ('2010-01', '2017-12'), '2018-2026': ('2018-01', '2026-12')}.items():
        w = both[(both.index >= pd.Period(a, 'M')) & (both.index <= pd.Period(b, 'M'))]
        gap = (w.ours - w.rsp)
        res['survivorship'][k] = {'ours_ann': float(w.ours.mean() * 12), 'rsp_ann': float(w.rsp.mean() * 12),
                                  'gap_ann': float(gap.mean() * 12), 'corr': float(w.corr().iloc[0, 1])}
        print('survivorship', k, {a: round(v, 4) for a, v in res['survivorship'][k].items()})
    last = fund[fund.date == fund.date.max()].dropna(subset=['mcap'])
    w = (last.set_index('ticker').mcap / last.mcap.sum()).sort_values(ascending=False)
    res['bench_top15'] = {k: float(v) for k, v in w.head(15).items()}
    res['bench_total_mcap_trn'] = float(last.mcap.sum() / 1e12)
    print('top 15 weights', {k: round(v, 4) for k, v in res['bench_top15'].items()}, 'total $tn', round(res['bench_total_mcap_trn'], 1))
    (OUT / 'audit.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
