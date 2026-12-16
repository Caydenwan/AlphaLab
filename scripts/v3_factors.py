"""V3 step 1: price-based factors on the point-in-time S&P 500 -> results/v3/factors.json.

    python scripts/v3_factors.py          # needs internet (GitHub Actions)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alphalab.v3 import data, evaluate, factors, fundamentals  # noqa: E402

OUT = ROOT / 'results' / 'v3'
PERIODS = {'2000-2026': ('2000-01-01', None), '2000-2009': ('2000-01-01', '2009-12-31'),
           '2010-2019': ('2010-01-01', '2019-12-31'), '2020-2026': ('2020-01-01', None)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    changes = data.load_membership()
    tickers = data.all_tickers(changes)
    px = data.download_prices(tickers)
    idx = data.market_index()
    ends = factors.month_ends(px)
    members = data.monthly_members(changes, ends)
    cov = data.coverage(members, px)
    panel = factors.build_panel(px, idx, members)
    panel = panel[panel.date >= '1999-12-31']
    mpx = px.loc[ends]
    res = {'universe': {'tickers_ever': len(tickers), 'tickers_with_prices': int(px.shape[1]),
                        'coverage_by_year': {str(y): float(v) for y, v in cov.groupby(cov.index.year).mean().items()},
                        'stocks_per_month_median': float(panel.groupby('date').size().median()),
                        'first_month': str(panel.date.min().date()), 'last_month': str(panel.date.max().date())},
           'factors': {}}
    ic_series = {}
    for f in factors.FACTORS:
        ic = evaluate.rank_ic(panel, f)
        qr = evaluate.quintiles(panel, f)
        ic_series[f] = ic
        res['factors'][f] = {name: evaluate.summary(ic.loc[lo:hi], qr.loc[lo:hi]) for name, (lo, hi) in PERIODS.items()}
        decay = {}
        for k in (1, 3, 6, 12):
            p2 = panel.assign(fk=evaluate.forward_k(panel, mpx, k))
            decay[k] = float(evaluate.rank_ic(p2, f, 'fk').mean())
        res['factors'][f]['decay'] = decay
        print(f, {k: round(v['mean_ic'], 4) for k, v in res['factors'][f].items() if k != 'decay'}, 'decay', {k: round(v, 4) for k, v in decay.items()})
    # fundamentals (SEC XBRL frames, 2009 onward)
    cik = fundamentals.ticker_cik()
    res['fundamentals'] = {'available': cik is not None}
    if cik is not None:
        fr = fundamentals.frames()
        tc = {t: cik[t] for t in px.columns if t in cik}
        pred = fundamentals.predecessors(fr, tc, fundamentals.entity_names())
        print(f'{len(pred)} predecessor CIKs merged:', {old: new for old, new in list(pred.items())[:60]})
        (data.CACHE / 'sec' / 'predecessors.json').write_text(json.dumps({str(k): v for k, v in pred.items()}))
        fr = fr[fr.cik.isin(set(cik.values()) | set(pred))]
        fr = fundamentals.add_company_shares(fr, sorted(set(tc.values()) | set(pred)))
        fr = fundamentals.merge_predecessors(fr, pred)
        fr = fundamentals.clean_shares(fr, cik, pd.read_parquet(data.CACHE / 'splits.parquet'))
        fp = fundamentals.add_fundamental_scores(panel[panel.date >= '2009-12-31'], mpx, fr, cik)
        cov_f = fp.groupby(fp.date.dt.year)['VALUE'].apply(lambda s: float(s.notna().mean()))
        res['fundamentals'].update({'predecessor_ciks': len(pred), 'mapped_tickers': int(sum(t in cik for t in px.columns)), 'value_coverage_by_year': {str(k): v for k, v in cov_f.items()}})
        fper = {'2010-2026': ('2010-01-01', None), '2010-2017': ('2010-01-01', '2017-12-31'), '2018-2026': ('2018-01-01', None)}
        for f in fundamentals.FUND_FACTORS + ['SIZE']:
            ic = evaluate.rank_ic(fp, f)
            qr = evaluate.quintiles(fp, f)
            ic_series[f] = ic
            res['factors'][f] = {name: evaluate.summary(ic.loc[lo:hi], qr.loc[lo:hi]) for name, (lo, hi) in fper.items()}
            print(f, {k: round(v['mean_ic'], 4) for k, v in res['factors'][f].items()})
        fp[['date', 'ticker'] + fundamentals.FUND_FACTORS + ['SIZE', 'mcap']].to_parquet(data.CACHE / 'fund_scores.parquet')
    corr = pd.DataFrame(ic_series).corr()
    res['ic_correlation'] = {a: {b: float(corr.loc[a, b]) for b in corr} for a in corr}
    score_corr = panel.groupby('date')[factors.FACTORS].corr().groupby(level=1).mean()
    res['score_correlation'] = {a: {b: float(score_corr.loc[a, b]) for b in factors.FACTORS} for a in factors.FACTORS}
    panel.to_parquet(data.CACHE / 'panel.parquet')
    res['ic_series'] = {'date': [str(d.date()) for d in pd.DataFrame(ic_series).index],
                        **{f: [None if not np.isfinite(v) else round(float(v), 5) for v in s] for f, s in pd.DataFrame(ic_series).items()}}
    (OUT / 'factors.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res['universe'], indent=1))


if __name__ == '__main__':
    main()
