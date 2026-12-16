"""Pipeline check: do our S&P 500 factor portfolios track Ken French's big-cap factors?

For each factor and month: value-weighted return of the top 30% minus the bottom 30% of scores in our
point-in-time S&P 500 universe, held for the next month. Compared with French's big-cap 2x3 spreads,
which are built from CRSP (no survivorship gap) with a different universe and rebalancing. High
correlation means our data and timing are right; it also gives an outside read on each period.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphalab.v3 import data, french  # noqa: E402
from alphalab.v3.evaluate import nw_t  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'results' / 'v3'
PERIODS = {'2000-2009': ('2000-01', '2009-12'), '2010-2017': ('2010-01', '2017-12'), '2018-2026': ('2018-01', '2026-12')}


def long_short(p: pd.DataFrame, factor: str, cut: float = 0.3) -> pd.Series:
    out = {}
    for t, g in p.groupby('date'):
        g = g[[factor, 'fwd', 'mcap']].dropna()
        g = g[g.mcap > 0]
        if len(g) < 50:
            continue
        lo, hi = g[factor].quantile(cut), g[factor].quantile(1 - cut)
        top, bot = g[g[factor] >= hi], g[g[factor] <= lo]
        r = np.average(top.fwd, weights=top.mcap) - np.average(bot.fwd, weights=bot.mcap)
        out[pd.Timestamp(t).to_period('M') + 1] = r      # fwd from t is next month's return (t may be a trading day before the calendar month end)
    return pd.Series(out).sort_index()


def window(x, a: str, b: str):
    p = x.index if isinstance(x.index, pd.PeriodIndex) else pd.PeriodIndex(x.index, freq='M')
    return x[(p >= pd.Period(a, 'M')) & (p <= pd.Period(b, 'M'))]


def stats(x: pd.Series) -> dict:
    x = x.dropna()
    return {'months': int(len(x)), 'ann': float(x.mean() * 12), 't_nw': nw_t(x.to_numpy())}


def main() -> None:
    panel = pd.read_parquet(data.CACHE / 'panel.parquet')
    fund = pd.read_parquet(data.CACHE / 'fund_scores.parquet')
    p = panel.merge(fund, on=['date', 'ticker'], how='inner')
    res = {'method': 'value-weighted top 30% minus bottom 30%, next-month return; French big-cap 2x3 spreads', 'factors': {}}
    for f, (name, hi) in french.BIG.items():
        ours = long_short(p, f)
        theirs = french.big_spread(name, hi)
        both = pd.concat({'ours': ours, 'french': theirs}, axis=1).dropna()
        row = {'corr_all': float(both.corr().iloc[0, 1]), 'months': int(len(both)), 'periods': {}}
        for k, (a, b) in PERIODS.items():
            w = window(both, a, b)
            row['periods'][k] = {'corr': float(w.corr().iloc[0, 1]) if len(w) > 12 else None,
                                 'ours': stats(w['ours']), 'french_big': stats(w['french'])}
        res['factors'][f] = row
        print(f'{f:7s} corr {row["corr_all"]:+.2f} | ' + ' | '.join(
            f'{k}: ours {v["ours"]["ann"]:+.1%} (t {v["ours"]["t_nw"]:+.1f}) French {v["french_big"]["ann"]:+.1%} (t {v["french_big"]["t_nw"]:+.1f})'
            for k, v in row['periods'].items()))
    # upper bound: the same composites built from French's CRSP big-cap spreads (no survivorship gap, full data)
    fr = pd.concat({f: french.big_spread(n, h) for f, (n, h) in french.BIG.items()}, axis=1)
    res['french_composites'] = {}
    for name, cols in {'round1_MOM_VALUE_PROFIT_INVEST': ['MOM', 'VALUE', 'PROFIT', 'INVEST'], 'all_five': list(french.BIG)}.items():
        c = fr[cols].mean(axis=1)
        res['french_composites'][name] = {k: stats(window(c, a, b)) for k, (a, b) in PERIODS.items()}
        print('French big composite', name, {k: f"{v['ann']:+.1%} t {v['t_nw']:+.2f}" for k, v in res['french_composites'][name].items()})
    res['last_french_month'] = str(french.table('6_Portfolios_2x3').index[-1])
    (OUT / 'validation.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
