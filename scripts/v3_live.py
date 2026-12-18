"""Append-only live ledger for the paper portfolios (docs/v3_1_protocol.md, "Live test").

Every monthly run recomputes the whole history, and floating-point differences between runners can move old
weights slightly. The live record must not move, so the first weights recorded for a month are written to
results/v3/live_ledger.json and never changed. Realised returns are computed from those stored weights:
next month's price change of each holding (a holding with no price is counted at 0 and flagged), minus 10 bp
on the turnover from the previous month's drifted weights.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alphalab.v3 import data, evaluate, factors  # noqa: E402

OUT = ROOT / 'results' / 'v3'
LEDGER = OUT / 'live_ledger.json'
SOURCES = {'v3.1': 'portfolio_v31.json', 'round1': 'portfolio.json', 'round2': 'portfolio_round2.json'}
PRIMARY = 'v3.1'
COST = 0.001


def realise(entries: dict, mret: pd.DataFrame) -> dict:
    months = sorted(entries)
    prev = None
    for m in months:
        e = entries[m]
        t = pd.Timestamp(m)
        nxt = mret.index[mret.index > t]
        w = pd.Series(e['weights'])
        b = pd.Series(e['benchmark'])
        if prev is not None and 'drifted' in prev:
            pw = pd.Series(prev['drifted'])
            e['turnover'] = float(w.subtract(pw, fill_value=0.0).abs().sum())
        if not len(nxt) or 'active' in e:
            prev = e
            continue
        r = mret.loc[nxt[0]]
        rw, rb = r.reindex(w.index), r.reindex(b.index)
        e['missing_prices'] = sorted(rw[rw.isna()].index.tolist())
        rp, rbm = float((w * rw.fillna(0.0)).sum()), float((b * rb.fillna(0.0)).sum())
        cost = COST * e.get('turnover', 1.0)
        e.update({'return_month': str(nxt[0].date()), 'port': rp - cost, 'bench': rbm, 'active': rp - cost - rbm})
        grown = w * (1 + rw.fillna(0.0))
        e['drifted'] = (grown / grown.sum()).round(6).to_dict()
        prev = e
    return entries


def summary(entries: dict) -> dict:
    a = np.array([e['active'] for _, e in sorted(entries.items()) if 'active' in e])
    te = [e['te_forecast_ann'] / np.sqrt(12) for _, e in sorted(entries.items()) if 'active' in e]
    out = {'months_recorded': len(entries), 'months_realised': int(len(a))}
    if len(a):
        out.update({'cum_active': float(np.prod(1 + a) - 1), 'active_ann': float(a.mean() * 12)})
    if len(a) >= 3:
        out.update({'te_realised_ann': float(a.std(ddof=1) * np.sqrt(12)), 't_nw': evaluate.nw_t(a),
                    'bias_stat': float(np.std(a / np.array(te), ddof=1)),
                    'bias_band_95': [1 - 1.96 / np.sqrt(2 * len(a)), 1 + 1.96 / np.sqrt(2 * len(a))]})
    return out


def main() -> None:
    led = json.loads(LEDGER.read_text()) if LEDGER.exists() else {'note': __doc__.strip().splitlines()[0], 'portfolios': {}}
    px = pd.read_parquet(data.CACHE / 'prices.parquet')
    ends = factors.month_ends(px)
    mret = px.loc[ends].pct_change(fill_method=None)
    for name, f in SOURCES.items():
        path = OUT / f
        if not path.exists():
            continue
        live = json.loads(path.read_text()).get('live', {})
        book = led['portfolios'].setdefault(name, {'entries': {}})
        for m, e in live.items():
            if m not in book['entries']:                      # first record wins; never overwritten
                book['entries'][m] = {**e, 'recorded_on': str(date.today())}
        book['entries'] = realise(book['entries'], mret)
        book['summary'] = summary(book['entries'])
        print(name, book['summary'])
    led['primary'] = PRIMARY
    LEDGER.write_text(json.dumps(led, indent=1))


if __name__ == '__main__':
    main()
