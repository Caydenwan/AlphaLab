"""V3 round 2 (docs/v3_protocol_round2.md). Run after scripts/v3_factors.py.

    python scripts/v3_round2.py      # signal study, design-stage selection; the portfolio once SELECTED2 is frozen
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
import v3_portfolio as P  # noqa: E402
from alphalab.v3 import data, evaluate, factors, fundamentals, round2  # noqa: E402

OUT = ROOT / 'results' / 'v3'
CANDIDATES = round2.SIGNALS + P.CANDIDATES
FALLBACK = round2.SIGNALS
WIN_T = 2.24
LIVE_FROM = '2026-12-31'
SELECTED2 = ['IND_VALUE', 'INT_VALUE', 'RESMOM', 'QUALITY', 'SUE']   # frozen 2026-12-15: no signal kept, fallback per protocol

PERIODS = {'2010-2017': ('2010-01-01', '2017-12-31'), '2018-2026': ('2018-01-01', None), '2010-2026': ('2010-01-01', None)}


def build() -> pd.DataFrame:
    p = P.load(fill=False)
    px = pd.read_parquet(data.CACHE / 'prices.parquet')
    ends = factors.month_ends(px)
    mret = px.loc[ends].pct_change(fill_method=None)
    cik = fundamentals.ticker_cik()
    pred = {int(k): v for k, v in json.loads((data.CACHE / 'sec' / 'predecessors.json').read_text()).items()}
    keep = set(cik.values()) | set(pred)
    fr = fundamentals.merge_predecessors(fundamentals.frames().pipe(lambda f: f[f.cik.isin(keep)]), pred)
    ex = fundamentals.merge_predecessors(round2.extra_frames().pipe(lambda f: f[f.cik.isin(keep)]), pred)
    p2 = round2.add_signals(p, mret, fr, ex, cik)
    p2.to_parquet(data.CACHE / 'round2.parquet')
    return p2, mret


def study(p2: pd.DataFrame, mret: pd.DataFrame) -> dict:
    out = {}
    for f in CANDIDATES:
        ic = evaluate.rank_ic(p2, f)
        qr = evaluate.quintiles(p2, f)
        out[f] = {k: evaluate.summary(ic.loc[lo:hi], qr.loc[lo:hi]) for k, (lo, hi) in PERIODS.items()}
        out[f]['coverage'] = float(p2[f].notna().mean())
    # residual momentum is price-only: also test it on the full 2000-2026 panel
    panel = pd.read_parquet(data.CACHE / 'panel.parquet')
    rm = round2.residual_momentum(mret, round2.ff3()).stack()
    rm.index.names = ['date', 'ticker']
    panel['RESMOM'] = pd.Series(list(zip(panel.date, panel.ticker))).map(rm.to_dict()).to_numpy()
    panel['RESMOM'] = panel.groupby('date')['RESMOM'].transform(factors.zscore)
    lp = {'2000-2009': ('2000-01-01', '2009-12-31'), '2000-2026': ('2000-01-01', None)}
    ic = evaluate.rank_ic(panel, 'RESMOM')
    qr = evaluate.quintiles(panel, 'RESMOM')
    out['RESMOM'].update({k: evaluate.summary(ic.loc[lo:hi], qr.loc[lo:hi]) for k, (lo, hi) in lp.items()})
    return out


def main() -> None:
    p2, mret = build()
    st = study(p2, mret)
    if SELECTED2 is None:            # design stage: hold back every 2018-2026 number until the choice is frozen
        st = {f: {k: v for k, v in s.items() if k in ('2010-2017', '2000-2009', 'coverage')} for f, s in st.items()}
    design = {f: st[f]['2010-2017'] for f in CANDIDATES}
    kept = [f for f in CANDIDATES if design[f]['mean_ic'] > 0 and design[f]['t_nw'] >= 1.0]
    sel = kept or FALLBACK
    res = {'protocol': 'docs/v3_protocol_round2.md', 'kept': kept, 'selected_by_rule': sel, 'signals': st}
    for f in CANDIDATES:
        s = st[f]
        h = s.get('2018-2026')
        print(f'{f:10s} design IC {s["2010-2017"]["mean_ic"]:+.4f} t {s["2010-2017"]["t_nw"]:+.2f}' + (f' | holdout IC {h["mean_ic"]:+.4f} t {h["t_nw"]:+.2f}' if h else '') + f' | cov {s["coverage"]:.2f}')
    print('kept', kept, 'selected', sel)
    (OUT / 'round2_signals.json').write_text(json.dumps(res, indent=1))
    if SELECTED2 is None:
        print('selection not frozen yet')
        return
    bt = P.backtest(p2, SELECTED2, live_from=LIVE_FROM)
    bt['win_threshold_t'] = WIN_T
    bt['win'] = bool(bt['holdout']['t_nw'] >= WIN_T)
    (OUT / 'portfolio_round2.json').write_text(json.dumps(bt, indent=1))
    print(json.dumps({k: v for k, v in bt.items() if k not in ('series', 'live')}, indent=1)[:3000])


if __name__ == '__main__':
    main()
