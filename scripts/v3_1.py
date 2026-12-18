"""AlphaLab v3.1, the model that goes live (docs/v3_1_protocol.md).

    python scripts/v3_1.py      # needs the cached panels from v3_factors.py and v3_round2.py

Stage 1 (SELECTED31 = None): signal selection on all 2010-2026 data, printed and saved; nothing else.
Stage 2 (SELECTED31 frozen): in-sample backtest with the v3.1 risk model and constraints, live weights from
2026-12-31, and a diagnostic: round 2's signals under the v3.1 risk model (does the risk bias go away?).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from alphalab.v3 import data, evaluate, round2  # noqa: E402
import v3_portfolio as P  # noqa: E402

OUT = ROOT / 'results' / 'v3'
CANDIDATES = list(dict.fromkeys(P.CANDIDATES + round2.SIGNALS))
FALLBACK = ['MOM', 'PROFIT']
LIVE_FROM = '2026-12-31'
T_MIN = 1.5
SELECTED31 = ['MOM', 'PROFIT']   # frozen 2026-12-18: no signal met the rule (PROFIT t 1.48 < 1.5), so the pre-set fallback


def select(p: pd.DataFrame) -> dict:
    out = {}
    for f in CANDIDATES:
        ic = evaluate.rank_ic(p, f).dropna()
        ic = ic[ic.index >= '2009-12-31']
        a, b = ic[ic.index <= '2017-12-31'], ic[ic.index >= '2018-01-01']
        out[f] = {'months': int(len(ic)), 'mean_ic': float(ic.mean()), 't_nw': evaluate.nw_t(ic.to_numpy()),
                  'mean_ic_2010_2017': float(a.mean()), 'mean_ic_2018_2026': float(b.mean())}
    kept = [f for f, s in out.items() if s['mean_ic'] > 0 and s['t_nw'] >= T_MIN
            and s['mean_ic_2010_2017'] > 0 and s['mean_ic_2018_2026'] > 0]
    return {'protocol': 'docs/v3_1_protocol.md', 'rule': f'mean IC > 0, NW t >= {T_MIN}, positive in both halves',
            'kept': kept, 'selected_by_rule': kept or FALLBACK, 'signals': out}


def main() -> None:
    p = pd.read_parquet(data.CACHE / 'round2.parquet')
    sel = select(p)
    for f, s in sel['signals'].items():
        print(f'{f:10s} IC {s["mean_ic"]:+.4f} t {s["t_nw"]:+.2f} | halves {s["mean_ic_2010_2017"]:+.4f} {s["mean_ic_2018_2026"]:+.4f}')
    print('kept', sel['kept'], '-> selected', sel['selected_by_rule'])
    (OUT / 'v31_selection.json').write_text(json.dumps(sel, indent=1))
    if SELECTED31 is None:
        print('selection not frozen yet')
        return
    bt = P.backtest(p.copy(), SELECTED31, live_from=LIVE_FROM, v31=True)
    bt['label'] = 'in-sample: v3.1 was designed with knowledge of 2010-2026; only the live record tests it'
    (OUT / 'portfolio_v31.json').write_text(json.dumps(bt, indent=1))
    print('v3.1', {k: bt[k] for k in ('design', 'holdout', 'full', 'bias')})
    diag = P.backtest(p.copy(), list(round2.SIGNALS), v31=True)
    d = {'what': "round 2's five signals with the v3.1 risk model and constraints (round 2 itself stays frozen)",
         'holdout': diag['holdout'], 'bias': diag['bias'], 'bias_band_95': diag['bias_band_95']}
    (OUT / 'v31_diagnostic_round2.json').write_text(json.dumps(d, indent=1))
    print('diagnostic', json.dumps(d))


if __name__ == '__main__':
    main()
