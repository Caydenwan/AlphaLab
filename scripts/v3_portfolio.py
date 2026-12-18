"""V3 portfolio test (docs/v3_protocol.md). Run after scripts/v3_factors.py (uses its cached panel).

    python scripts/v3_portfolio.py design     # signal selection on 2010-2017 -> results/v3/selection.json
    python scripts/v3_portfolio.py run        # full backtest with the frozen selection -> results/v3/portfolio.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alphalab.v3 import data, evaluate, fundamentals, optimize, risk  # noqa: E402

OUT = ROOT / 'results' / 'v3'
CANDIDATES = ['MOM', 'STR', 'LOWVOL', 'LOWBETA', 'VALUE', 'PROFIT', 'INVEST']
FALLBACK = ['MOM', 'VALUE', 'PROFIT', 'INVEST']
STYLES = CANDIDATES + ['SIZE']
DESIGN = ('2010-01-01', '2017-12-31')
HOLDOUT = '2018-01-01'
SELECTED = ['MOM', 'VALUE', 'PROFIT', 'INVEST']    # frozen 2026-12-15 after Correction 1: no candidate passed, so the protocol's fallback


def load(fill: bool = True) -> pd.DataFrame:
    panel = pd.read_parquet(data.CACHE / 'panel.parquet')
    fund = pd.read_parquet(data.CACHE / 'fund_scores.parquet')
    p = panel.merge(fund, on=['date', 'ticker'], how='inner')
    p = p[p.date >= '2009-12-31'].dropna(subset=['mcap'])
    cik = fundamentals.ticker_cik()
    sic = fundamentals.sic_map([cik[t] for t in p.ticker.unique() if t in cik])
    p['industry'] = p.ticker.map(lambda t: risk.industry(sic.get(cik.get(t))))
    if fill:
        for c in STYLES:
            p[c] = p[c].fillna(0.0)
    return p


def design() -> None:
    p = load()
    w = p[(p.date >= DESIGN[0]) & (p.date <= DESIGN[1])]
    stats = {}
    for f in CANDIDATES:
        ic = evaluate.rank_ic(w, f)
        stats[f] = {'mean_ic': float(ic.mean()), 't_nw': evaluate.nw_t(ic.to_numpy())}
    kept = [f for f in CANDIDATES if stats[f]['mean_ic'] > 0 and stats[f]['t_nw'] >= 1.0]
    sel = kept or FALLBACK
    out = {'protocol': 'docs/v3_protocol.md', 'design': list(DESIGN), 'ic': stats, 'kept': kept, 'selected': sel,
           'industries': p.groupby('industry').ticker.nunique().to_dict(), 'months': int(w.date.nunique())}
    (OUT / 'selection.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def composite(g: pd.DataFrame, sel: list[str]) -> pd.Series:
    z = g[sel].mean(axis=1)
    return (z - z.mean()) / z.std()


def run() -> None:
    assert SELECTED, 'freeze SELECTED after the design stage'
    p = load()
    res = backtest(p.copy(), SELECTED, live_from='2026-12-31')    # round 1 also runs live (secondary, frozen)
    (OUT / 'portfolio.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'series'}, indent=1))
    # Sensitivity, not a test: the frozen choice came from the selection rule on the data as it was then. After the
    # data corrections the same rule can pick differently; run that pick too and label it (seen after the holdout).
    rule = json.loads((OUT / 'selection.json').read_text())['selected']
    if sorted(rule) != sorted(SELECTED):
        alt = backtest(p.copy(), rule)
        alt['note'] = 'selection rule re-applied to corrected data after the holdout had been seen; sensitivity only'
        (OUT / 'portfolio_rule_rerun.json').write_text(json.dumps({k: v for k, v in alt.items() if k != 'series'}, indent=1))
        print('rule rerun', rule, json.dumps(alt['holdout']))


def backtest(p: pd.DataFrame, selected: list[str], live_from: str | None = None, v31: bool = False) -> dict:
    """Monthly optimised portfolio with the risk model on STYLES and a composite of `selected`.

    v31=True (docs/v3_1_protocol.md): the selected signals join the risk model's styles, volatility regime
    adjustment is on, and every risk style outside the alpha is held within +/- 0.10 active exposure."""
    SELECTED = selected
    styles = list(dict.fromkeys(STYLES + list(selected))) if v31 else STYLES
    neutral = {k: 0.10 for k in styles if k not in selected} if v31 else None
    for c in dict.fromkeys(styles + list(selected)):     # as frozen: missing signal values count as 0
        p[c] = p[c].fillna(0.0)
    rm = risk.RiskModel(p, styles, vra=v31)
    live = {}
    dates = sorted(p.date.unique())
    rows, prev = [], pd.Series(dtype=float)
    rng = np.random.default_rng(7)
    bias = {'benchmark': [], 'active': [], 'random': []}
    for t in dates:
        fc = rm.forecast(t)
        if fc is None:
            continue
        g = p[p.date == t].set_index('ticker').loc[fc.X.index]
        bench = g['mcap'] / g['mcap'].sum()
        z = composite(g, SELECTED)
        prev_drift = prev.reindex(g.index).fillna(0.0)
        w = optimize.solve(z, bench, fc, prev_drift, g['industry'], neutral=neutral)
        if live_from and t >= pd.Timestamp(live_from):
            live[str(t.date())] = {'te_forecast_ann': float(np.sqrt(fc.var(w - bench) * 12)),
                                   'weights': {k: round(float(v), 6) for k, v in w[w > 1e-4].items()},
                                   'benchmark': {k: round(float(v), 6) for k, v in bench[bench > 1e-4].items()}}
        if g['fwd'].isna().all():                  # latest month end: weights only, return not known yet
            prev = w
            continue
        fwd = g['fwd'].fillna(0.0)
        turnover = float((w - prev_drift).abs().sum()) if len(prev) else float(w.sum())
        act = w - bench
        r_p, r_b = float(w @ fwd), float(bench @ fwd)
        cost = optimize.COST * turnover
        te_fc = float(np.sqrt(fc.var(act)))
        x_act = fc.X.T @ act
        attrib = (x_act * rm.factor_returns.loc[t].reindex(x_act.index).fillna(0.0)).to_dict() if t in rm.factor_returns.index else {}
        rows.append({'date': t, 'port': r_p - cost, 'bench': r_b, 'active': r_p - cost - r_b, 'gross_active': r_p - r_b,
                     'turnover': turnover, 'te_forecast': te_fc, 'n_hold': int((w > 1e-4).sum()), 'n_univ': len(g),
                     'missing_fwd': int(g['fwd'].isna().sum()),
                     **{f'exp_{k}': float(x_act.get(k, 0.0)) for k in styles}, **{f'att_{k}': v for k, v in attrib.items()}})
        bias['benchmark'].append(r_b / np.sqrt(fc.var(bench)))
        bias['active'].append((r_p - r_b) / te_fc if te_fc > 0 else np.nan)
        for _ in range(20):
            rw = pd.Series(rng.dirichlet(np.ones(len(g)) * 0.5), index=g.index)
            bias['random'].append(float(rw @ fwd) / np.sqrt(fc.var(rw)))
        # drift weights to the end of next month
        grown = w * (1 + fwd)
        prev = grown / grown.sum()
    R = pd.DataFrame(rows).set_index('date')
    # data check: our cap-weighted benchmark against the S&P 500 index itself
    idx = data.market_index()
    ix = idx.groupby(idx.index.to_period('M')).last()
    ix.index = ix.index.to_timestamp('M')
    ixr = ix.pct_change().shift(-1).reindex(R.index)            # next month's index return, aligned like 'bench'
    check = pd.DataFrame({'bench': R['bench'], 'index': ixr}).dropna()
    for t in (R.index[0], R.index[len(R) // 2], R.index[-1]):
        g = p[p.date == t]
        top = (g.set_index('ticker')['mcap'] / g['mcap'].sum()).nlargest(10)
        print('top benchmark weights', t.date(), {k: round(v, 3) for k, v in top.items()})
    def stats(x: pd.DataFrame) -> dict:
        a = x['active']
        te = a.std() * np.sqrt(12)
        rel = (1 + x['port']).cumprod() / (1 + x['bench']).cumprod()
        return {'months': int(len(a)), 'active_ann': float(a.mean() * 12), 'te_realised': float(te),
                'ir': float(a.mean() * 12 / te), 't_nw': evaluate.nw_t(a.to_numpy()), 'gross_active_ann': float(x['gross_active'].mean() * 12),
                'turnover_ann': float(x['turnover'].mean() * 12), 'te_forecast_avg': float(x['te_forecast'].mean() * np.sqrt(12)),
                'max_relative_dd': float((rel / rel.cummax() - 1).min()), 'port_ann': float(x['port'].mean() * 12),
                'bench_ann': float(x['bench'].mean() * 12), 'holdings_avg': float(x['n_hold'].mean()), 'universe_avg': float(x['n_univ'].mean())}
    att_cols = [c for c in R if c.startswith('att_')]
    res = {'selected': SELECTED, 'first_month': str(R.index[0].date()),
           'design': stats(R.loc[:DESIGN[1]]), 'holdout': stats(R.loc[HOLDOUT:]), 'full': stats(R),
           'attribution_holdout_ann': {c[4:]: float(R.loc[HOLDOUT:, c].mean() * 12) for c in att_cols},
           'avg_active_exposure_holdout': {k: float(R.loc[HOLDOUT:, f'exp_{k}'].mean()) for k in styles},
           'bias': {k: {'stat': float(np.nanstd(v)), 'n': int(np.isfinite(v).sum())} for k, v in bias.items()},
           'benchmark_check': {'corr_with_sp500': float(check.corr().iloc[0, 1]), 'bench_ann': float(check['bench'].mean() * 12),
                               'sp500_price_ann': float(check['index'].mean() * 12), 'te_vs_sp500': float((check['bench'] - check['index']).std() * np.sqrt(12))},
           'bias_band_95': [1 - 1.96 * np.sqrt(1 / (2 * len(R))), 1 + 1.96 * np.sqrt(1 / (2 * len(R)))],
           'series': {'date': [str(d.date()) for d in R.index], 'active': R['active'].round(6).tolist(),
                      'port': R['port'].round(6).tolist(), 'bench': R['bench'].round(6).tolist(), 'te_forecast': R['te_forecast'].round(6).tolist()}}
    res['live'] = live
    if live_from:
        L = R.loc[pd.Timestamp(live_from):]
        res['live_stats'] = stats(L) if len(L) >= 2 else {'months': int(len(L)), 'active': L['active'].round(6).tolist()}
        lb = [x for d, x in zip(R.index, bias['active']) if d >= pd.Timestamp(live_from)]
        res['live_bias'] = {'stat': float(np.nanstd(lb)) if len(lb) >= 2 else None, 'n': len(lb)}
    if v31:
        res['vra_lambdas'] = {str(k.date()): [round(a, 4), round(b2, 4)] for k, (a, b2) in rm.lambdas.items()}
    return res


if __name__ == '__main__':
    {'design': design, 'run': run}[sys.argv[1]]()
