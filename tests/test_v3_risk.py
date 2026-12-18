import numpy as np
import pandas as pd
import pytest

from alphalab.v3 import optimize, risk

STY = ['A', 'B']


def synthetic_panel(T=80, N=200, seed=0):
    rng = np.random.default_rng(seed)
    inds = rng.choice(['Tech', 'Finance', 'Energy', 'Shops'], N)
    mcap = np.exp(rng.normal(10, 1, N))
    true_f = rng.normal(0, [0.02, 0.01], (T, 2))
    ind_f = {k: rng.normal(0.005, 0.04, T) for k in set(inds)}
    spec = rng.uniform(0.04, 0.10, N)
    rows = []
    for t in range(T):
        Xs = rng.normal(size=(N, 2))
        r = Xs @ true_f[t] + np.array([ind_f[i][t] for i in inds]) + rng.normal(0, spec)
        rows.append(pd.DataFrame({'date': pd.Timestamp('2010-01-31') + pd.offsets.MonthEnd(t), 'ticker': [f'S{i}' for i in range(N)],
                                  'A': Xs[:, 0], 'B': Xs[:, 1], 'fwd': r, 'mcap': mcap, 'industry': inds}))
    return pd.concat(rows, ignore_index=True), true_f, spec


def test_cross_section_recovers_factor_returns():
    p, true_f, _ = synthetic_panel(T=40, N=2000)
    rm = risk.RiskModel(p, STY)
    est = rm.factor_returns[STY].to_numpy()
    assert np.corrcoef(est[:, 0], true_f[:, 0])[0, 1] > 0.98
    assert np.corrcoef(est[:, 1], true_f[:, 1])[0, 1] > 0.95


def test_forecast_uses_only_past_months_and_is_calibrated():
    p, _, _ = synthetic_panel()
    rm = risk.RiskModel(p, STY)
    dates = sorted(p.date.unique())
    z = []
    for t in dates[40:-1]:
        fc = rm.forecast(t)
        g = p[p.date == t].set_index('ticker')
        w = pd.Series(1 / len(g), index=g.index)            # equal-weight portfolio
        z.append((w * g['fwd']).sum() / np.sqrt(fc.var(w)))
    bias = np.std(z)
    assert 0.7 < bias < 1.3
    # changing next month's returns must not change this month's forecast
    t = dates[50]
    p2 = p.copy()
    p2.loc[p2.date >= t, 'fwd'] *= 3
    a, b = rm.forecast(t), risk.RiskModel(p2, STY).forecast(t)
    pd.testing.assert_frame_equal(a.F, b.F)


def test_optimizer_respects_constraints():
    p, _, _ = synthetic_panel()
    rm = risk.RiskModel(p, STY)
    t = sorted(p.date.unique())[60]
    fc = rm.forecast(t)
    g = p[p.date == t].set_index('ticker')
    bench = g['mcap'] / g['mcap'].sum()
    w = optimize.solve(g['A'], bench, fc, bench, g['industry'])
    act = w - bench.reindex(w.index)
    assert w.min() >= -1e-9 and w.sum() == pytest.approx(1, abs=1e-6)
    assert act.abs().max() <= optimize.MAX_ACTIVE + 1e-4
    assert np.sqrt(fc.var(act) * 12) <= optimize.TE_TARGET * 1.02
    assert (w * g['A'].reindex(w.index)).sum() > (bench * g['A']).sum()      # tilts toward the signal


def test_industry_mapping():
    assert risk.industry(7372) == 'Tech' and risk.industry(6021) == 'Finance' and risk.industry(None) == 'Other'


def test_vra_scales_up_when_realised_risk_exceeds_forecast():
    """Factor returns that suddenly become 3x more volatile should lift lambda above 1."""
    import numpy as np
    import pandas as pd
    from alphalab.v3 import risk
    rng = np.random.default_rng(3)
    rows = []
    dates = pd.date_range('2000-01-31', periods=90, freq='ME')
    tick = [f'S{i}' for i in range(80)]
    expo = rng.normal(size=80)
    for k, t in enumerate(dates):
        scale = 1.0 if k < 60 else 3.0
        f = rng.normal(0, 0.02 * scale)
        r = expo * f + rng.normal(0, 0.03 * scale, 80)
        for i, s in enumerate(tick):
            rows.append({'date': t, 'ticker': s, 'industry': 'Tech' if i % 2 else 'Energy', 'mcap': 1e9 + i, 'A': expo[i], 'fwd': r[i]})
    p = pd.DataFrame(rows)
    rm = risk.RiskModel(p, ['A'], vra=True)
    lf, ls = rm.vra_lambdas(dates[-1])
    lf0, ls0 = rm.vra_lambdas(dates[58])
    assert ls > 1.3 and ls0 < 1.15
    assert rm.forecast(dates[-1]).d.mean() > rm.raw_forecast(dates[-1]).d.mean()
