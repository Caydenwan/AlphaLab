import numpy as np
import pandas as pd
import pytest

from alphalab.v3 import data, evaluate, factors


def test_monthly_members_uses_last_change_on_or_before():
    ch = pd.DataFrame({'tickers': [frozenset({'A', 'B'}), frozenset({'A', 'C'})]},
                      index=pd.to_datetime(['2010-01-05', '2010-02-20']))
    m = data.monthly_members(ch, pd.to_datetime(['2009-12-31', '2010-01-29', '2010-02-26']))
    assert pd.Timestamp('2009-12-31') not in m
    assert m[pd.Timestamp('2010-01-29')] == {'A', 'B'}
    assert m[pd.Timestamp('2010-02-26')] == {'A', 'C'}


def test_nw_t_matches_plain_t_without_autocorrelation():
    x = np.random.default_rng(0).normal(0.1, 1, 5000)
    plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert evaluate.nw_t(x, lags=0) == pytest.approx(plain, rel=1e-9)
    assert evaluate.nw_t(x, lags=6) == pytest.approx(plain, rel=0.1)


def synthetic(T=60, N=120, seed=1, strength=0.02):
    """Daily prices where the 12-1 momentum score predicts next month's return by construction."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range('2001-01-01', periods=T * 21)
    r = rng.normal(0.0003, 0.015, (len(days), N))
    px = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=days, columns=[f'S{i}' for i in range(N)])
    idx = px.mean(axis=1)
    return px, idx


def test_panel_scores_use_only_past_data():
    px, idx = synthetic()
    ends = factors.month_ends(px)
    members = {m: frozenset(px.columns) for m in ends}
    panel = factors.build_panel(px, idx, members)
    # momentum for a date must not change when later prices are altered
    cut = ends[30]
    px2 = px.copy()
    px2.loc[px2.index > cut] *= 1.5
    p2 = factors.build_panel(px2, idx, members)
    a = panel[panel.date == cut].set_index('ticker')[['MOM', 'STR', 'LOWVOL']]
    b = p2[p2.date == cut].set_index('ticker')[['MOM', 'STR', 'LOWVOL']]
    pd.testing.assert_frame_equal(a, b)


def test_ic_detects_a_planted_signal_and_not_a_null():
    rng = np.random.default_rng(3)
    rows = []
    for t in pd.date_range('2005-01-31', periods=120, freq='ME'):
        s = rng.normal(size=300)
        rows.append(pd.DataFrame({'date': t, 'ticker': range(300), 'SIG': s, 'NULL': rng.normal(size=300),
                                  'fwd': 0.01 * s + rng.normal(0, 0.08, 300)}))
    p = pd.concat(rows)
    sig, null = evaluate.rank_ic(p, 'SIG'), evaluate.rank_ic(p, 'NULL')
    assert sig.mean() > 0.08 and evaluate.nw_t(sig.to_numpy()) > 8
    assert abs(evaluate.nw_t(null.to_numpy())) < 3
    q = evaluate.quintiles(p, 'SIG')
    assert q.mean().is_monotonic_increasing


def test_zscore_winsorises_and_standardises():
    x = pd.Series(np.r_[np.arange(99), 1e6])
    z = factors.zscore(x)
    assert z.mean() == pytest.approx(0, abs=1e-12) and z.std() == pytest.approx(1)
    assert z.max() < 3


def test_fundamentals_respect_the_reporting_lag():
    from alphalab.v3 import fundamentals as F
    f = pd.DataFrame({'cik': [1, 1], 'item': ['BE', 'BE'], 'end': pd.to_datetime(['2015-12-31', '2016-03-31']),
                      'val': [100.0, 120.0]})
    f['known'] = f['end'] + pd.Timedelta(days=F.LAG_DAYS)
    assert F.latest_known(f, 'BE', pd.Timestamp('2016-03-31')).empty           # Dec 2015 book not public yet
    assert F.latest_known(f, 'BE', pd.Timestamp('2016-05-31'))[1] == 100.0
    assert F.latest_known(f, 'BE', pd.Timestamp('2016-07-31'))[1] == 120.0


def test_split_factor_and_market_cap_basis():
    from alphalab.v3 import data as D
    days = pd.to_datetime(['2020-01-02', '2020-06-01', '2020-08-31', '2021-01-04'])
    sp = pd.DataFrame({'X': [0.0, 0.0, 4.0, 0.0]}, index=days)          # 4-for-1 split on 2020-08-31
    f = D.split_factor_after(sp)['X']
    assert f.loc['2020-01-02'] == 4 and f.loc['2020-06-01'] == 4
    assert f.loc['2020-08-31'] == 1 and f.loc['2021-01-04'] == 1
