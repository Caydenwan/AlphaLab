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


def test_round2_pieces():
    from alphalab.v3 import round2 as R2
    # intangible capital: R&D 100 a year, 15% depreciation; first year 100 / 0.25 = 400, then 0.85*400 + 100
    f = pd.DataFrame({'cik': [1, 1], 'item': ['RD', 'RD'], 'end': pd.to_datetime(['2010-12-31', '2011-12-31']), 'val': [100.0, 100.0]})
    cap = R2.intangible_capital(f).set_index('end')['val']
    assert cap.loc['2010-12-31'] == pytest.approx(400) and cap.loc['2011-12-31'] == pytest.approx(440)
    # SUE: a jump in EPS after steady quarterly changes gives a large positive surprise
    ends = pd.date_range('2010-03-31', periods=16, freq='QE')
    noise = np.random.default_rng(1).normal(0, 0.01, 16)
    eps = [1.0 + 0.01 * i + (0.5 if i == 15 else 0) + noise[i] for i in range(16)]
    e = pd.DataFrame({'cik': 1, 'item': 'EPS', 'end': ends, 'val': eps})
    s = R2.sue_table(e).set_index('end')['val']
    assert s.iloc[-1] > 5 and s.iloc[:-1].abs().max() < 5


def test_residual_momentum_removes_factor_moves():
    from alphalab.v3 import round2 as R2
    rng = np.random.default_rng(0)
    idx = pd.date_range('2000-01-31', periods=60, freq='ME')
    fac = pd.DataFrame({'MKT': rng.normal(0.01, 0.04, 60), 'SMB': rng.normal(0, 0.02, 60), 'HML': rng.normal(0, 0.02, 60), 'RF': 0.001}, index=idx)
    pure_beta = 1.5 * fac['MKT'] + fac['RF']                       # only market exposure, no residual drift
    drift = fac['MKT'] + fac['RF'] + 0.02 + rng.normal(0, 0.005, 60)  # persistent stock-specific return
    m = pd.DataFrame({'BETA': pure_beta, 'DRIFT': drift})
    r = R2.residual_momentum(m, fac).iloc[-1]
    assert abs(r['BETA']) < 1e-6 or np.isnan(r['BETA'])
    assert np.isfinite(r['DRIFT'])


def test_residual_momentum_aligns_trading_day_month_ends():
    """Returns are stamped on the last trading day; factors on the calendar month end. They must still line up."""
    from alphalab.v3 import round2 as R2
    rng = np.random.default_rng(1)
    cal = pd.date_range('2000-01-31', periods=48, freq='ME')
    fac = pd.DataFrame({'MKT': rng.normal(0.01, 0.04, 48), 'SMB': rng.normal(0, 0.02, 48), 'HML': rng.normal(0, 0.02, 48), 'RF': 0.001}, index=cal)
    trade = pd.date_range('2000-01-31', periods=48, freq='BME')
    m = pd.DataFrame({'A': rng.normal(0.01, 0.06, 48)}, index=trade)
    r = R2.residual_momentum(m, fac)
    assert r['A'].notna().sum() == 48 - 36 + 1


def test_french_parser_reads_first_monthly_table():
    from alphalab.v3.french import parse_first_monthly
    txt = ('This file was created...\n\n  Average Value Weighted Returns -- Monthly\n'
           ',SMALL LoBM,ME1 BM2,SMALL HiBM,BIG LoBM,ME2 BM2,BIG HiBM\n'
           '192607,1.0,2.0,3.0,4.0,5.0,-99.99\n192608,1.5,2.5,3.5,4.5,5.5,6.5\n\n'
           '  Average Equal Weighted Returns -- Monthly\n,a,b\n192607,9,9\n')
    t = parse_first_monthly(txt)
    assert list(t.columns)[3] == 'BIG LoBM' and len(t) == 2
    assert np.isnan(t.iloc[0, 5]) and abs(t.iloc[1, 5] - 0.065) < 1e-12


def test_gross_profit_fill_only_where_untagged():
    from alphalab.v3.fundamentals import gross_profit_fill
    rows = [(1, 'GP', '2019-12-31', 50.0)]
    alt = [(1, 'REV', '2019-12-31', 100.0, 0), (1, 'COGS', '2019-12-31', 70.0, 0),      # tagged GP wins
           (2, 'REV', '2019-12-31', 200.0, 1), (2, 'REV', '2019-12-31', 210.0, 0),      # priority 0 tag wins
           (2, 'COGS', '2019-12-31', 110.0, 0), (3, 'REV', '2019-12-31', 80.0, 0)]      # no cost: no GP
    out = gross_profit_fill(rows, alt)
    assert out == [(2, 'GP', '2019-12-31', 100.0)]


def test_market_cap_uses_larger_share_count_and_counts_a_company_once():
    from alphalab.v3 import fundamentals as F
    t = pd.Timestamp('2020-06-30')
    panel = pd.DataFrame({'date': t, 'ticker': ['GOOG', 'GOOGL', 'XOM']})
    px = pd.DataFrame({'GOOG': [100.0], 'GOOGL': [101.0], 'XOM': [50.0]}, index=[t])
    known = t - pd.Timedelta(days=10)
    f = pd.DataFrame([(1, 'SH', known, 300.0), (1, 'SHW', known, 700.0), (2, 'SHW', known, 40.0),
                      (1, 'BE', known, 1.0), (2, 'BE', known, 1.0), (1, 'AT', known, 2.0), (2, 'AT', known, 2.0)],
                     columns=['cik', 'item', 'known', 'val'])
    f['end'] = f['known']
    out = F.add_fundamental_scores(panel, px, f, {'GOOG': 1, 'GOOGL': 1, 'XOM': 2}).set_index('ticker')
    assert out.loc['GOOG', 'mcap'] == 100.0 * 700          # class-level cover count (300) loses to the total (700)
    assert np.isnan(out.loc['GOOGL', 'mcap'])              # second class of the same company
    assert out.loc['XOM', 'mcap'] == 50.0 * 40             # no cover-page count at all: weighted average fills in


def test_share_count_takes_total_but_drops_outliers():
    from alphalab.v3.fundamentals import share_count
    src = pd.DataFrame({'SH': [300.0, 100.0, np.nan], 'SHW': [700.0, 101.0, 50.0],
                        'SHB': [690.0, 99.0, np.nan], 'SHC': [np.nan, 400.0, np.nan]}, index=['multi', 'typo', 'one'])
    out = share_count(src)
    assert out['multi'] == 700.0 and out['typo'] == 101.0 and out['one'] == 50.0


def test_predecessor_ciks_are_found_and_merged():
    from alphalab.v3 import fundamentals as F
    d = pd.to_datetime
    f = pd.DataFrame([(10, 'BE', d('2015-12-31'), 1.0), (10, 'BE', d('2018-12-31'), 2.0),   # old Disney CIK
                      (20, 'BE', d('2018-12-31'), 9.0), (20, 'BE', d('2020-12-31'), 3.0),   # new holdco CIK
                      (30, 'BE', d('2012-12-31'), 5.0)],                                    # same name, long gone
                     columns=['cik', 'item', 'end', 'val'])
    f['known'] = f['end'] + pd.Timedelta(days=120)
    names = {10: 'Walt Disney Co', 20: 'The Walt Disney Company', 30: 'WALT DISNEY CO.'}
    pred = F.predecessors(f, {'TEST': 20}, names)
    assert pred == {10: 20}                              # 30 ended more than 3 years before CIK 20 began
    m = F.merge_predecessors(f, pred)
    assert sorted(m[m.cik == 20]['val']) == [1.0, 3.0, 9.0]   # overlapping period keeps the new CIK's value
    assert F.norm_name('The Walt Disney Company') == F.norm_name('WALT DISNEY CO')


def test_live_ledger_realises_from_stored_weights_only():
    import sys
    sys.path.insert(0, 'scripts')
    import v3_live as L
    idx = pd.to_datetime(['2026-12-31', '2027-01-29', '2027-02-26'])
    mret = pd.DataFrame({'A': [np.nan, 0.10, 0.0], 'B': [np.nan, 0.0, 0.05]}, index=idx)
    e = {'2026-12-31': {'weights': {'A': 0.6, 'B': 0.4}, 'benchmark': {'A': 0.5, 'B': 0.5}, 'te_forecast_ann': 0.03},
         '2027-01-29': {'weights': {'A': 0.5, 'B': 0.5}, 'benchmark': {'A': 0.5, 'B': 0.5}, 'te_forecast_ann': 0.03}}
    out = L.realise(e, mret)
    first = out['2026-12-31']
    assert abs(first['port'] - (0.06 - 0.001)) < 1e-12 and abs(first['bench'] - 0.05) < 1e-12
    drift_a = 0.66 / 1.06                       # A grew 10%, B flat
    assert abs(out['2027-01-29']['turnover'] - 2 * abs(0.5 - drift_a)) < 1e-6
    again = L.realise(out, mret)                # realised months are not recomputed
    assert again['2026-12-31']['active'] == first['active']
