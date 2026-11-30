import hashlib
import numpy as np
import pandas as pd
import pytest
from alphalab.engine import synthetic, rank
from alphalab.research_data import FACTORS
from alphalab.extensions import build_signals,select_members,evaluate
from alphalab.mirror import check

def fixture():
    r=synthetic();rng=np.random.default_rng(143);f=pd.DataFrame(rng.normal(0,.025,(len(r),6)),index=r.index,columns=FACTORS);f['RF']=.001
    return r,f

def test_future_perturbation_all_signals():
    r,f=fixture();a,_=build_signals(r,f);rng=np.random.default_rng(9);r.iloc[120:]=rng.normal(.03,.025,r.iloc[120:].shape);f.iloc[120:]=rng.normal(.01,.02,f.iloc[120:].shape);b,_=build_signals(r,f)
    for k in a:np.testing.assert_allclose(a[k][48:121],b[k][48:121])

def test_residual_recovers_orthogonal_signal():
    r,f=fixture();rng=np.random.default_rng(22);beta=rng.normal(0,.5,(5,25));r.iloc[:]=f[FACTORS[:5]].to_numpy()@beta+f.RF.to_numpy()[:,None]
    # Add only during score window, not trailing beta fit.
    r.iloc[48:59]+=np.linspace(-.003,.003,25)
    s,_=build_signals(r,f);np.testing.assert_array_equal(s['residual'][60],rank(np.arange(25)))

def test_buffer_retains_only_eligible_incumbents():
    score=np.arange(25);inc=[24,23,22,15,14]
    picks=select_members(score,inc,True);assert set(picks)=={24,23,22,21,15};assert len(set(picks))==5
    assert set(select_members(score,inc,False))=={20,21,22,23,24}

def test_equal_benchmark_and_no_future_rebalancing():
    r,f=fixture();s,_=build_signals(r,f);a=evaluate(r,f,s['momentum'],150,200,False);b=evaluate(r,f,s['momentum'],150,200,True)
    assert a['benchmark']==b['benchmark'];np.testing.assert_allclose(np.sum(b['holdings'],axis=1),1)
    assert np.all(np.count_nonzero(b['holdings'],axis=1)==5)
    rng=np.random.default_rng(10);r.iloc[180:]=rng.normal(.01,.025,r.iloc[180:].shape);f.iloc[180:]=rng.normal(.01,.02,f.iloc[180:].shape);t,_=build_signals(r,f);c=evaluate(r,f,t['momentum'],150,200,True)
    np.testing.assert_allclose(b['holdings'][:31],c['holdings'][:31]);np.testing.assert_allclose(b['active'][:30],c['active'][:30])

def test_checksum_pinned_and_no_fallback():
    b=b'example';h=hashlib.sha256(b).hexdigest();assert check(b,len(b),h)==b
    with pytest.raises(ValueError):check(b'changed',len(b),h)


def test_exploratory_study_serializes_and_reports_all_rules():
    import json
    from alphalab.extensions import study,SPECS
    r,f=fixture();q=study(r,f,{'type':'synthetic'},'2001-09','2014-02')
    assert set(q['results'])==set(SPECS)
    assert all(v['alphaHolm']>=v['alphaP'] for v in q['results'].values())
    assert q['evaluation'][2]==len(r.loc['2014-02':])
    json.dumps(q,allow_nan=False)

def test_singular_factor_fit_fails_closed():
    r,f=fixture();f['SMB']=f['HML']
    with pytest.raises(ValueError,match='Rank-deficient'):build_signals(r,f)
