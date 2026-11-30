import io,zipfile,json
import numpy as np
import pandas as pd
import pytest
from alphalab.research import (hac_mean,block_ci,holm,make_splits,signal_array,signal_evidence,
    fit_ic_weights,ff_regression,experiment,synthetic_experiment,run_period)
from alphalab.research_data import parse_factors,align,load,FF5,FACTORS
from alphalab.engine import synthetic

def fixture_factors(r):
    rng=np.random.default_rng(87)
    f=pd.DataFrame(rng.normal(0,.025,(len(r),6)),index=r.index,columns=FACTORS)
    f['RF']=.001
    return f

def zipped(text):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w') as z:z.writestr('source.csv',text)
    return b.getvalue()

def factor_zip(r,cols):
    return zipped('Research file\n,'+','.join(cols)+'\n'+'\n'.join(str(d).replace('-','')+','+','.join(str(100*x) for x in row) for d,row in r[cols].iterrows())+'\n\nAnnual Factors:\n2020,999')

def test_factor_parsing_units_and_monthly_only():
    r=synthetic();f=fixture_factors(r)
    a=parse_factors(factor_zip(f,FF5),'ff5');b=parse_factors(factor_zip(f,['Mom']),'mom')
    np.testing.assert_allclose(a,f[FF5]);np.testing.assert_allclose(b,f[['Mom']]);assert a.index.equals(r.index)
    r2,f2=align(r,a.iloc[10:],b.iloc[:-5]);assert r2.index.equals(f2.index);assert len(r2)==len(r)-15

def test_no_silent_missing_month():
    r=synthetic();f=fixture_factors(r)
    with pytest.raises(ValueError,match='Nonconsecutive'):align(r,f[FF5].drop(r.index[30]),f[['Mom']])
    with pytest.raises(ValueError,match='all three'):load(portfolio_zip='one.zip')

def test_no_download_fallback(monkeypatch):
    import alphalab.research_data as d
    def fail(*a,**kw):raise OSError('network offline')
    monkeypatch.setattr(d.urllib.request,'urlopen',fail)
    with pytest.raises(OSError,match='network offline'):load()

def test_holm_order_and_missing_family():
    assert holm({'a':.01,'b':.03,'c':.02,'d':None})=={'a':.04,'b':.06,'c':.06,'d':None}

def test_inference_and_bootstrap_reproducibility():
    x=np.random.default_rng(4).normal(.05,.1,200)
    q=hac_mean(x);assert q['ci95'][0]<x.mean()<q['ci95'][1];assert q['p']<.01
    assert block_ci(x)==block_ci(x);assert block_ci(np.r_[x,np.nan]) is None
    assert hac_mean([1,2])['p'] is None

def test_ff6_known_coefficients():
    r=synthetic();f=fixture_factors(r);beta=np.array([.8,.2,-.4,.3,0,.6])
    y=f.RF+0.002+f[FACTORS].to_numpy()@beta+np.random.default_rng(2).normal(0,.0002,len(f))
    q=ff_regression(y,f);assert q['available'];assert q['annual_alpha']==pytest.approx(.024,abs=.0004)
    np.testing.assert_allclose(list(q['betas'].values()),beta,atol=.002);assert q['p']<.001
    f['Mom']=f['HML'];assert not ff_regression(y,f)['available']

def test_chronological_split_and_horizon_boundaries():
    r=synthetic();a=r.to_numpy();s=signal_array(a)['momentum'];lo,hi=make_splits(len(a))['test']
    q=signal_evidence(a,s,lo,hi)
    for h in [1,3,6,12]:assert q[str(h)]['n']==hi-lo-h+1
    with pytest.raises(ValueError):make_splits(150)

def test_final_period_does_not_change_selection_or_training_weights():
    r=synthetic();f=fixture_factors(r);x=experiment(r,f,{'type':'fixture'})
    lo,_=make_splits(len(r))['test'];changed=r.copy();changed.iloc[lo:]=np.random.default_rng(14).normal(0,.04,changed.iloc[lo:].shape)
    y=experiment(changed,f,{'type':'fixture'})
    assert x['selected']==y['selected'];assert x['train_ic_weights']==y['train_ic_weights']
    for k,v in x['validation'].items():
        assert v==pytest.approx(y['validation'][k],rel=1e-12,abs=1e-14)
    assert x['test']['net']!=y['test']['net']

def test_signal_decay_cannot_read_past_segment():
    r=synthetic();a=r.to_numpy().copy();S=signal_array(a);lo,hi=30,120
    q=signal_evidence(a,S['reversal'],lo,hi);a[hi:]=2
    assert q==signal_evidence(a,S['reversal'],lo,hi)

def test_trading_cost_accounting_and_frozen_comparison():
    r=synthetic();f=fixture_factors(r);s=signal_array(r.to_numpy())['reversal']
    q=run_period(r,f,s,100,160,10,100,'long_short');np.testing.assert_allclose(np.array(q['gross'])-q['costs'],q['net'])
    assert q['strategy']['turnover']>0;assert len(q['reference'])==60

def test_null_vs_planted_control_and_serializable():
    null=synthetic_experiment();planted=synthetic_experiment(True)
    assert null['test']['signal_evidence']['1']['holm_p']>.05
    assert planted['selected']=='reversal';assert planted['test']['signal_evidence']['1']['mean']>.15
    assert planted['test']['signal_evidence']['1']['holm_p']<.01
    assert planted['test']['ff6']['annual_alpha']>0
    assert not null['test']['evidence_gate']['passed']
    assert planted['test']['evidence_gate']['passed']
    assert null['test']['active_ff6']['annual_alpha']<0
    assert planted['test']['active_ff6']['annual_alpha']>0
    json.dumps(planted,allow_nan=False)
