import io,json,subprocess,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from alphalab.engine import backtest,scores,synthetic,step,rank
from alphalab.data import parse_french,read_csv
ROOT=Path(__file__).resolve().parents[1]

def test_rank_ties():
    np.testing.assert_equal(rank([4,1,4,2]),[3.5,1,3.5,2])

def test_no_current_month_leakage():
    r=synthetic().to_numpy();s=scores(r,20,'composite');r[20:]=99
    np.testing.assert_equal(scores(r,20,'composite'),s)

def test_skip_month_momentum():
    r=synthetic().to_numpy();s=scores(r,20,'momentum');r[19]=99
    np.testing.assert_equal(scores(r,20,'momentum'),s)

def test_cash_and_costs():
    p,tx,d=step(np.zeros(2),np.array([1.,-1.]),np.array([.02,-.01]),.001,.001,.002)
    assert p==pytest.approx(.03+.001-.002-.002);assert tx==2
    np.testing.assert_allclose(d,[1.02/(1+p),-.99/(1+p)])

def test_costs_reduce_net_value():
    a=backtest(synthetic(),start='2010-01',cost_bps=0);b=backtest(synthetic(),start='2010-01',cost_bps=25)
    assert b['strategy']['nav'][-1]<a['strategy']['nav'][-1]

def test_same_period_and_net_gross():
    x=backtest(synthetic(),start='2010-01',mode='long_short');w=np.array(x['last_weights']);assert w.sum()==pytest.approx(0);assert abs(w).sum()==pytest.approx(2);assert len(x['strategy']['nav'])==len(x['benchmark']['nav'])==x['months']+1

def test_missing_month_rejected():
    with pytest.raises(ValueError):backtest(synthetic().drop(synthetic().index[20]))

def test_missing_return_rejected():
    r=synthetic();r.iloc[5,3]=np.nan
    with pytest.raises(ValueError):backtest(r)

def test_french_parser_first_monthly_value_weighted_only():
    r=synthetic().iloc[:80]*100
    header='Source text\n\n  Average Value Weighted Returns -- Monthly\n,'+','.join(r.columns)+'\n'+'\n'.join(str(d).replace('-','')+','+','.join(str(v) for v in row) for d,row in r.iterrows())+'\n\n Average Equal Weighted Returns -- Monthly\n'
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w') as z:z.writestr('table.csv',header)
    out=parse_french(b.getvalue());np.testing.assert_allclose(out,r/100)

@pytest.mark.parametrize('signal',['momentum','lowvol','reversal','composite'])
@pytest.mark.parametrize('mode',['long_only','long_short'])
def test_browser_python_parity(signal,mode):
    r=read_csv(ROOT/'web/synthetic.csv');cfg=dict(signal=signal,start='2010-01',mode=mode,fraction=.2,cost_bps=10,borrow_bps=100)
    p=backtest(r,**cfg)
    script="const fs=require('fs'),e=require('./web/engine.js');console.log(JSON.stringify(e.backtest(e.parse(fs.readFileSync('./web/synthetic.csv','utf8')),JSON.parse(process.argv[1]))));"
    j=json.loads(subprocess.check_output(['node','-e',script,json.dumps(cfg)],cwd=ROOT))
    for k in ['strategy','benchmark']:
        for q in ['nav','cagr','vol','sharpe','max_drawdown','turnover']:np.testing.assert_allclose(p[k][q],j[k][q],rtol=1e-9,atol=1e-11)
    for k in ['ic','mean_ic','positive_ic','buckets','last_weights']:np.testing.assert_allclose(p[k],j[k],atol=1e-10)
