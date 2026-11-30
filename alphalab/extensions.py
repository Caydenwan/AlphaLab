"""Exploratory fixed-rule comparison on a previously viewed period.
No strategy selection or independent holdout claim. FF5 residual ranking is not beta-neutral allocation.
"""
import numpy as np
from .engine import validate, rank, scores, metrics, step
from .research import hac_mean, ff_regression, holm, corr
from .research_data import FACTORS

SPECS={
    'momentum': ('momentum', False),
    'momentum_buffer': ('momentum', True),
    'residual': ('residual', False),
    'residual_buffer': ('residual', True),
    'regime': ('regime', False),
    'lowvol': ('lowvol', False),
}

def build_signals(r, f):
    validate(r)
    if not r.index.equals(f.index) or not np.isfinite(f[FACTORS+['RF']].to_numpy()).all():
        raise ValueError('Require aligned finite factor returns')
    a=r.to_numpy(float); x=f[FACTORS[:5]].to_numpy(float); rf=f.RF.to_numpy(float)
    n,k=a.shape
    S={key:np.full((n,k),np.nan) for key in ('momentum','residual','lowvol','regime')}
    regimes=np.zeros(n,dtype=bool)
    for t in range(48,n):
        S['momentum'][t]=scores(a,t,'momentum');S['lowvol'][t]=scores(a,t,'lowvol')
        # 36-month estimation interval precedes the 11-month signal measurement interval.
        X=np.column_stack([np.ones(36),x[t-48:t-12]])
        if np.linalg.matrix_rank(X)<6:raise ValueError('Rank-deficient trailing FF5 fit')
        beta=np.linalg.lstsq(X,a[t-48:t-12]-rf[t-48:t-12,None],rcond=None)[0]
        Z=np.column_stack([np.ones(11),x[t-12:t-1]])
        residual=(a[t-12:t-1]-rf[t-12:t-1,None]-Z@beta).sum(axis=0)
        S['residual'][t]=rank(residual)
        regimes[t]=x[t-12:t,0].sum()>=0
        S['regime'][t]=S['momentum'][t] if regimes[t] else S['lowvol'][t]
    return S,regimes

def select_members(score, incumbent=(), buffer=False):
    s=np.asarray(score,float);n=len(s)
    if n<5 or not np.isfinite(s).all() or np.ptp(s)<1e-12:raise ValueError('Invalid score')
    q=int(np.floor(.2*n)); cap=int(np.floor(.4*n));order=np.argsort(s,kind='stable')[::-1].tolist()
    picks=[int(j) for j in incumbent if j in order[:cap]] if buffer else []
    if len(set(picks))!=len(picks) or len(picks)>q:raise ValueError('Invalid incumbent')
    for j in order:
        if len(picks)==q:break
        if j not in picks:picks.append(j)
    return picks

def evaluate(r,f,signal,lo,hi,buffer=False,cost_bps=10):
    if not 48<=lo<hi<=len(r) or not 0<=cost_bps<=100:raise ValueError('Invalid interval or cost')
    a=r.to_numpy(float);rf=f.RF.to_numpy(float);k=a.shape[1];prev=np.zeros(k);ref=np.zeros(k);inc=[]
    net=[];reference=[];turn=[];bt=[];ics=[];holdings=[]
    for t in range(lo,hi):
        inc=select_members(signal[t],inc,buffer);w=np.zeros(k);w[inc]=1/len(inc)
        p,tx,prev=step(prev,w,a[t],rf[t],cost_bps/1e4,0)
        b,btx,ref=step(ref,np.full(k,1/k),a[t],rf[t],cost_bps/1e4,0)
        net.append(p);reference.append(b);turn.append(tx);bt.append(btx);ics.append(corr(signal[t],rank(a[t])));holdings.append(w.tolist())
    active=np.array(net)-reference
    return dict(strategy=metrics(net,turn,rf[lo:hi]),benchmark=metrics(reference,bt,rf[lo:hi]),active=active,ic=ics,holdings=holdings)

def study(r,f,source,validation_start='2001-09',evaluation_start='2014-02'):
    S,regimes=build_signals(r,f)
    v=int(r.index.searchsorted(validation_start));t=int(r.index.searchsorted(evaluation_start));n=len(r)
    if v<48 or t-v<36 or n-t<36 or str(r.index[v])!=validation_start or str(r.index[t])!=evaluation_start:
        raise ValueError('Requested historical intervals unavailable')
    results={}
    for name,(key,buf) in SPECS.items():
        va=evaluate(r,f,S[key],v,t,buf);z=evaluate(r,f,S[key],t,n,buf);active=z['active'];ff=f.iloc[t:];h=hac_mean(active);a=ff_regression(active+ff.RF.to_numpy(),ff);ic=hac_mean(z['ic'])
        cs={str(c):float(12*evaluate(r,f,S[key],t,n,buf,c)['active'].mean()) for c in (0,10,25,50)}
        results[name]={'validationAnnualActive':float(12*va['active'].mean()),'cagr':z['strategy']['cagr'],'sharpe':z['strategy']['sharpe'],'dd':z['strategy']['max_drawdown'],'turnover':z['strategy']['turnover'],'annualActive':float(12*active.mean()),'activeP':h['p'],'activeCI':None if h['ci95'] is None else [12*x for x in h['ci95']], 'alpha':a.get('annual_alpha'),'alphaP':a.get('p'),'alphaCI':a.get('annual_alpha_ci95'),'ic':ic['mean'],'icP':ic['p'],'cost':cs,'regimes':{label:{'n':int(mask.sum()),'annualActive':float(12*active[mask].mean()) if mask.any() else None} for label,mask in [('positive',regimes[t:]),('negative',~regimes[t:])]}}
    adjusted=holm({k:x['alphaP'] for k,x in results.items()})
    for k,x in results.items():x['alphaHolm']=adjusted[k]
    base=evaluate(r,f,S['momentum'],t,n)['benchmark'];base={k:v for k,v in base.items() if k!='nav'}
    return {'source':source,'months':n,'first':str(r.index[0]),'last':str(r.index[-1]),'validation':[str(r.index[v]),str(r.index[t-1])],'evaluation':[str(r.index[t]),str(r.index[-1]),n-t],'base':base,'results':results,'warning':'Exploratory reuse of already viewed data, not independent validation. Do not select or deploy on this evidence.'}
