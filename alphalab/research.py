"""Chronological research with frozen selection, dependence-aware inference, explicit costs.
Research portfolios are not tradable stocks; inference is retrospective, not a proof of alpha.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from .engine import validate, rank, scores, step, metrics, synthetic
from .research_data import FACTORS

SIGNALS=('momentum','lowvol','reversal','composite')
HORIZONS=(1,3,6,12)

def hac_mean(x,lags=6):
    x=np.asarray(x,float);valid=x[np.isfinite(x)];n=len(valid)
    if n<24 or n!=len(x):return {'n':n,'mean':float(valid.mean()) if n else None,'se':None,'t':None,'p':None,'ci95':None}
    fit=sm.OLS(x,np.ones((n,1))).fit(cov_type='HAC',cov_kwds={'maxlags':min(lags,n-1),'use_correction':True})
    mu=float(fit.params[0]);se=float(fit.bse[0]);t=mu/se if se>1e-14 else None
    return {'n':n,'mean':mu,'se':se,'t':t,'p':float(2*norm.sf(abs(t))) if t is not None else None,'ci95':[mu-1.96*se,mu+1.96*se] if t is not None else None}

def block_ci(x,block=12,draws=2000,seed=83):
    x=np.asarray(x,float)
    if len(x)<max(24,block) or not np.isfinite(x).all():return None
    rng=np.random.default_rng(seed);n=len(x)
    ids=(rng.integers(0,n,(draws,int(np.ceil(n/block)),1))+np.arange(block))%n
    return np.percentile(x[ids.reshape(draws,-1)[:,:n]].mean(axis=1),[2.5,97.5]).tolist()

def holm(p):
    out={k:None for k in p};valid=sorted((v,k) for k,v in p.items() if v is not None);prev=0
    # Missing p-values count as untested members of the prespecified family.
    for i,(v,k) in enumerate(valid):prev=max(prev,min(1.,(len(p)-i)*v));out[k]=prev
    return out

def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.ptp(a)>1e-12 and np.ptp(b)>1e-12 else np.nan

def signal_array(a):
    n,k=a.shape;out={s:np.full((n,k),np.nan) for s in SIGNALS}
    for t in range(12,n):
        for s in SIGNALS:out[s][t]=scores(a,t,s)
    return out

def make_splits(n,warmup=12):
    m=n-warmup;v=warmup+int(.6*m);test=warmup+int(.8*m)
    if min(v-warmup,test-v,n-test)<36:raise ValueError('Need at least 36 months in each chronological segment (~192 total)')
    return {'train':(warmup,v),'validation':(v,test),'test':(test,n)}

def fixed_weights(s,fraction=.2,mode='long_only'):
    if not np.isfinite(s).all() or np.ptp(s)<1e-12:raise ValueError('Signal unavailable or constant')
    q=max(1,int(np.floor(len(s)*fraction)));order=np.argsort(s,kind='stable');w=np.zeros(len(s));w[order[-q:]]=1/q
    if mode=='long_short':w[order[:q]]=-1/q
    return w

def run_period(r,f,s,lo,hi,cost_bps=10,borrow_bps=100,mode='long_only',fraction=.2):
    a=r.to_numpy(float);rf=f.RF.to_numpy(float);k=a.shape[1];prev=np.zeros(k);ref=np.zeros(k);p=[];b=[];turn=[];bt=[];gross=[];costs=[]
    for t in range(lo,hi):
        w=fixed_weights(s[t],fraction,mode)
        tx=float(np.abs(w-prev).sum());gross.append(float(w@a[t]+(1-w.sum())*rf[t]));costs.append(tx*cost_bps/1e4+max(0,-w[w<0].sum())*borrow_bps/120000)
        y,x,prev=step(prev,w,a[t],rf[t],cost_bps/1e4,borrow_bps/120000)
        z,j,ref=step(ref,np.full(k,1/k),a[t],rf[t],cost_bps/1e4,0)
        p.append(y);b.append(z);turn.append(x);bt.append(j)
    p=np.array(p);b=np.array(b);rf=rf[lo:hi]
    return dict(dates=[str(i) for i in r.index[lo:hi]],strategy=metrics(p,turn,rf),benchmark=metrics(b,bt,rf),net=p.tolist(),reference=b.tolist(),gross=gross,costs=costs,active=hac_mean(p-b),mean_cost_bps=float(np.mean(costs)*1e4),tracking_error=float(np.std(p-b,ddof=1)*np.sqrt(12)))

def ff_regression(net,f,lags=6):
    y=np.asarray(net,float)-f.RF.to_numpy(float);x=f[FACTORS].to_numpy(float)
    if len(y)!=len(f) or len(y)<36 or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Insufficient or invalid regression sample')
    X=sm.add_constant(x,has_constant='add')
    if np.linalg.matrix_rank(X)!=X.shape[1]:return {'available':False,'reason':'Rank deficient factor matrix'}
    fit=sm.OLS(y,X).fit(cov_type='HAC',cov_kwds={'maxlags':min(lags,len(y)-1),'use_correction':True})
    if not np.isfinite(fit.params).all() or not np.isfinite(fit.bse).all() or fit.bse[0]<1e-14:return {'available':False,'reason':'Degenerate regression uncertainty'}
    return {'available':True,'n':len(y),'annual_alpha':float(12*fit.params[0]),'annual_alpha_ci95':(12*np.asarray(fit.conf_int())[0]).tolist(),'t':float(fit.tvalues[0]),'p':float(fit.pvalues[0]),'r2':float(fit.rsquared) if np.isfinite(fit.rsquared) else None,'betas':dict(zip(FACTORS,map(float,fit.params[1:]))),'hac_lags':lags}

def signal_evidence(a,s,lo,hi):
    evidence={}
    for h in HORIZONS:
        # Every forward return lies fully inside the specified segment.
        ic=[corr(s[t],rank(np.prod(1+a[t:t+h],axis=0)-1)) for t in range(lo,hi-h+1)]
        ic=np.asarray(ic);valid=ic[np.isfinite(ic)];std=float(valid.std(ddof=1)) if len(valid)>1 else 0.
        q=hac_mean(ic,lags=max(6,h-1));q.update(icir=float(valid.mean()/std) if std>1e-14 else None,positive=float(np.mean(valid>0)) if len(valid) else None,bootstrap_ci95=block_ci(ic,block=max(12,h)),horizon=h,omitted=len(ic)-len(valid))
        evidence[str(h)]=q
    return evidence

def fit_ic_weights(a,S,lo,hi,shrink=.5):
    # Fixed one-month IC rule; only completed outcomes in the supplied training segment.
    z=np.array([np.nanmean([corr(S[k][t],rank(a[t])) for t in range(lo,hi)]) for k in SIGNALS[:3]])
    z=np.maximum(np.nan_to_num(z,nan=0.),0);w=z/z.sum() if z.sum()>1e-12 else np.ones(3)/3
    return (1-shrink)*w+shrink/3

def learned_scores(S,w):return sum(v*S[k] for v,k in zip(w,SIGNALS[:3]))


def experiment(r,f,source,mode='long_only',cost_bps=10,borrow_bps=100,fraction=.2):
    validate(r)
    if not r.index.equals(f.index) or not all(c in f for c in FACTORS+['RF']) or not np.isfinite(f[FACTORS+['RF']].to_numpy()).all():raise ValueError('Factor dates and finite data required')
    if mode not in ('long_only','long_short') or not 0<=cost_bps<=100 or not 0<=borrow_bps<=1000 or not .1<=fraction<=.4:raise ValueError('Invalid config')
    a=r.to_numpy();S=signal_array(a);splits=make_splits(len(r));tr,va,te=[splits[k] for k in ('train','validation','test')]
    w=fit_ic_weights(a,S,*tr);S['shrunk_ic']=learned_scores(S,w)
    def evaluate(k,period):return run_period(r,f,S[k],*period,cost_bps,borrow_bps,mode,fraction)
    # Select on validation mean active net return only; train IC weights are frozen.
    validation={k:evaluate(k,va) for k in S};selected=max(S,key=lambda k:(validation[k]['active']['mean'], -list(S).index(k)))
    test=evaluate(selected,te);test_f=f.iloc[te[0]:te[1]]
    test['ff6']=ff_regression(test['net'],test_f)
    test['benchmark_ff6']=ff_regression(test['reference'],test_f)
    # Active return is already a zero-investment spread; add RF only to reuse excess-return helper.
    test['active_ff6']=ff_regression(np.array(test['net'])-np.array(test['reference'])+test_f.RF.to_numpy(),test_f)
    test['signal_evidence']=signal_evidence(a,S[selected],*te)
    # Prespecified four-horizon family; avoid selecting horizon using final results.
    adjust=holm({k:v['p'] for k,v in test['signal_evidence'].items()})
    for k,v in test['signal_evidence'].items():v['holm_p']=adjust[k]
    test['cost_sensitivity']={str(c):run_period(r,f,S[selected],*te,c,borrow_bps,mode,fraction)['active']['mean'] for c in (0,10,25,50)}
    # Lagged regime calculated on full history, then sliced, to avoid losing test warmup.
    lag=f['Mkt-RF'].rolling(12).sum().shift(1).iloc[te[0]:te[1]].to_numpy();active=np.array(test['net'])-np.array(test['reference']);test['regimes']={k:{'n':int(m.sum()),'annual_active_arithmetic':float(12*active[m].mean()) if m.any() else None} for k,m in [('prior_market_positive',lag>=0),('prior_market_negative',lag<0)]}
    # Conservative prespecified evidence gate, not a trading recommendation.
    alpha=test['active_ff6']; ic=test['signal_evidence']['1']; active=test['active']
    checks={'positive_validation_net_active':bool(validation[selected]['active']['mean']>0),
            'positive_test_ic_holm':ic['mean'] is not None and ic['mean']>0 and ic['holm_p'] is not None and ic['holm_p']<.05,
            'positive_test_active_hac':active['ci95'] is not None and active['ci95'][0]>0,
            'positive_test_active_ff6':alpha.get('available',False) and alpha['annual_alpha_ci95'][0]>0,
            'positive_active_at_25bps':bool(test['cost_sensitivity']['25']>0)}
    test['evidence_gate']={'checks':checks,'passed':all(checks.values()),'interpretation':'Screening evidence only; not proof of tradable alpha or prospective validation.'}
    def brief(x):return {'cagr':x['strategy']['cagr'],'sharpe':x['strategy']['sharpe'],'active_mean_monthly':x['active']['mean'],'turnover_annual_gross':x['strategy']['turnover']}
    return {'source':source,'mode':mode,'cost_bps':cost_bps,'borrow_bps':borrow_bps,'fraction':fraction,'splits':{k:{'first':str(r.index[x]),'last':str(r.index[y-1]),'months':y-x} for k,(x,y) in splits.items()},'train_ic_weights':dict(zip(SIGNALS[:3],map(float,w))),'selection_rule':'highest validation mean monthly net active return, deterministic ties; weights frozen after training','selected':selected,'validation':{k:brief(v) for k,v in validation.items()},'test':test,'warning':'Retrospective chronological split, not genuinely unseen prospective data. Do not use final test to revise rules; repeated runs consume it. Long-short vs equal-weight is not risk-matched.'}

def synthetic_experiment(planted=False,seed=42):
    r=synthetic(seed);rng=np.random.default_rng(seed+100);n=len(r)
    # Independent fake factor series solely to exercise regression. Not French data.
    f=pd.DataFrame(rng.normal(0,.025,(n,6)),index=r.index,columns=FACTORS);f['RF']=.001
    if planted:
        # Deliberately insert a strong reversal mechanism after warmup; unit-test power only.
        a=r.to_numpy().copy()
        for t in range(12,n):a[t]+=.025*(rank(-a[t-1])-(a.shape[1]+1)/2)/((a.shape[1]-1)/2)
        r=pd.DataFrame(a,index=r.index,columns=r.columns)
    return experiment(r,f,{'type':'SYNTHETIC — PLANTED REVERSAL' if planted else 'SYNTHETIC — NO PLANTED ALPHA','seed':seed})
