"""Monthly cross-sectional research. Decimal simple total returns; no live signals."""
import numpy as np
import pandas as pd


def validate(r):
    if len(r)<72 or r.shape[1]<5 or r.shape[1]>100:
        raise ValueError('Require at least 72 months and 5–100 assets')
    if not isinstance(r.index,pd.PeriodIndex) or r.index.freqstr!='M' or not r.index.is_unique or not np.all(np.diff(r.index.asi8)==1):
        raise ValueError('Require consecutive, unique monthly dates')
    if r.index[-1]>=pd.Timestamp.now(tz='UTC').tz_localize(None).to_period('M'):
        raise ValueError('Only completed calendar months are allowed')
    if not r.columns.is_unique or not np.isfinite(r.values).all() or (r.values<=-1).any() or (r.values>10).any():
        raise ValueError('Invalid, missing or implausible decimal returns; no imputation')


def rank(x):
    return pd.Series(x).rank(method='average').to_numpy()


def scores(a,t,signal):
    # t is the month to be held. Momentum excludes the immediately prior month.
    mom=np.prod(1+a[t-12:t-1],axis=0)-1
    low=-np.std(a[t-12:t],axis=0,ddof=1)
    rev=-a[t-1]
    if signal=='momentum':return rank(mom)
    if signal=='lowvol':return rank(low)
    if signal=='reversal':return rank(rev)
    if signal=='composite':return (rank(mom)+rank(low)+rank(rev))/3
    raise ValueError('Unknown signal')


def metrics(returns,turnover,rf):
    x=np.array(returns,float);ex=x-np.array(rf);nav=np.r_[1.,np.cumprod(1+x)]
    vol=x.std(ddof=1)*np.sqrt(12);evol=ex.std(ddof=1)*np.sqrt(12)
    return dict(cagr=float(nav[-1]**(12/len(x))-1),vol=float(vol),sharpe=float(12*ex.mean()/evol) if evol>1e-12 else None,
      max_drawdown=float(np.min(nav/np.maximum.accumulate(nav)-1)),turnover=float(np.mean(turnover)*12),nav=nav.tolist())


def step(prev,w,ret,rf,cost,borrow):
    # Net cash/collateral balance earns RF; gross short exposure pays borrow fee.
    turnover=float(np.abs(w-prev).sum())
    pnl=float(w@ret+(1-w.sum())*rf-cost*turnover-borrow*np.maximum(-w,0).sum())
    if pnl<=-1:raise ValueError('Portfolio insolvent under stated gross exposure')
    return pnl,turnover,w*(1+ret)/(1+pnl)


def backtest(r,signal='momentum',start='2010-01',fraction=.2,cost_bps=10,borrow_bps=100,mode='long_only',rf=None):
    validate(r);a=r.to_numpy(float);n,k=a.shape
    if not .1<=fraction<=.4 or not 0<=cost_bps<=100 or not 0<=borrow_bps<=1000 or mode not in ('long_only','long_short'):
        raise ValueError('Invalid configuration')
    cash=np.zeros(n) if rf is None else np.asarray(rf,float)
    if cash.shape!=(n,) or not np.isfinite(cash).all() or (cash<=-1).any():raise ValueError('Invalid aligned cash returns')
    start=pd.Period(start,freq='M');first=max(12,int(r.index.searchsorted(start)))
    if n-first<24:raise ValueError('Require at least 24 evaluation months after signal warm-up')
    q=max(1,int(np.floor(k*fraction)));prev=np.zeros(k);ref=np.zeros(k);out=[];bench=[];turn=[];bt=[];ics=[];buckets=[];last=None
    for t in range(first,n):
        s=scores(a,t,signal);order=np.argsort(s,kind='stable');w=np.zeros(k)
        # Stable sort breaks exact ties by the original column order. Zero-information signals are rejected.
        if np.ptp(s)<1e-12:raise ValueError('Signal has no cross-sectional dispersion')
        w[order[-q:]]=1/q
        if mode=='long_short':w[order[:q]]=-1/q
        p,tx,prev=step(prev,w,a[t],cash[t],cost_bps/1e4,borrow_bps/1e4/12)
        b,btx,ref=step(ref,np.full(k,1/k),a[t],cash[t],cost_bps/1e4,0)
        ar=rank(a[t]);ic=float(np.corrcoef(s,ar)[0,1]) if np.ptp(ar)>0 else None
        out.append(p);bench.append(b);turn.append(tx);bt.append(btx);ics.append(ic)
        buckets.append([float(a[t,ix].mean()) for ix in np.array_split(order,5)])
        last=w
    valid=[x for x in ics if x is not None];m=metrics(out,turn,cash[first:]);bm=metrics(bench,bt,cash[first:])
    return dict(dates=[str(x) for x in r.index[first:]],strategy=m,benchmark=bm,ic=ics,mean_ic=float(np.mean(valid)) if valid else None,
        positive_ic=float(np.mean(np.array(valid)>0)) if valid else None,buckets=np.mean(buckets,axis=0).tolist(),
        months=n-first,assets=list(r.columns),last_weights=last.tolist(),last_weight_date=str(r.index[-1]),rf_supplied=rf is not None,
        gross_exposure=2 if mode=='long_short' else 1,net_exposure=0 if mode=='long_short' else 1,
        assumptions=dict(signal=signal,mode=mode,fraction=fraction,cost_bps=cost_bps,borrow_bps=borrow_bps))


def synthetic(seed=42):
    rng=np.random.default_rng(seed);n=360;k=25
    # Explicit synthetic fixture. Shared market and heterogeneous noise; no claimed edge.
    x=rng.normal(.005,.035,(n,1))+rng.normal(0,.045,(n,k))
    return pd.DataFrame(x,index=pd.period_range('1995-01',periods=n,freq='M'),columns=[f'P{i+1:02d}' for i in range(k)])
