"""Explicit provenance, strict monthly alignment, no implicit synthetic fallback."""
import hashlib, io, re, zipfile, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from .data import BASE, FILES, parse_french
from .engine import validate

FF_FILES={'ff5':'F-F_Research_Data_5_Factors_2x3_CSV.zip','mom':'F-F_Momentum_Factor_CSV.zip'}
FF5=['Mkt-RF','SMB','HML','RMW','CMA','RF']
FACTORS=['Mkt-RF','SMB','HML','RMW','CMA','Mom']

def fetch_raw(name, path=None):
    if path is None:
        url=BASE+name
        with urllib.request.urlopen(url,timeout=25) as stream:
            raw=stream.read(10_000_001)
        source={'url':url,'origin':'official download'}
    else:
        path=Path(path)
        raw=path.read_bytes();source={'file':path.name,'origin':'user-supplied, claimed French archive'}
    if not 0<len(raw)<=10_000_000:raise ValueError('Invalid archive size')
    return raw,dict(source,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))

def parse_factors(raw, kind):
    if kind not in FF_FILES:raise ValueError('Unknown factor dataset')
    if not 0<len(raw)<=10_000_000:raise ValueError('Invalid archive size')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        entries=[x for x in z.infolist() if x.filename.lower().endswith('.csv') and x.file_size<20_000_000]
        if len(entries)!=1:raise ValueError('Expected one CSV')
        lines=z.read(entries[0]).decode('utf-8-sig',errors='strict').splitlines()
    first=next((i for i,s in enumerate(lines) if re.match(r'^\s*\d{6}\s*,',s)),None)
    if first is None or first==0:raise ValueError('No monthly factor table')
    end=first
    while end<len(lines) and re.match(r'^\s*\d{6}\s*,',lines[end]):end+=1
    x=pd.read_csv(io.StringIO('\n'.join(lines[first-1:end])),index_col=0)
    x.columns=[str(c).strip() for c in x.columns]
    expected=FF5 if kind=='ff5' else ['Mom']
    if list(x.columns)!=expected:raise ValueError(f'Unexpected {kind} columns: {list(x.columns)}')
    x.index=pd.PeriodIndex([str(i)[:4]+'-'+str(i)[4:] for i in x.index],freq='M')
    x=x.apply(pd.to_numeric,errors='raise')
    if x.isin([-99.99,-999]).any().any() or not np.isfinite(x.to_numpy()).all():raise ValueError('Factor missing values')
    return x/100

def align(portfolios,ff5,mom):
    for x in (portfolios,ff5,mom):
        if not isinstance(x.index,pd.PeriodIndex) or x.index.freqstr!='M' or not x.index.is_unique or not np.all(np.diff(x.index.asi8)==1):raise ValueError('Nonconsecutive source months')
    first=max(x.index[0] for x in (portfolios,ff5,mom));last=min(x.index[-1] for x in (portfolios,ff5,mom))
    if first>last:raise ValueError('No common months')
    r=portfolios.loc[first:last];f=ff5.loc[first:last].join(mom.loc[first:last],how='inner')
    validate(r)
    if not r.index.equals(f.index) or not np.isfinite(f.to_numpy()).all() or (f.RF<=-1).any():raise ValueError('Invalid aligned factors')
    return r,f

def load(dataset='size_value', portfolio_zip=None,ff5_zip=None,mom_zip=None):
    if dataset not in FILES:raise ValueError('Unknown portfolio dataset')
    if any(x is not None for x in (portfolio_zip,ff5_zip,mom_zip)) and not all(x is not None for x in (portfolio_zip,ff5_zip,mom_zip)):
        raise ValueError('Supply all three archives or none')
    raw,p=fetch_raw(FILES[dataset],portfolio_zip);r=parse_french(raw)
    raw,f=fetch_raw(FF_FILES['ff5'],ff5_zip);ff5=parse_factors(raw,'ff5')
    raw,m=fetch_raw(FF_FILES['mom'],mom_zip);mom=parse_factors(raw,'mom')
    r,factors=align(r,ff5,mom)
    return r,factors,{'type':'official archive download' if portfolio_zip is None else 'user-supplied archives (identity not independently verified)','universe':dataset,'portfolios':p,'ff5':f,'momentum':m,'first':str(r.index[0]),'last':str(r.index[-1]),'months':len(r)}
