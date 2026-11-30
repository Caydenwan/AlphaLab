"""Research-only local ingestion. Raw vendor files are not bundled or redistributed."""
import io, zipfile, re, hashlib, urllib.request
import pandas as pd
from .engine import validate
BASE='https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/'
FILES={'size_value':'25_Portfolios_5x5_CSV.zip','size_momentum':'25_Portfolios_ME_Prior_12_2_CSV.zip'}

def parse_french(raw):
    if len(raw)>10_000_000:raise ValueError('ZIP too large')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        entries=[i for i in z.infolist() if i.filename.lower().endswith('.csv') and i.file_size<20_000_000]
        if len(entries)!=1:raise ValueError('Expected one CSV in ZIP')
        s=z.read(entries[0]).decode('utf-8-sig',errors='replace')
    # First monthly value-weighted table only. Fail closed on a different layout.
    lines=s.splitlines();begin=next((i for i,l in enumerate(lines) if 'average value weighted returns' in l.lower() and 'monthly' in l.lower()),None)
    if begin is None:raise ValueError('Monthly value-weighted section not found')
    first=next((i for i in range(begin+1,len(lines)) if re.match(r'^\s*\d{6},',lines[i])),None)
    if first is None or first==0:raise ValueError('No monthly observations')
    end=first
    while end<len(lines) and re.match(r'^\s*\d{6},',lines[end]):end+=1
    r=pd.read_csv(io.StringIO('\n'.join(lines[first-1:end])),index_col=0)
    if r.shape[1]!=25:raise ValueError('Expected exactly 25 research portfolios')
    r.columns=[str(c).strip() for c in r.columns]
    r.index=pd.PeriodIndex([str(x)[:4]+'-'+str(x)[4:] for x in r.index],freq='M')
    r=r.apply(pd.to_numeric,errors='raise')
    # French missing markers; no filling, dropping or manufactured data.
    if r.isin([-99.99,-999]).any().any():raise ValueError('Missing-value marker found; choose complete sample')
    r=r/100;validate(r);return r

def download(dataset):
    url=BASE+FILES[dataset]
    with urllib.request.urlopen(url,timeout=30) as f:raw=f.read(10_000_001)
    return parse_french(raw),{'url':url,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}

def read_csv(path):
    r=pd.read_csv(path,index_col=0);r.index=pd.PeriodIndex(r.index,freq='M');r=r.apply(pd.to_numeric,errors='raise');validate(r);return r
