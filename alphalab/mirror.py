"""Explicit, hash-pinned historical mirror retrieval; no implicit fallback."""
import hashlib, io, zipfile, urllib.request
from pathlib import Path
from .data import parse_french, BASE
from .research_data import parse_factors, align
MIRROR='https://raw.githubusercontent.com/anshhkrishna/factor-zoo-postpublication/main/data/ken-french/'
FILES=[('25_Portfolios_5x5.csv',2332849,'0777e37a089befee86f2e126e42898825479627db50bd02492491f9f87b20b9e'),('F-F_Research_Data_5_Factors_2x3.csv',51185,'6973d875fd92308133f1569a3318e1e95e22b2b506ed8f5815245b8b4ad9eecb'),('F-F_Momentum_Factor.csv',21608,'193eef112a0327a90e9759dc226afc7755fa86b39b38b50c6db0ec47860763cb')]

def check(raw,size,sha):
    if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('Pinned data checksum mismatch; do not silently accept a new vintage')
    return raw

def load_mirror(directory,download=False):
    path=Path(directory);path.mkdir(parents=True,exist_ok=True);raw=[];provenance=[]
    for name,size,sha in FILES:
        file=path/name
        if file.exists(): b=check(file.read_bytes(),size,sha)
        elif download:
            with urllib.request.urlopen(MIRROR+name,timeout=30) as response:b=check(response.read(size+1),size,sha)
            file.write_bytes(b)
        else: raise FileNotFoundError(file)
        # The older parser accepts ZIPs; wrap the exact verified CSV in memory only.
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr(name,b)
        raw.append(buf.getvalue());provenance.append({'file':name,'bytes':size,'sha256':sha,'mirror':MIRROR+name,'original_url':BASE+name.replace('.csv','_CSV.zip')})
    r,f=align(parse_french(raw[0]),parse_factors(raw[1],'ff5'),parse_factors(raw[2],'mom'))
    if (len(r),str(r.index[0]),str(r.index[-1]))!=(756,'1963-07','2026-06'):raise ValueError('Unexpected pinned common sample')
    return r,f,{'type':'hash-verified third-party mirror of French data; not directly authenticated by Dartmouth','retrieved_by_mirror':'2026-08-14','files':provenance,'cutoff':'2026-06'}
