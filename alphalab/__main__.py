import argparse,json
from pathlib import Path
from .engine import backtest,synthetic
from .data import download,read_csv,parse_french

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--download',choices=['size_value','size_momentum']);g.add_argument('--zip');g.add_argument('--csv');g.add_argument('--synthetic',action='store_true')
    p.add_argument('--signal',choices=['momentum','lowvol','reversal','composite'],default='momentum');p.add_argument('--start',default='2010-01');p.add_argument('--mode',choices=['long_only','long_short'],default='long_only');p.add_argument('--cost-bps',type=float,default=10);p.add_argument('--borrow-bps',type=float,default=100);p.add_argument('--fraction',type=float,default=.2);p.add_argument('--output',default='result.json');a=p.parse_args()
    if a.download:r,source=download(a.download)
    elif a.zip:r=parse_french(Path(a.zip).read_bytes());source={'type':'user-supplied French ZIP','file':Path(a.zip).name}
    elif a.csv:r=read_csv(a.csv);source={'type':'user-supplied CSV','file':Path(a.csv).name}
    else:r=synthetic();source={'type':'SYNTHETIC — NOT MARKET DATA'}
    result=backtest(r,a.signal,a.start,a.fraction,a.cost_bps,a.borrow_bps,a.mode);result['source']=source
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps({'source':source,'months':result['months'],'strategy':{k:v for k,v in result['strategy'].items() if k!='nav'},'mean_ic':result['mean_ic']},indent=2))
if __name__=='__main__':main()
