"""Run frozen research; never falls back to synthetic on download failure."""
import argparse,json
from pathlib import Path
from .research_data import load
from .research import experiment,synthetic_experiment

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--download',choices=['size_value','size_momentum']);g.add_argument('--archives',nargs=3,metavar=('PORTFOLIOS','FF5','MOM'));g.add_argument('--synthetic',choices=['null','planted']);p.add_argument('--dataset',choices=['size_value','size_momentum'],default='size_value');p.add_argument('--mode',choices=['long_only','long_short'],default='long_only');p.add_argument('--output',required=True);a=p.parse_args()
    if a.synthetic:
        if a.mode!='long_only':p.error('Synthetic controls are frozen long-only')
        result=synthetic_experiment(a.synthetic=='planted')
    else:
        r,f,s=load(a.download or a.dataset,*(a.archives or (None,None,None)));result=experiment(r,f,s,mode=a.mode)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'source':result['source'],'selected':result['selected'],'splits':result['splits'],'test_alpha':result['test']['ff6'],'test_ic_1m':result['test']['signal_evidence']['1']},indent=2))
if __name__=='__main__':main()
