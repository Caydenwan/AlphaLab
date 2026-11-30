import argparse,json
from pathlib import Path
from .mirror import load_mirror
from .research import experiment
from .extensions import study

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',default='data/mirror');p.add_argument('--download',action='store_true');p.add_argument('--out',default='results');a=p.parse_args()
    r,f,source=load_mirror(a.data_dir,a.download);dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    for name,result in [('python_v2_baseline',experiment(r,f,source)),('python_v3_exploration',study(r,f,source))]:
        (dest/(name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(name,'saved')
if __name__=='__main__':main()
