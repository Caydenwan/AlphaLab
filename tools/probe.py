"""One-off probe: which free data sources are reachable from GitHub Actions (prints only, saves nothing)."""
import json
import os
import subprocess
import urllib.request

UA = {'User-Agent': os.environ.get('SEC_USER_AGENT') or 'AlphaLab research project'}


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()


FR = 'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/'
for f in ['25_Portfolios_5x5_CSV.zip', 'F-F_Research_Data_5_Factors_2x3_CSV.zip', 'F-F_Momentum_Factor_CSV.zip']:
    try:
        print('FRENCH ok', f, len(get(FR + f)))
    except Exception as e:
        print('FRENCH fail', f, e)

try:
    subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/fja05680/sp500', '/tmp/sp500'], check=True)
    print('SP500 repo files:', os.listdir('/tmp/sp500'))
except Exception as e:
    print('SP500 fail', e)

for u in ['https://data.sec.gov/api/xbrl/frames/us-gaap/StockholdersEquity/USD/CY2015Q4I.json',
          'https://data.sec.gov/api/xbrl/frames/us-gaap/GrossProfit/USD/CY2015.json',
          'https://www.sec.gov/files/company_tickers.json']:
    try:
        d = json.loads(get(u))
        rows = d['data'] if isinstance(d, dict) and 'data' in d else list(d.values())
        print('SEC ok', u.split('/')[-1], 'rows', len(rows), rows[0])
    except Exception as e:
        print('SEC fail', u.split('/')[-1], e)

import yfinance as yf  # noqa: E402
for t in ['AAPL', 'XOM', 'GE', 'LEH', 'TWTR', 'YHOO', 'CELG', 'ATVI', 'XLNX']:
    try:
        df = yf.download(t, start='1995-01-01', progress=False, auto_adjust=True)
        print('YF', t, len(df), df.index[0].date() if len(df) else None, df.index[-1].date() if len(df) else None)
    except Exception as e:
        print('YF fail', t, e)
