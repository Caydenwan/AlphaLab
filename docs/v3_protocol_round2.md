# AlphaLab V3, round 2: protocol (written before any round-2 signal was computed)

Written 2026-12-15, after round 1 (docs/v3_protocol.md, Correction 1) failed out of sample:
holdout 2018-2026 active return -0.7% a year, IR -0.20, t -0.57.

## Why a round 2, and what it can and cannot show
Round 1's holdout has been seen. Testing new signals on the same 2018-2026 period is a **second look**, so:
* every new signal must answer a problem diagnosed in round 1 and come from published research; no
  signal is added because it looked good in our data;
* the win threshold is raised for two looks (Bonferroni, two-sided 5%): holdout t >= 2.24, not 2.0;
* a live paper portfolio starts from the first month end after this protocol (2026-12-31) and is updated
  monthly by GitHub Actions; that is the only fully out-of-sample evidence, and it is reported separately.

## Diagnosis from round 1 and the new candidates
1. **IND_VALUE**, industry-relative value: book/market z-scored within industry. Round 1's VALUE was
   largely a bet against technology (Asness, Porter and Stevens 2000).
2. **INT_VALUE**, intangible-adjusted value: (book equity + knowledge capital + organisation capital) /
   market cap. Knowledge capital = R&D accumulated with 15% annual depreciation; organisation capital =
   30% of SG&A accumulated with 20% depreciation (Peters and Taylor 2017; Eisfeldt, Kim and Papanikolaou
   2022). XBRL history starts in 2008, so the stocks are built from 2008 with the first year capitalised as
   expense / (depreciation + 10% growth).
3. **RESMOM**, residual momentum: the sum of monthly residuals from months t-12 to t-2 of a 36-month
   regression on the Fama-French three factors, divided by their standard deviation (Blitz, Huij and
   Martens 2011). Round 1's MOM carried market and style bets.
4. **QUALITY**: mean of z-scores of gross profit / assets, ROE (net income / book equity) and minus
   leverage (liabilities / assets) (Asness, Frazzini and Pedersen 2019, simplified).
5. **SUE**, earnings surprise: (diluted EPS this quarter - same quarter last year) / standard deviation of
   that change over the previous 8 quarters, known 75 days after quarter end (Bernard and Thomas 1989).
   Fiscal Q4 is skipped because XBRL quarterly frames usually omit it.

All other choices are unchanged from round 1: universe, benchmark, lags (120 days for balance-sheet and
annual items), winsorising, risk model, optimiser (IC 0.02, tracking error 3%, +/-2% per stock, +/-3% per
industry, 10 bp costs).

## Selection (design period 2010-01 to 2017-12 only)
Candidates are the five above plus round 1's seven. Keep every candidate whose design-period mean rank IC
has Newey-West t >= 1.0; composite = equal-weighted mean of the kept z-scores. If none is kept, the
composite is the equal-weighted mean of IND_VALUE, INT_VALUE, RESMOM, QUALITY and SUE. Frozen in code
before the portfolio run.

## Reports
* Per signal: rank IC, Newey-West t, quintile spreads for 2010-2017, 2018-2026 and 2010-2026; price-only
  signals also 2000-2026.
* Portfolio: design and holdout as in round 1; win only if holdout t >= 2.24.
* Live paper portfolio: weights at each month end from 2026-12-31, return and active return as months pass.

## Correction R2-1 (2026-12-15, before the selection was frozen)
The first design-stage run showed RESMOM with 0% coverage. Cause: monthly stock returns are stamped on the
last trading day and the French factors on the calendar month end, so the dates never matched and every
regression window was skipped. Fixed by aligning both on the calendar month; a test now covers it. The
signal definition is unchanged, no holdout (2018+) number was computed or viewed, and the selection rule
is applied to the rerun. The other four signals' design statistics did not change with this fix.

## Result (2026-12-15)
Selection frozen in commit 21668a1 before the portfolio run: no signal met the rule, so the fallback composite
of all five was used. Design 2013-2017: active +0.50%/yr, IR 0.17, t 0.39. Holdout 2018-01 to 2026-11:
active -0.95%/yr, TE 3.6%, IR -0.27, t -0.68, turnover 1.07/yr. Threshold t >= 2.24 not met: **no win**.
Largest holdout drags: SIZE -0.72%/yr (smaller than the cap-weighted benchmark while mega-caps led) and
VALUE -0.34%/yr. Active bias statistic 1.109, at the edge of the 95% band (0.893 to 1.107).
Per the protocol there is no round 3 on this holdout. The frozen composite runs as a live paper portfolio
from 2026-12-31 (monthly scheduled run).
