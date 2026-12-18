# AlphaLab v3.1: the model that goes live (written 2026-12-18, before any v3.1 number is computed)

Rounds 1 and 2 used up the 2018-2026 holdout. v3.1 is built with full knowledge of 2010-2026, so **its
backtest is in-sample and is reported as such**. The only test of v3.1 is the live paper portfolio that starts
at the 2026-12-31 month end and is updated by the monthly scheduled run. Nothing below may change after the
first live month is recorded.

## What changes from round 1 and round 2, and why

1. **Risk model covers the alpha.** Round 2's alpha loaded on signals (SUE, RESMOM, QUALITY, ...) that were not
   factors in the risk model, so the optimizer treated those bets as stock-specific and diversifiable. Realised
   tracking error came out 3.8% against a 3.0% target (active bias statistic 1.20, outside the 95% band).
   v3.1 adds every selected signal to the risk model's style factors.
2. **Volatility regime adjustment** (as in Barra USE4). Each month the factor covariance and the specific
   variances are scaled by lambda^2, an exponentially weighted (half-life 12 months) average of the model's own
   recent bias: mean squared standardized factor returns for the factor part, cap-weighted mean squared
   standardized specific returns for the specific part. Applied once 12 months of the model's own forecasts
   exist; lambda = 1 before that.
3. **No unintended style bets.** Both rounds lost 0.6% to 0.8% a year to SIZE, a bet the alpha never asked
   for. v3.1 keeps the active exposure to every risk style that is not part of the alpha within +/- 0.10
   standard deviations. Everything else (TE 3%, +/-2% per stock, +/-3% per industry, long only, 10 bp costs,
   IC 0.02 in Grinold's rule) is unchanged.

## Signal selection (all data, 2010-01 to the latest complete month)

Candidates: the 12 signals of rounds 1 and 2 (MOM, STR, LOWVOL, LOWBETA, VALUE, PROFIT, INVEST, IND_VALUE,
INT_VALUE, RESMOM, QUALITY, SUE), on the corrected data (Corrections 1 to 4).
Keep a signal if its monthly rank IC over 2010-2026 has mean > 0 and Newey-West t >= 1.5, **and** its mean IC
is positive in both 2010-2017 and 2018-2026 (a signal that worked in only one half is not kept).
The composite is the equal-weighted mean of the kept signals. If none is kept, v3.1 uses MOM and PROFIT, the
two large-cap anomalies with the most out-of-sample support in the literature, chosen here before the run.
The selection is printed by a first run, frozen in `scripts/v3_1.py`, and committed before the portfolio run.

## Live test (the only test)

* Three portfolios run live from 2026-12-31: **v3.1 (primary)**, and the frozen round-1 and round-2 portfolios
  (secondary, unchanged).
* Each monthly run records the new weights and the realised active return of the months since.
* Primary criterion, checked once after 36 live months: v3.1 active return Newey-West t >= 2. Power is low: with
  a true IR of 0.5 the chance of t >= 2 after 36 months is about 13% (about 39% at IR 1.0), so a miss is not
  proof of no skill.
* Risk check, every month: v3.1's live active bias statistic, against the band 1 +/- 1.96/sqrt(2n).

## Results (2026-12-18)
Selection: no signal met the rule (PROFIT: IC +0.014, t 1.48, positive in both halves; just under 1.5), so the
pre-set fallback MOM + PROFIT was frozen in commit "v3.1: freeze SELECTED31" before the portfolio run.

In-sample backtest 2013-01 to 2026-11 (not evidence): active +0.23%/yr, realised TE 2.6% (forecast 2.9%),
t 0.32, turnover 0.9x/yr. 2018-2026 part: -0.24%/yr. (Reruns on different GitHub runners move single months by
up to 0.1% through floating-point differences in the optimizer; hence the append-only live ledger below.) Average active exposure: PROFIT +0.84, MOM +0.32, SIZE -0.09.
Active bias statistic 0.89, at the lower edge of the band (0.893): after the fixes the model slightly
overstates active risk, the safer direction. Volatility regime multiplier: 0.80 in 2013-14, 1.41 at end 2020.

Diagnostic: round 2's five signals under the v3.1 risk model and constraints: active bias 1.04 (was 1.20),
realised TE 2.8%, holdout -0.13%/yr (frozen round 2: -1.35%/yr). The misaligned risk model and the SIZE bet
explain most of round 2's extra loss and its risk miss.

Live ledger: `scripts/v3_live.py` writes each month's weights to `results/v3/live_ledger.json` the first time
they appear and never changes them; realised returns come from those stored weights and the next month's prices,
minus 10 bp on turnover. v3.1 is primary; rounds 1 and 2 are tracked the same way.

Live: the first live weights are recorded by the run after the 2026-12-31 month end. Scheduled runs only fire
from the default branch, so the live record starts once this work is merged into main.
