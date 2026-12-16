# AlphaLab V3: protocol for the portfolio test (written before any portfolio was run)

Written 2026-12-15, after the price-factor IC study (results/v3/factors.json, 2000-2026) and before the
fundamental-factor results or any portfolio result had been seen.

## Question
Can a benchmark-relative S&P 500 portfolio built the institutional way (factor scores, a Barra-style risk
model, an optimiser with a tracking-error budget and trading costs) beat its cap-weighted benchmark
after costs, out of sample?

## Universe and benchmark
Point-in-time S&P 500 members (fja05680/sp500) with Yahoo prices and SEC fundamentals (mapped CIK,
market cap = latest public share count x price). Benchmark: cap-weighted over the same names each month.
Period: 2010-01 to the latest month (fundamentals start in 2009 and are used with a 120-day lag).

## Signals
Candidates, each a cross-sectional z-score (winsorised 1%/99%): MOM (12-1), STR (1-month reversal),
LOWVOL, LOWBETA, VALUE (book/market), PROFIT (gross profit/assets), INVEST (minus asset growth).

**Selection, design period 2010-01 to 2017-12 only:** keep every candidate whose mean monthly rank IC in
the design period has Newey-West t >= 1.0. Composite = equal-weighted mean of the kept z-scores,
re-standardised. If none is kept, the composite is the equal-weighted mean of MOM, VALUE, PROFIT and
INVEST (the four with the longest academic record). The choice is written into code before the holdout runs.

## Risk model
Monthly WLS cross-section on industry dummies (SIC-based, about Fama-French 12) and the seven style
exposures plus SIZE (log market cap); weights sqrt(market cap). Factor covariance: EWMA half-life 24
months, 36 months minimum. Specific variance: EWMA half-life 24, shrunk 50% to the cross-sectional median.
Checked by the bias statistic (std of realised return / forecast risk; 1 is perfect) on the benchmark, the
optimised active portfolio and 20 random portfolios.

## Portfolio
Monthly. Maximise IC x specific vol x composite z (Grinold; IC = 0.02 fixed) minus 10 bp per dollar
traded, long only, fully invested, forecast tracking error <= 3% a year, active weight per stock within
+/-2%, per industry within +/-3%. No parameter is tuned.

## Report
Design (2010-2017) and holdout (2018 onward), the holdout run once: annual active return after costs,
realised tracking error, information ratio, Newey-West t of monthly active return, turnover, max relative
drawdown, factor attribution of the active return (exposure x factor return), and the bias statistics.
A win requires holdout information ratio > 0 with t >= 2. Anything else is reported as it is.

## Correction 1 (2026-12-15, after the first portfolio run)

A data check comparing the cap-weighted benchmark with the S&P 500 index (correlation 0.77, a top weight of
99.6% in AMD in 2012) found two bugs in market capitalisation:

1. Yahoo prices are split-adjusted, but SEC share counts are as reported, so every company that later split
   (Apple, Nvidia, Tesla...) had its past market cap understated, and companies with reverse splits (GE)
   overstated. Because later splits mostly happen to past winners, this was a look-ahead bias that also
   leaked into VALUE (book/market) and SIZE.
2. A few share counts are wrong by orders of magnitude (units, one share class).

Fix: share counts are put on today's split basis using Yahoo's split history, and counts more than 3x away
from the company's median are dropped. The design stage is rerun under the unchanged selection rule, the new
choice is frozen before the portfolio run, and the first run's numbers are discarded. The benchmark check
(correlation with the S&P 500) is now part of every run.

## Correction 2 (2026-12-15)
The month-end calendar treated the last available day of the current, unfinished month as a month end,
so the final month in round 1 used a partial-month return (to Dec 15). The unfinished month is now dropped;
the latest complete month end is kept with no forward return, for the live paper portfolio. Round 1 is
rerun unchanged otherwise.

## Pipeline validation against Ken French (2026-12-16)
`scripts/v3_validate.py` builds value-weighted top-30%-minus-bottom-30% spreads in our S&P 500 universe and
compares them with French's big-cap 2x3 spreads (CRSP, no survivorship gap). Monthly correlation 2010-2026:
VALUE 0.92, MOM 0.93, STR 0.94, INVEST 0.72, PROFIT 0.34 before and 0.44 after Correction 3 (ours is gross
profit, French's is operating profit). Price data, timing and market caps are confirmed; PROFIT was the weak link.

Upper bound: the same composites built from French's big-cap spreads, 2018-01 onward: round-1 mix +0.5%/yr
(t 0.21), all five -0.1%/yr (t -0.03). With complete, survivorship-free data the holdout is still flat, so the
null result is not a data artifact.

## Correction 3 (2026-12-16, after the holdout had been seen)
Found by the validation: only 42% of names had gross profit, because many filers never tag GrossProfit. Gross
profit is now revenue minus cost of revenue when the tag is missing (coverage 66%). The design-stage selection
does not change (PROFIT design t 0.71, still below 1; nothing kept, same fallback). Reruns: round 1 holdout
+0.12%/yr, t 0.11 (was -0.68%, t -0.57); round 2 holdout -1.08%/yr, t -0.79 (was -0.95%, t -0.68). These are
bug-fix reruns of frozen specs, not new tests; both originals stay on record above.
