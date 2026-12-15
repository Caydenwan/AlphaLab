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
