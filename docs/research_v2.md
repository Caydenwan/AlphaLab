# AlphaLab Research V2 — Research protocol and numerical verification

## Question
Do lagged cross-sectional ranking signals predict subsequent relative portfolio returns, and can that predictability survive costs, benchmark comparison, and adjustment for known risk factors? Initial research uses **preconstructed U.S. research portfolios**, not a point-in-time stock universe or tradable securities. No current investment recommendations are generated.

## Frozen baseline protocol

Primary universe: the first monthly value-weighted table of Kenneth French's 25 size/book-to-market portfolios. A size/momentum portfolio panel is a separate secondary robustness study, not another opportunity to select on the same final test. Align the official FF5 and momentum series by month, preserving the risk-free rate. Use only consecutive completed monthly observations. Archive downloads are fingerprinted with SHA-256 and the input data cutoff is recorded. User-provided archives are labelled as such. No synthetic fallback is allowed.

After a twelve-month signal warmup, split the common sample chronologically into 60% training, 20% validation and 20% final test; require at least 36 months in each segment. Exact dates and lengths are included in each JSON result. To reproduce a specific experiment, keep the original input archives (including their vintage and cutoff); updating the files shifts the split. Once real final-test results are viewed, freeze that experiment and do not tune on it. A genuinely unseen future paper portfolio is a later milestone.

Candidates are momentum (12-to-2 month cumulative return), low volatility (negative trailing twelve-month standard deviation), reversal (negative previous month return), equal-rank composite, and a shrunk IC-weighted composite. The latter estimates the mean one-month Spearman IC of the three base signals in training only, clips negative estimates to zero, normalizes positive scores (equal weight if all nonpositive), and shrinks 50% toward equal weighting. The fixed 50% regularization is a prespecified illustrative rule, not an estimated optimal hyperparameter. Select a single candidate by highest mean monthly net active return over the validation segment. Only that frozen rule is evaluated in the final test. Subsequent realized past returns may update its lagged input signals, not its learned combination weights. If final test fails, report failure; do not retroactively substitute another strategy.

## Execution assumptions

Default long-only equal-weight top quintile; same-universe equal-weight benchmark. Both rebalance monthly and begin each validation/test segment from cash. Default costs 10 bps on gross traded notional including initial entry. Optional 100/100 long-short charges annual 100 bps modeled borrow, divided by 12; RF on net cash collateral, no margin/liquidity/short availability model. Long-short versus equal-weight is not a risk-matched comparison; default long-only is the primary research protocol. There is no forced final liquidation. Monthly net return and realized pretrade drift use the original canonical engine. Net active return is the difference of the strategy and benchmark net simple returns. It is not relative wealth growth.

## Evidence

* Monthly rank IC = cross-sectional correlation of average signal ranks and forward return ranks. ICIR = mean IC / sample standard deviation, unannualized. Horizons 1, 3, 6, 12 months; overlapping outcomes are contained entirely within the test segment. Newey–West HAC with six lags for one-month IC, max(6,horizon−1) for overlapping outcomes. Asymptotic two-sided normal p-values; Holm adjustment across the four prespecified horizon tests. If IC has missing months, inference is suppressed rather than compressing time. Circular block-bootstrap percentile CI (2,000 draws, 12-month blocks, fixed seed) is a separate diagnostic, not a simultaneous interval.
* OLS on strategy and benchmark monthly excess returns with FF5 plus Mom, and separately on their net active spread. HAC(6), annualized arithmetic intercept = 12 times monthly intercept. Use the active-spread regression for the primary alpha screen. Full rank required; no causal interpretation. Synthetic regressors are only numerical controls, not actual FF factors.
* Cost stress: 0, 10, 25, 50 bps with the same selected rule, no reselection. Regime grouping uses the sign of the sum of the previous twelve monthly market excess returns, not the current month or future returns. These are descriptive, not separate optimized strategies.
* Preliminary screening gate (all conditions): positive validation net active mean; positive final one-month IC with Holm-adjusted p < 0.05; lower 95% HAC CI for final net active mean > 0; lower 95% HAC CI for active FF6 intercept > 0; positive mean net active return at 25 bps. Thresholds are research choices, not universal standards or guarantees. The joint gate is conservative in spirit, not a formally calibrated overall false-discovery probability. Multiple strategy/universe/configuration runs or repeated holdout inspection require additional correction and new held-out data.

## Actual numerical controls

Both runs use seeded synthetic panels, 25 assets and 360 monthly observations; train 1996-01–2013-04 (208 months), validation 2013-05–2019-02 (70), test 2019-03–2024-12 (70). The positive control deliberately injects lagged reversal strength 2.5 percentage points times a centered normalized rank into subsequent returns. This unusually strong mechanism is for detection verification, not a plausible investment return forecast. The null control has no planted cross-sectional predictor. Both selected reversal on validation. Synthetic factor returns are random independent series, not historical Fama–French data.

| Final test metric | Null control | Planted reversal |
|---|---:|---:|
| Rank IC, 1 month | -0.01251 | 0.30547 |
| ICIR | -0.05578 | 1.50382 |
| Positive IC | 54.29% | 91.43% |
| HAC IC t statistic | -0.586 | 14.203 |
| 1-month Holm-adjusted p | 1.000 | 3.49e-45 |
| Strategy CAGR | 1.82% | 29.91% |
| Benchmark CAGR | 7.57% | 7.57% |
| Mean monthly net active return | -0.4347% | 1.6168% |
| Annualized active FF6 alpha | -4.185% | 19.949% |
| Active FF6 alpha 95% CI | [-8.392%, 0.022%] | [15.406%, 24.491%] |
| Mean monthly net active at 25 bps | -0.6621% | 1.3564% |
| Preliminary evidence gate | FAIL | PASS |

The null example's negative net active performance is consistent with costs and random variation. Its positive validation mean did not transfer to final test, illustrating why validation selection is not proof of predictive ability. The planted example passes the fixed screen. One seed per control is not a calibrated false-positive/power study. All 28 automated tests passed locally, including known-coefficient regression, factor ZIP format fixtures, no synthetic fallback, month alignment, portfolio accounting, Python/browser parity for the legacy UI, and a future perturbation test. The latter compares training and validation metrics within floating-point tolerance.

## Status and open issues

Official archive URLs were checked against the French Data Library listing. Actual downloads in this environment failed due to network/DNS restrictions. Therefore no real-market test results are presented. External public mirrors have not been verified or incorporated. First execute the primary protocol using the original three official ZIP files before undertaking more feature development. Data format tested on constructed fixtures; live parsing awaits real files. Latest-vintage French series may be revised, and preconstructed portfolios' reporting delays, constituent turnover and embedded trading costs are not modeled. The next stage needs independent real-data evidence, point-in-time equities/fundamentals, historical universe membership and delistings, regime and cross-universe stability, liquidity/market impact, and pre-registered walk-forward/forward validation. No UI changes in Research V2; browser remains the older fixed-rule workbench, not an interface to the new inference engine.
