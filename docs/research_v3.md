# AlphaLab Research V3 — Does implementation improve a weak signal?

## Research question and design

The V2 primary historical screen failed; positive returns did not establish statistically significant predictive ability. V3 is an explicitly **exploratory** extension using the same viewed 2014-02–2026-06 interval, not a new independent holdout. The goal is to separate signal engineering from implementation costs. Fixed candidates: standard 12–2 momentum, momentum with membership buffer, residual momentum, residual with buffer, lagged regime switch, and low volatility. A same-universe monthly equal-weight portfolio is the reference. All strategies hold five of the 25 value-weighted size/book-to-market research portfolios, equal weight at each monthly rebalance. Each evaluation segment starts from cash; no terminal liquidation. Gross traded notional is charged 10 bps (stress 0, 25, 50 bps). These research portfolios are not executable securities, and their own constituent turnover, spreads, liquidity and reporting delays are not captured.

* Residual score: fit asset excess returns on FF5 plus intercept over t−48 through t−13. Freeze coefficients; sum regression residuals over t−12 through t−2. Rank cross-sectionally. This avoids fitting the score period itself; it is not a beta-neutral portfolio constraint. No assumption that estimated betas remain stable.
* Buffer: retain incumbents while still in the top 40%, then fill vacancies with highest-ranked nonmembers; still hold the top-sized quintile and rebalance equal weights monthly. Fixed threshold, not tuned.
* Regime: use momentum if the sum of the prior 12 months' market excess returns is nonnegative; otherwise use low volatility. Factor data assumed available by formation, not verified point-in-time. No thresholds optimized.
* Common sample: 1963-07–2026-06, 756 months. Earlier comparison interval 2001-09–2014-01; exploratory evaluation 2014-02–2026-06, 149 months. Same periods for every candidate. No model winner selected for production.
* Inference: HAC(6) mean active returns, one-month rank IC, and FF5+Mom regression on net active spread; two-sided asymptotic p-values and 95% intervals. Holm correction across six active-alpha regressions. This correction is only illustrative within this family; it cannot undo earlier exploration. IC measures the underlying ranking, not the buffered membership itself.

## Observed results (actual historical mirror, independent JavaScript calculation)

| Rule | CAGR | Sharpe | Gross turnover/year | Annual active arithmetic | FF6 active alpha | Alpha p |
|---|---:|---:|---:|---:|---:|---:|
| Equal weight | 11.74% | 0.594 | 31% | — | — | — |
| Momentum | 13.50% | 0.690 | 650% | 1.46% | 0.76% | 0.719 |
| Momentum buffer | 14.03% | 0.721 | 264% | 1.91% | 0.70% | 0.721 |
| Residual | 13.05% | 0.636 | 659% | 1.34% | 0.99% | 0.385 |
| Residual buffer | 13.88% | 0.663 | 304% | 2.15% | 1.47% | 0.233 |
| Regime | 13.02% | 0.678 | 679% | 0.96% | 0.94% | 0.653 |
| Low volatility | 12.87% | 0.755 | 305% | 0.44% | -0.25% | 0.800 |

No active-mean, one-month IC or active FF6 alpha is statistically significant at 5% even before adjustment. All six alpha Holm p-values equal 1.0. Momentum buffer reduces gross turnover by 59.35%; at 50 bps its historical arithmetic active return is +0.98%, versus -1.02% without buffer. Its FF6 active alpha is slightly smaller, consistent with execution improvement rather than demonstrated new predictive power. Residual buffer has a higher point estimate of alpha but worse drawdown (-34.64% vs -23.48% for momentum buffer); its 95% alpha interval is [-0.94%, 3.87%]. The regime rule is not better on net returns than momentum and the prior-negative subset contains only 18 months versus 131 positive. Do not fit a regime classifier to this small subset. Low volatility has highest realized Sharpe among the fixed candidates but negative active FF6 intercept. The earlier comparison interval favored unbuffered momentum on active mean (1.64% vs 1.50% buffered), so the implementation improvement is not universal.

## Reproduction and verification boundary

The real experiment read the entire historical CSV mirror through GitHub, checked expected byte lengths and known blob identifiers (the three SHA-256 digests were verified in V2), then computed the six rules in a separate JavaScript numerical environment. Baseline metrics reproduce the previously reported V2 momentum result. The new Python implementation (`alphalab/extensions.py`) passed synthetic known-coefficient, buffer, no-look-ahead, accounting, serialization and failure-mode tests; 35 total tests pass. Local DNS prevented downloading the raw mirror into this runtime. Therefore the Python implementation has not been cross-checked on actual mirror returns; the reported real results are not Python run outputs. Source files are not redistributed. The supplied loader pins all three exact CSV hashes and requires the exact common period. With network access run:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m alphalab.extensions_cli --download
```

Compare `results/python_v3_exploration.json` with `results/real_v3_exploration.json` (numerical tolerances for linear algebra, normal-tail approximation and tied ranks); investigate discrepancies before making claims. `python_v2_baseline.json` reruns the original frozen V2 pipeline. The mirror is attributed to Kenneth French Data Library, independently maintained copy, not an authenticated fresh official download. No data or results in the browser were updated.

## Next decision

Keep standard momentum as a benchmark. Pre-register buffer as an implementation challenger, not a proven investment strategy. Test a second, economically distinct universe (e.g., French industry portfolios rather than size/momentum portfolios already sorted by the signal); keep rule/cost/horizon frozen, test an extra month of reporting lag, and use paired comparisons of net active difference. After that, freeze the prospective rule and track subsequent unseen months. Move toward point-in-time individual-stock data, delistings, historical membership, slippage and capacity before making an investable claim. No further UI or ML optimization until evidence improves.
