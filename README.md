# AlphaLab

**Point-in-time S&P 500 factor research, a Barra-style risk model and benchmark-relative portfolio
construction, run under pre-registered protocols, with a live paper portfolio from 2026-12-31.**

Yunhao (Cayden) Wan · Independent research

## V3 at a glance

| Stage | What it does |
|---|---|
| Universe | Monthly S&P 500 constituents as they were at the time (fja05680/sp500); Yahoo prices; 26 same-company ticker renames mapped |
| Fundamentals | SEC XBRL (frames + companyfacts), 120-day reporting lag, split-adjusted share counts, pre-reorganization CIKs merged |
| Signals | 12: momentum, reversal, low vol, low beta, value, gross profitability, investment, industry-relative value, intangible-adjusted value, residual momentum, quality, SUE |
| Evaluation | Rank IC with Newey-West t; design 2010-2017, holdout 2018-2026; Bonferroni bar t >= 2.24 for the second look |
| Risk model | Monthly WLS cross-section, 12 industries + styles, EWMA covariance, shrunk specific risk, volatility regime adjustment (v3.1); checked with bias statistics |
| Portfolio | cvxpy: max Grinold alpha minus 10 bp costs, TE <= 3%, +/-2% per stock, +/-3% per industry, long only; v3.1 adds +/-0.10 on styles outside the alpha |
| Validation | Our factor spreads vs Ken French's CRSP big-cap factors: correlation 0.92 to 0.94 for value, momentum, reversal |

## Results (holdout 2018-01 to 2026-11, active return vs our cap-weighted S&P 500)

| Portfolio | Active/yr | t | Status |
|---|---|---|---|
| Round 1 (frozen fallback: MOM, VALUE, PROFIT, INVEST) | -0.35% | -0.28 | no edge |
| Round 2 (frozen: 5 literature signals) | -1.35% | -0.97 | no edge |
| Selection rule re-applied to corrected data (STR) | -2.80% | -2.12 | sensitivity only; reversal died in large caps |
| Upper bound: same composites from French's CRSP big-cap factors | +0.5% / -0.1% | 0.21 / -0.03 | flat even with perfect data |

**Finding:** in large-cap US stocks the classic anomalies carried no premium after 2018. French's own big-cap
factors agree, so this is not a data artifact. The same composite had t 1.65 to 1.80 in 2000-2009.

**v3.1** (the model that goes live) fixes the two construction problems the rounds exposed: the risk model now
covers the alpha (round 2's active risk bias fell from 1.20 to 1.04 under the v3.1 model) and the unintended
SIZE bet is gone. Its 2013-2026 backtest (+0.23%/yr, t 0.32) is in-sample and is not evidence; the monthly
live record is the only test. Live weights go into an append-only ledger (`results/v3/live_ledger.json`)
the first time they are recorded and are never recomputed. See [v3.1 protocol](docs/v3_1_protocol.md),
[V3 protocol and the four data corrections](docs/v3_protocol.md), [round 2](docs/v3_protocol_round2.md).

```bash
python scripts/v3_factors.py && python scripts/v3_portfolio.py design && python scripts/v3_portfolio.py run
python scripts/v3_round2.py && python scripts/v3_1.py && python scripts/v3_validate.py && python scripts/v3_audit.py
```
Raw data is downloaded and cached in GitHub Actions, never committed; `results/v3/` holds the outputs.

---

## Research V2 (Ken French portfolios)

**Research-first: signal discovery, risk-adjusted alpha and chronological validation.** The legacy browser interface is intentionally frozen; the new research engine is Python only.

## Reproduce Research V2

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m alphalab.research_cli --synthetic null --output results/null.json
python -m alphalab.research_cli --synthetic planted --output results/planted.json
# Primary real-market protocol (requires network access)
python -m alphalab.research_cli --download size_value --output results/market.json
# Or manually download the three original ZIP files and import them without network access:
python -m alphalab.research_cli --archives 25_Portfolios_5x5_CSV.zip F-F_Research_Data_5_Factors_2x3_CSV.zip F-F_Momentum_Factor_CSV.zip --output results/market.json
```

Data: [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). Use monthly value-weighted size/book-to-market portfolios, monthly FF5 and monthly momentum. Three raw files are required. No automatic synthetic fallback. No external market files are bundled. The direct official download failed in the build environment, so empirical historical results remain pending. Both included JSON files are explicitly synthetic controls.

### New research engine

- `alphalab/research_data.py`: factor archive ingestion, SHA-256 provenance and strict common monthly sample.
- `alphalab/research.py`: training-only IC weighting (50% shrinkage toward equal), chronological 60/20/20 split, validation-only model selection, final-test Rank IC, ICIR, HAC inference, block bootstrap, Holm correction, 1/3/6/12-month decay, FF5+momentum strategy and active-spread regressions, net cost sensitivity, lagged-regime attribution and preliminary evidence gate.
- `alphalab/research_cli.py`: reproducible command-line workflow; real data failures stop the experiment.
- `results/null.json` and `results/planted.json`: reproducible null and deliberately planted signal controls.
- [Research protocol, actual controls and limitations](docs/research_v2.md).
- 28 automated tests passed locally. No verified real-market alpha claim. A single holdout is not prospective evidence; do not tune on its results. No GitHub upload or deployment performed.

---

## Legacy browser workbench (unchanged)

**Systematic investing & cross-sectional factor research**

An independent research prototype for evaluating lagged momentum, low-volatility, short-term reversal and an equal-rank composite on a monthly return panel. The Python reference implementation and offline browser workbench use equivalent algorithms and are cross-checked by regression tests.

![Actual browser screenshot; synthetic data](docs/screenshots/overview.png)

[Signal quality](docs/screenshots/signal-quality.png) · [Strategy comparison](docs/screenshots/comparison.png) · [Mobile view](docs/screenshots/mobile.png)

## Workbench redesign

The redesigned workspace removes the persistent configuration sidebar. Select one of four signals to update historical growth, drawdown, benchmark and signal-quality panels. Compare all signals at identical settings. Data imports and settings are separate dialogs, with explicit apply/cancel. Chart supports mouse and touch inspection. Imports remain local to the session; default data remain synthetic, not market history. Direct official dataset download links are provided; automatic data ingestion is not implemented. The numerical engine is unchanged.

Desktop Chromium and 390/820 px viewport smoke checks passed, including signal selection, chart switching, settings apply/cancel, CSV import, demo reset and no horizontal page overflow. Actual Safari/iPad device testing remains pending.

## Run

Open `web/index.html` in a modern desktop browser, or serve locally:

```bash
python -m http.server 8000 --directory web
```

Visit `http://localhost:8000`. The initial dataset is an explicitly labeled, seeded synthetic fixture, not market data. The workbench supports local CSV and original French CSV ZIP imports. If ZIP decompression is unsupported, extract its CSV first. No account, external API, or hosted computation is required.

## Reproduce Python research

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m alphalab --synthetic --start 2010-01
python -m alphalab --download size_value --start 2000-01 --signal momentum
python -m alphalab --zip /path/to/25_Portfolios_5x5_CSV.zip --start 2000-01
```

Data source: [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The downloader records the URL and raw ZIP SHA-256; first monthly value-weighted table only. The sample must have 72 consecutive completed months and no missing markers. Current environment cannot fetch external ZIP files; live-data ingestion has not been independently exercised against the official download, only a format fixture. No raw vendor data is bundled or redistributed. User-supplied CSVs require `date,asset1,...,assetN` and decimal simple total returns, unique names, 5–100 columns, consecutive months. Original French monthly tables use percentage units and are converted explicitly.

## Research methods

- Signal month t uses only information dated through t−1. Momentum compounds t−12 through t−2; low volatility ranks negative sample standard deviation over t−12 through t−1; reversal ranks negative t−1 return. Composite uses equal ranks. Ties are average-ranked, with stable column-order tie breaks for portfolio membership.
- Select top floor(N × fraction) equal weights. Optional 100/100 long–short is dollar neutral, not beta/sector neutral. Rebalance monthly. Reference is same-universe equal weight on identical dates.
- Net return = asset-weighted total returns + net cash/collateral return − traded-notional costs − modeled short borrow fee. Gross traded-notional turnover uses drifted pre-trade risky weights; includes initial entry, no forced final liquidation. Cash return defaults to zero (Python supports aligned RF array; browser currently zero only).
- CAGR, annualized sample volatility, excess Sharpe, drawdown from NAV including initial capital, annual gross turnover. No extrapolation of annualized returns as predictions.
- Spearman Rank IC each month, positive IC frequency, five rank-group arithmetic average next-month gross returns, fixed-rule comparative evaluation and cost sensitivity. Return spreads and research portfolios are not executable stocks.

## Verification and scope

17 local regression tests and Chromium-rendered smoke checks (tabs, long–short mode, French-format ZIP fixture, demo reset and mobile width), including eight browser/Python parity combinations, no current-month leakage, skip-month momentum, costs, gross/net exposures, missing inputs and French-format ingestion. The repository includes CI configuration for those tests. No claims of realized alpha, true point-in-time stock selection, or institutional production readiness. The browser compares fixed rules retrospectively; interactive selection consumes the holdout. Independent chronological model selection, Fama–French regression with HAC errors, factor decay, neutralization, firm-level fundamentals and point-in-time universe are planned next steps. French portfolio series can be revised and are preconstructed research series; their underlying implementation cost and publication delays are not modeled. Short availability, margin calls, funding spreads, tax, market impact and liquidity limits are not modeled. Synthetic data are for numerical and interface tests only.

## Structure

- `alphalab/engine.py`: canonical Python signals, portfolio accounting and evaluation.
- `alphalab/data.py`: local download/validation and provenance.
- `web/`: standalone interactive UI and parity-tested JavaScript implementation.
- `tests/`: Python and cross-runtime regression.
- `.github/workflows/regression.yml`: GitHub Actions workflow.

## Research V3 — historical exploratory extensions (UI unchanged)

[Research note](docs/research_v3.md) · [Observed comparison](results/real_v3_comparison.csv) · [Detailed metrics](results/real_v3_exploration.json)

V3 adds fixed-rule residual momentum, a membership buffer and lagged regime switching. The same already-viewed V2 historical test interval is explicitly exploratory; none of the six alpha regressions are significant. The actual historical mirror was analyzed in an independent numerical environment. Local Python real-data cross-verification remains pending due to DNS failure; 35 local tests pass on fixtures and numerical controls. No raw data are bundled. On a networked machine, `python -m alphalab.extensions_cli --download` retrieves the hash-pinned mirror and runs both the frozen V2 baseline and V3 comparison. The browser is still the legacy research demo and is not wired to the new engine.
