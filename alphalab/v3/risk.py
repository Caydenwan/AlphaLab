"""A Barra-style fundamental factor risk model, estimated month by month with no look-ahead.

Each month s the cross-section of next-month stock returns is regressed (weighted least squares, weights
sqrt(market cap)) on industry dummies and z-scored style exposures:

    r_i = sum_j X_ij f_j + u_i

giving factor returns f_s and specific returns u_s. A forecast made at month end t uses only regressions
whose returns were known by t (s <= t - 1):

* factor covariance F_t: exponentially weighted, half-life 24 months, at least 36 months of history;
* specific variance d_i: exponentially weighted squared residuals, half-life 24 months, shrunk halfway
  toward the cross-sectional median (Barra-style Bayesian shrinkage), median used when fewer than 12 obs.

Portfolio variance: (X'w)' F (X'w) + sum_i w_i^2 d_i.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HALFLIFE = 24
MIN_MONTHS = 36
VRA_HALFLIFE = 12          # volatility regime adjustment (v3.1)
VRA_MIN = 12

# Industry groups from SIC codes, approximately the Fama-French 12 definitions
_IND = [
    ('Energy', [(1300, 1399), (2900, 2999)]),
    ('Utilities', [(4900, 4949)]),
    ('Telecom', [(4800, 4899)]),
    ('Finance', [(6000, 6999)]),
    ('Healthcare', [(2830, 2836), (3840, 3851), (8000, 8099)]),
    ('Tech', [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)]),
    ('Chemicals', [(2800, 2829), (2840, 2899)]),
    ('Durables', [(2500, 2519), (3630, 3659), (3710, 3711), (3714, 3714), (3716, 3716), (3750, 3751), (3792, 3792), (3900, 3939), (3990, 3999)]),
    ('NonDurables', [(100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)]),
    ('Shops', [(5000, 5999), (7200, 7299), (7600, 7699)]),
    ('Manufacturing', [(2520, 2799), (3000, 3099), (3200, 3569), (3580, 3629), (3700, 3799), (3830, 3899)]),
]
INDUSTRIES = [n for n, _ in _IND] + ['Other']


def industry(sic) -> str:
    try:
        s = int(sic)
    except (TypeError, ValueError):
        return 'Other'
    for name, ranges in _IND:
        if any(a <= s <= b for a, b in ranges):
            return name
    return 'Other'


def ewma_weights(n: int, halflife: float = HALFLIFE) -> np.ndarray:
    w = 0.5 ** (np.arange(n - 1, -1, -1) / halflife)
    return w / w.sum()


def exposures(g: pd.DataFrame, styles: list[str]) -> pd.DataFrame:
    ind = pd.get_dummies(g['industry']).reindex(columns=INDUSTRIES, fill_value=0).astype(float)
    ind = ind.loc[:, ind.sum() > 0]
    X = pd.concat([ind, g[styles].fillna(0.0)], axis=1)
    X.index = g['ticker'].to_numpy()
    return X


def cross_section(g: pd.DataFrame, styles: list[str]):
    """One month's WLS regression. Returns (factor returns, residuals by ticker)."""
    g = g.dropna(subset=['fwd', 'mcap'])
    X = exposures(g, styles)
    y = g['fwd'].to_numpy()
    w = np.sqrt(g['mcap'].to_numpy())
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X.to_numpy() * sw[:, None], y * sw, rcond=None)
    u = y - X.to_numpy() @ beta
    return pd.Series(beta, index=X.columns), pd.Series(u, index=X.index)


@dataclass
class Forecast:
    X: pd.DataFrame          # exposures of today's universe
    F: pd.DataFrame          # factor covariance (monthly)
    d: pd.Series             # specific variance (monthly)

    def var(self, w: pd.Series) -> float:
        w = w.reindex(self.X.index).fillna(0.0)
        x = self.X.T @ w
        x = x.reindex(self.F.index).fillna(0.0)
        return float(x @ self.F @ x + (w ** 2 * self.d.reindex(w.index)).sum())


class RiskModel:
    def __init__(self, panel: pd.DataFrame, styles: list[str], vra: bool = False):
        self.styles = styles
        self.panel = panel
        self.vra = vra
        self._raw: dict = {}
        self.lambdas: dict = {}
        fr, res = {}, {}
        for t, g in panel.groupby('date'):
            if g['fwd'].notna().sum() < 50:
                continue
            f, u = cross_section(g, styles)
            fr[t], res[t] = f, u
        self.factor_returns = pd.DataFrame(fr).T.sort_index()
        self.residuals = pd.DataFrame(res).T.sort_index()

    def forecast(self, t: pd.Timestamp) -> Forecast | None:
        fc = self.raw_forecast(t)
        if fc is None or not self.vra:
            return fc
        lf, ls = self.vra_lambdas(t)
        self.lambdas[t] = (lf, ls)
        return Forecast(X=fc.X, F=fc.F * lf ** 2, d=fc.d * ls ** 2)

    def vra_lambdas(self, t: pd.Timestamp) -> tuple[float, float]:
        """Volatility regime adjustment: lambda^2 = EWMA of the model's own recent squared bias statistics.
        Uses months s < t whose realised returns (factor_returns / residuals at s) were known by t."""
        bf, bs = [], []
        for s in self.factor_returns.index[self.factor_returns.index < t]:
            b = self._bias(s)
            if b is not None:
                bf.append(b[0])
                bs.append(b[1])
        if len(bf) < VRA_MIN:
            return 1.0, 1.0
        w = ewma_weights(len(bf), VRA_HALFLIFE)
        bs_arr = np.array(bs)
        ws = np.where(np.isfinite(bs_arr), w, 0.0)
        lf = float(np.sqrt(np.dot(w, bf)))
        ls = float(np.sqrt(np.dot(ws, np.nan_to_num(bs_arr)) / ws.sum())) if ws.sum() > 0 else 1.0
        return lf, ls

    def _bias(self, s: pd.Timestamp):
        """(factor, specific) squared bias statistics of the raw forecast made at s, cached."""
        if not hasattr(self, '_bias_cache'):
            self._bias_cache = {}
            self._mcap = self.panel.pivot_table(index='date', columns='ticker', values='mcap', aggfunc='first')
        if s in self._bias_cache:
            return self._bias_cache[s]
        out = None
        fc = self.raw_forecast(s)
        if fc is not None:
            f = self.factor_returns.loc[s].reindex(fc.F.index)
            v = pd.Series(np.diag(fc.F.to_numpy()), index=fc.F.index)
            ok = (v > 1e-12) & f.notna()
            if ok.sum():
                u = self.residuals.loc[s].reindex(fc.X.index)
                mc = self._mcap.loc[s].reindex(fc.X.index)
                m = u.notna() & mc.notna() & (fc.d > 0)
                out = (float(((f[ok] ** 2) / v[ok]).mean()),
                       float(np.average(u[m] ** 2 / fc.d[m], weights=mc[m])) if m.sum() else np.nan)
        self._bias_cache[s] = out
        return out

    def raw_forecast(self, t: pd.Timestamp) -> Forecast | None:
        if t not in self._raw:
            self._raw[t] = self._forecast(t)
        return self._raw[t]

    def _forecast(self, t: pd.Timestamp) -> Forecast | None:
        g = self.panel[self.panel.date == t].dropna(subset=['mcap'])
        hist_f = self.factor_returns.loc[:t].iloc[:-1]       # returns of month t are not known at t
        if len(hist_f) < MIN_MONTHS or g.empty:
            return None
        hist_f = hist_f.fillna(0.0)
        w = ewma_weights(len(hist_f))
        demeaned = hist_f - (hist_f.T @ w)
        F = (demeaned.T * w) @ demeaned
        X = exposures(g, self.styles)
        F = F.reindex(index=X.columns, columns=X.columns).fillna(0.0)
        hist_u = self.residuals.loc[:t].iloc[:-1].reindex(columns=X.index)
        wu = ewma_weights(len(hist_u))
        sq = hist_u ** 2
        obs = sq.notna().sum()
        num = (sq.fillna(0.0).T * wu).T.sum()
        den = (sq.notna().astype(float).T * wu).T.sum()
        d_raw = num / den.replace(0, np.nan)
        med = float(d_raw[obs >= 12].median()) if (obs >= 12).any() else float(np.nanmedian(d_raw))
        d = np.where(obs >= 12, 0.5 * d_raw + 0.5 * med, med)
        return Forecast(X=X, F=F, d=pd.Series(d, index=X.index).fillna(med))
