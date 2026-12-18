"""Factor evaluation: rank IC, Newey-West t-statistics, quintile spreads, decay, subperiods."""
from __future__ import annotations

import numpy as np
import pandas as pd


def nw_t(x: np.ndarray, lags: int = 6) -> float:
    """t-statistic of the mean with a Newey-West (Bartlett) long-run variance."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < lags + 5:
        return np.nan
    e = x - x.mean()
    lrv = e @ e / n
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(lrv / n))


def rank_ic(panel: pd.DataFrame, factor: str, target: str = 'fwd') -> pd.Series:
    def one(g):
        g = g[[factor, target]].dropna()
        if len(g) < 30:
            return np.nan
        return g[factor].rank().corr(g[target].rank())
    return panel.groupby('date').apply(one, include_groups=False)


def quintiles(panel: pd.DataFrame, factor: str, target: str = 'fwd', q: int = 5) -> pd.DataFrame:
    """Equal-weighted next-month return of each quintile, by month (Q5 = highest score)."""
    def one(g):
        g = g[[factor, target]].dropna()
        if len(g) < 50:
            return pd.Series(np.nan, index=range(1, q + 1))
        b = pd.qcut(g[factor].rank(method='first'), q, labels=range(1, q + 1))
        return g.groupby(b, observed=True)[target].mean()
    return panel.groupby('date').apply(one, include_groups=False)


def summary(ic: pd.Series, qr: pd.DataFrame) -> dict:
    ic = ic.dropna()
    spread = (qr[5] - qr[1]).dropna()
    mono = qr.mean().is_monotonic_increasing
    return {'months': int(len(ic)), 'mean_ic': float(ic.mean()), 'ic_std': float(ic.std()),
            'icir': float(ic.mean() / ic.std()), 't_nw': nw_t(ic.to_numpy()), 'share_positive': float((ic > 0).mean()),
            'q_means': {int(k): float(v) for k, v in qr.mean().items()},
            'q_sharpe': {int(k): float(qr[k].mean() / qr[k].std() * np.sqrt(12)) for k in qr.columns},
            'q_vol': {int(k): float(qr[k].std() * np.sqrt(12)) for k in qr.columns}, 'spread_mean': float(spread.mean()),
            'spread_ann': float(spread.mean() * 12), 'spread_t_nw': nw_t(spread.to_numpy()), 'monotonic': bool(mono)}


def forward_k(panel: pd.DataFrame, px_month: pd.DataFrame, k: int) -> pd.Series:
    """Return from month t to t+k for each panel row (for IC decay)."""
    r = px_month.shift(-k) / px_month - 1
    s = r.stack()
    s.index.names = ['date', 'ticker']
    return panel.set_index(['date', 'ticker']).index.map(s.to_dict().get)
