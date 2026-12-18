"""Benchmark-relative portfolio construction (the way an institutional quant equity fund does it).

Each month: maximise expected active return minus trading costs, long only, fully invested, subject to
* forecast tracking error (active risk) <= TE_TARGET a year, using the factor risk model,
* active weight per stock within +/- MAX_ACTIVE,
* active weight per industry within +/- MAX_IND_ACTIVE.

Expected active return follows Grinold's rule alpha_i = IC * omega_i * z_i (omega_i = specific volatility).
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

from .risk import Forecast

TE_TARGET = 0.03
MAX_ACTIVE = 0.02
MAX_IND_ACTIVE = 0.03
COST = 0.0010              # per dollar traded, one way
IC = 0.02


def solve(z: pd.Series, bench: pd.Series, fc: Forecast, prev: pd.Series, industries: pd.Series,
          te: float = TE_TARGET, neutral: dict[str, float] | None = None) -> pd.Series:
    """neutral: style name -> bound on the active exposure (v3.1 keeps styles outside the alpha within 0.10)."""
    names = fc.X.index
    z = z.reindex(names).fillna(0.0)
    b = bench.reindex(names).fillna(0.0).to_numpy()
    b = b / b.sum()
    w0 = prev.reindex(names).fillna(0.0).to_numpy()
    omega = np.sqrt(fc.d.reindex(names).to_numpy())
    alpha = IC * omega * z.to_numpy()
    X = fc.X.to_numpy()
    F = fc.F.to_numpy()
    F = 0.5 * (F + F.T) + 1e-12 * np.eye(len(F))
    L = np.linalg.cholesky(F)
    sd = np.sqrt(fc.d.reindex(names).to_numpy())
    w = cp.Variable(len(names))
    a = w - b
    risk = cp.sum_squares(L.T @ (X.T @ a)) + cp.sum_squares(cp.multiply(sd, a))
    ind = pd.get_dummies(industries.reindex(names).fillna('Other')).astype(float).to_numpy()
    cons = [w >= 0, cp.sum(w) == 1, cp.abs(a) <= MAX_ACTIVE, cp.abs(ind.T @ a) <= MAX_IND_ACTIVE,
            risk <= te ** 2 / 12]
    for k, bound in (neutral or {}).items():
        if k in fc.X.columns:
            cons.append(cp.abs(fc.X[k].to_numpy() @ a) <= bound)
    obj = cp.Maximize(alpha @ w - COST * cp.norm1(w - w0))
    prob = cp.Problem(obj, cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve(solver=cp.SCS)
    if w.value is None:
        return pd.Series(b, index=names)
    out = np.clip(w.value, 0, None)
    return pd.Series(out / out.sum(), index=names)
