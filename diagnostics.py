"""
Diagnostics (read-only: these never create model features).

ol_hypothesis_check: does offensive-line experience / cohesion actually predict less pressure and a longer
time to throw, once you control for how the team had been doing before? The regression's dependent variable is
the CURRENT game's outcome, which is fine for a diagnostic. It is never used as a feature.
"""
import numpy as np
import pandas as pd

OL_FEATURES = ["ol_pair_mean", "ol_unit_streak", "ol_mean_exp", "ol_n_rookie", "ol_n_inexp"]
OUTCOMES = ("pressure_rate_allowed", "avg_time_to_throw")


def ols(y, X, names):
    """Plain least squares with classical standard errors. Returns a DataFrame of coef / se / t."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    cov = (resid @ resid / dof) * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    return pd.DataFrame({"coef": beta, "se": se, "t": beta / np.where(se > 0, se, np.nan)}, index=names)


def ol_hypothesis_check(tg, verbose=True):
    """
    For each outcome, regress it on the team's own prior (recency-weighted) level plus OL experience and
    cohesion features. A |t| above ~2 means the feature explains pressure/time-to-throw beyond the team's history.
    Returns {outcome: coefficient table}.
    """
    results = {}
    for outcome in OUTCOMES:
        ctrl = f"{outcome}_rw"
        need = [outcome, ctrl] + OL_FEATURES
        if not all(c in tg.columns for c in need):
            continue
        d = tg[need].dropna()
        if len(d) < 300:
            continue
        X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in [ctrl] + OL_FEATURES])
        table = ols(d[outcome], X, ["intercept", ctrl] + OL_FEATURES)
        results[outcome] = table
        if verbose:
            print(f"\nOL hypothesis check: {outcome} (n = {len(d)})")
            print(table.round(4).to_string())
    if verbose and not results:
        print("\n[diagnostics] OL hypothesis check skipped (needs player-level pressure/time-to-throw + OL features).")
    return results
