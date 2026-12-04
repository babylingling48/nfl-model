"""
Stages 3-4: the DISTRIBUTION of the margin (and total) around the market line.

Why centre on the line?  If the main line is efficient, the line IS the best estimate of the mean. Alternate
lines can still be mispriced, because they depend on the SHAPE around that mean: how spread out the game is, how
much probability piles up on key numbers (3, 6, 7, 10, 14) and how fat the tails are. That is what is modelled here.

  P(margin = m) is proportional to  exp( kernel((m - centre) / scale) + theta[|m|] )   for integer m in -60..60

  centre  market line (+ an optional model shift, e.g. the stage-2 predicted miss)
  scale   game-specific, log-linear in pre-game features (total line, |spread|, weather, dome, ...), fitted by
          maximum likelihood with a ridge penalty
  kernel  normal, or Student-t (nu) for fatter tails
  theta   free weight per |margin| (the key-number lumps), ridge-penalised toward 0, shared across all games:
          pooling is what lets us estimate "how much extra mass sits on 3" from ~4,500 games

Totals use the same machinery without the tilt (lumps are much weaker for totals).
Everything is fit on TRAIN rows only; see walk_forward_dist for the season-by-season protocol.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

MAX_M = 60
MARGIN_SUPPORT = np.arange(-MAX_M, MAX_M + 1)
TOTAL_SUPPORT = np.arange(0, 111)
ABS_MAX = 40                                   # tilt parameters for |m| = 0..40; beyond that theta is fixed at 0


# ----------------------------------------------------------------------------- scale model (heteroscedastic MLE)
def fit_scale(X, miss, l2=5.0):
    """
    log sigma_i = b0 + X_i . w, maximising the normal likelihood of `miss` with a ridge penalty on w.
    X: (n, d) standardised features (d may be 0 -> constant scale). Returns (b0, w).
    """
    X = np.asarray(X, float).reshape(len(miss), -1)
    miss = np.asarray(miss, float)
    d = X.shape[1]

    def f(p):
        eta = p[0] + X @ p[1:]
        s2 = np.exp(2 * eta)
        nll = np.sum(eta + miss ** 2 / (2 * s2)) + l2 * np.sum(p[1:] ** 2)
        g = 1.0 - miss ** 2 / s2
        return nll, np.concatenate([[g.sum()], X.T @ g + 2 * l2 * p[1:]])

    x0 = np.concatenate([[np.log(max(miss.std(), 1e-3))], np.zeros(d)])
    res = minimize(f, x0, jac=True, method="L-BFGS-B")
    return float(res.x[0]), res.x[1:]


# ----------------------------------------------------------------------------- the discrete distribution
def log_kernel(support, centre, sigma, kernel="normal", nu=8.0):
    """(n, S) matrix of log-kernel values. sigma is the standard deviation; the t kernel is rescaled to match it."""
    z = (support[None, :] - centre[:, None]) / sigma[:, None]
    if kernel == "normal":
        return -0.5 * z ** 2
    s = np.sqrt((nu - 2.0) / nu)                                   # t scale that gives variance sigma^2
    return -0.5 * (nu + 1.0) * np.log1p((z / s) ** 2 / nu)


def tilt_index(support):
    return np.minimum(np.abs(support), ABS_MAX + 1)                # index ABS_MAX+1 is the fixed-zero dummy


def pmf_from(logk, theta, support):
    th = np.append(theta, 0.0)[tilt_index(support)] if theta is not None else 0.0
    lp = logk + th
    return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))


def fit_tilt(logk, actual_idx, support, l2=3.0):
    """Maximise sum_i log p_i(actual_i) - l2 * ||theta||^2 over theta (one weight per |margin|)."""
    n = len(actual_idx)
    ti = tilt_index(support)
    A = np.zeros((len(support), ABS_MAX + 1))
    ok = ti <= ABS_MAX
    A[np.where(ok)[0], ti[ok]] = 1.0
    obs = A[actual_idx].sum(axis=0)

    def f(theta):
        P = pmf_from(logk, theta, support)
        ll = np.log(np.maximum(P[np.arange(n), actual_idx], 1e-300)).sum()
        grad = -(obs - (P @ A).sum(axis=0)) + 2 * l2 * theta
        return -ll + l2 * np.sum(theta ** 2), grad

    res = minimize(f, np.zeros(ABS_MAX + 1), jac=True, method="L-BFGS-B")
    return res.x


class DistributionModel:
    """
    kind='margin': actual = home - away points, line = spread_line, support -60..60, optional key-number tilt.
    kind='total' : actual = home + away points, line = total_line, support 0..110, no tilt.
    scale_cols: pre-game columns that drive the game-specific spread. shift_col: optional per-game shift of the centre.
    """

    def __init__(self, kind="margin", kernel="normal", nu=8.0, tilt=False, scale_cols=(), l2_scale=5.0,
                 l2_theta=3.0, shift_col=None):
        assert kind in ("margin", "total") and kernel in ("normal", "t")
        self.kind, self.kernel, self.nu, self.tilt = kind, kernel, nu, tilt and kind == "margin"
        self.scale_cols, self.l2_scale, self.l2_theta, self.shift_col = list(scale_cols), l2_scale, l2_theta, shift_col
        self.line_col = "spread_line" if kind == "margin" else "total_line"
        self.support = MARGIN_SUPPORT if kind == "margin" else TOTAL_SUPPORT

    def _centre(self, df):
        c = df[self.line_col].to_numpy(float)
        return c + (df[self.shift_col].to_numpy(float) if self.shift_col else 0.0)

    def _X(self, df):
        if not self.scale_cols:
            return np.zeros((len(df), 0))
        X = df[self.scale_cols].to_numpy(float)
        X = np.where(np.isnan(X), self.mu_, X)
        return (X - self.mu_) / self.sd_

    def _sigma(self, df):
        return np.exp(self.b0_ + self._X(df) @ self.w_)

    def fit(self, df):
        d = df[df[self.kind].notna() & df[self.line_col].notna()]
        if self.scale_cols:
            Xr = d[self.scale_cols].to_numpy(float)
            self.mu_ = np.nanmean(Xr, axis=0)
            self.sd_ = np.where(np.nanstd(Xr, axis=0) > 1e-9, np.nanstd(Xr, axis=0), 1.0)
        centre = self._centre(d)
        actual = d[self.kind].to_numpy(float)
        self.b0_, self.w_ = fit_scale(self._X(d), actual - centre, self.l2_scale)
        self.theta_ = None
        if self.tilt:
            logk = log_kernel(self.support, centre, self._sigma(d), self.kernel, self.nu)
            idx = np.clip(np.round(actual).astype(int) - self.support[0], 0, len(self.support) - 1)
            self.theta_ = fit_tilt(logk, idx, self.support, self.l2_theta)
        return self

    def pmf(self, df):
        """(support, P) with P of shape (n_games, len(support)); each row sums to 1."""
        logk = log_kernel(self.support, self._centre(df), self._sigma(df), self.kernel, self.nu)
        return self.support, pmf_from(logk, self.theta_, self.support)


def log_score(P, support, actual):
    """Per-game log probability the model gave to the integer outcome that happened."""
    idx = np.clip(np.round(np.asarray(actual, float)).astype(int) - support[0], 0, len(support) - 1)
    return np.log(np.maximum(P[np.arange(len(idx)), idx], 1e-12))


# ----------------------------------------------------------------------------- walk-forward
def walk_forward_dist(df, make_model, seasons, train_from, kind="margin"):
    """
    For each test season, fit on EARLIER seasons only and return per-game rows:
    [season, game_id, actual, line, logp] plus the stacked pmf matrix for the same rows (same order).
    """
    line_col = "spread_line" if kind == "margin" else "total_line"
    d = df[df[kind].notna() & df[line_col].notna()]
    rows, mats, support = [], [], None
    for s in seasons:
        tr = d[(d["season"] >= train_from) & (d["season"] < s)]
        te = d[d["season"] == s]
        if tr.empty or te.empty:
            continue
        m = make_model().fit(tr)
        support, P = m.pmf(te)
        rows.append(pd.DataFrame({"season": s, "game_id": te["game_id"].to_numpy(), "actual": te[kind].to_numpy(float),
                                  "line": te[line_col].to_numpy(float), "logp": log_score(P, support, te[kind])}))
        mats.append(P)
    return pd.concat(rows, ignore_index=True), np.vstack(mats), support
