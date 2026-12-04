"""
The JOINT distribution of (home points, away points) on an exact integer grid 0..65 x 0..65.

  marginals  each team's points ~ negative binomial around its market-implied mean, times a learned weight per
             points value (extra mass on 0, 3, 6, 7, 10, 13, 14, 17, 20, 21, ... the scoring denominations),
             shared by both teams and ridge-penalised toward 0.
             implied means:  home = (total + spread) / 2,   away = (total - spread) / 2   (nflverse spread > 0: home favoured)
  copula     links the two marginals. 'independence', 'gaussian', 't' (heavier joint tails), or the closed-form
             'frank' (either sign, no tail dependence), 'clayton' / 'gumbel' (lower / upper tail dependence; set
             survival=True to flip the tail). A vine copula is just ONE bivariate copula in two dimensions, so these
             families are the full menu until we model 3+ quantities together.

Scores are integers, so a copula is not uniquely determined by ranks. Cell probabilities are therefore exact
rectangle probabilities:  P(H=i, A=j) = C(F_H(i),F_A(j)) - C(F_H(i-1),F_A(j)) - C(F_H(i),F_A(j-1)) + C(F_H(i-1),F_A(j-1)).
Gaussian/t rectangles are integrated numerically through the copula's conditional ("h") function.

Estimation is inference-functions-for-margins: fit the marginals first, then the copula parameter by maximum
likelihood on the exact cell probabilities of the games that happened. Everything is fit on TRAIN rows only.

From the grid you get margin and total distributions (diagonals), team totals, and ANY combined event with the
dependence between the two scores built in (see event_prob).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln, logsumexp, ndtr, ndtri, stdtr, stdtrit

S = 66                                             # points 0..65 (a score above 65 is counted as 65)
PTS = np.arange(S)
GL_X, GL_W = np.polynomial.legendre.leggauss(8)    # Gauss-Legendre nodes/weights on [-1, 1]
FAMILIES = ("independence", "gaussian", "t", "frank", "clayton", "gumbel")


# ----------------------------------------------------------------------------- marginals
def nb_logpmf(mean, r):
    """(n, S) log pmf of a negative binomial with the given means and dispersion r (variance = m + m^2 / r)."""
    m = np.clip(np.asarray(mean, float), 3.0, 60.0)[:, None]
    k = PTS[None, :]
    return gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(r / (r + m)) + k * np.log(m / (r + m))


def marginal_pmf(mean, r, theta=None):
    lp = nb_logpmf(mean, r)
    if theta is not None:
        lp = lp + theta[None, :]
    return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))


def fit_dispersion(mh, ma, h, a, theta):
    def nll(logr):
        r = np.exp(logr)
        Ph, Pa = marginal_pmf(mh, r, theta), marginal_pmf(ma, r, theta)
        return -(np.log(np.maximum(Ph[np.arange(len(h)), h], 1e-300)).sum() + np.log(np.maximum(Pa[np.arange(len(a)), a], 1e-300)).sum())
    return float(np.exp(minimize_scalar(nll, bounds=(np.log(1.0), np.log(300.0)), method="bounded").x))


def fit_points_tilt(mh, ma, h, a, r, l2=3.0):
    """One weight per points value, shared by home and away, maximising the marginal likelihood (ridge toward 0)."""
    n = len(h)
    obs = np.bincount(h, minlength=S) + np.bincount(a, minlength=S)
    lh, la = nb_logpmf(mh, r), nb_logpmf(ma, r)

    def f(theta):
        Ph = np.exp(lh + theta - logsumexp(lh + theta, axis=1, keepdims=True))
        Pa = np.exp(la + theta - logsumexp(la + theta, axis=1, keepdims=True))
        ll = np.log(np.maximum(Ph[np.arange(n), h], 1e-300)).sum() + np.log(np.maximum(Pa[np.arange(n), a], 1e-300)).sum()
        grad = -(obs - Ph.sum(axis=0) - Pa.sum(axis=0)) + 2 * l2 * theta
        return -ll + l2 * np.sum(theta ** 2), grad
    return minimize(f, np.zeros(S), jac=True, method="L-BFGS-B").x


# ----------------------------------------------------------------------------- copulas
def _arch_cdf(u, v, family, theta):
    """Closed-form Archimedean copula CDFs; broadcast over arrays."""
    with np.errstate(all="ignore"):
        if family == "frank":
            if abs(theta) < 1e-8:
                return u * v
            return -np.log1p(np.expm1(-theta * u) * np.expm1(-theta * v) / np.expm1(-theta)) / theta
        if family == "clayton":
            c = (u ** -theta + v ** -theta - 1.0) ** (-1.0 / theta)
            return np.where((u > 0) & (v > 0), c, 0.0)
        if family == "gumbel":
            return np.exp(-((-np.log(u)) ** theta + (-np.log(v)) ** theta) ** (1.0 / theta))
    raise ValueError(family)


def copula_cdf(u, v, cop):
    """C(u, v) for the closed-form families (with optional survival flip)."""
    fam, th = cop["family"], cop["theta"]
    if fam == "independence":
        return u * v
    if cop.get("survival"):
        return u + v - 1.0 + _arch_cdf(1.0 - u, 1.0 - v, fam, th)
    return _arch_cdf(u, v, fam, th)


def _h(w, v, family, rho, nu):
    """Conditional CDF  P(V <= v | U = w)  of the Gaussian or t copula (the 'h-function')."""
    if family == "gaussian":
        return ndtr((ndtri(v) - rho * ndtri(w)) / np.sqrt(1.0 - rho ** 2))
    x, y = stdtrit(nu, w), stdtrit(nu, v)
    return stdtr(nu + 1.0, (y - rho * x) / np.sqrt((nu + x * x) * (1.0 - rho ** 2) / (nu + 1.0)))


def cell_probs(cdfH, cdfA, h, a, cop):
    """Exact probability of the OBSERVED cell (h, a) for every game: used for maximum likelihood."""
    n = len(h)
    idx = np.arange(n)
    u1, v1 = cdfH[idx, h], cdfA[idx, a]
    u0 = np.where(h > 0, cdfH[idx, np.maximum(h - 1, 0)], 0.0)
    v0 = np.where(a > 0, cdfA[idx, np.maximum(a - 1, 0)], 0.0)
    fam = cop["family"]
    if fam in ("gaussian", "t"):
        w = u0[:, None] + (u1 - u0)[:, None] * (GL_X[None, :] + 1.0) / 2.0          # nodes inside the home bin
        wt = (u1 - u0)[:, None] * GL_W[None, :] / 2.0
        d = _h(w, v1[:, None], fam, cop["rho"], cop.get("nu", 0)) - _h(w, v0[:, None], fam, cop["rho"], cop.get("nu", 0))
        return np.maximum((wt * d).sum(axis=1), 0.0)
    return np.maximum(copula_cdf(u1, v1, cop) - copula_cdf(u0, v1, cop) - copula_cdf(u1, v0, cop) + copula_cdf(u0, v0, cop), 0.0)


def copula_joint(PH, PA, cop):
    """(n, S, S) joint pmf from the two marginal pmfs and a copula."""
    n = PH.shape[0]
    cH = np.hstack([np.zeros((n, 1)), np.clip(np.cumsum(PH, axis=1), 0, 1)])
    cA = np.hstack([np.zeros((n, 1)), np.clip(np.cumsum(PA, axis=1), 0, 1)])
    cH[:, -1] = cA[:, -1] = 1.0
    fam = cop["family"]
    if fam == "independence":
        J = PH[:, :, None] * PA[:, None, :]
    elif fam in ("gaussian", "t"):
        J = np.empty((n, S, S))
        rho, nu = cop["rho"], cop.get("nu", 0)
        for g in range(n):
            u0, u1 = cH[g, :-1], cH[g, 1:]
            w = u0[:, None] + (u1 - u0)[:, None] * (GL_X[None, :] + 1.0) / 2.0        # (S, 8)
            wt = (u1 - u0)[:, None] * GL_W[None, :] / 2.0
            hm = _h(w.reshape(-1, 1), cA[g][None, :], fam, rho, nu).reshape(S, len(GL_X), S + 1)
            Sm = (wt[:, :, None] * hm).sum(axis=1)                                     # (S, S+1): C(u_i, v_j) - C(u_{i-1}, v_j)
            J[g] = np.diff(Sm, axis=1)
    else:
        C = copula_cdf(cH[:, :, None], cA[:, None, :], cop)
        J = C[:, 1:, 1:] - C[:, :-1, 1:] - C[:, 1:, :-1] + C[:, :-1, :-1]
    J = np.maximum(J, 0.0)
    return J / J.sum(axis=(1, 2), keepdims=True)


def fit_copula(cdfH, cdfA, h, a, family, survival=False, nu_grid=(3, 5, 8, 15, 40)):
    """Maximum-likelihood dependence parameter(s). Returns (cop dict, log-likelihood)."""
    if family == "independence":
        cop = {"family": "independence", "theta": 0.0}
        return cop, float(np.log(np.maximum(cell_probs(cdfH, cdfA, h, a, cop), 1e-300)).sum())

    def ll(cop):
        return np.log(np.maximum(cell_probs(cdfH, cdfA, h, a, cop), 1e-300)).sum()

    if family == "gaussian":
        res = minimize_scalar(lambda r: -ll({"family": "gaussian", "rho": r}), bounds=(-0.9, 0.9), method="bounded")
        return {"family": "gaussian", "rho": float(res.x)}, float(-res.fun)
    if family == "t":
        best = None
        for nu in nu_grid:
            res = minimize_scalar(lambda r: -ll({"family": "t", "rho": r, "nu": float(nu)}), bounds=(-0.9, 0.9), method="bounded")
            if best is None or -res.fun > best[1]:
                best = ({"family": "t", "rho": float(res.x), "nu": float(nu)}, float(-res.fun))
        return best
    bounds = {"frank": (-20.0, 20.0), "clayton": (0.01, 12.0), "gumbel": (1.0, 12.0)}[family]
    res = minimize_scalar(lambda t: -ll({"family": family, "theta": t, "survival": survival}), bounds=bounds, method="bounded")
    return {"family": family, "theta": float(res.x), "survival": survival}, float(-res.fun)


# ----------------------------------------------------------------------------- the model
class JointScoreModel:
    """Fit on a DataFrame with home_pts, away_pts, spread_line, total_line (+ optional per-team mean shift columns)."""

    def __init__(self, copula="gaussian", survival=False, tilt=True, l2_theta=3.0, shift_home=None, shift_away=None):
        assert copula in FAMILIES
        self.copula, self.survival, self.tilt, self.l2_theta = copula, survival, tilt, l2_theta
        self.shift_home, self.shift_away = shift_home, shift_away

    def _means(self, d):
        s, t = d["spread_line"].to_numpy(float), d["total_line"].to_numpy(float)
        mh, ma = (t + s) / 2.0, (t - s) / 2.0
        if self.shift_home:
            mh = mh + d[self.shift_home].to_numpy(float)
        if self.shift_away:
            ma = ma + d[self.shift_away].to_numpy(float)
        return mh, ma

    def _marginals(self, d):
        mh, ma = self._means(d)
        return marginal_pmf(mh, self.r_, self.theta_), marginal_pmf(ma, self.r_, self.theta_)

    @staticmethod
    def _scores(d):
        h = np.clip(np.round(d["home_pts"].to_numpy(float)), 0, S - 1).astype(int)
        a = np.clip(np.round(d["away_pts"].to_numpy(float)), 0, S - 1).astype(int)
        return h, a

    def fit(self, df):
        d = df.dropna(subset=["home_pts", "away_pts", "spread_line", "total_line"])
        h, a = self._scores(d)
        mh, ma = self._means(d)
        r, theta = 7.0, np.zeros(S)
        for _ in range(2):
            r = fit_dispersion(mh, ma, h, a, theta)
            if self.tilt:
                theta = fit_points_tilt(mh, ma, h, a, r, self.l2_theta)
        self.r_, self.theta_ = r, theta
        PH, PA = self._marginals(d)
        cH, cA = np.clip(np.cumsum(PH, axis=1), 0, 1), np.clip(np.cumsum(PA, axis=1), 0, 1)
        self.cop_, self.loglik_ = fit_copula(cH, cA, h, a, self.copula, self.survival)
        return self

    def joint(self, df):
        PH, PA = self._marginals(df)
        return copula_joint(PH, PA, self.cop_)


# ----------------------------------------------------------------------------- distributions and events from the grid
def margin_pmf(J):
    """(support, P): margin = home - away from the diagonals of the grid."""
    support = np.arange(-(S - 1), S)
    P = np.stack([J.diagonal(offset=-m, axis1=1, axis2=2).sum(axis=-1) for m in support], axis=1)
    return support, P


def total_pmf(J):
    """(support, P): total = home + away from the anti-diagonals."""
    support = np.arange(0, 2 * S - 1)
    Jf = J[:, :, ::-1]
    P = np.stack([Jf.diagonal(offset=S - 1 - t, axis1=1, axis2=2).sum(axis=-1) for t in support], axis=1)
    return support, P


def event_prob(J, margin_gt=None, margin_lt=None, total_gt=None, total_lt=None,
               home_ge=None, home_le=None, away_ge=None, away_le=None):
    """
    Probability of the AND of any set of conditions, per game, with the dependence between the two scores
    included. Thresholds may be scalars or per-game arrays. Examples:
        home covers -3.5 and the game goes over 44.5:   event_prob(J, margin_gt=3.5, total_gt=44.5)
        both teams score 24+:                           event_prob(J, home_ge=24, away_ge=24)
    """
    n = J.shape[0]
    H, A = PTS[:, None], PTS[None, :]
    M, T = H - A, H + A

    def b(x):
        x = np.asarray(x, float)
        return x.reshape(-1, 1, 1) if x.ndim else x

    mask = np.ones((n, S, S), dtype=bool)
    if margin_gt is not None: mask &= M[None] > b(margin_gt)
    if margin_lt is not None: mask &= M[None] < b(margin_lt)
    if total_gt is not None: mask &= T[None] > b(total_gt)
    if total_lt is not None: mask &= T[None] < b(total_lt)
    if home_ge is not None: mask &= H[None] >= b(home_ge)
    if home_le is not None: mask &= H[None] <= b(home_le)
    if away_ge is not None: mask &= A[None] >= b(away_ge)
    if away_le is not None: mask &= A[None] <= b(away_le)
    return (J * mask).sum(axis=(1, 2))


def event_calibration(J, home, away, events):
    """
    events: {name: (kwargs for event_prob, observed(home, away) -> bool array)}.
    Returns predicted mean probability, observed frequency and z for each event (|z| > 3 = mis-calibrated).
    """
    home, away = np.asarray(home, float), np.asarray(away, float)
    rows = []
    for name, (kw, obs_fn) in events.items():
        p = event_prob(J, **kw)
        o = obs_fn(home, away).astype(float)
        se = np.sqrt((p * (1 - p)).sum()) / len(p)
        rows.append(dict(event=name, predicted=p.mean(), observed=o.mean(), z=(o.mean() - p.mean()) / se if se > 0 else np.nan))
    return pd.DataFrame(rows).set_index("event")


# ----------------------------------------------------------------------------- walk-forward
def walk_forward_joint(df, make_model, seasons, train_from, keep_joint=False):
    """
    Each test season is predicted by a model fit on EARLIER seasons only. Returns per-game log probabilities of
    the exact (home, away) score, of the margin and of the total implied by the joint grid.
    """
    d = df.dropna(subset=["home_pts", "away_pts", "spread_line", "total_line"])
    rows, grids = [], []
    for s in seasons:
        tr, te = d[(d["season"] >= train_from) & (d["season"] < s)], d[d["season"] == s]
        if tr.empty or te.empty:
            continue
        m = make_model().fit(tr)
        J = m.joint(te)
        h, a = JointScoreModel._scores(te)
        ms, MP = margin_pmf(J)
        ts, TP = total_pmf(J)
        n = np.arange(len(te))
        rows.append(pd.DataFrame({
            "season": s, "game_id": te["game_id"].to_numpy(), "home": h, "away": a,
            "logp_joint": np.log(np.maximum(J[n, h, a], 1e-12)),
            "logp_margin": np.log(np.maximum(MP[n, (h - a) - ms[0]], 1e-12)),
            "logp_total": np.log(np.maximum(TP[n, (h + a) - ts[0]], 1e-12)),
            "param": m.cop_.get("rho", m.cop_.get("theta", np.nan))}))
        if keep_joint:
            grids.append(J)
    out = pd.concat(rows, ignore_index=True)
    return (out, np.concatenate(grids)) if keep_joint else out
