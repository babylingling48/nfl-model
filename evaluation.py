"""
Evaluation helpers.

With ~270 games a season, accuracy has a standard error of about 3 points, so a 1-point gain is noise.
Judge feature sets by LOG LOSS over many seasons and by PAIRED bootstrap differences on the same games.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EPS = 1e-4


def _clip(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def game_logloss(y, p):
    p = _clip(p)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def score(y, p):
    y, p = np.asarray(y, dtype=float), _clip(p)
    return {"n": len(y), "acc": float(np.mean((p >= 0.5) == (y == 1))),
            "logloss": float(game_logloss(y, p).mean()), "brier": float(np.mean((p - y) ** 2))}


def paired_bootstrap(y, p_a, p_b, n_boot=2000, seed=0):
    """
    Mean log-loss difference (A minus B) over the SAME games with a 95% bootstrap interval.
    Negative = A is better. If the interval contains 0 the difference is not distinguishable from noise.
    """
    d = game_logloss(y, p_a) - game_logloss(y, p_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "significant": bool(lo > 0 or hi < 0)}


def reliability_table(y, p, bins=10):
    """Predicted vs actual win rate by probability bin (a calibrated model sits on the diagonal)."""
    df = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": _clip(p)})
    df["bin"] = pd.cut(df["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    t = df.groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    return t[t["n"] > 0]


def platt_walk_forward(preds):
    """
    Adds `p_cal`: Platt scaling of each season's probabilities, learned ONLY on earlier seasons'
    predictions (no look-ahead). The first season stays uncalibrated.
    preds: DataFrame[season, y, p]
    """
    out = preds.copy()
    out["p"] = out["p"].astype(float)                 # models may return float32; calibrated values are float64
    out["p_cal"] = out["p"]
    seasons = sorted(out["season"].unique())
    for s in seasons[1:]:
        tr = out[out["season"] < s]
        if tr["y"].nunique() < 2 or len(tr) < 100:
            continue
        z = np.log(_clip(tr["p"]) / (1 - _clip(tr["p"]))).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, tr["y"].astype(int))
        m = out["season"] == s
        zt = np.log(_clip(out.loc[m, "p"]) / (1 - _clip(out.loc[m, "p"]))).reshape(-1, 1)
        out.loc[m, "p_cal"] = lr.predict_proba(zt)[:, 1]
    return out


def vegas_prob(games):
    """No-vig home win probability from the closing moneylines (the market benchmark to compare against)."""
    def am(o):
        o = pd.to_numeric(o, errors="coerce")
        return np.where(o < 0, -o / (-o + 100.0), 100.0 / (o + 100.0))
    ph, pa = am(games["home_moneyline"]), am(games["away_moneyline"])
    return pd.Series(ph / (ph + pa), index=games.index)


def paired_bootstrap_values(loss_a, loss_b, n_boot=2000, seed=0):
    """
    Paired bootstrap on ANY per-game loss (squared error, log loss, ...): mean(A) - mean(B) with a 95%
    interval over the same games. Negative = A better; if the interval contains 0 it is noise.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "significant": bool(lo > 0 or hi < 0), "n": int(len(d))}
