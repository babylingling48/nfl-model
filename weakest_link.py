"""
Stage 1: weakest-link and matchup features.

Football offenses and defenses behave more like a series circuit than an average: a broken pass-protection
unit can sink a good QB and good receivers. An average of ratings hides that; a MIN keeps it. So for each team
we build 'unit scores' and expose their mean, their weakest value (min), and a soft-min, so the model can tell
whether the weakest unit adds information beyond the average (the ablation in nfl_tabfm_v3.py checks exactly that).

Leak-safety: every input is already a prior-games-only value (rolled stats, play-level ratings as of the day
before, QB prior rating, this week's injury report). Standardising each input across all teams in the SAME
(season, week) only mixes in other teams' prior-only values, so nothing from the game itself can enter.

The component WEIGHTS below are judgement calls, not fitted values. TabFM also receives the raw components,
so it can correct a poor weighting; treat them as a starting point to ablate.
"""
import warnings

import numpy as np
import pandas as pd

# unit -> [(component column base name, sign, weight)]; `_h` / `_a` are appended per side.
# sign +1: higher is better for the unit; -1: higher is worse. miss_* are weighted starters out (injury report).
UNITS = {
    "off": {
        "pass_pro":  [("pl_sack_off", -1, 1.0), ("pressure_rate_allowed_rw", -1, 1.0),
                      ("off_sack_rate_rw", -1, 0.5), ("miss_OL", -1, 0.5)],
        "qb":        [("qb_epa_prior", +1, 1.0)],
        "receivers": [("wr_separation_rw", +1, 1.0), ("miss_WR_TE", -1, 0.5)],
        "run":       [("pl_rush_off", +1, 1.0), ("off_rush_epa_rw", +1, 0.5), ("miss_RB", -1, 0.3)],
    },
    "def": {
        "pass_rush":   [("pl_sack_def", +1, 1.0), ("pressure_rate_generated_rw", +1, 1.0),
                        ("def_sack_rate_rw", +1, 0.5), ("miss_DL", -1, 0.5)],
        "coverage":    [("pl_pass_def", -1, 1.0), ("def_pass_epa_rw", -1, 0.5), ("miss_DB", -1, 0.5)],
        "run_defense": [("pl_rush_def", -1, 1.0), ("def_rush_epa_rw", -1, 0.5),
                        ("miss_LB", -1, 0.3), ("miss_DL", -1, 0.3)],
    },
}
Z_CLIP = 3.0
MIN_TEAMS = 8          # need this many team-sides in a (season, week) to standardise


def softmin(z, tau=1.0):
    """Smooth minimum over columns: -tau * log(mean(exp(-z/tau))). NaN-aware; all-NaN rows -> NaN."""
    z = np.asarray(z, dtype=float)
    e = np.where(np.isnan(z), np.nan, np.exp(-z / tau))
    n = np.sum(~np.isnan(z), axis=1)
    s = np.nansum(e, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n > 0, -tau * np.log(s / np.where(n > 0, n, 1)), np.nan)


def _zscore_component(df, base, group_cols):
    """z-score of one component across ALL team-sides (home and away stacked) within each (season, week)."""
    n = len(df)
    stacked = pd.concat([df[list(group_cols)].assign(v=df[f"{base}_h"].to_numpy(float)),
                         df[list(group_cols)].assign(v=df[f"{base}_a"].to_numpy(float))], ignore_index=True)
    g = stacked.groupby(list(group_cols))["v"]
    mean, std = g.transform("mean"), g.transform("std", ddof=0)
    cnt = g.transform("count")
    z = (stacked["v"] - mean) / std.where(std > 1e-12)
    z = z.where(cnt >= MIN_TEAMS).clip(-Z_CLIP, Z_CLIP)
    z = z.to_numpy()
    return z[:n], z[n:]


def unit_scores(df, units=UNITS, group_cols=("season", "week")):
    """Per side, each unit's score = weighted mean of its available components' signed z-scores."""
    n = len(df)
    out, cache = {}, {}
    for kind, spec in units.items():
        for unit, comps in spec.items():
            num = {"h": np.zeros(n), "a": np.zeros(n)}
            den = {"h": np.zeros(n), "a": np.zeros(n)}
            used = False
            for base, sign, w in comps:
                if f"{base}_h" not in df.columns or f"{base}_a" not in df.columns:
                    continue                                     # component not available: skip it
                used = True
                if base not in cache:
                    cache[base] = _zscore_component(df, base, group_cols)
                for side, z in zip(("h", "a"), cache[base]):
                    ok = ~np.isnan(z)
                    num[side] += np.where(ok, sign * w * np.nan_to_num(z), 0.0)
                    den[side] += np.where(ok, w, 0.0)
            if used:
                for side in ("h", "a"):
                    d = den[side]
                    out[f"wl_{unit}_{side}"] = np.where(d > 0, num[side] / np.where(d > 0, d, 1.0), np.nan)
    return pd.DataFrame(out, index=df.index)


def weakest_link_features(df, units=UNITS, tau=1.0, group_cols=("season", "week")):
    """
    Returns (features DataFrame, {"wl_units": [...], "wl_weakest": [...]}).
      wl_units    the unit scores themselves + the mean per side (what an AVERAGE model would see)
      wl_weakest  min / soft-min per side, the weakest head-to-head matchup, and the passing-game 'chain'
    """
    u = unit_scores(df, units, group_cols)
    cols_units, cols_weak = list(u.columns), []
    feats = {}
    for side in ("h", "a"):
        for kind in ("off", "def"):
            names = [f"wl_{n}_{side}" for n in units[kind] if f"wl_{n}_{side}" in u.columns]
            if not names:
                continue
            M = u[names].to_numpy(float)
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                feats[f"wl_{kind}_mean_{side}"] = np.nanmean(M, axis=1)
                feats[f"wl_{kind}_min_{side}"] = np.where(np.isnan(M).all(axis=1), np.nan, np.nanmin(np.where(np.isnan(M), np.inf, M), axis=1))
            feats[f"wl_{kind}_softmin_{side}"] = softmin(M, tau)
    f = pd.DataFrame(feats, index=df.index)
    cols_units += [c for c in f.columns if "_mean_" in c]
    cols_weak += [c for c in f.columns if "_min_" in c or "_softmin_" in c]
    for kind in ("off", "def"):
        if f"wl_{kind}_min_h" in f and f"wl_{kind}_min_a" in f:
            f[f"wl_{kind}_min_diff"] = f[f"wl_{kind}_min_h"] - f[f"wl_{kind}_min_a"]
            cols_weak.append(f"wl_{kind}_min_diff")

    # head-to-head matchups: this offense's unit minus the opposing defense's unit
    need = {"prot": ("pass_pro", "pass_rush"), "rec": ("receivers", "coverage"), "run": ("run", "run_defense")}
    parts = {}
    for off_side, def_side, tag in (("h", "a", "h"), ("a", "h", "a")):
        for name, (ou, du) in need.items():
            if f"wl_{ou}_{off_side}" in u.columns and f"wl_{du}_{def_side}" in u.columns:
                parts[f"wl_mu_{name}_{tag}"] = u[f"wl_{ou}_{off_side}"] - u[f"wl_{du}_{def_side}"]
    mu = pd.DataFrame(parts, index=df.index)
    for tag in ("h", "a"):
        cols = [c for c in mu.columns if c.endswith(f"_{tag}")]
        if cols:
            M = mu[cols].to_numpy(float)
            with np.errstate(all="ignore"):
                mu[f"wl_mu_min_{tag}"] = np.where(np.isnan(M).all(axis=1), np.nan, np.nanmin(np.where(np.isnan(M), np.inf, M), axis=1))
    if "wl_mu_min_h" in mu and "wl_mu_min_a" in mu:
        mu["wl_mu_min_diff"] = mu["wl_mu_min_h"] - mu["wl_mu_min_a"]
    cols_weak += list(mu.columns)
    f = pd.concat([f, mu], axis=1)

    # passing-game chain: protection edge, QB, receiver edge. All three must hold up.
    chain = {}
    for tag in ("h", "a"):
        need_cols = [f"wl_mu_prot_{tag}", f"wl_qb_{tag}", f"wl_mu_rec_{tag}"]
        have = [c for c in need_cols if c in f.columns or c in u.columns]
        if len(have) == 3:
            M = np.column_stack([(f[c] if c in f.columns else u[c]).to_numpy(float) for c in need_cols])
            chain[f"wl_pass_chain_{tag}"] = softmin(M, tau)
    c = pd.DataFrame(chain, index=df.index)
    if "wl_pass_chain_h" in c and "wl_pass_chain_a" in c:
        c["wl_pass_chain_diff"] = c["wl_pass_chain_h"] - c["wl_pass_chain_a"]
    cols_weak += list(c.columns)

    all_f = pd.concat([u, f, c], axis=1)
    return all_f, {"wl_units": cols_units, "wl_weakest": cols_weak}
