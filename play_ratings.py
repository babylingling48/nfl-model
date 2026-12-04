"""
Stage 2: play-level models aggregated to game-level features.

A game gives a team ~65 plays, but a season of games gives ~45,000 plays. Fitting offense/defense effects
on PLAYS (with down, distance, field position, score and home field controlled) gives much sharper,
opponent- and context-adjusted unit ratings than averaging 17 game-level numbers.

Three ridge models, each  y = context + offense_team_effect + defense_team_effect :
    pass  EPA per dropback                    -> pass offense (QB+OL+receivers) / pass defense (rush+coverage)
    rush  EPA per designed run                -> run offense / run defense
    sack  sack indicator per dropback         -> pass protection (offense) / pass rush (defense)

Why this is cheap AND leak-safe
  The models are linear, so training reduces to running sums A = X'WX and b = X'Wy. The sums are
  updated date by date with exponential time decay. A game dated d is scored with the sums as they stood
  BEFORE any play from date d was added, so it can never see its own date or the future. No refitting
  per game, no simulation: ~400 small matrix solves for the whole history.

Sign convention (offense effect / defense effect):
    pass, rush : higher offense effect = better; higher DEFENSE effect = allows MORE EPA = worse defense
    sack       : higher offense effect = gives up MORE sacks = worse protection;
                 higher defense effect  = generates MORE sacks = better pass rush
"""
import numpy as np
import pandas as pd

PLAY_LAMBDA = 250.0            # ridge on team effects, in "plays worth" of evidence (tune: 100-500)
PLAY_HALFLIFE_DAYS = 300       # recent plays count more
MIN_WEIGHT = 3000.0            # decayed plays needed before a model is trusted (~2 weeks of league play)
WP_BAND = (0.05, 0.95)
CTX_NAMES = ["down2", "down3", "down4", "log_ydstogo", "yardline", "score_diff", "home"]
TARGETS = ("pass", "rush", "sack")


def _col(df, name, default=np.nan):
    return pd.to_numeric(df[name], errors="coerce") if name in df.columns else pd.Series(default, index=df.index, dtype=float)


def _prepare_plays(pbp, game_dates, ti):
    p = pbp[pbp["posteam"].notna() & pbp["defteam"].notna() & pbp["epa"].notna()].copy()
    p = p[p["wp"].between(*WP_BAND)]
    db = _col(p, "qb_dropback", 0.0).fillna(0.0) == 1
    run = (p["play_type"] == "run") & ~db
    p = p[db | run].copy()
    p["is_db"] = (_col(p, "qb_dropback", 0.0).fillna(0.0) == 1).to_numpy()
    p["date"] = p["game_id"].map(game_dates)
    p = p[p["date"].notna()]
    p["oi"] = p["posteam"].map(ti)
    p["di"] = p["defteam"].map(ti)
    p = p[p["oi"].notna() & p["di"].notna()]
    down = _col(p, "down", 1.0).fillna(1.0)
    p["down2"], p["down3"], p["down4"] = (down == 2).astype(float), (down == 3).astype(float), (down == 4).astype(float)
    p["log_ydstogo"] = np.log1p(_col(p, "ydstogo", 10.0).fillna(10.0).clip(0, 40))
    p["yardline"] = _col(p, "yardline_100", 50.0).fillna(50.0) / 100.0
    p["score_diff"] = (_col(p, "score_differential", 0.0).fillna(0.0) / 14.0).clip(-3, 3)
    p["home"] = (p["posteam_type"] == "home").astype(float) if "posteam_type" in p.columns else 0.0
    p["y_epa"] = p["epa"].astype(float)
    p["y_sack"] = _col(p, "sack", 0.0).fillna(0.0)
    p["day"] = p["date"].to_numpy().astype("datetime64[D]").astype("int64")
    return p.sort_values("day")


def play_level_ratings(pbp, games, lam=PLAY_LAMBDA, halflife_days=PLAY_HALFLIFE_DAYS, min_weight=MIN_WEIGHT):
    """
    Returns one row per game with, for each target t in pass/rush/sack:
      pl_{t}_off_h, pl_{t}_def_h, pl_{t}_off_a, pl_{t}_def_a   team effects as of the day BEFORE the game
      pl_{t}_edge_h / _edge_a / _edge_d                        expected effect of each side's offense vs the other's defense
    NaN until `min_weight` decayed plays have accumulated.
    """
    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    ti = {t: i for i, t in enumerate(teams)}
    T, K = len(teams), len(CTX_NAMES)
    D = 1 + K + 2 * T
    game_dates = dict(zip(games["game_id"], pd.to_datetime(games["gameday"])))
    plays = _prepare_plays(pbp, game_dates, ti)

    g_day = pd.to_datetime(games["gameday"]).to_numpy().astype("datetime64[D]").astype("int64")
    g_h, g_a = games["home_team"].map(ti).to_numpy(), games["away_team"].map(ti).to_numpy()
    all_days = np.unique(np.concatenate([g_day, plays["day"].unique()]))
    by_day = {d: grp for d, grp in plays.groupby("day")}

    pen = np.full(D, lam)
    pen[0] = 1e-6                                           # intercept
    pen[1:1 + K] = 1e-3                                     # context controls: barely penalised
    state = {t: [np.zeros((D, D)), np.zeros(D), 0.0] for t in TARGETS}   # A, b, total weight
    last_day = None
    out = {f"pl_{t}_{s}_{x}": np.full(len(games), np.nan) for t in TARGETS for s in ("off", "def") for x in ("h", "a")}
    day_rows = {d: np.where(g_day == d)[0] for d in np.unique(g_day)}

    for d in all_days:
        if last_day is not None:                            # decay everything to this date
            f = 0.5 ** ((d - last_day) / halflife_days)
            for t in TARGETS:
                state[t][0] *= f
                state[t][1] *= f
                state[t][2] *= f
        rows = day_rows.get(d)
        if rows is not None:                                # score games on d BEFORE adding d's plays
            for t in TARGETS:
                A, b, w = state[t]
                if w < min_weight:
                    continue
                beta = np.linalg.solve(A + np.diag(pen), b)
                off, dfn = beta[1 + K:1 + K + T], beta[1 + K + T:]
                for s, idx in (("h", g_h), ("a", g_a)):
                    out[f"pl_{t}_off_{s}"][rows] = off[idx[rows]]
                    out[f"pl_{t}_def_{s}"][rows] = dfn[idx[rows]]
        grp = by_day.get(d)
        if grp is not None:                                 # now fold date d's plays into the running sums
            n = len(grp)
            X = np.zeros((n, D))
            X[:, 0] = 1.0
            X[:, 1:1 + K] = grp[CTX_NAMES].to_numpy(float)
            r = np.arange(n)
            X[r, 1 + K + grp["oi"].to_numpy(int)] = 1.0
            X[r, 1 + K + T + grp["di"].to_numpy(int)] = 1.0
            isdb = grp["is_db"].to_numpy()
            for t, m, y in (("pass", isdb, grp["y_epa"].to_numpy()), ("sack", isdb, grp["y_sack"].to_numpy()),
                            ("rush", ~isdb, grp["y_epa"].to_numpy())):
                Xm = X[m]
                state[t][0] += Xm.T @ Xm
                state[t][1] += Xm.T @ y[m]
                state[t][2] += float(m.sum())
        last_day = d

    res = pd.DataFrame(out)
    res.insert(0, "game_id", games["game_id"].to_numpy())
    for t in TARGETS:
        res[f"pl_{t}_edge_h"] = res[f"pl_{t}_off_h"] + res[f"pl_{t}_def_a"]
        res[f"pl_{t}_edge_a"] = res[f"pl_{t}_off_a"] + res[f"pl_{t}_def_h"]
        res[f"pl_{t}_edge_d"] = res[f"pl_{t}_edge_h"] - res[f"pl_{t}_edge_a"]
    return res
