"""
Leak-safe team-strength and situation features (all use only games on strictly EARLIER dates
or pre-game facts):

  adjusted_ratings   ridge offense/defense ratings that account for opponent quality
  standings_features division/playoff position BEFORE each game (stakes, eliminated, clinched)
  market_features    betting-line implied team totals and no-vig moneyline probability
  referee_rating     crew tendency toward penalties, from earlier games
"""
import numpy as np
import pandas as pd

from leakage_safe import shrunk_rating_decay

# ---------------------------------------------------------------------------
# 1. Opponent-adjusted offense/defense ratings (weighted ridge regression)
# ---------------------------------------------------------------------------
RATING_HALFLIFE_DAYS = 300     # recent games count more
RATING_LAMBDA = 20.0           # ridge strength: shrinks ratings toward average when data is thin


def adjusted_ratings(games, tg, value_col, prefix, lam=RATING_LAMBDA,
                     halflife_days=RATING_HALFLIFE_DAYS, min_rows=150):
    """
    Model: value(team, opp) = mu + hfa*home + off[team] + def[opp]      (def > 0 = allows more than average)
    Fitted separately for each game date using ONLY team-games dated before that date, with
    recency weights 0.5^(age/halflife). `value_col` can be points (pf) or EPA/play (off_epa).

    games: needs game_id, gameday, home_team, away_team (+ optional location)
    tg   : one row per team-game with team, opp, is_home, gameday, <value_col>
    Returns one row per game: {prefix}_off_h/_def_h/_off_a/_def_a and {prefix}_exp_diff (expected home margin
    in the units of value_col, from ratings alone).
    """
    teams = sorted(set(tg["team"]) | set(tg["opp"]))
    ti = {t: i for i, t in enumerate(teams)}
    T = len(teams)
    neutral = ((games["location"] == "Neutral").astype(float).to_numpy()
               if "location" in games.columns else np.zeros(len(games)))
    neu = dict(zip(games["game_id"], neutral))

    obs = tg.dropna(subset=[value_col]).copy()
    obs["home_flag"] = obs["is_home"].to_numpy(float) * (1.0 - obs["game_id"].map(neu).fillna(0.0).to_numpy())
    o_t = obs["team"].map(ti).to_numpy()
    o_o = obs["opp"].map(ti).to_numpy()
    o_y = obs[value_col].to_numpy(float)
    o_h = obs["home_flag"].to_numpy(float)
    o_d = obs["gameday"].to_numpy().astype("datetime64[D]").astype("int64")

    g_day = games["gameday"].to_numpy().astype("datetime64[D]").astype("int64")
    g_h = games["home_team"].map(ti).to_numpy()
    g_a = games["away_team"].map(ti).to_numpy()
    res = np.full((len(games), 4), np.nan)
    hfa_arr = np.full(len(games), np.nan)

    pen = np.full(2 + 2 * T, lam)
    pen[:2] = 1e-6                                              # intercept and home edge unpenalised
    for d in np.unique(g_day):
        m = o_d < d                                             # strictly earlier games only
        if m.sum() < min_rows:
            continue
        n = int(m.sum())
        X = np.zeros((n, 2 + 2 * T))
        X[:, 0] = 1.0
        X[:, 1] = o_h[m]
        r = np.arange(n)
        X[r, 2 + o_t[m]] = 1.0
        X[r, 2 + T + o_o[m]] = 1.0
        w = 0.5 ** ((d - o_d[m]) / halflife_days)
        A = X.T @ (X * w[:, None]) + np.diag(pen)
        beta = np.linalg.solve(A, X.T @ (w * o_y[m]))
        rows = np.where(g_day == d)[0]
        for i in rows:
            res[i] = (beta[2 + g_h[i]], beta[2 + T + g_h[i]], beta[2 + g_a[i]], beta[2 + T + g_a[i]])
            hfa_arr[i] = beta[1] * (1.0 - neutral[i])
    out = pd.DataFrame({"game_id": games["game_id"].to_numpy(),
                        f"{prefix}_off_h": res[:, 0], f"{prefix}_def_h": res[:, 1],
                        f"{prefix}_off_a": res[:, 2], f"{prefix}_def_a": res[:, 3]})
    out[f"{prefix}_exp_diff"] = (hfa_arr + (out[f"{prefix}_off_h"] + out[f"{prefix}_def_a"])
                                 - (out[f"{prefix}_off_a"] + out[f"{prefix}_def_h"]))
    return out


# ---------------------------------------------------------------------------
# 2. Standings / late-season stakes (state of the race BEFORE each game)
# ---------------------------------------------------------------------------
DIVISIONS = {
    "BUF": ("AFC", "E"), "MIA": ("AFC", "E"), "NE": ("AFC", "E"), "NYJ": ("AFC", "E"),
    "BAL": ("AFC", "N"), "CIN": ("AFC", "N"), "CLE": ("AFC", "N"), "PIT": ("AFC", "N"),
    "HOU": ("AFC", "S"), "IND": ("AFC", "S"), "JAX": ("AFC", "S"), "TEN": ("AFC", "S"),
    "DEN": ("AFC", "W"), "KC": ("AFC", "W"), "LV": ("AFC", "W"), "LAC": ("AFC", "W"),
    "DAL": ("NFC", "E"), "NYG": ("NFC", "E"), "PHI": ("NFC", "E"), "WAS": ("NFC", "E"),
    "CHI": ("NFC", "N"), "DET": ("NFC", "N"), "GB": ("NFC", "N"), "MIN": ("NFC", "N"),
    "ATL": ("NFC", "S"), "CAR": ("NFC", "S"), "NO": ("NFC", "S"), "TB": ("NFC", "S"),
    "ARI": ("NFC", "W"), "LA": ("NFC", "W"), "SF": ("NFC", "W"), "SEA": ("NFC", "W"),
}
STAKE_COLS = ["win_pct_before", "games_left", "gb_div", "gb_cut", "eliminated", "clinched_div"]


def standings_features(games):
    """
    One row per (game_id, team). Records are as of the DAY BEFORE each game, using only earlier games.
      win_pct_before, games_left            season progress
      gb_div        wins behind the division leader (0 if leading)
      gb_cut        wins above(+)/below(-) the 7th-best team in the conference (the playoff cut line)
      eliminated    1 if the team can no longer reach the cut line (ignores tiebreakers)
      clinched_div  1 if no division rival can catch the team (ignores tiebreakers)
    Playoff games and teams outside DIVISIONS get zeros.
    """
    gt = games["game_type"] if "game_type" in games.columns else pd.Series("REG", index=games.index)
    base = games.assign(_gt=gt)
    long = pd.concat([
        base[["game_id", "season", "gameday", "_gt", "home_team", "home_score", "away_score"]]
        .rename(columns={"home_team": "team", "home_score": "pf", "away_score": "pa"}),
        base[["game_id", "season", "gameday", "_gt", "away_team", "away_score", "home_score"]]
        .rename(columns={"away_team": "team", "away_score": "pf", "home_score": "pa"}),
    ], ignore_index=True)
    long["w"] = np.where(long["pf"].isna() | long["pa"].isna(), 0.0,
                         np.where(long["pf"] > long["pa"], 1.0, np.where(long["pf"] < long["pa"], 0.0, 0.5)))
    long["played"] = (~(long["pf"].isna() | long["pa"].isna())).astype(float)
    reg = long[long["_gt"] == "REG"].sort_values(["season", "team", "gameday"])

    rows = []
    for season, sg in reg.groupby("season"):
        total_games = 17 if season >= 2021 else 16
        per_team = {}
        for t, g in sg.groupby("team"):
            per_team[t] = (g["gameday"].to_numpy().astype("datetime64[D]").astype("int64"),
                           g["w"].cumsum().to_numpy(), g["played"].cumsum().to_numpy())
        for day, dg in sg.groupby("gameday"):
            d = np.datetime64(day, "D").astype("int64")
            wins, played = {}, {}
            for t, (days, cw, cp) in per_team.items():
                k = np.searchsorted(days, d, side="left")       # this team's games dated before d
                wins[t] = cw[k - 1] if k > 0 else 0.0
                played[t] = cp[k - 1] if k > 0 else 0.0
            for r in dg.itertuples(index=False):
                t = r.team
                feat = dict(game_id=r.game_id, team=t, win_pct_before=wins[t] / played[t] if played[t] else 0.0,
                            games_left=float(total_games - played[t]), gb_div=0.0, gb_cut=0.0,
                            eliminated=0.0, clinched_div=0.0)
                if t in DIVISIONS:
                    conf, div = DIVISIONS[t]
                    mates = [x for x in wins if x != t and x in DIVISIONS and DIVISIONS[x] == (conf, div)]
                    if mates:
                        leader = max(wins[x] for x in mates)
                        feat["gb_div"] = max(0.0, leader - wins[t])
                        feat["clinched_div"] = float(wins[t] > max(wins[x] + (total_games - played[x]) for x in mates))
                    conf_w = sorted((wins[x] for x in wins if x in DIVISIONS and DIVISIONS[x][0] == conf), reverse=True)
                    if conf_w:
                        cut = conf_w[6] if len(conf_w) >= 7 else conf_w[-1]
                        feat["gb_cut"] = wins[t] - cut
                        feat["eliminated"] = float(wins[t] + (total_games - played[t]) < cut)
                rows.append(feat)
    out = pd.DataFrame(rows)
    allkeys = pd.concat([games[["game_id", "home_team"]].rename(columns={"home_team": "team"}),
                         games[["game_id", "away_team"]].rename(columns={"away_team": "team"})])
    return allkeys.merge(out, on=["game_id", "team"], how="left").fillna({c: 0.0 for c in STAKE_COLS})


# ---------------------------------------------------------------------------
# 3. Market-implied features (the line is public before kickoff)
# ---------------------------------------------------------------------------
def _american_to_prob(o):
    o = pd.to_numeric(o, errors="coerce")
    return np.where(o < 0, -o / (-o + 100.0), 100.0 / (o + 100.0))


def market_features(games):
    g = games
    s = pd.to_numeric(g.get("spread_line"), errors="coerce")        # positive = home favoured
    t = pd.to_numeric(g.get("total_line"), errors="coerce")
    out = pd.DataFrame({"game_id": g["game_id"]})
    out["spread_line"] = s
    out["total_line"] = t
    out["implied_home"] = (t + s) / 2.0
    out["implied_away"] = (t - s) / 2.0
    if "home_moneyline" in g.columns and "away_moneyline" in g.columns:
        ph, pa = _american_to_prob(g["home_moneyline"]), _american_to_prob(g["away_moneyline"])
        out["ml_prob_home"] = ph / (ph + pa)                          # vig removed
    return out


# ---------------------------------------------------------------------------
# 4. Referee crew tendency (penalties per game in the crew's EARLIER games)
# ---------------------------------------------------------------------------
def referee_rating(games, pen_per_game, k=16, halflife_days=730):
    """pen_per_game: DataFrame[game_id, pen_total] for PLAYED games (both teams' penalties)."""
    if "referee" not in games.columns:
        return pd.DataFrame({"game_id": games["game_id"], "ref_pen_rating": np.nan})
    ev = games[["game_id", "referee", "gameday"]].merge(pen_per_game, on="game_id")
    ev = ev.rename(columns={"pen_total": "v"}).assign(n=1.0)
    r = shrunk_rating_decay(ev, games[["referee", "gameday"]], by="referee", k=k,
                            halflife_days=halflife_days, out="ref_pen_rating")
    out = pd.DataFrame({"game_id": games["game_id"].to_numpy(), "ref_pen_rating": r["ref_pen_rating"].to_numpy()})
    return out
