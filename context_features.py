"""
Context + coaching features. All leak-safe (see leakage_safe.py).

coordinators.csv (optional, you maintain it) columns:
    team,season,role,name,from_week,to_week
    role is OC or DC; from_week/to_week optional (blank = whole season).
"""
import os
import numpy as np
import pandas as pd

from leakage_safe import (elo_pre_game, shrunk_rating_decay, add_recency, RETAIN_TEAM, RETAIN_PLAYER,
                          COACH_HALFLIFE_DAYS, COORD_HALFLIFE_DAYS)

# --- one franchise = one code across relocations / data-source spellings --------------
TEAM_FIX = {
    "LAR": "LA", "STL": "LA", "SL": "LA", "OAK": "LV", "LVR": "LV", "SD": "LAC", "SDG": "LAC",
    "WSH": "WAS", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU", "JAC": "JAX",
    "NWE": "NE", "GNB": "GB", "KAN": "KC", "NOR": "NO", "SFO": "SF", "TAM": "TB",
}


def norm_team(s):
    return s.replace(TEAM_FIX)


# Approximate stadium-area coordinates (lat, lon): used for travel distance and weather lookups.
TEAM_COORDS = {
    "ARI": (33.53, -112.26), "ATL": (33.76, -84.40), "BAL": (39.28, -76.62), "BUF": (42.77, -78.79),
    "CAR": (35.23, -80.85), "CHI": (41.86, -87.62), "CIN": (39.09, -84.52), "CLE": (41.51, -81.70),
    "DAL": (32.75, -97.09), "DEN": (39.74, -105.02), "DET": (42.34, -83.05), "GB": (44.50, -88.06),
    "HOU": (29.68, -95.41), "IND": (39.76, -86.16), "JAX": (30.32, -81.64), "KC": (39.05, -94.48),
    "LA": (33.95, -118.34), "LAC": (33.95, -118.34), "LV": (36.09, -115.18), "MIA": (25.96, -80.24),
    "MIN": (44.97, -93.26), "NE": (42.09, -71.26), "NO": (29.95, -90.08), "NYG": (40.81, -74.07),
    "NYJ": (40.81, -74.07), "PHI": (39.90, -75.17), "PIT": (40.45, -80.02), "SEA": (47.60, -122.33),
    "SF": (37.40, -121.97), "TB": (27.98, -82.50), "TEN": (36.17, -86.77), "WAS": (38.91, -76.86),
}


def _col(df, name, default=np.nan):
    return df[name] if name in df.columns else pd.Series(default, index=df.index)


# ---------------------------------------------------------------------------
# One row per team per game
# ---------------------------------------------------------------------------
def team_game_long(games):
    base = games[["game_id", "season", "week", "gameday"]]
    h = base.assign(team=games["home_team"], opp=games["away_team"], is_home=1,
                    pf=games["home_score"], pa=games["away_score"], coach=_col(games, "home_coach"))
    a = base.assign(team=games["away_team"], opp=games["home_team"], is_home=0,
                    pf=games["away_score"], pa=games["home_score"], coach=_col(games, "away_coach"))
    tg = pd.concat([h, a], ignore_index=True)
    tg["margin"] = tg["pf"] - tg["pa"]
    tg["win"] = np.where(tg["pf"].isna() | tg["pa"].isna(), np.nan, (tg["pf"] > tg["pa"]).astype(float))
    return tg.sort_values(["team", "gameday"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Schedule / travel / rest / venue context (all known before kickoff)
# ---------------------------------------------------------------------------
def _haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    x = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(x))


def context_features(games):
    g = pd.DataFrame({"game_id": games["game_id"]})
    loc = _col(games, "location", "Home").fillna("Home")
    g["neutral"] = (loc == "Neutral").astype(float)

    lat_h = games["home_team"].map(lambda t: TEAM_COORDS.get(t, (np.nan, np.nan))[0])
    lon_h = games["home_team"].map(lambda t: TEAM_COORDS.get(t, (np.nan, np.nan))[1])
    lat_a = games["away_team"].map(lambda t: TEAM_COORDS.get(t, (np.nan, np.nan))[0])
    lon_a = games["away_team"].map(lambda t: TEAM_COORDS.get(t, (np.nan, np.nan))[1])
    g["travel_km_away"] = _haversine_km(lat_a, lon_a, lat_h, lon_h).fillna(0.0) * (1 - g["neutral"])
    g["tz_shift_away"] = ((lon_h - lon_a) / 15.0).fillna(0.0) * (1 - g["neutral"])   # rough hours

    rest_h = pd.to_numeric(_col(games, "home_rest"), errors="coerce")
    rest_a = pd.to_numeric(_col(games, "away_rest"), errors="coerce")
    g["rest_diff"] = (rest_h - rest_a).fillna(0.0).clip(-7, 7)
    g["short_week_h"] = (rest_h <= 5).astype(float)
    g["short_week_a"] = (rest_a <= 5).astype(float)
    g["bye_h"] = (rest_h >= 13).astype(float)
    g["bye_a"] = (rest_a >= 13).astype(float)

    hour = pd.to_numeric(_col(games, "gametime").astype(str).str[:2], errors="coerce")
    g["primetime"] = (hour >= 19).astype(float)
    g["div_game"] = pd.to_numeric(_col(games, "div_game", 0), errors="coerce").fillna(0.0)
    g["is_dome"] = _col(games, "roof").isin(["dome", "closed"]).astype(float)
    g["grass"] = (_col(games, "surface").astype(str).str.lower() == "grass").astype(float)
    g["altitude"] = (games["home_team"] == "DEN").astype(float)

    elo = elo_pre_game(games)
    g = g.merge(elo, on="game_id", how="left")
    g["elo_diff"] = g["elo_home"] + 48.0 * (1 - g["neutral"]) - g["elo_away"]
    return g.drop(columns=["elo_home", "elo_away"])


# ---------------------------------------------------------------------------
# Coaching: leak-safe career ratings
# ---------------------------------------------------------------------------
def attach_coordinators(tg, path):
    c = pd.read_csv(path, comment="#")
    c["team"] = norm_team(c["team"])
    for col in ("from_week", "to_week"):
        if col not in c.columns:
            c[col] = np.nan
    for role in ("OC", "DC"):
        r = c[c["role"].str.upper() == role]
        m = tg[["game_id", "team", "season", "week"]].merge(r, on=["team", "season"], how="left")
        ok = (m["week"] >= m["from_week"].fillna(1)) & (m["week"] <= m["to_week"].fillna(30))
        m = m[ok & m["name"].notna()].drop_duplicates(["game_id", "team"], keep="last")
        tg = tg.merge(m[["game_id", "team", "name"]].rename(columns={"name": role.lower()}),
                      on=["game_id", "team"], how="left")
    return tg


def coach_features(tg, coord_path=None, k=16):
    """
    tg: team-game table with gameday, coach, margin (+ off_epa / def_epa if you have play-by-play stats).
    Adds, for each team-game:
      hc_rating     head coach career avg point margin BEFORE this game (calendar-decayed, shrunk to league mean)
      hc_tenure     games this HC has previously coached THIS team
      oc_rating     coordinator's career off EPA/play before this game  (needs coordinators.csv + off_epa)
      dc_rating     coordinator's career def EPA/play allowed before this game (needs coordinators.csv + def_epa)
    Ratings follow the coach across teams, which is how a 'Spagnuolo effect' can show up for a new team.
    Caveat: a coordinator's results are confounded with his roster; shrinkage (k) limits small-sample noise.
    """
    tg = tg.copy()
    ev = tg.loc[tg["margin"].notna(), ["coach", "gameday", "margin"]].rename(columns={"margin": "v"}).assign(n=1.0)
    r = shrunk_rating_decay(ev, tg[["coach", "gameday"]], by="coach", k=k,
                            halflife_days=COACH_HALFLIFE_DAYS, out="hc_rating")
    tg["hc_rating"] = r["hc_rating"].to_numpy()
    tg["hc_tenure"] = tg.sort_values(["team", "coach", "gameday"]).groupby(["team", "coach"]).cumcount().reindex(tg.index)

    if coord_path and os.path.exists(coord_path):
        tg = attach_coordinators(tg, coord_path)
        for role, stat in (("dc", "def_epa"), ("oc", "off_epa")):
            if role in tg.columns and stat in tg.columns:
                ev = tg.loc[tg[stat].notna() & tg[role].notna(), [role, "gameday", stat]].rename(columns={stat: "v"}).assign(n=1.0)
                r = shrunk_rating_decay(ev, tg[[role, "gameday"]], by=role, k=k,
                                        halflife_days=COORD_HALFLIFE_DAYS, out=f"{role}_rating")
                tg[f"{role}_rating"] = r[f"{role}_rating"].to_numpy()
    elif coord_path:
        print(f"[coaching] {coord_path} not found -> skipping coordinator ratings (head coach only).")
    return tg


# ---------------------------------------------------------------------------
# Team table with recency-weighted form (+ coaching); wide home-vs-away helpers
# ---------------------------------------------------------------------------
def build_team_table(games, team_stats=None, player_stats=None, coord_path=None, use_coaching=True):
    """
    One row per team-game with `<stat>_rw` columns (recency-weighted, PRIOR games only).
    team_stats / player_stats: DataFrames keyed (game_id, team) describing the CURRENT game.
    Team-level stats forget at RETAIN_TEAM per offseason; roster-driven (player) stats at RETAIN_PLAYER.
    """
    tg = team_game_long(games)
    team_cols = ["pf", "pa", "margin", "win"]
    player_cols = []
    if team_stats is not None:
        tg = tg.merge(team_stats, on=["game_id", "team"], how="left")
        team_cols += [c for c in team_stats.columns if c not in ("game_id", "team")]
    if player_stats is not None:
        tg = tg.merge(player_stats, on=["game_id", "team"], how="left")
        player_cols = [c for c in player_stats.columns if c not in ("game_id", "team")]
    tg = add_recency(tg, "team", team_cols, RETAIN_TEAM)
    if player_cols:
        tg = add_recency(tg, "team", player_cols, RETAIN_PLAYER)
    if use_coaching:
        tg = coach_features(tg, coord_path)
    return tg, team_cols, player_cols


def widen(games, tg, side_cols):
    """One row per game: each side column suffixed _h (home team) / _a (away team)."""
    H = tg[["game_id", "team"] + side_cols].rename(columns={c: f"{c}_h" for c in side_cols})
    A = tg[["game_id", "team"] + side_cols].rename(columns={c: f"{c}_a" for c in side_cols})
    df = games.merge(H, left_on=["game_id", "home_team"], right_on=["game_id", "team"]).drop(columns="team")
    return df.merge(A, left_on=["game_id", "away_team"], right_on=["game_id", "team"]).drop(columns="team")


def add_diffs(df, cols):
    """Returns (new df with d_<col> = home minus away appended in one concat, new column names)."""
    if not cols:
        return df, []
    new = pd.DataFrame({f"d_{c}": df[f"{c}_h"] - df[f"{c}_a"] for c in cols}, index=df.index)
    return pd.concat([df, new], axis=1), list(new.columns)
