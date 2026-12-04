"""
Play-by-play (one row per PLAY) -> team-game stats (one row per TEAM per GAME).

    pip install nflreadpy        (only needed to LOAD data; the aggregators below are pure pandas)

Groups produced
  core   off_/def_ EPA per play, success, pass/rush EPA, sack and turnover rates (garbage time removed)
  luck   third-down rate, interception rate, fumbles lost: noisy, tend to regress to average
  pace   plays per game, pass rate over expected, neutral-situation pass rate
  pen    penalties committed / drawn, by type (uses ALL plays: false starts are no-plays)

All values describe the CURRENT game. Roll them with leakage_safe.add_recency (prior games only).
"""
import numpy as np
import pandas as pd

WP_BAND = (0.05, 0.95)

STAT_COLS = [                       # core group (kept under this name for older scripts)
    "off_epa", "off_success", "off_pass_epa", "off_rush_epa", "off_sack_rate", "off_turnover_rate",
    "def_epa", "def_success", "def_pass_epa", "def_rush_epa", "def_sack_rate", "def_turnover_rate",
]
LUCK_COLS = ["off_third_rate", "off_int_rate", "off_fum_lost_rate", "def_int_rate", "def_fum_lost_rate"]
PACE_COLS = ["off_plays", "off_pass_oe", "off_neutral_pass_rate"]
PEN_COLS = ["pen_n", "pen_yds", "pen_false_start", "pen_off_holding", "pen_dpi", "pen_def_holding",
            "pen_offside", "pen_drawn_n", "pen_drawn_yds"]

KEEP = ["game_id", "play_id", "season", "week", "posteam", "defteam", "play_type", "epa", "success",
        "pass", "rush", "sack", "interception", "fumble_lost", "qb_dropback", "wp", "down",
        "third_down_converted", "third_down_failed", "half_seconds_remaining", "pass_oe",
        "passer_player_id", "penalty", "penalty_team", "penalty_type", "penalty_yards",
        "ydstogo", "yardline_100", "score_differential", "posteam_type", "qtr"]   # context for play-level models


def _c(df, name, default=0.0):
    """Column as float with NaN -> default (some pbp versions lack columns)."""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype=float)


def load_pbp_slim(seasons):
    """Load play-by-play one season at a time and keep only the columns used here (memory-friendly)."""
    import nflreadpy as nfl
    from context_features import norm_team
    parts = []
    for s in seasons:
        d = nfl.load_pbp([s]).to_pandas()
        d = d[[c for c in KEEP if c in d.columns]].copy()
        for c in ("posteam", "defteam", "penalty_team"):
            if c in d.columns:
                d[c] = norm_team(d[c])
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------------------
def _core(pbp, wp_band):
    p = pbp[pbp["play_type"].isin(["pass", "run"]) & pbp["epa"].notna() & pbp["posteam"].notna()].copy()
    if wp_band is not None:
        p = p[p["wp"].between(*wp_band)]                           # drop garbage time
    p["pass_epa"] = p["epa"].where(_c(p, "pass") == 1)
    p["rush_epa"] = p["epa"].where(_c(p, "rush") == 1)
    p["sack"] = _c(p, "sack")
    p["turnover"] = ((_c(p, "interception") == 1) | (_c(p, "fumble_lost") == 1)).astype(float)

    def side(team_col, prefix):
        g = p.groupby(["game_id", team_col]).agg(
            epa=("epa", "mean"), success=("success", "mean"), pass_epa=("pass_epa", "mean"),
            rush_epa=("rush_epa", "mean"), sack_rate=("sack", "mean"), turnover_rate=("turnover", "mean"))
        g.columns = [f"{prefix}_{c}" for c in g.columns]
        g.index = g.index.set_names(["game_id", "team"])
        return g.reset_index()

    return side("posteam", "off").merge(side("defteam", "def"), on=["game_id", "team"], how="outer")


def _luck(pbp):
    pl = pbp[pbp["play_type"].isin(["pass", "run"]) & pbp["posteam"].notna()].copy()
    pl["conv"], pl["fail"] = _c(pl, "third_down_converted"), _c(pl, "third_down_failed")
    pl["ints"], pl["fl"], pl["db"] = _c(pl, "interception"), _c(pl, "fumble_lost"), _c(pl, "qb_dropback")
    off = pl.groupby(["game_id", "posteam"]).agg(conv=("conv", "sum"), fail=("fail", "sum"), ints=("ints", "sum"),
                                                db=("db", "sum"), fl=("fl", "sum"), n=("ints", "size"))
    off["off_third_rate"] = off["conv"] / (off["conv"] + off["fail"]).replace(0, np.nan)
    off["off_int_rate"] = off["ints"] / off["db"].replace(0, np.nan)
    off["off_fum_lost_rate"] = off["fl"] / off["n"]
    off = off[["off_third_rate", "off_int_rate", "off_fum_lost_rate"]]
    off.index = off.index.set_names(["game_id", "team"])

    dfn = pl[pl["defteam"].notna()].groupby(["game_id", "defteam"]).agg(ints=("ints", "sum"), db=("db", "sum"),
                                                                       fl=("fl", "sum"), n=("ints", "size"))
    dfn["def_int_rate"] = dfn["ints"] / dfn["db"].replace(0, np.nan)
    dfn["def_fum_lost_rate"] = dfn["fl"] / dfn["n"]
    dfn = dfn[["def_int_rate", "def_fum_lost_rate"]]
    dfn.index = dfn.index.set_names(["game_id", "team"])
    return off.join(dfn, how="outer").reset_index()


def _pace(pbp):
    pl = pbp[pbp["play_type"].isin(["pass", "run"]) & pbp["posteam"].notna()].copy()
    pl["pass_f"] = _c(pl, "pass")
    pl["pass_oe"] = pd.to_numeric(pl["pass_oe"], errors="coerce") if "pass_oe" in pl.columns else np.nan
    neutral = pl[_c(pl, "down").isin([1, 2]) & _c(pl, "wp", 0.5).between(0.2, 0.8)
                 & (_c(pl, "half_seconds_remaining", 999) > 120)]
    a = pl.groupby(["game_id", "posteam"]).agg(off_plays=("pass_f", "size"), off_pass_oe=("pass_oe", "mean"))
    b = neutral.groupby(["game_id", "posteam"])["pass_f"].mean().rename("off_neutral_pass_rate")
    out = a.join(b, how="left")
    out.index = out.index.set_names(["game_id", "team"])
    return out.reset_index()


def pbp_team_game(pbp, wp_band=WP_BAND):
    """core + luck + pace in one table keyed (game_id, team)."""
    out = _core(pbp, wp_band)
    for part in (_luck(pbp), _pace(pbp)):
        out = out.merge(part, on=["game_id", "team"], how="outer")
    return out


# ---------------------------------------------------------------------------------------
def penalty_team_game(pbp, tg0):
    """
    Penalties committed (by type) and drawn per team-game. Uses ALL plays (no-play penalties).
    tg0: team_game_long(games) (needs game_id, team, opp, pf). Unplayed games stay NaN.
    NOTE: check penalty_type spellings on first run: pbp["penalty_type"].value_counts().
    """
    p = pbp[(_c(pbp, "penalty") == 1) & pbp["penalty_team"].notna()].copy()
    ptype = p["penalty_type"].astype(str) if "penalty_type" in p.columns else pd.Series("", index=p.index)
    p["yds"] = _c(p, "penalty_yards")
    p["false_start"] = (ptype == "False Start").astype(float)
    p["off_holding"] = (ptype == "Offensive Holding").astype(float)
    p["dpi"] = (ptype == "Defensive Pass Interference").astype(float)
    p["def_holding"] = (ptype == "Defensive Holding").astype(float)
    p["offside"] = ptype.isin(["Defensive Offside", "Neutral Zone Infraction", "Encroachment"]).astype(float)
    g = p.groupby(["game_id", "penalty_team"]).agg(
        pen_n=("yds", "size"), pen_yds=("yds", "sum"), pen_false_start=("false_start", "sum"),
        pen_off_holding=("off_holding", "sum"), pen_dpi=("dpi", "sum"),
        pen_def_holding=("def_holding", "sum"), pen_offside=("offside", "sum"))
    g.index = g.index.set_names(["game_id", "team"])
    base = tg0[["game_id", "team", "opp", "pf"]].merge(g.reset_index(), on=["game_id", "team"], how="left")
    cols = ["pen_n", "pen_yds", "pen_false_start", "pen_off_holding", "pen_dpi", "pen_def_holding", "pen_offside"]
    for c in cols:
        base[c] = np.where(base["pf"].isna(), np.nan, base[c].fillna(0.0))        # unplayed -> NaN
    drawn = base[["game_id", "team", "pen_n", "pen_yds"]].rename(
        columns={"team": "opp", "pen_n": "pen_drawn_n", "pen_yds": "pen_drawn_yds"})
    base = base.merge(drawn, on=["game_id", "opp"], how="left")
    return base[["game_id", "team"] + cols + ["pen_drawn_n", "pen_drawn_yds"]]


def pbp_dropbacks(pbp, tg0):
    """Dropbacks by each team's offense and faced by its defense (to turn pressure counts into rates)."""
    d = (pbp[(_c(pbp, "qb_dropback") == 1) & pbp["posteam"].notna()]
         .groupby(["game_id", "posteam"]).size().rename("off_dropbacks").reset_index()
         .rename(columns={"posteam": "team"}))
    out = tg0[["game_id", "team", "opp"]].merge(d, on=["game_id", "team"], how="left")
    faced = d.rename(columns={"team": "opp", "off_dropbacks": "def_dropbacks"})
    return out.merge(faced, on=["game_id", "opp"], how="left")[["game_id", "team", "off_dropbacks", "def_dropbacks"]]


# ---------------------------------------------------------------------------------------
def load_team_game_epa(seasons):
    """Older helper kept for v2 scripts: core EPA stats only."""
    from context_features import norm_team
    pbp = load_pbp_slim(seasons)
    out = _core(pbp, WP_BAND)
    out["team"] = norm_team(out["team"])
    return out[["game_id", "team"] + STAT_COLS]
