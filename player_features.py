"""
Aggregate player-level nflverse data (Next Gen Stats, PFR advanced stats, participation)
into TEAM-WEEK features you can roll and merge into the TabFM pipeline.

    pip install nflreadpy

UNTESTED: written without network access. Column names come from the nflverse data
dictionaries -- print(df.columns) on first run and adjust if anything is missing.

Every function returns: season, week, team, <feature columns>
Use attach_game_id() to map them onto game_id, then roll them with shift(1) like the
other stats (a game must only see stats from BEFORE kickoff).
"""
import numpy as np
import pandas as pd
import nflreadpy as nfl


# ---------------------------------------------------------------------------
# Next Gen Stats: receiver separation / cushion (tracking data, 2016+)
# ---------------------------------------------------------------------------
def ngs_receiving_team_week(seasons) -> pd.DataFrame:
    ngs = nfl.load_nextgen_stats(list(seasons), stat_type="receiving").to_pandas()
    ngs = ngs[(ngs["week"] > 0) & (ngs["season_type"] == "REG")]  # week 0 = season-total rows
    ngs = ngs[ngs["targets"] >= 1]

    def agg(g):
        w = g["targets"]
        return pd.Series({
            "wr_separation": np.average(g["avg_separation"], weights=w),
            "wr_cushion": np.average(g["avg_cushion"], weights=w),
        })

    return ngs.groupby(["season", "week", "team_abbr"]).apply(agg).reset_index().rename(
        columns={"team_abbr": "team"}
    )


def ngs_passing_team_week(seasons) -> pd.DataFrame:
    ngs = nfl.load_nextgen_stats(list(seasons), stat_type="passing").to_pandas()
    ngs = ngs[(ngs["week"] > 0) & (ngs["season_type"] == "REG")]
    # avg_time_to_throw is a blend of QB speed and pass protection
    return (ngs.groupby(["season", "week", "team_abbr"])[["avg_time_to_throw", "aggressiveness"]]
            .mean().reset_index().rename(columns={"team_abbr": "team"}))


# ---------------------------------------------------------------------------
# PFR advanced stats: pressure allowed (pass-block proxy) and pressure generated
# ---------------------------------------------------------------------------
def pfr_pressure_team_week(seasons) -> pd.DataFrame:
    # Offense side: how often did the opposing defense pressure our QB?
    # (Per-OL pass-block grades are PFF/SIS-paid data and are NOT in nflverse;
    #  team pressure-allowed rate is the free proxy.)
    p = nfl.load_pfr_advstats(list(seasons), stat_type="pass", summary_level="week").to_pandas()
    p = p.groupby(["season", "week", "team"]).agg(
        times_pressured=("times_pressured", "sum"),
        times_sacked=("times_sacked", "sum"),
        times_hurried=("times_hurried", "sum"),
        times_hit=("times_hit", "sum"),
        times_blitzed=("times_blitzed", "sum"),
    ).reset_index()
    p = p.rename(columns={
        "times_pressured": "pressure_allowed",
        "times_sacked": "sacks_allowed_pfr",
        "times_blitzed": "blitzed_by_opp",
    })[["season", "week", "team", "pressure_allowed", "sacks_allowed_pfr", "blitzed_by_opp"]]

    # Defense side: how much pressure did WE generate?
    d = nfl.load_pfr_advstats(list(seasons), stat_type="def", summary_level="week").to_pandas()
    d = d.groupby(["season", "week", "team"]).agg(
        pressure_generated=("def_pressures", "sum"),
        blitzes=("def_times_blitzed", "sum"),
    ).reset_index()
    return p.merge(d, on=["season", "week", "team"], how="outer")


# ---------------------------------------------------------------------------
# Participation: coverage tendencies (man/zone, shell types). Historical coverage only.
# ---------------------------------------------------------------------------
def coverage_tendencies_team_week(seasons) -> pd.DataFrame:
    part = nfl.load_participation(list(seasons)).to_pandas()
    pbp = nfl.load_pbp(list(seasons)).to_pandas()
    pbp = pbp[(pbp["pass"] == 1) & pbp["defteam"].notna()][["game_id", "play_id", "season", "week", "defteam"]]

    m = pbp.merge(part, left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "play_id"], how="inner")
    cov = m["defense_coverage_type"].astype(str)
    m["man"] = (m["defense_man_zone_type"] == "MAN_COVERAGE").astype(float)
    m["cover3"] = cov.str.contains("COVER_3").astype(float)
    m["cover1"] = cov.str.contains("COVER_1").astype(float)
    m["cover2"] = cov.str.contains("COVER_2").astype(float)
    m["cover4"] = cov.str.contains("COVER_4").astype(float)
    m["rushers"] = pd.to_numeric(m["number_of_pass_rushers"], errors="coerce")

    return (m.groupby(["season", "week", "defteam"])[["man", "cover3", "cover1", "cover2", "cover4", "rushers"]]
            .mean().reset_index().rename(columns={
                "defteam": "team", "man": "def_man_rate", "cover3": "def_cover3_rate",
                "cover1": "def_cover1_rate", "cover2": "def_cover2_rate",
                "cover4": "def_cover4_rate", "rushers": "def_avg_rushers"}))


# ---------------------------------------------------------------------------
# Glue: map (season, week, team) -> game_id and combine everything
# ---------------------------------------------------------------------------
def attach_game_id(feats: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    from context_features import norm_team          # same franchise codes as the games table
    feats = feats.copy()
    feats["team"] = norm_team(feats["team"])
    keys = pd.concat([
        games[["season", "week", "game_id", "home_team"]].rename(columns={"home_team": "team"}),
        games[["season", "week", "game_id", "away_team"]].rename(columns={"away_team": "team"}),
    ])
    return feats.merge(keys, on=["season", "week", "team"], how="inner").drop(columns=["season", "week"])


def build_player_level_features(seasons, games: pd.DataFrame) -> pd.DataFrame:
    """One row per (game_id, team). Roll these with shift(1) before using them."""
    parts = [
        ngs_receiving_team_week(seasons),
        ngs_passing_team_week(seasons),
        pfr_pressure_team_week(seasons),
        coverage_tendencies_team_week(seasons),
    ]
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on=["season", "week", "team"], how="outer")
    return attach_game_id(out, games)
