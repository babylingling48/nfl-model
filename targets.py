"""
Stage 1: what are we predicting, and what does the market already know?

nflverse sign convention: spread_line > 0 means the HOME team is favoured by that many points.
  expected margin (home - away) under the market  = spread_line
  expected total points under the market          = total_line
  home covers   <=>  margin - spread_line > 0     (push if exactly 0)
  over hits     <=>  total  - total_line  > 0     (push if exactly 0)

The market's own errors (`miss_*`) are the baseline every model has to beat: a model with no edge
has the same error as the line, so its bets win about 50%, below the 52.4% needed to break even at -110.
"""
import numpy as np
import pandas as pd

BREAKEVEN_110 = 110.0 / 210.0       # 52.38%: win rate needed at -110 odds


def build_targets(games):
    """One row per game: points, margin, total, the market's lines, the market's misses, cover/over outcomes."""
    t = pd.DataFrame({"game_id": games["game_id"].to_numpy()})
    hs = pd.to_numeric(games["home_score"], errors="coerce").to_numpy()
    as_ = pd.to_numeric(games["away_score"], errors="coerce").to_numpy()
    sp = pd.to_numeric(games["spread_line"], errors="coerce").to_numpy() if "spread_line" in games else np.full(len(games), np.nan)
    tl = pd.to_numeric(games["total_line"], errors="coerce").to_numpy() if "total_line" in games else np.full(len(games), np.nan)
    t["home_pts"], t["away_pts"] = hs, as_
    t["margin"] = hs - as_
    t["total"] = hs + as_
    t["spread_line"], t["total_line"] = sp, tl
    t["miss_margin"] = t["margin"] - sp                  # >0: home beat the spread
    t["miss_total"] = t["total"] - tl                    # >0: went over
    t["home_cover"] = np.where(np.isnan(t["miss_margin"]) | np.isclose(t["miss_margin"], 0), np.nan,
                               (t["miss_margin"] > 0).astype(float))
    t["over"] = np.where(np.isnan(t["miss_total"]) | np.isclose(t["miss_total"], 0), np.nan,
                         (t["miss_total"] > 0).astype(float))
    return t


def attach_targets(df, games):
    """Merge the target columns onto the feature table (replacing any same-named columns)."""
    t = build_targets(games)
    keep = [c for c in t.columns if c != "game_id"]
    return df.drop(columns=[c for c in keep if c in df.columns]).merge(t, on="game_id", how="left")


def market_report(targets_df, seasons, verbose=True):
    """Per season: how wrong the line is, and the base rates a bettor faces (cover %, over %, pushes)."""
    d = targets_df[targets_df["season"].isin(seasons) & targets_df["miss_margin"].notna()]
    rows = []
    for s, g in d.groupby("season"):
        rows.append(dict(season=int(s), games=len(g),
                         bias_margin=g["miss_margin"].mean(), sd_margin=g["miss_margin"].std(),
                         bias_total=g["miss_total"].mean(), sd_total=g["miss_total"].std(),
                         home_cover=g["home_cover"].mean(), over=g["over"].mean(),
                         push_rate=float((np.isclose(g["miss_margin"], 0)).mean())))
    rep = pd.DataFrame(rows).set_index("season")
    if verbose and len(rep):
        print("\nSTAGE 1: the market baseline (the line's own error; a model with no edge looks exactly like this)")
        print(rep.round(3).to_string())
        print(f"Break-even win rate at -110: {BREAKEVEN_110:.4f}")
    return rep
