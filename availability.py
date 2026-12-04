"""
Who is actually playing, how experienced they are, and how well the offensive line fits together.
Built from snap counts + injury reports (+ play-by-play for QB quality, players table for experience).

Leak-safety design
  * "Starters" for game g come ONLY from snap counts of games BEFORE g: a player's role is a
    recency-weighted snap share (half-life 2 appearances, fading across seasons) through the previous game.
  * This week's injury report (issued before kickoff) says which of them are Out/Doubtful.
  * Experience uses static facts (rookie year, draft pick) and career starts counted from earlier games.
  * OL cohesion counts only games before g. QB quality = decayed career EPA/dropback before g's date.

Depth charts are deliberately NOT used: their snapshot timing in nflverse can't be verified
(and the format changed in 2025), so they risk post-game information. Lagged snap shares carry
the same "who starts" signal leak-free.
"""
from itertools import combinations

import numpy as np
import pandas as pd

from context_features import norm_team
from leakage_safe import ewma_state, shrunk_rating_decay, QB_HALFLIFE_DAYS

POS_GROUP = {
    "QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR_TE", "TE": "WR_TE",
    "T": "OL", "OT": "OL", "G": "OL", "OG": "OL", "C": "OL", "OL": "OL",
    "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL",
    "LB": "LB", "ILB": "LB", "OLB": "LB", "MLB": "LB",
    "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "DB": "DB",
}
GROUPS = ["QB", "RB", "WR_TE", "OL", "DL", "LB", "DB"]
OUT_STATUS = {"out", "doubtful"}
QUESTIONABLE = {"questionable"}
STARTER_SHARE = 0.5
SNAP_HALFLIFE = 2          # appearances: judge a player's role mostly on his last couple of games
SNAP_RETAIN = 0.5          # ... and let it fade across seasons
OL_WINDOW = 34             # team games (~2 seasons) over which linemen "starting together" is counted

AVAIL_COLS = [f"miss_{g}" for g in GROUPS] + ["q_starters_w", "inj_report_present", "qb_change",
                                              "qb_epa_prior", "qb_dropbacks_prior"]
EXPERIENCE_COLS = ["starter_exp_mean", "n_rookie_starters", "qb_exp_years", "qb_draft_pick"]
CHURN_COLS = ["starter_churn"]
OL_COLS = ["ol_new_faces", "ol_changes_prev", "ol_unit_streak", "ol_pair_mean", "ol_pair_min",
           "ol_n_rookie", "ol_mean_exp", "ol_min_exp", "ol_n_inexp", "ol_mean_starts_log",
           "ol_mean_draft_pick", "ol_synergy"]


def load_availability_inputs(seasons):
    import nflreadpy as nfl
    seasons = list(seasons)
    snaps = nfl.load_snap_counts(seasons).to_pandas()
    inj = nfl.load_injuries(seasons).to_pandas()
    xw = nfl.load_ff_playerids().to_pandas()           # gsis_id <-> pfr_id crosswalk
    players = nfl.load_players().to_pandas()           # rookie season / draft info (static facts)
    return snaps, inj, xw, players


def team_game_keys(games):
    h = games[["game_id", "season", "week", "gameday", "home_team"]].rename(columns={"home_team": "team"})
    a = games[["game_id", "season", "week", "gameday", "away_team"]].rename(columns={"away_team": "team"})
    k = pd.concat([h, a], ignore_index=True).sort_values(["team", "gameday"]).reset_index(drop=True)
    k["tgi"] = k.groupby("team").cumcount()           # n-th game ever for that team
    return k


def _num(df, name):
    return pd.to_numeric(df[name], errors="coerce") if name in df.columns else pd.Series(np.nan, index=df.index)


def prepare_players(players):
    """gsis_id -> rookie_year, draft_pick. Static attributes: no look-ahead."""
    if players is None or "gsis_id" not in players.columns:
        return pd.DataFrame({"gsis_id": [], "rookie_year": [], "draft_pick": []})
    rk = pd.DataFrame({"gsis_id": players["gsis_id"],
                       "rookie_year": _num(players, "rookie_season").fillna(_num(players, "draft_year"))})
    rk["draft_pick"] = _num(players, "draft_pick").fillna(260.0) if "draft_pick" in players.columns else np.nan
    return rk.dropna(subset=["gsis_id"]).drop_duplicates("gsis_id")


def prepare_snaps(snaps, xw, keys, players=None):
    s = snaps.drop(columns=["game_id", "gameday", "tgi"], errors="ignore").copy()
    s["team"] = norm_team(s["team"])
    s = s[s["position"].isin(POS_GROUP)].copy()
    s["group"] = s["position"].map(POS_GROUP)

    off = s["offense_pct"].fillna(0.0).astype(float)
    de = s["defense_pct"].fillna(0.0).astype(float)
    share = np.maximum(off, de)
    pos = share[share > 0]
    if len(pos) and pos.median() > 1.5:                # units check (percent vs fraction), robust to outliers
        share = share / 100.0
    s["share"] = share
    s["off_snaps"] = s["offense_snaps"].fillna(0.0).astype(float)

    x = xw[["gsis_id", "pfr_id"]].dropna().drop_duplicates("pfr_id")
    s = s.merge(x, left_on="pfr_player_id", right_on="pfr_id", how="left")
    rate = s["gsis_id"].notna().mean() if len(s) else 0.0
    print(f"[availability] snap-count rows matched to gsis_id: {rate:.1%}")
    s = s.dropna(subset=["gsis_id"])
    s = s.merge(keys[["season", "week", "team", "game_id", "gameday", "tgi"]],
                on=["season", "week", "team"], how="inner")
    s = s.drop_duplicates(["gsis_id", "game_id"]).sort_values(["gsis_id", "gameday"]).reset_index(drop=True)

    sh, se = s["share"].to_numpy(), s["season"].to_numpy()
    share_ewm = np.full(len(s), np.nan)
    starts = np.zeros(len(s))
    for idx in s.groupby("gsis_id", sort=False).indices.values():
        share_ewm[idx] = ewma_state(sh[idx], se[idx], SNAP_HALFLIFE, SNAP_RETAIN)   # inclusive of this game
        starts[idx] = np.cumsum(sh[idx] >= STARTER_SHARE)                            # career starts incl. this game
    s["share_ewm"], s["starts_incl"] = share_ewm, starts
    return s.merge(prepare_players(players), on="gsis_id", how="left")


def prepare_injuries(inj, keys):
    i = inj.copy()
    i["team"] = norm_team(i["team"])
    i["status"] = i["report_status"].astype(str).str.strip().str.lower()
    i = i.merge(keys[["season", "week", "team", "game_id"]], on=["season", "week", "team"], how="inner")
    return (i[["game_id", "team", "gsis_id", "status"]]
            .dropna(subset=["gsis_id"]).drop_duplicates(["game_id", "gsis_id"], keep="last"))


def starters_for_next_game(s, keys):
    """Starters as known at the END of each team's game p, re-keyed to the team's NEXT game g."""
    st = s[(s["share_ewm"] >= STARTER_SHARE) & (s["share"] > 0)].copy()
    st["tgi_next"] = st["tgi"] + 1
    nxt = keys[["team", "tgi", "game_id", "season"]].rename(
        columns={"tgi": "tgi_next", "game_id": "gid", "season": "g_season"})
    st = st.merge(nxt, on=["team", "tgi_next"], how="inner")
    st["exp_years"] = st["g_season"] - st["rookie_year"]
    # roster churn: did this player play >= 4 games for THIS team last season? (entirely earlier data)
    cnt = s.groupby(["team", "gsis_id", "season"]).size().rename("prev_games").reset_index()
    cnt["g_season"] = cnt["season"] + 1
    st = st.merge(cnt[["team", "gsis_id", "g_season", "prev_games"]], on=["team", "gsis_id", "g_season"], how="left")
    st["returning"] = (st["prev_games"].fillna(0) >= 4).astype(float)
    return st[["gid", "team", "gsis_id", "group", "share_ewm", "exp_years", "returning"]]


def missing_starter_features(keys, st, inj_p):
    i = inj_p.rename(columns={"game_id": "gid"})
    m = st.merge(i, on=["gid", "team", "gsis_id"], how="left")
    m["w_out"] = np.where(m["status"].isin(OUT_STATUS), m["share_ewm"], 0.0)
    m["w_q"] = np.where(m["status"].isin(QUESTIONABLE), m["share_ewm"], 0.0)

    piv = (m.pivot_table(index=["gid", "team"], columns="group", values="w_out", aggfunc="sum", fill_value=0.0)
             .reindex(columns=GROUPS, fill_value=0.0))
    piv.columns = [f"miss_{c}" for c in piv.columns]
    q = m.groupby(["gid", "team"])["w_q"].sum().rename("q_starters_w")

    av = m[~m["status"].isin(OUT_STATUS)].copy()                     # experience/churn of who is available
    av["w_exp"] = av["share_ewm"].where(av["exp_years"].notna(), 0.0)
    av["x_exp"] = av["exp_years"].fillna(0.0) * av["w_exp"]
    av["rookie"] = (av["exp_years"] <= 0).astype(float)
    av["not_ret"] = (1.0 - av["returning"]) * av["share_ewm"]
    ex = av.groupby(["gid", "team"]).agg(x=("x_exp", "sum"), w=("w_exp", "sum"), n_rookie_starters=("rookie", "sum"),
                                         nr=("not_ret", "sum"), sw=("share_ewm", "sum"))
    ex["starter_exp_mean"] = ex["x"] / ex["w"].replace(0, np.nan)
    ex["starter_churn"] = ex["nr"] / ex["sw"].replace(0, np.nan)
    ex = ex[["starter_exp_mean", "n_rookie_starters", "starter_churn"]]

    feats = piv.join(q, how="outer").join(ex, how="outer").reset_index().rename(columns={"gid": "game_id"})
    present = (inj_p.groupby(["game_id", "team"]).size().rename("inj_report_present").clip(upper=1).reset_index())
    out = (keys[["game_id", "team"]].merge(feats, on=["game_id", "team"], how="left")
               .merge(present, on=["game_id", "team"], how="left"))
    fill = [f"miss_{g}" for g in GROUPS] + ["q_starters_w", "inj_report_present"]
    out[fill] = out[fill].fillna(0.0)             # 0 = nothing missing; inj_report_present says if data exists
    return out


def expected_qb(keys, s, inj_p):
    """Previous game's QB, unless he is Out/Doubtful this week -> best other QB from the last 4 games."""
    qb = s[s["group"] == "QB"][["team", "tgi", "gsis_id", "off_snaps"]]
    top = (qb.sort_values("off_snaps", ascending=False).drop_duplicates(["team", "tgi"])
             .rename(columns={"gsis_id": "prev_qb", "tgi": "tgi_prev"})[["team", "tgi_prev", "prev_qb"]])
    k = keys[["game_id", "team", "tgi"]].copy()
    k["tgi_prev"] = k["tgi"] - 1
    k = k.merge(top, on=["team", "tgi_prev"], how="left")
    k = k.merge(inj_p.rename(columns={"gsis_id": "prev_qb", "status": "prev_status"}),
                on=["game_id", "team", "prev_qb"], how="left")
    k["prev_out"] = k["prev_status"].isin(OUT_STATUS)

    parts = []
    for off in range(4):                               # QB snaps from the 4 games before g
        t = qb.rename(columns={"tgi": "tgi_src"}).copy()
        t["tgi"] = t["tgi_src"] + 1 + off
        parts.append(t)
    w = pd.concat(parts).merge(keys[["game_id", "team", "tgi"]], on=["team", "tgi"], how="inner")
    w = w.groupby(["game_id", "team", "gsis_id"], as_index=False)["off_snaps"].sum()
    w = w.merge(k[["game_id", "team", "prev_qb"]], on=["game_id", "team"], how="left")
    w = w[w["gsis_id"] != w["prev_qb"]]
    w = w.merge(inj_p.rename(columns={"status": "st"}), on=["game_id", "team", "gsis_id"], how="left")
    w = w[~w["st"].isin(OUT_STATUS)]
    backup = (w.sort_values("off_snaps", ascending=False).drop_duplicates(["game_id", "team"])
                [["game_id", "team", "gsis_id"]].rename(columns={"gsis_id": "backup_qb"}))
    k = k.merge(backup, on=["game_id", "team"], how="left")
    k["exp_qb"] = k["prev_qb"].where(~k["prev_out"], k["backup_qb"])
    k["qb_change"] = k["prev_out"].astype(float)
    return k[["game_id", "team", "exp_qb", "qb_change"]]


def ol_features(keys, s, inj_p, window=OL_WINDOW):
    """
    Offensive line experience + cohesion. Lineup for game g = last game's five (top OL by snaps),
    minus anyone Out/Doubtful this week, refilled from last game's other linemen.
      ol_pair_mean    average number of prior games (last ~2 seasons) each PAIR of the five started together
      ol_pair_min     the least-familiar pair
      ol_unit_streak  consecutive games the same five started (0 if the lineup changed for g)
      ol_new_faces / ol_changes_prev   lineup churn this week / last week
      ol_n_rookie, ol_mean_exp, ol_min_exp, ol_n_inexp (<16 career starts), ol_mean_starts_log   experience
      ol_synergy      cohesion x experience: (pair_mean / window) * mean log career starts
    """
    ol = s[s["group"] == "OL"].sort_values(["team", "tgi", "off_snaps", "share"],
                                           ascending=[True, True, False, False], kind="stable")
    by = {k: g for k, g in ol.groupby(["team", "tgi"], sort=False)}
    top5 = {k: g["gsis_id"].head(5).tolist() for k, g in by.items()}
    outs = inj_p[inj_p["status"].isin(OUT_STATUS)]
    out_map = {k: set(g["gsis_id"]) for k, g in outs.groupby(["game_id", "team"])}

    info = {}
    for tm, k in keys.groupby("team"):
        k = k.sort_values("tgi")
        lineups = [top5.get((tm, int(i)), []) for i in k["tgi"]]
        ids = sorted({p for l in lineups for p in l})
        col = {p: i for i, p in enumerate(ids)}
        M = np.zeros((len(lineups), max(len(ids), 1)), dtype=bool)
        for i, l in enumerate(lineups):
            for p in l:
                M[i, col[p]] = True
        key = [tuple(sorted(l)) if len(l) == 5 else None for l in lineups]
        streak = np.zeros(len(lineups), dtype=int)
        for i in range(len(lineups)):
            if key[i] is None:
                streak[i] = 0
            elif i > 0 and key[i - 1] is not None and key[i] == key[i - 1]:
                streak[i] = streak[i - 1] + 1
            else:
                streak[i] = 1
        info[tm] = (M, col, streak)

    rows = []
    for r in keys.itertuples(index=False):
        tm, ti, gid, gs = r.team, int(r.tgi), r.game_id, r.season
        res = {"game_id": gid, "team": tm}
        base = top5.get((tm, ti - 1)) if ti >= 1 else None
        if base and len(base) == 5:
            M, col, streak = info[tm]
            out_set = out_map.get((gid, tm), set())
            cand = by[(tm, ti - 1)].drop_duplicates("gsis_id")
            order = cand.sort_values("share_ewm", ascending=False, kind="stable")["gsis_id"].tolist()
            fill = [p for p in order if p not in base and p not in out_set]
            S = ([p for p in base if p not in out_set] + fill)[:5]

            res["ol_new_faces"] = float(len(set(S) - set(base)))
            res["ol_unit_streak"] = float(streak[ti - 1]) if (len(S) == 5 and set(S) == set(base)) else 0.0
            prev2 = top5.get((tm, ti - 2)) if ti >= 2 else None
            res["ol_changes_prev"] = float(5 - len(set(base) & set(prev2))) if prev2 and len(prev2) == 5 else np.nan
            if len(S) >= 2:
                lo = max(0, ti - window)                    # prior team games only: rows lo .. ti-1
                cnt = [int((M[lo:ti, col[a]] & M[lo:ti, col[b]]).sum()) if (a in col and b in col) else 0
                       for a, b in combinations(S, 2)]
                res["ol_pair_mean"], res["ol_pair_min"] = float(np.mean(cnt)), float(min(cnt))
            d = cand.set_index("gsis_id").reindex(S)
            ex = gs - d["rookie_year"]
            stt = d["starts_incl"]
            res["ol_n_rookie"] = float((ex <= 0).sum())
            res["ol_mean_exp"] = float(ex.mean()) if ex.notna().any() else np.nan
            res["ol_min_exp"] = float(ex.min()) if ex.notna().any() else np.nan
            res["ol_n_inexp"] = float((stt < 16).sum())
            res["ol_mean_starts_log"] = float(np.log1p(stt).mean()) if stt.notna().any() else np.nan
            res["ol_mean_draft_pick"] = float(d["draft_pick"].mean()) if "draft_pick" in d and d["draft_pick"].notna().any() else np.nan
            if "ol_pair_mean" in res and not np.isnan(res["ol_mean_starts_log"]):
                res["ol_synergy"] = res["ol_pair_mean"] / window * res["ol_mean_starts_log"]
        rows.append(res)
    out = pd.DataFrame(rows)
    for c in OL_COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out[["game_id", "team"] + OL_COLS]


def qb_events(pbp, keys):
    p = pbp[(pbp["qb_dropback"] == 1) & pbp["passer_player_id"].notna() & pbp["epa"].notna()]
    ev = (p.groupby(["passer_player_id", "game_id"])
            .agg(v=("epa", "sum"), n=("epa", "size")).reset_index()
            .rename(columns={"passer_player_id": "qb"}))
    dates = keys[["game_id", "gameday"]].drop_duplicates("game_id")
    return ev.merge(dates, on="game_id", how="inner")


def build_availability(games, snaps, inj, xw, pbp=None, players=None, qb_k=150):
    """One row per (game_id, team): missing starters, experience, churn, QB change/rating, OL cohesion."""
    keys = team_game_keys(games)
    s = prepare_snaps(snaps, xw, keys, players)
    inj_p = prepare_injuries(inj, keys)

    st = starters_for_next_game(s, keys)
    out = missing_starter_features(keys, st, inj_p)

    qb = expected_qb(keys, s, inj_p)
    out = out.merge(qb[["game_id", "team", "qb_change"]], on=["game_id", "team"], how="left")
    out["qb_change"] = out["qb_change"].fillna(0.0)

    rk = prepare_players(players)
    qq = keys[["game_id", "team", "gameday", "season"]].merge(
        qb[["game_id", "team", "exp_qb"]], on=["game_id", "team"]).merge(
        rk, left_on="exp_qb", right_on="gsis_id", how="left")
    out = out.merge(pd.DataFrame({"game_id": qq["game_id"], "team": qq["team"],
                                  "qb_exp_years": qq["season"] - qq["rookie_year"],
                                  "qb_draft_pick": qq["draft_pick"]}), on=["game_id", "team"], how="left")

    if pbp is not None:
        ev = qb_events(pbp, keys)
        q = qq[["game_id", "team", "gameday", "exp_qb"]].rename(columns={"exp_qb": "qb"})
        r = shrunk_rating_decay(ev, q[["qb", "gameday"]], by="qb", k=qb_k, halflife_days=QB_HALFLIFE_DAYS,
                                out="qb_epa_prior")
        q = q.assign(qb_epa_prior=r["qb_epa_prior"].to_numpy(), qb_dropbacks_prior=r["qb_epa_prior_n"].to_numpy())
        out = out.merge(q[["game_id", "team", "qb_epa_prior", "qb_dropbacks_prior"]], on=["game_id", "team"], how="left")

    return out.merge(ol_features(keys, s, inj_p), on=["game_id", "team"], how="left")
