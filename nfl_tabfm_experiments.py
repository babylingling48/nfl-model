"""
nfl_tabfm_v3.py -- leak-safe NFL game model with Google TabFM (Python).

Feature groups (each can be switched off in CFG and is ablated one at a time):
  form       points / margin / win rate            pbp        EPA, success, sack/turnover rates
  luck       third-down, INT and fumble rates, Pythagorean gap (regression-to-mean signals)
  pace       plays, pass-rate-over-expected, neutral pass rate
  penalty    penalties committed/drawn by type     player     separation, pressure rate, coverage tendencies
  adjusted   opponent-adjusted offense/defense ratings (points and EPA)
  avail      starters missing (injury report), QB change, QB prior rating
  experience starter experience, rookies, QB experience/draft slot
  churn      share of expected starters new to the team
  oline      OL experience + cohesion (games started together, streak, new faces, synergy)
  coach      head coach / coordinator career ratings   stakes   playoff race position
  playlevel  play-level ridge models (pass EPA, rush EPA, sack rate): opponent/context-adjusted unit edges
  wl_units   unit scores (pass protection, QB, receivers, run | pass rush, coverage, run defense) + means
  wl_weakest weakest unit (min / soft-min), weakest head-to-head matchup, passing-game chain
  referee    crew penalty tendency                     weather  Open-Meteo
  context    Elo, rest, travel, primetime, venue       market   spread, total, implied totals, moneyline prob

Recency: every rolled stat blends short/mid/long exponentially weighted averages of PRIOR games,
roster-driven stats fade faster across offseasons (see leakage_safe.py).

Files needed in this folder: leakage_safe.py context_features.py availability.py ratings.py
pbp_features.py player_features.py weather.py evaluation.py (+ optional coordinators.csv)

    pip install pandas numpy scipy scikit-learn requests nflreadpy "tabfm[pytorch]"
    python test_no_leakage.py && python test_new_features.py       # offline checks
    python nfl_tabfm_v3.py [--margin] [--window-test]
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neural_network import MLPClassifier

import evaluation as ev
from availability import AVAIL_COLS, CHURN_COLS, EXPERIENCE_COLS, GROUPS, OL_COLS, build_availability
from context_features import add_diffs, build_team_table, context_features, norm_team, team_game_long, widen
from leakage_safe import POST_GAME_COLUMNS, assert_no_forbidden
from pbp_features import (LUCK_COLS, PACE_COLS, PEN_COLS, STAT_COLS, pbp_dropbacks, pbp_team_game,
                          penalty_team_game)
from play_ratings import MIN_WEIGHT as PL_MIN_WEIGHT, TARGETS as PL_TARGETS, play_level_ratings
from ratings import STAKE_COLS, adjusted_ratings, market_features, referee_rating, standings_features
from weakest_link import weakest_link_features

GAMES_URL = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"

CFG = dict(
    load_from=2010,                       # warm-up seasons for rolling windows / Elo / ratings
    train_from=2016,                      # first training season (tracking-era data)
    test_seasons=list(range(2020, 2026)),  # walk-forward folds: each trains on EARLIER seasons only
    selection_max=2023,                   # choose groups on folds <= this; treat later folds as a one-time check
    use_pbp=True, use_luck=True, use_pace=True, use_penalties=True, use_player_level=True,
    use_availability=True, use_adjusted=True, use_stakes=True, use_referee=True, use_coaching=True,
    use_playlevel=True, use_weakest=True,
    playlevel_min_weight=PL_MIN_WEIGHT,   # decayed plays needed before play-level ratings are trusted
    use_weather=True, use_market=True,    # use_market=False -> market-free model
    coordinators_csv="coordinators.csv",
    final_groups=None,                    # e.g. ["form", "context", "adjusted"] to override the automatic choice
    margin_sd=13.5,                       # NFL margin spread, used to turn a margin forecast into a win probability
)


# ----------------------------------------------------------------------------- data
def load_games(cfg):
    g = pd.read_csv(GAMES_URL)
    g = g[g["season"] >= cfg["load_from"]].copy()
    g["gameday"] = pd.to_datetime(g["gameday"])
    for c in ("home_team", "away_team"):
        g[c] = norm_team(g[c])
    for c in ("home_coach", "away_coach", "roof", "surface", "gametime", "location", "referee", "game_type"):
        if c not in g.columns:
            g[c] = np.nan
    return g.reset_index(drop=True)


def load_sources(games, cfg):
    """Everything that needs the network. build_dataset() only consumes this dict, so it is testable offline."""
    from availability import load_availability_inputs
    from pbp_features import load_pbp_slim
    seasons = range(cfg["load_from"], int(games["season"].max()) + 1)
    src = {"pbp": load_pbp_slim(seasons)}
    if cfg["use_player_level"]:
        try:
            import player_features
            src["player_level"] = player_features.build_player_level_features(seasons, games)
        except Exception as e:
            print(f"[player-level] skipped: {e}")
    if cfg["use_availability"]:
        try:
            src["snaps"], src["inj"], src["xw"], src["players"] = load_availability_inputs(seasons)
        except Exception as e:
            print(f"[availability] skipped: {e}")
    if cfg["use_weather"]:
        try:
            from weather import get_game_weather
            src["weather"] = get_game_weather(games)
        except Exception as e:
            print(f"[weather] skipped: {e}")
    return src


# ----------------------------------------------------------------------------- features
def pythag(pf, pa, exp=2.37):
    return pf ** exp / (pf ** exp + pa ** exp)


def build_dataset(games, src, cfg, return_tg=False):
    """
    Returns (df, groups, forbidden_raw_names). df has one row per game; `groups` maps group name ->
    feature columns. Every feature uses only earlier games or pre-game facts (see test_new_features.py).
    """
    tg0 = team_game_long(games)
    pbp = src.get("pbp")

    # ---- team-game stats from play-by-play
    team_stats, pen_stats = None, None
    pbp_names, luck_names, pace_names, pen_names = [], [], [], []
    if pbp is not None and (cfg["use_pbp"] or cfg["use_luck"] or cfg["use_pace"]):
        full = pbp_team_game(pbp)
        full["team"] = norm_team(full["team"])
        pbp_names = [c for c in STAT_COLS if c in full.columns] if cfg["use_pbp"] else []
        luck_names = [c for c in LUCK_COLS if c in full.columns] if cfg["use_luck"] else []
        pace_names = [c for c in PACE_COLS if c in full.columns] if cfg["use_pace"] else []
        team_stats = full[["game_id", "team"] + pbp_names + luck_names + pace_names]
    if pbp is not None and cfg["use_penalties"]:
        pen_stats = penalty_team_game(pbp, tg0)
        pen_names = [c for c in PEN_COLS if c in pen_stats.columns]
        team_stats = pen_stats if team_stats is None else team_stats.merge(pen_stats, on=["game_id", "team"], how="outer")

    # ---- player-level team-week stats (separation, pressure rate, coverage tendencies)
    player_stats = None
    pl = src.get("player_level")
    if pl is not None and cfg["use_player_level"]:
        pl = pl.copy()
        pl["team"] = norm_team(pl["team"])
        if pbp is not None:
            pl = pl.merge(pbp_dropbacks(pbp, tg0), on=["game_id", "team"], how="left")
            for num, den, name in (("pressure_allowed", "off_dropbacks", "pressure_rate_allowed"),
                                   ("pressure_generated", "def_dropbacks", "pressure_rate_generated"),
                                   ("blitzed_by_opp", "off_dropbacks", "blitz_rate_faced"),
                                   ("blitzes", "def_dropbacks", "blitz_rate")):
                if num in pl.columns:
                    pl[name] = pl[num] / pl[den].replace(0, np.nan)
        counts = ["pressure_allowed", "pressure_generated", "blitzed_by_opp", "blitzes", "sacks_allowed_pfr",
                  "off_dropbacks", "def_dropbacks"]
        player_stats = pl.drop(columns=[c for c in counts if c in pl.columns])

    tg, team_cols, player_cols = build_team_table(games, team_stats, player_stats,
                                                  cfg["coordinators_csv"], cfg["use_coaching"])

    # ---- availability, experience, churn, OL cohesion (needs snaps + injuries)
    av_cols = []
    if cfg["use_availability"] and "snaps" in src:
        av = build_availability(games, src["snaps"], src["inj"], src["xw"], pbp=pbp, players=src.get("players"))
        tg = tg.merge(av, on=["game_id", "team"], how="left")
        av_cols = [c for c in av.columns if c not in ("game_id", "team")]

    # ---- standings / stakes
    stake_cols = []
    if cfg["use_stakes"]:
        tg = tg.merge(standings_features(games), on=["game_id", "team"], how="left")
        stake_cols = STAKE_COLS

    coach_cols = [c for c in ("hc_rating", "hc_tenure", "dc_rating", "oc_rating") if c in tg.columns]
    rw = lambda cols: [f"{c}_rw" for c in cols]
    side_cols = rw(team_cols + player_cols) + coach_cols + av_cols + stake_cols
    df = widen(games, tg, side_cols)

    def diff(cols):
        nonlocal df
        df, names = add_diffs(df, cols)
        return names

    def both(cols):
        return [f"{c}{s}" for c in cols for s in ("_h", "_a")]

    groups = {}
    groups["form"] = diff(rw(["pf", "pa", "margin", "win"]))
    groups["pbp"] = diff(rw(pbp_names))
    if "off_epa" in pbp_names and "def_epa" in pbp_names:
        for s in ("h", "a"):
            o, d_ = ("h", "a") if s == "h" else ("a", "h")
            df[f"exp_epa_{s}"] = (df[f"off_epa_rw_{o}"] + df[f"def_epa_rw_{d_}"]) / 2   # offense vs the other's defense
        df["d_exp_epa"] = df["exp_epa_h"] - df["exp_epa_a"]
        groups["pbp"].append("d_exp_epa")
    groups["luck"] = diff(rw(luck_names))
    for s in ("h", "a"):                                    # actual vs points-implied win rate: regression signal
        df[f"luck_{s}"] = df[f"win_rw_{s}"] - pythag(df[f"pf_rw_{s}"], df[f"pa_rw_{s}"])
    df["d_luck"] = df["luck_h"] - df["luck_a"]
    groups["luck"] += ["luck_h", "luck_a", "d_luck"]
    groups["pace"] = diff(rw(pace_names))
    groups["penalty"] = diff(rw(pen_names))
    groups["player"] = diff(rw(player_cols))
    groups["coach"] = diff(coach_cols)

    if av_cols:
        core = [c for c in [f"miss_{g}" for g in GROUPS] + ["q_starters_w", "inj_report_present", "qb_change",
                                                              "qb_dropbacks_prior"] if c in av_cols]
        groups["avail"] = both(core) + (diff(["qb_epa_prior"]) + both(["qb_epa_prior"]) if "qb_epa_prior" in av_cols else [])
        exp_cols = [c for c in EXPERIENCE_COLS if c in av_cols]
        groups["experience"] = both(exp_cols) + (diff(["qb_exp_years"]) if "qb_exp_years" in av_cols else [])
        ch = [c for c in CHURN_COLS if c in av_cols]
        groups["churn"] = both(ch) + diff(ch)
        ol = [c for c in OL_COLS if c in av_cols]
        key_ol = [c for c in ("ol_pair_mean", "ol_mean_exp", "ol_unit_streak", "ol_synergy", "ol_n_rookie") if c in ol]
        groups["oline"] = both(ol) + diff(key_ol)
    groups["stakes"] = both(stake_cols)

    # ---- opponent-adjusted ratings (ridge, fit only on earlier games)
    if cfg["use_adjusted"]:
        adj = adjusted_ratings(games, tg0, "pf", "ap")
        if "off_epa" in tg.columns:
            adj = adj.merge(adjusted_ratings(games, tg, "off_epa", "ae"), on="game_id")
        df = df.merge(adj, on="game_id", how="left")
        groups["adjusted"] = [c for c in adj.columns if c != "game_id"]

    # ---- stage 2: play-level models (pass / rush / sack) -> opponent- and context-adjusted unit edges
    if cfg.get("use_playlevel", True) and pbp is not None:
        pl_res = play_level_ratings(pbp, games, min_weight=cfg.get("playlevel_min_weight", PL_MIN_WEIGHT))
        df = df.merge(pl_res, on="game_id", how="left")
        groups["playlevel"] = [f"pl_{t}_edge_{x}" for t in PL_TARGETS for x in ("h", "a", "d")]

    # ---- stage 1: unit scores, weakest link, matchups (inputs are all prior-only)
    if cfg.get("use_weakest", True):
        wl, wl_groups = weakest_link_features(df)
        df = pd.concat([df, wl.drop(columns=[c for c in wl.columns if c in df.columns])], axis=1)
        groups.update(wl_groups)

    # ---- referee crew, context, weather, market
    if cfg["use_referee"] and pen_stats is not None:
        pen_pg = (pen_stats.groupby("game_id")["pen_n"].sum(min_count=1).dropna().rename("pen_total").reset_index())
        df = df.merge(referee_rating(games, pen_pg), on="game_id", how="left")
        groups["referee"] = ["ref_pen_rating"]

    ctx = context_features(games)
    df = df.drop(columns=[c for c in ctx.columns if c != "game_id" and c in df.columns]).merge(ctx, on="game_id", how="left")
    groups["context"] = ["elo_diff", "rest_diff", "short_week_h", "short_week_a", "bye_h", "bye_a", "primetime",
                         "div_game", "grass", "altitude", "neutral", "travel_km_away", "tz_shift_away"]

    wx = src.get("weather")
    if cfg["use_weather"] and wx is not None:
        wx = wx.rename(columns={"temp": "wx_temp", "wind": "wx_wind", "precip": "wx_precip"})
        df = df.merge(wx[["game_id", "wx_temp", "wx_wind", "wx_precip"]], on="game_id", how="left")
        t_fb = pd.to_numeric(df["temp"], errors="coerce") if "temp" in df.columns else np.nan   # nflverse observed
        w_fb = pd.to_numeric(df["wind"], errors="coerce") if "wind" in df.columns else np.nan
        df["wx_temp"] = df["wx_temp"].fillna(t_fb).fillna(60.0)
        df["wx_wind"] = df["wx_wind"].fillna(w_fb).fillna(5.0)
        df["wx_precip"] = df["wx_precip"].fillna(0.0)
        groups["weather"] = ["wx_temp", "wx_wind", "wx_precip", "is_dome"]

    if cfg["use_market"]:
        mk = market_features(games)
        df = df.drop(columns=[c for c in mk.columns if c != "game_id" and c in df.columns]).merge(mk, on="game_id", how="left")
        groups["market"] = [c for c in ("spread_line", "total_line", "implied_home", "implied_away", "ml_prob_home")
                            if c in mk.columns]

    df = df.copy()
    df["home_win"] = np.where(df["home_score"].isna(), np.nan, (df["result"] > 0).astype(float))
    df["is_upcoming"] = (df["home_score"].isna() & (df["gameday"] >= pd.Timestamp.today().normalize())).astype(int)
    groups = {k: [c for c in dict.fromkeys(v) if c in df.columns] for k, v in groups.items()}
    groups = {k: v for k, v in groups.items() if v}
    raw = set(team_cols) | set(player_cols) | {"pressure_allowed", "pressure_generated"}
    return (df, groups, raw, tg) if return_tg else (df, groups, raw)


# ----------------------------------------------------------------------------- evaluation
def walk_forward(df, features, make_model, seasons, train_from, window=None, target="win", sd=13.5):
    """
    Expanding (or fixed-window) walk-forward: each test season is predicted by a model trained ONLY on
    earlier seasons. target='margin' fits a regressor on the point margin and converts it to a win
    probability with a normal curve (sd = margin_sd).
    """
    done = df[df["home_win"].notna() & (df["result"] != 0)]
    out = []
    for s in seasons:
        lo = train_from if window is None else max(train_from, s - window)
        tr = done[(done["season"] >= lo) & (done["season"] < s)]
        te = done[done["season"] == s]
        if tr.empty or te.empty:
            continue
        Xtr = tr[features].fillna(0.0).to_numpy(dtype=np.float32)
        Xte = te[features].fillna(0.0).to_numpy(dtype=np.float32)
        model = make_model()
        if target == "win":
            model.fit(Xtr, tr["home_win"].astype(int).to_numpy())
            p = np.asarray(model.predict_proba(Xte)[:, 1], dtype=float)
        else:
            model.fit(Xtr, tr["result"].to_numpy(dtype=np.float32))
            p = norm.cdf(model.predict(Xte) / sd)
        out.append(pd.DataFrame({"season": s, "game_id": te["game_id"].to_numpy(),
                                 "y": te["home_win"].astype(int).to_numpy(), "p": p}))
    return pd.concat(out, ignore_index=True)


def leak_screen(df, features, warn_auc=0.80):
    """Cheap sanity check: no single pre-game feature should almost perfectly separate winners."""
    done = df[df["home_win"].notna()]
    rows = []
    for c in features:
        x = done[c]
        ok = x.notna()
        if ok.sum() > 200 and x[ok].nunique() > 2:
            a = roc_auc_score(done.loc[ok, "home_win"], x[ok])
            rows.append((c, max(a, 1 - a)))
    rows.sort(key=lambda r: -r[1])
    print("\nTop single-feature AUCs (expect <= ~0.70; market / Elo / ratings are the highest):")
    for c, a in rows[:6]:
        print(f"  {c:35s} {a:.3f}" + ("   <-- SUSPICIOUS" if a > warn_auc else ""))


def make_factories():

    return {

        "logreg": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                C=0.1
            )
        ),
        "mpl": lambda: make_pipeline(
            StandardScaler(),
            MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=0.001,
            learning_rate_init=0.0005,
            max_iter=3000,
            random_state=42,
            )
        ),
        "gbm": lambda: HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.05,
            max_iter=200,
            l2_regularization=1.0,
        ),

        "xgb": lambda: XGBClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        ),

        "lgbm": lambda: LGBMClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.03,
            random_state=42,
            verbose=-1,
        ),

        "cat": lambda: CatBoostClassifier(
            iterations=500,
            depth=4,
            learning_rate=0.03,
            verbose=False,
            random_seed=42,
        ),
    }


def make_tabfm_regressor():
    """Margin model. I could not verify TabFM's regression API: adjust this to the documented one."""
    import tabfm
    from tabfm import tabfm_v1_0_0_pytorch as tabfm_v1_0_0
    Reg = getattr(tabfm, "TabFMRegressor", None)
    if Reg is None:
        raise RuntimeError("tabfm.TabFMRegressor not found -- check the TabFM docs for the regression interface")
    model = tabfm_v1_0_0.load(model_type="regression")
    return lambda: Reg(model=model)


def pick_scores(preds, cfg):
    sel = preds[preds["season"] <= cfg["selection_max"]]
    fin = preds[preds["season"] > cfg["selection_max"]]
    return ev.score(sel["y"], sel["p"]), (ev.score(fin["y"], fin["p"]) if len(fin) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", action="store_true", help="also fit a point-margin model (needs TabFM regressor)")
    ap.add_argument("--window-test", action="store_true", help="test how many seasons of history to train on")
    args = ap.parse_args()
    cfg = CFG

    games = load_games(cfg)
    src = load_sources(games, cfg)
    df, groups, raw, tg = build_dataset(games, src, cfg, return_tg=True)
    all_features = [c for g in groups.values() for c in g]
    assert_no_forbidden(all_features, POST_GAME_COLUMNS | raw)
    leak_screen(df, all_features)
    from diagnostics import ol_hypothesis_check
    ol_hypothesis_check(tg)
    print(f"\n{len(all_features)} features in {len(groups)} groups: " + ", ".join(f"{k}({len(v)})" for k, v in groups.items()))

    fac = make_factories()
    seasons, tf = cfg["test_seasons"], cfg["train_from"]

    # ---- ablation: base = form + context, add one group at a time (TabFM).
    #      wl_weakest is always tested together with wl_units, so it is compared with the AVERAGE-only version.
    base = [g for g in ("form", "context") if g in groups]
    bl = "+".join(base)
    sets = {bl: list(base)}
    for g in [g for g in groups if g not in base]:
        gl = ["wl_units", "wl_weakest"] if g == "wl_weakest" and "wl_units" in groups else [g]
        sets[bl + " + " + " + ".join(gl)] = base + gl
    results = {}
    print(f"\n{'feature set':58s} {'sel logloss':>12s} {'sel acc':>8s} {'final logloss':>14s} {'final acc':>10s}")
    for name, gl in sets.items():
        cols = [c for g in gl for c in groups[g]]
        preds = walk_forward(df, cols, fac["cat"], seasons, tf)
        results[name] = preds
        s_, f_ = pick_scores(preds, cfg)
        print(f"{name:58s} {s_['logloss']:12.4f} {s_['acc']:8.3f} {f_['logloss']:14.4f} {f_['acc']:10.3f}")
    print("Choose groups with the 'sel' columns; treat 'final' as a one-time honest check.")

    def compare(a, b_, title):
        p = results[a].merge(results[b_], on=["season", "game_id", "y"], suffixes=("", "_b"))
        r = ev.paired_bootstrap(p["y"], p["p"], p["p_b"])
        print(f"  {title:44s} diff {r['diff']:+.4f}  95% [{r['lo']:+.4f}, {r['hi']:+.4f}] {'*' if r['significant'] else ''}")

    def sel_diff(a, b_):
        p = results[a].merge(results[b_], on=["season", "game_id", "y"], suffixes=("", "_b"))
        p = p[p["season"] <= cfg["selection_max"]]
        return float((ev.game_logloss(p["y"], p["p"]) - ev.game_logloss(p["y"], p["p_b"])).mean())

    # keep a group only if it lowers log loss on the SELECTION folds (final folds stay untouched)
    chosen = list(base)
    for name, gl in list(sets.items())[1:]:
        if sel_diff(name, bl) < 0:
            chosen += [g for g in gl if g not in chosen]
    if cfg.get("final_groups"):
        chosen = [g for g in cfg["final_groups"] if g in groups]
    features = [c for g in chosen for c in groups[g]]
    print(f"\nGroups kept for the final model: {chosen}  ({len(features)} of {len(all_features)} features)")

    print("\nPaired bootstrap vs base (log-loss difference, negative = set helps; * = outside noise):")
    for name in list(sets)[1:]:
        compare(name, bl, name.replace(bl + " + ", ""))
    u_name = bl + " + wl_units"
    w_name = bl + " + wl_units + wl_weakest"
    if u_name in results and w_name in results:
        print("\nDoes the WEAKEST unit add information beyond the AVERAGE of units?")
        compare(w_name, u_name, "units + weakest  vs  units only")

    # ---- full model vs baselines and an ensemble
    # allp = {name: walk_forward(df, features, f, seasons, tf) for name, f in fac.items()}

    # m = allp["gbm"].rename(columns={"p": "p_tabfm"})
    # for name in ("logreg", "gbm"):
    #     m = m.merge(allp[name].rename(columns={"p": f"p_{name}"}), on=["season", "game_id", "y"])
    # m["p"] = m[["p_tabfm", "p_logreg", "p_gbm"]].mean(axis=1)
    # print("\nChosen groups, walk-forward:")
    # for name, col in (("TabFM", "p_tabfm"), ("Logistic regression", "p_logreg"), ("Gradient boosting", "p_gbm"),
    #                   ("Ensemble (mean of 3)", "p")):
    #     s_ = ev.score(m["y"], m[col])
    #     print(f"  {name:22s} acc {s_['acc']:.3f} | logloss {s_['logloss']:.4f} | brier {s_['brier']:.4f}")
    # vm = games[["game_id"]].assign(p_vegas=ev.vegas_prob(games)).dropna()
    # mv = m.merge(vm, on="game_id")
    # if len(mv):
    #     print(f"  {'Vegas (no-vig moneyline)':22s} acc {np.mean((mv['p_vegas'] >= .5) == (mv['y'] == 1)):.3f} | "
    #           f"logloss {ev.game_logloss(mv['y'], mv['p_vegas']).mean():.4f}   <- the benchmark to beat")

    # # ---- optional: training-window length and a margin target
    # if args.window_test:
    #     print("\nTraining-window test (TabFM, chosen groups):")
    #     for w in (3, 5, 8, None):
    #         q = walk_forward(df, features, fac["tabfm"], seasons, tf, window=w)
    #         s_ = ev.score(q["y"], q["p"])
    #         print(f"  last {w if w else 'all'} seasons: logloss {s_['logloss']:.4f} acc {s_['acc']:.3f}")
    # if args.margin:
    #     try:
    #         q = walk_forward(df, features, make_tabfm_regressor(), seasons, tf, target="margin", sd=cfg["margin_sd"])
    #         s_ = ev.score(q["y"], q["p"])
    #         print(f"\nMargin-target TabFM: acc {s_['acc']:.3f} | logloss {s_['logloss']:.4f}")
    #     except Exception as e:
    #         print(f"\n[margin] skipped: {e}")
    model_names = [
    "logreg",
    "mpl",
    "gbm",
    "xgb",
    "lgbm",
    "cat"
    ]
    for name in model_names:
        print(f"Running {name}...")
    allp = {
    name: walk_forward(
        df,
        features,
        fac[name],
        seasons,
        tf
    )
    for name in model_names
    }

    m = allp["gbm"].rename(columns={"p": "p_gbm"})

    for name in ["logreg","mpl", "xgb", "lgbm", "cat"]:
        m = m.merge(
            allp[name].rename(columns={"p": f"p_{name}"}),
            on=["season", "game_id", "y"]
        )

    m["p"] = (
    0.50 * m["p_cat"]
    + 0.30 * m["p_gbm"]
    + 0.20 * m["p_logreg"]
    )

    print("\nModel Leaderboard:")

    print("\nModel Leaderboard:")

    for name, col in (
        ("Logistic Regression", "p_logreg"),
        ("Neural","p_mpl"),
        ("Gradient Boosting", "p_gbm"),
        ("XGBoost", "p_xgb"),
        ("LightGBM", "p_lgbm"),
        ("CatBoost", "p_cat"),
        ("Ensemble", "p"),
    ):
        s_ = ev.score(m["y"], m[col])

        print(
            f"{name:22s} "
            f"acc {s_['acc']:.3f} | "
            f"logloss {s_['logloss']:.4f} | "
            f"brier {s_['brier']:.4f}"
        )

    vm = games[["game_id"]].assign(
        p_vegas=ev.vegas_prob(games)
    ).dropna()

    mv = m.merge(vm, on="game_id")

    if len(mv):
        print(
            f"  {'Vegas (no-vig moneyline)':22s} "
            f"acc {np.mean((mv['p_vegas'] >= .5) == (mv['y'] == 1)):.3f} | "
            f"logloss {ev.game_logloss(mv['y'], mv['p_vegas']).mean():.4f} "
            f"<- the benchmark to beat"
        )

    cal = ev.platt_walk_forward(m[["season", "y", "p"]])

    print(
        f"\nEnsemble logloss raw "
        f"{ev.score(cal['y'], cal['p'])['logloss']:.4f} -> calibrated "
        f"{ev.score(cal['y'], cal['p_cal'])['logloss']:.4f}"
    )

    print(
        ev.reliability_table(
            cal["y"],
            cal["p_cal"]
        ).round(3).to_string()
    )


    # ---- upcoming games: refit on everything completed, ensemble the three models
    up = df[df["is_upcoming"] == 1].copy()

    if len(up):
        next_week = up["week"].min()
        up = up[up["week"] == next_week].copy()
        done = df[df["home_win"].notna() & (df["result"] != 0) & (df["season"] >= tf)]
        Xh = done[features].fillna(0.0).to_numpy(dtype=np.float32)
        Xu = up[features].fillna(0.0).to_numpy(dtype=np.float32)
        ps = []
        for f in (fac["cat"], fac["gbm"], fac["logreg"]):
            mdl = f()
            mdl.fit(Xh, done["home_win"].astype(int).to_numpy())
            ps.append(mdl.predict_proba(Xu)[:, 1])
        res = up[["gameday", "week", "away_team", "home_team"]].copy()
        res["home_win_prob"] = np.mean(ps, axis=0).round(3)
        res["pick"] = np.where(res["home_win_prob"] >= 0.5, res["home_team"], res["away_team"])
        print("\nUpcoming games (predict only the NEXT week: later weeks lack fresh snap/injury data):")
        print(res.sort_values("gameday").to_string(index=False))


if __name__ == "__main__":
    main()
