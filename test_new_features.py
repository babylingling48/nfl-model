"""
Run:  python test_new_features.py     (no internet / nflreadpy needed)

Unit tests with hand-checked numbers + the "future perturbation" leak test (scramble every
post-game value dated on/after a random cut; features of earlier games must not change).
"""
import numpy as np
import pandas as pd

from leakage_safe import (future_perturbation_test, ewma_prior, ewma_state, recency_blend,
                          shrunk_rating_decay, add_recency)
from context_features import team_game_long
from ratings import adjusted_ratings, standings_features, market_features, referee_rating
from pbp_features import pbp_team_game, penalty_team_game, pbp_dropbacks
from availability import ol_features, build_availability
import evaluation as ev
import nfl_tabfm_v3 as v3
from play_ratings import play_level_ratings
from weakest_link import weakest_link_features, softmin
from diagnostics import ol_hypothesis_check, ols

TEAMS = ["KC", "BUF", "BAL", "MIA", "SF", "DAL", "PHI", "SEA"]


def make_games(teams=TEAMS, seasons=range(2018, 2023), weeks=14, seed=1):
    rng = np.random.default_rng(seed)
    strength = {t: rng.normal(0, 3) for t in teams}
    refs = ["R1", "R2", "R3"]
    rows = []
    for s in seasons:
        start = pd.Timestamp(f"{s}-09-10")
        for w in range(1, weeks + 1):
            order = rng.permutation(teams)
            for i in range(0, len(teams), 2):
                h, a = order[i], order[i + 1]
                d = strength[h] - strength[a]
                rows.append(dict(
                    game_id=f"{s}_{w:02d}_{a}_{h}", season=s, week=w, game_type="REG",
                    gameday=start + pd.Timedelta(days=7 * (w - 1)), gametime="13:00",
                    home_team=h, away_team=a,
                    home_score=max(0, int(rng.normal(24 + d / 2, 9))),
                    away_score=max(0, int(rng.normal(23 - d / 2, 9))),
                    location="Home", home_rest=7, away_rest=7, div_game=0,
                    roof="outdoors", surface="grass", referee=refs[(w + i) % 3],
                    true_d=d, spread_line=d + 1.0, total_line=47.0,
                    home_moneyline=-150, away_moneyline=130,
                    home_coach=f"HC_{h}", away_coach=f"HC_{a}"))
    return pd.DataFrame(rows)


def wide(tg, games, cols):
    H = tg[["game_id", "team"] + cols].rename(columns={c: f"{c}_h" for c in cols})
    A = tg[["game_id", "team"] + cols].rename(columns={c: f"{c}_a" for c in cols})
    df = games[["game_id", "gameday", "home_team", "away_team"]]
    df = df.merge(H, left_on=["game_id", "home_team"], right_on=["game_id", "team"]).drop(columns="team")
    return df.merge(A, left_on=["game_id", "away_team"], right_on=["game_id", "team"]).drop(columns="team")


# ------------------------------------------------------------------ recency weighting math
def test_recency_math():
    ref = [np.nan, np.nan, 1.585786, 2.226541, 3.222682, 4.009494]
    assert np.allclose(ewma_prior([1, 2, 3, 4, 5, 6], [1, 1, 1, 2, 2, 2], 2, 0.5, 2), ref, equal_nan=True, atol=1e-5)
    assert np.allclose(ewma_state([1, 3], [1, 1], 1), [1.0, 3.5 / 1.5])
    ref = [np.nan, np.nan, 1.642403, 2.367962, 3.162403, 4.010745]
    assert np.allclose(recency_blend([1, 2, 3, 4, 5, 6], [1] * 6, (1, 2), (0.7, 0.3), 1.0, 2), ref,
                       equal_nan=True, atol=1e-5)
    d0 = pd.Timestamp("2020-01-01")
    ev = pd.DataFrame({"e": list("AAABBB"), "gameday": [d0 + pd.Timedelta(days=x) for x in (0, 30, 60) * 2],
                       "v": [10, 20, 30, 0, 0, 0], "n": 1.0})
    q = pd.DataFrame({"e": list("AAAAC"), "gameday": [d0 + pd.Timedelta(days=x) for x in (0, 30, 60, 90, 60)]})
    r = shrunk_rating_decay(ev, q, "e", 2, 30, "r")["r"].to_numpy()
    assert np.allclose(r, [0, 6, 10, 14.347826, 7.5], atol=1e-5), r
    print("PASS  recency math: EWMA, offseason retain, blend, decayed shrunk rating (matches reference values)")


# ------------------------------------------------------------------ ratings, standings, market, referee
def test_ratings_and_context(games):
    tg = team_game_long(games)
    ap = adjusted_ratings(games, tg, "pf", "ap")
    m = games.merge(ap, on="game_id")
    late = m[(m.season >= 2020) & m.ap_exp_diff.notna()]
    corr = np.corrcoef(late["ap_exp_diff"], late["true_d"])[0, 1]
    assert corr > 0.6, corr
    print(f"PASS  adjusted ratings recover true team strength (corr {corr:.2f} with the hidden truth)")

    pen = pd.DataFrame({"game_id": games["game_id"], "gameday": games["gameday"],
                        "pen_total": np.random.default_rng(5).integers(8, 20, len(games)).astype(float)})

    def build(games, pen):
        tg = team_game_long(games)
        a = adjusted_ratings(games, tg, "pf", "ap")
        s = standings_features(games)
        h = games[["game_id", "gameday", "home_team", "away_team"]].merge(a, on="game_id")
        h = h.merge(s.rename(columns={c: f"{c}_h" for c in s.columns if c not in ("game_id", "team")}),
                    left_on=["game_id", "home_team"], right_on=["game_id", "team"]).drop(columns="team")
        h = h.merge(s.rename(columns={c: f"{c}_a" for c in s.columns if c not in ("game_id", "team")}),
                    left_on=["game_id", "away_team"], right_on=["game_id", "team"]).drop(columns="team")
        h = h.merge(referee_rating(games, pen[["game_id", "pen_total"]]), on="game_id")
        return h

    out = build(games, pen)
    feats = [c for c in out.columns if c not in ("game_id", "gameday", "home_team", "away_team")]
    assert out[feats].notna().any().all(), "vacuous: a feature is all-NaN"
    future_perturbation_test(build, dict(games=games, pen=pen),
                             {"games": ("gameday", ["home_score", "away_score"]), "pen": ("gameday", ["pen_total"])},
                             feats, n_trials=4)
    print(f"PASS  no look-ahead: adjusted ratings, standings/stakes, referee crew ({len(feats)} features)")


def test_standings_unit():
    g = pd.DataFrame([
        dict(game_id="w1", season=2022, gameday=pd.Timestamp("2022-09-11"), game_type="REG",
             home_team="BUF", away_team="MIA", home_score=24, away_score=17),
        dict(game_id="w2", season=2022, gameday=pd.Timestamp("2022-09-18"), game_type="REG",
             home_team="MIA", away_team="NE", home_score=20, away_score=10),
        dict(game_id="w3", season=2022, gameday=pd.Timestamp("2022-09-25"), game_type="REG",
             home_team="BUF", away_team="NE", home_score=np.nan, away_score=np.nan)])
    s = standings_features(g).set_index(["game_id", "team"])
    buf, ne = s.loc[("w3", "BUF")], s.loc[("w3", "NE")]
    assert buf.win_pct_before == 1.0 and buf.gb_div == 0 and buf.gb_cut == 1 and buf.games_left == 16
    assert ne.win_pct_before == 0.0 and ne.gb_div == 1 and ne.gb_cut == 0 and ne.eliminated == 0
    assert s.loc[("w1", "BUF")].win_pct_before == 0.0          # nothing played before week 1
    print("PASS  standings: records are as of the day BEFORE each game (hand-checked mini season)")


def test_market():
    g = pd.DataFrame({"game_id": ["x"], "spread_line": [3.0], "total_line": [45.0],
                      "home_moneyline": [-150], "away_moneyline": [130]})
    m = market_features(g).iloc[0]
    assert m.implied_home == 24.0 and m.implied_away == 21.0
    assert abs(m.ml_prob_home - 0.6 / (0.6 + 100 / 230)) < 1e-9
    print("PASS  market: implied team totals and no-vig moneyline probability")


# ------------------------------------------------------------------ pbp aggregators (hand-checked)
def test_pbp_aggregators():
    cols = ["game_id", "posteam", "defteam", "play_type", "epa", "success", "pass", "rush", "sack",
            "interception", "fumble_lost", "qb_dropback", "wp", "down", "third_down_converted",
            "third_down_failed", "half_seconds_remaining", "pass_oe"]
    rows = [  # team X offense (4 plays) then team Y offense (2 plays), game G1
        ["G1", "X", "Y", "pass", 0.5, 1, 1, 0, 0, 0, 0, 1, 0.5, 1, 0, 0, 1000, 10],
        ["G1", "X", "Y", "run", -0.1, 0, 0, 1, 0, 0, 0, 0, 0.5, 2, 0, 0, 900, -5],
        ["G1", "X", "Y", "pass", 0.3, 1, 1, 0, 0, 0, 0, 1, 0.5, 3, 1, 0, 800, 20],
        ["G1", "X", "Y", "pass", -2.0, 0, 1, 0, 0, 1, 0, 1, 0.5, 3, 0, 1, 700, 0],
        ["G1", "Y", "X", "pass", 0.1, 1, 1, 0, 0, 0, 0, 1, 0.5, 1, 0, 0, 600, 0],
        ["G1", "Y", "X", "run", 0.0, 0, 0, 1, 0, 0, 0, 0, 0.5, 2, 0, 0, 500, 0]]
    pbp = pd.DataFrame(rows, columns=cols)
    t = pbp_team_game(pbp).set_index("team")
    x = t.loc["X"]
    assert abs(x.off_epa - (-0.325)) < 1e-9 and abs(x.def_epa - 0.05) < 1e-9
    assert x.off_plays == 4 and abs(x.off_third_rate - 0.5) < 1e-9 and abs(x.off_int_rate - 1 / 3) < 1e-9
    assert abs(x.off_pass_oe - 6.25) < 1e-9 and abs(x.off_neutral_pass_rate - 0.5) < 1e-9
    assert x.def_int_rate == 0.0 and t.loc["Y"].off_plays == 2
    print("PASS  pbp aggregators: EPA core, third-down/interception luck stats, pace, neutral pass rate")

    tg0 = pd.DataFrame({"game_id": ["G1", "G1", "G2", "G2"], "team": ["X", "Y", "X", "Y"],
                        "opp": ["Y", "X", "Y", "X"], "pf": [20, 17, np.nan, np.nan]})
    pen = pd.DataFrame({"game_id": "G1", "penalty": 1, "penalty_team": ["X", "X", "Y"],
                        "penalty_type": ["False Start", "Offensive Holding", "Defensive Pass Interference"],
                        "penalty_yards": [5, 10, 15]})
    r = penalty_team_game(pen, tg0).set_index(["game_id", "team"])
    px, py = r.loc[("G1", "X")], r.loc[("G1", "Y")]
    assert px.pen_n == 2 and px.pen_yds == 15 and px.pen_false_start == 1 and px.pen_off_holding == 1
    assert px.pen_drawn_n == 1 and px.pen_drawn_yds == 15 and py.pen_n == 1 and py.pen_dpi == 1 and py.pen_drawn_n == 2
    assert r.loc["G2"]["pen_n"].isna().all()
    print("PASS  penalties: committed/drawn by type; unplayed games stay NaN")

    d = pbp_dropbacks(pbp, tg0[tg0.game_id == "G1"]).set_index("team")
    assert d.loc["X", "off_dropbacks"] == 3 and d.loc["X", "def_dropbacks"] == 1
    print("PASS  dropbacks: offense and faced-by-defense counts")


# ------------------------------------------------------------------ offensive-line cohesion (hand-checked)
def test_ol_cohesion():
    def mk(tgi, ids, snaps=60):
        return pd.DataFrame({"team": "A", "tgi": tgi, "gsis_id": ids, "off_snaps": snaps, "share": 0.9,
                             "share_ewm": 0.9, "group": "OL", "rookie_year": 2015.0, "starts_incl": 20.0,
                             "draft_pick": 100.0})
    s = pd.concat([mk(t, [f"P{i}" for i in range(1, 6)]) for t in range(3)] +
                  [mk(t, ["P1", "P2", "P3", "P4", "P6"]) for t in (3, 4)] + [mk(4, ["P7"], snaps=10)])
    keys = pd.DataFrame({"game_id": [f"A{i}" for i in range(6)], "team": "A", "tgi": range(6), "season": 2020})
    none = pd.DataFrame({"game_id": [], "team": [], "gsis_id": [], "status": []})
    f = ol_features(keys, s, none).set_index("game_id").loc["A5"]
    assert f.ol_pair_mean == 3.8 and f.ol_pair_min == 2 and f.ol_unit_streak == 2 and f.ol_new_faces == 0
    assert f.ol_n_rookie == 0 and f.ol_mean_exp == 5 and f.ol_n_inexp == 0 and f.ol_mean_draft_pick == 100
    inj = pd.DataFrame({"game_id": ["A5"], "team": ["A"], "gsis_id": ["P6"], "status": ["out"]})
    f = ol_features(keys, s, inj).set_index("game_id").loc["A5"]
    assert f.ol_pair_mean == 3.0 and f.ol_pair_min == 0 and f.ol_new_faces == 1 and f.ol_unit_streak == 0
    print("PASS  OL cohesion: pair co-starts (3.8 avg / 2 min), 2-game streak; an injured lineman breaks it")


# ------------------------------------------------------------------ mock sources for a full offline pipeline run
def make_sources(games, seed=11):
    from test_no_leakage import make_player_data
    rng = np.random.default_rng(seed)
    snaps, inj, xw, _ = make_player_data(games)
    rows = []
    for g in games.itertuples():
        for team, opp in ((g.home_team, g.away_team), (g.away_team, g.home_team)):
            for k in range(14):
                is_pen = k >= 12
                typ = "no_play" if is_pen else ("pass" if k % 2 == 0 else "run")
                rows.append(dict(
                    game_id=g.game_id, gameday=g.gameday, season=g.season, week=g.week, posteam=team, defteam=opp,
                    play_type=typ, epa=rng.normal(0, 1), success=float(rng.random() < 0.45),
                    **{"pass": float(typ == "pass"), "rush": float(typ == "run")},
                    sack=float(typ == "pass" and rng.random() < 0.06),
                    interception=float(typ == "pass" and rng.random() < 0.03), fumble_lost=float(rng.random() < 0.01),
                    qb_dropback=float(typ == "pass"), wp=rng.uniform(0.1, 0.9), down=1 + k % 3,
                    third_down_converted=float(k % 3 == 2 and rng.random() < 0.4),
                    third_down_failed=float(k % 3 == 2 and rng.random() < 0.6),
                    half_seconds_remaining=900 - 20 * k, pass_oe=rng.normal(0, 8),
                    passer_player_id=f"{team}_QB0" if typ == "pass" else None,
                    penalty=float(is_pen), penalty_team=team if is_pen else None,
                    penalty_type="False Start" if is_pen else None, penalty_yards=5.0 if is_pen else np.nan))
    pbp = pd.DataFrame(rows)
    pl = pd.DataFrame([dict(game_id=g.game_id, team=t, wr_separation=rng.normal(3, 0.5),
                            pressure_allowed=float(rng.integers(5, 20)), pressure_generated=float(rng.integers(5, 20)),
                            blitzed_by_opp=float(rng.integers(3, 12)), blitzes=float(rng.integers(3, 12)))
                       for g in games.itertuples() for t in (g.home_team, g.away_team)])
    pid = xw["gsis_id"]
    players = pd.DataFrame({"gsis_id": pid, "rookie_season": rng.integers(2012, 2021, len(pid)).astype(float),
                            "draft_year": np.nan, "draft_pick": rng.integers(1, 250, len(pid)).astype(float)})
    wx = pd.DataFrame({"game_id": games["game_id"], "temp": rng.normal(60, 15, len(games)),
                       "wind": rng.uniform(0, 20, len(games)), "precip": rng.uniform(0, 0.2, len(games))})
    return dict(pbp=pbp, snaps=snaps, inj=inj, xw=xw, players=players, player_level=pl, weather=wx)


def test_availability_with_players(games):
    src = make_sources(games)
    av = build_availability(games, src["snaps"], src["inj"], src["xw"], pbp=src["pbp"], players=src["players"])
    assert av["starter_exp_mean"].notna().any() and av["n_rookie_starters"].notna().any()
    assert av["starter_churn"].nunique() >= 2 and av["qb_exp_years"].notna().any() and av["ol_pair_mean"].notna().any()
    print("PASS  availability with players table: experience, churn, QB experience, OL cohesion all populated")


def test_full_pipeline(games):
    """The WHOLE v3 feature build, offline, on mock sources: runs end to end and cannot see the future."""
    g = games.assign(result=games["home_score"] - games["away_score"])
    src = make_sources(g)
    cfg = dict(v3.CFG, coordinators_csv=None, playlevel_min_weight=300.0)   # mock has few plays per game
    static = {k: src[k] for k in ("inj", "xw", "players", "weather")}

    def build(games, pbp, snaps, player_level):
        df, groups, raw = v3.build_dataset(games, dict(pbp=pbp, snaps=snaps, player_level=player_level, **static), cfg)
        feats = [c for grp in groups.values() for c in grp]
        build.groups = groups
        return df[["game_id", "gameday"] + feats]

    out = build(g, src["pbp"], src["snaps"], src["player_level"])
    groups = build.groups
    feats = [c for c in out.columns if c not in ("game_id", "gameday")]
    expected = {"form", "pbp", "luck", "pace", "penalty", "player", "coach", "avail", "experience", "churn",
                "oline", "stakes", "adjusted", "playlevel", "wl_units", "wl_weakest", "referee", "context",
                "weather", "market"}
    assert expected <= set(groups), expected - set(groups)
    dead = [c for c in feats if out[c].isna().all()]
    assert not dead, f"features that are always NaN: {dead}"
    print(f"      v3 builds {len(feats)} features in {len(groups)} groups: " + ", ".join(f"{k}({len(v)})" for k, v in groups.items()))

    perturb = {
        "games": ("gameday", ["home_score", "away_score"]),
        "pbp": ("gameday", ["epa", "success", "sack", "interception", "fumble_lost", "qb_dropback", "wp", "pass", "rush",
                            "third_down_converted", "third_down_failed", "pass_oe", "penalty_yards", "penalty"]),
        "snaps": ("gameday", ["offense_snaps", "offense_pct", "defense_pct"]),
        "player_level": ("_d", ["wr_separation", "pressure_allowed", "pressure_generated", "blitzed_by_opp", "blitzes"]),
    }
    dates = g.set_index("game_id")["gameday"]
    pl = src["player_level"].assign(_d=src["player_level"]["game_id"].map(dates))
    future_perturbation_test(build, dict(games=g, pbp=src["pbp"], snaps=src["snaps"], player_level=pl),
                             perturb, feats, n_trials=3)
    print(f"PASS  no look-ahead through the ENTIRE v3 pipeline ({len(feats)} features)")

    # the evaluation harness runs on the built dataset (cheap models, mock labels)
    df, groups, _, tg = v3.build_dataset(g, src, cfg, return_tg=True)
    diag = ol_hypothesis_check(tg, verbose=False)
    assert "pressure_rate_allowed" in diag and {"coef", "se", "t"} <= set(diag["pressure_rate_allowed"].columns)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.1))
    allf = [c for grp in groups.values() for c in grp]
    wf = v3.walk_forward(df, allf, mk, [2020, 2021, 2022], 2018)
    sc = ev.score(wf["y"], wf["p"])
    cal = ev.platt_walk_forward(wf)
    bs = ev.paired_bootstrap(wf["y"], wf["p"], np.full(len(wf), 0.5), n_boot=300)
    assert len(wf) > 100 and 0 < sc["logloss"] < 2 and "p_cal" in cal and len(ev.reliability_table(wf["y"], wf["p"])) > 0
    assert set(bs) == {"diff", "lo", "hi", "significant"}
    print("PASS  harness: walk-forward, Platt calibration, paired bootstrap, reliability table run on the built dataset")


# ------------------------------------------------------------------ stage 2: play-level models
def make_play_mock(games, seed=21):
    rng = np.random.default_rng(seed)
    teams = sorted(set(games.home_team) | set(games.away_team))
    off_p = {t: rng.normal(0, 0.15) for t in teams}        # true pass-offense quality
    def_p = {t: rng.normal(0, 0.15) for t in teams}        # true pass defense (positive = allows more EPA)
    off_s = {t: rng.normal(0, 0.02) for t in teams}        # true tendency to give up sacks
    rows = []
    for g in games.itertuples():
        for team, opp, ptype in ((g.home_team, g.away_team, "home"), (g.away_team, g.home_team, "away")):
            for k in range(65):
                db = k < 40
                rows.append((g.game_id, g.gameday, team, opp, "pass" if db else "run",
                             (off_p[team] + def_p[opp] if db else 0.0) + rng.normal(0, 1.0),
                             float(db), float(db and rng.random() < 0.07 + off_s[team]), 0.5,
                             1 + k % 4, 5 + k % 10, 20 + k, rng.normal(0, 7), ptype))
    pbp = pd.DataFrame(rows, columns=["game_id", "gameday", "posteam", "defteam", "play_type", "epa", "qb_dropback",
                                      "sack", "wp", "down", "ydstogo", "yardline_100", "score_differential", "posteam_type"])
    return pbp, off_p, def_p, off_s


def test_play_level(games):
    pbp, off_p, def_p, off_s = make_play_mock(games)
    res = play_level_ratings(pbp, games)
    m = games.merge(res, on="game_id")
    first = m[(m.season == 2018) & (m.week == 1)]
    assert first["pl_pass_off_h"].isna().all(), "ratings must be NaN before any plays have been seen"
    late = m[(m.season >= 2020)]
    c1 = np.corrcoef(late["pl_pass_off_h"], late["home_team"].map(off_p))[0, 1]
    c2 = np.corrcoef(late["pl_pass_def_a"], late["away_team"].map(def_p))[0, 1]
    c3 = np.corrcoef(late["pl_sack_off_h"], late["home_team"].map(off_s))[0, 1]
    assert c1 > 0.6 and c2 > 0.6 and c3 > 0.5, (c1, c2, c3)
    print(f"PASS  play-level ridge models recover hidden team effects (pass off {c1:.2f}, pass def {c2:.2f}, sack {c3:.2f})")

    def build(games, pbp):
        return games[["game_id", "gameday"]].merge(play_level_ratings(pbp, games), on="game_id")

    feats = [c for c in res.columns if c != "game_id"]
    future_perturbation_test(build, dict(games=games, pbp=pbp),
                             {"pbp": ("gameday", ["epa", "sack", "qb_dropback", "wp"])}, feats, n_trials=3)
    print(f"PASS  no look-ahead: play-level ratings are scored from sums that exclude the game's own date ({len(feats)} features)")


# ------------------------------------------------------------------ stage 1: weakest link (hand-checked)
def test_weakest_link_unit():
    assert abs(softmin(np.array([[-1.0, 1.0]]))[0] - (-np.log(np.cosh(1.0)))) < 1e-12
    units = {"off": {"u1": [("x", 1, 1.0), ("nope", 1, 1.0)],              # missing component is skipped
                     "u2": [("y", 1, 1.0)],
                     "u3": [("x", -1, 1.0), ("y", 1, 0.5)]},                 # sign and weights
             "def": {"ghost": [("nothing_here", 1, 1.0)]}}                   # no usable components: no column
    # 4 games in ONE (season, week) -> 8 team-sides; x is +-1 sd around its mean, y is the mirror image
    df = pd.DataFrame({"season": 2020, "week": 1, "x_h": [1, 3, 1, 3.], "x_a": [1, 3, 1, 3.],
                       "y_h": [3, 1, 3, 1.], "y_a": [3, 1, 3, 1.]})
    f, groups = weakest_link_features(df, units=units)
    assert "wl_ghost_h" not in f.columns
    assert np.allclose(f["wl_u1_h"], [-1, 1, -1, 1]) and np.allclose(f["wl_u2_h"], [1, -1, 1, -1])
    assert np.allclose(f["wl_u3_h"], [1.0, -1.0, 1.0, -1.0])                  # (-(-1) + .5*1)/1.5 = 1
    assert np.allclose(f["wl_off_min_h"], -1.0)                               # the weakest unit, whichever it is
    assert np.allclose(f["wl_off_mean_h"][[0, 2]], 1 / 3)                     # the average hides it: (-1+1+1)/3
    assert np.allclose(f["wl_off_softmin_h"][[0, 2]], -np.log((np.exp(1) + 2 * np.exp(-1)) / 3))
    assert {"wl_units", "wl_weakest"} == set(groups)
    print("PASS  weakest link: unit scores, signs/weights, missing components, min vs mean vs soft-min (hand-checked)")


def test_ols():
    x = np.linspace(0, 1, 200)
    t = ols(2 + 3 * x, np.column_stack([np.ones(200), x]), ["a", "b"])
    assert np.allclose(t["coef"], [2, 3], atol=1e-8)
    print("PASS  diagnostics: OLS recovers known coefficients")


# ------------------------------------------------------------------ main() dry run (mock data, cheap models, no TabFM)
def test_main_dry_run(games, extra_args=()):
    import contextlib, io, sys
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    g = games.assign(result=games["home_score"] - games["away_score"]).copy()
    src = make_sources(g)
    up = (g["season"] == g["season"].max()) & (g["week"] == g["week"].max())          # last week = "upcoming"
    g.loc[up, ["home_score", "away_score", "result"]] = np.nan
    g.loc[up, "gameday"] = pd.Timestamp.today().normalize() + pd.Timedelta(days=3)

    cheap = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.1))
    old = (v3.load_games, v3.load_sources, v3.make_factories, dict(v3.CFG), sys.argv)
    v3.load_games = lambda cfg: g
    v3.load_sources = lambda games, cfg: src
    v3.make_factories = lambda: {"tabfm": cheap, "logreg": cheap,
                                 "gbm": lambda: HistGradientBoostingClassifier(max_depth=2, max_iter=30)}
    v3.CFG.update(coordinators_csv=None, playlevel_min_weight=300.0, train_from=2018,
                  test_seasons=[2020, 2021, 2022], selection_max=2021)
    sys.argv = ["nfl_tabfm_v3.py", *extra_args]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            v3.main()
    finally:
        v3.load_games, v3.load_sources, v3.make_factories, cfg_old, sys.argv = old
        v3.CFG.clear(); v3.CFG.update(cfg_old)
    out = buf.getvalue()
    if "--window-test" in extra_args:
        assert "Training-window test" in out and "last 3 seasons" in out
        print("PASS  main() --window-test path runs")
        return
    for must in ("Groups kept for the final model", "Paired bootstrap vs base", "Does the WEAKEST unit add",
                 "Chosen groups, walk-forward", "Ensemble (mean of 3)", "calibrated", "Upcoming games"):
        assert must in out, f"main() output is missing: {must}"
    print("PASS  main() end to end (ablation, group selection, bootstrap, ensemble, calibration, upcoming games)")


if __name__ == "__main__":
    games = make_games()
    test_recency_math()
    test_market()
    test_standings_unit()
    test_pbp_aggregators()
    test_ratings_and_context(games)
    test_ol_cohesion()
    test_availability_with_players(games)
    test_weakest_link_unit()
    test_ols()
    test_play_level(games)
    test_full_pipeline(games)
    test_main_dry_run(games)
    test_main_dry_run(games, extra_args=("--window-test",))
    print("\nAll v3 tests passed.")
