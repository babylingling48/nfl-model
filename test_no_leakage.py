"""
Run:  python test_no_leakage.py        (no internet or nflreadpy needed)

Runs the "future perturbation" leak test on synthetic data: post-game values dated on/after a
random cut date are replaced with noise, and every feature of games up to the cut must be
bit-for-bit unchanged. A deliberately leaky feature must FAIL the same test (negative control).
"""
import os
import re
import tempfile
import numpy as np
import pandas as pd

from leakage_safe import future_perturbation_test, lagged_rolling, shrunk_rating
from context_features import team_game_long, coach_features, context_features
from availability import build_availability


# ------------------------------------------------------------------ synthetic league
def make_games(n_teams=8, seasons=(2020, 2021, 2022), weeks=14, seed=1):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(n_teams)]
    strength = {t: rng.normal(0, 3) for t in teams}
    rows = []
    for s in seasons:
        start = pd.Timestamp(f"{s}-09-10")
        for w in range(1, weeks + 1):
            order = rng.permutation(teams)
            for i in range(0, n_teams, 2):
                h, a = order[i], order[i + 1]
                d = strength[h] - strength[a]
                coach = lambda t: "HC_X" if (t == "T0" and s == 2022 and w >= 8) else f"HC_{t}"
                rows.append(dict(
                    game_id=f"{s}_{w:02d}_{a}_{h}", season=s, week=w,
                    gameday=start + pd.Timedelta(days=7 * (w - 1)), gametime="13:00",
                    home_team=h, away_team=a,
                    home_score=max(0, int(rng.normal(24 + d / 2, 9))),
                    away_score=max(0, int(rng.normal(23 - d / 2, 9))),
                    location="Home", home_rest=7, away_rest=7, div_game=0,
                    roof="outdoors", surface="grass",
                    home_coach=coach(h), away_coach=coach(a)))
    return pd.DataFrame(rows)


def wide(roll, games, side_cols):
    H = roll[["game_id", "team"] + side_cols].rename(columns={c: f"{c}_h" for c in side_cols})
    A = roll[["game_id", "team"] + side_cols].rename(columns={c: f"{c}_a" for c in side_cols})
    df = games[["game_id", "gameday", "home_team", "away_team"]]
    df = df.merge(H, left_on=["game_id", "home_team"], right_on=["game_id", "team"]).drop(columns="team")
    df = df.merge(A, left_on=["game_id", "away_team"], right_on=["game_id", "team"]).drop(columns="team")
    feats = []
    for c in side_cols:
        df[f"d_{c}"] = df[f"{c}_h"] - df[f"{c}_a"]
        feats.append(f"d_{c}")
    return df, feats


# ------------------------------------------------------------------ test 1: rolling + coach + Elo
def build_core(games):
    tg = team_game_long(games)
    roll = lagged_rolling(tg, "team", ["pf", "pa", "margin", "win"], windows=(3, 6))
    roll = coach_features(roll)                       # head-coach rating + tenure
    side = [c for c in roll.columns if re.search(r"_r\d+$", c)] + ["hc_rating", "hc_tenure"]
    df, feats = wide(roll, games, side)
    df = df.merge(context_features(games)[["game_id", "elo_diff"]], on="game_id")
    return df[["game_id", "gameday"] + feats + ["elo_diff"]]


def build_leaky(games):                                # deliberately WRONG: no shift(1)
    tg = team_game_long(games)
    tg["leak"] = tg.groupby("team")["margin"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    df, feats = wide(tg, games, ["leak"])
    return df[["game_id", "gameday"] + feats]


def test_core(games):
    out = build_core(games)
    feats = [c for c in out.columns if c not in ("game_id", "gameday")]
    assert out[feats].notna().any().all(), "vacuous test: a feature is all-NaN"
    future_perturbation_test(build_core, {"games": games},
                             {"games": ("gameday", ["home_score", "away_score"])}, feats, n_trials=5)
    print(f"PASS  rolling form + head-coach rating + Elo ({len(feats)} features)")

    leaky_feats = ["d_leak"]
    try:
        future_perturbation_test(build_leaky, {"games": games},
                                 {"games": ("gameday", ["home_score", "away_score"])}, leaky_feats, n_trials=5)
    except AssertionError:
        print("PASS  negative control: the leaky feature was caught")
    else:
        raise SystemExit("FAIL  the test did not catch a deliberately leaky feature")


# ------------------------------------------------------------------ test 2: coordinators
def test_coordinators(games):
    rows = []
    for t in sorted(set(games.home_team)):
        for s in sorted(set(games.season)):
            name = "DC_X" if (t == "T0" and s == 2020) or (t == "T1" and s >= 2021) else f"DC_{t}"
            rows.append((t, s, "DC", name, "", ""))
    path = os.path.join(tempfile.mkdtemp(), "coordinators.csv")
    pd.DataFrame(rows, columns=["team", "season", "role", "name", "from_week", "to_week"]).to_csv(path, index=False)

    def build(games):
        tg = team_game_long(games)
        tg["def_epa"] = tg["pa"] / 30.0               # stand-in for EPA allowed (a function of outcomes)
        tg = coach_features(tg, path)
        return tg[["game_id", "gameday", "team", "dc_rating"]]

    out = build(games)
    x = out[(out.team == "T1") & (out.gameday == out.gameday[out.game_id.str.startswith("2021_01")].iloc[0])]
    assert abs(x["dc_rating"].iloc[0] - out["dc_rating"].mean()) > 1e-6, "DC_X history did not follow him to T1"
    future_perturbation_test(build, {"games": games}, {"games": ("gameday", ["home_score", "away_score"])},
                             ["dc_rating"], key=("game_id", "team"), n_trials=5)
    print("PASS  coordinator ratings follow the person across teams and use only prior games")


# ------------------------------------------------------------------ test 3: shrunk_rating arithmetic
def test_shrunk_rating():
    d = pd.to_datetime(["2020-09-10", "2020-09-17", "2020-09-24"] * 2)
    ev = pd.DataFrame({"e": ["A"] * 3 + ["B"] * 3, "gameday": d, "v": [10, 20, 30, 0, 0, 0], "n": 1.0})
    r = shrunk_rating(ev, ev[["e", "gameday"]], by="e", k=2, out="r")
    a = r[r["e"] == "A"]["r"].to_numpy()
    assert np.allclose(a, [0.0, (10 + 2 * 5) / 3, (30 + 2 * 7.5) / 4]), a
    print("PASS  shrunk_rating: a game never rates itself; league mean uses earlier dates only")
    dup = pd.DataFrame({"t": ["x", "x"], "gameday": pd.to_datetime(["2020-01-01"] * 2), "v": [1, 2]})
    try:
        lagged_rolling(dup, "t", ["v"])
    except ValueError:
        print("PASS  lagged_rolling rejects two games for one team on the same date")
    else:
        raise SystemExit("FAIL  duplicate team-date was accepted")


# ------------------------------------------------------------------ test 4: availability (snaps + injuries + QB)
SLOTS = [("QB", 1), ("RB", 1), ("WR", 3), ("TE", 1), ("T", 2), ("G", 2), ("C", 1),
         ("DE", 2), ("DT", 2), ("LB", 3), ("CB", 3), ("S", 2)]
OFFENSE = {"QB", "RB", "WR", "TE", "T", "G", "C"}


def make_player_data(games, seed=3):
    rng = np.random.default_rng(seed)
    snaps, inj, pbp = [], [], []
    roster = {t: [(f"{t}_{pos}{j}", pos, j < n) for pos, n in SLOTS for j in range(n + (pos == "QB"))]
              for t in sorted(set(games.home_team))}
    skill = {pid: rng.normal(0, 0.15) for ps in roster.values() for pid, pos, _ in ps if pos == "QB"}
    for g in games.itertuples():
        for t in (g.home_team, g.away_team):
            present = {pid: (rng.random() < 0.9) for pid, pos, st in roster[t] if st}
            qb_starter = f"{t}_QB0"
            for pid, pos, st in roster[t]:
                if pos == "QB" and not st:
                    play = not present[qb_starter]
                elif st:
                    play = present[pid]
                else:
                    play = rng.random() < 0.3
                share = (0.95 if st else 0.2) if play else 0.0
                if pos == "QB" and not st and play:
                    share = 1.0
                if play:
                    snaps.append(dict(season=g.season, week=g.week, team=t, position=pos, player=pid,
                                      pfr_player_id=pid + "_pfr", game_id=g.game_id, gameday=g.gameday,
                                      offense_snaps=round(65 * share) if pos in OFFENSE else 0,
                                      offense_pct=share if pos in OFFENSE else 0.0,
                                      defense_pct=0.0 if pos in OFFENSE else share))
                if st and not present[pid] and rng.random() < 0.8:
                    inj.append(dict(season=g.season, week=g.week, team=t, gsis_id=pid, report_status="Out"))
                elif st and present[pid] and rng.random() < 0.1:
                    inj.append(dict(season=g.season, week=g.week, team=t, gsis_id=pid, report_status="Questionable"))
                if pos == "QB" and play:
                    for _ in range(5):
                        pbp.append(dict(game_id=g.game_id, gameday=g.gameday, passer_player_id=pid,
                                        qb_dropback=1, epa=rng.normal(0.05 + skill[pid], 0.8)))
    ids = [pid for ps in roster.values() for pid, _, _ in ps]
    xw = pd.DataFrame({"gsis_id": ids, "pfr_id": [i + "_pfr" for i in ids]})
    return pd.DataFrame(snaps), pd.DataFrame(inj), xw, pd.DataFrame(pbp)


def test_availability(games):
    snaps, inj, xw, pbp = make_player_data(games)

    def build(games, snaps, inj, xw, pbp):
        av = build_availability(games, snaps, inj, xw, pbp=pbp)
        return av.merge(games[["game_id", "gameday"]], on="game_id")

    av = build(games, snaps, inj, xw, pbp)
    feats = [c for c in av.columns if c not in ("game_id", "team", "gameday")]
    assert av["miss_OL"].sum() > 0 and av["qb_change"].sum() > 0 and av["qb_epa_prior"].notna().sum() > 0, \
        "vacuous test: availability features are empty"
    future_perturbation_test(
        build, dict(games=games, snaps=snaps, inj=inj, xw=xw, pbp=pbp),
        {"snaps": ("gameday", ["offense_snaps", "offense_pct", "defense_pct"]), "pbp": ("gameday", ["epa"])},
        feats, key=("game_id", "team"), n_trials=4)
    print(f"PASS  availability: starters missing, QB change, QB prior EPA ({len(feats)} features)")


# ------------------------------------------------------------------ test 5: weather windowing (mocked API)
def test_weather():
    import weather
    t0 = pd.Timestamp("2023-10-01 00:00", tz="UTC")
    times = pd.date_range(t0, periods=72, freq="h")
    weather.fetch_hourly = lambda lat, lon, start, end, historical: pd.DataFrame(
        {"time": times, "temp": np.arange(72, dtype=float), "wind": 5.0, "precip": 0.01})
    g = pd.DataFrame({"game_id": ["a", "b", "c"], "season": 2023,
                      "gameday": pd.to_datetime(["2023-10-01"] * 3), "gametime": "13:00",
                      "home_team": ["DEN", "DEN", "DEN"], "roof": ["outdoors", "dome", "outdoors"],
                      "location": ["Home", "Home", "Neutral"]})
    out = weather.get_game_weather(g, cache_path=os.path.join(tempfile.mkdtemp(), "w.csv"), today="2024-01-01", pause=0)
    a = out.set_index("game_id")
    assert abs(a.loc["a", "temp"] - 18.0) < 1e-9, a.loc["a"]     # 13:00 EDT = 17:00 UTC -> hours 17,18,19
    assert a.loc["b", "temp"] == 70.0 and a.loc["b", "precip"] == 0.0
    assert np.isnan(a.loc["c", "temp"])                           # neutral site: left for the caller
    print("PASS  weather: kickoff converted ET->UTC, 3h window, domes set indoor, neutral sites left NaN")


if __name__ == "__main__":
    games = make_games()
    test_shrunk_rating()
    test_core(games)
    test_coordinators(games)
    test_availability(games)
    test_weather()
    print("\nAll leakage tests passed.")
