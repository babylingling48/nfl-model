"""
Run:  python test_distribution.py     (no internet, no TabFM)

Each test plants a KNOWN structure in synthetic games and checks the machinery finds it:
  * key-number lumps (extra mass on margins of 3, 7, ...) and a game-specific spread
  * probability arithmetic (pmf sums to 1, cdf/push/over/under), edge and Kelly math (hand-checked)
  * calibration at alternate lines flags a model that ignores the lumps and passes one that learned them
  * a book that prices alternate lines with a plain bell curve is beaten by the lump-aware model, and a model
    that prices like the book finds nothing
  * the season-by-season harness never trains on the test season or later
"""
import numpy as np
import pandas as pd

import alt_lines as al
import score_distribution as sd


def true_theta():
    th = np.zeros(sd.ABS_MAX + 1)
    th[[1, 2, 4, 5, 8, 9]] = -0.15                     # key numbers steal mass from their neighbours
    th[3], th[7], th[6], th[10], th[14] = 0.70, 0.55, 0.30, 0.35, 0.30
    return th


def lumpy_world(n=10000, seed=0, sigma=12.0, sigma_fn=None, feats=None):
    """Margins drawn from  normal kernel x exp(theta[|m|])  around a half-point 'market line'."""
    rng = np.random.default_rng(seed)
    base = np.floor(rng.normal(0, 5, n)) + 0.5                          # the market line (home favoured if > 0)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    sig = np.full(n, sigma) if sigma_fn is None else sigma_fn(x1)
    logk = sd.log_kernel(sd.MARGIN_SUPPORT, base, sig)
    P = sd.pmf_from(logk, true_theta(), sd.MARGIN_SUPPORT)
    u = rng.random(n)
    idx = (np.cumsum(P, axis=1) < u[:, None]).sum(axis=1)
    return pd.DataFrame({"game_id": np.arange(n).astype(str), "season": 2016 + np.arange(n) * 10 // n,
                         "margin": sd.MARGIN_SUPPORT[np.minimum(idx, len(sd.MARGIN_SUPPORT) - 1)].astype(float),
                         "spread_line": base, "x1": x1, "x2": x2}), P


# ------------------------------------------------------------------ probability arithmetic
def test_pmf_math():
    support = np.arange(-2, 3)
    P = np.array([[0.1, 0.2, 0.4, 0.2, 0.1]])
    over, under, push = al.side_probs(P, support, np.array([0.0]))
    assert np.allclose([over[0], under[0], push[0]], [0.3, 0.3, 0.4])
    over, under, push = al.side_probs(P, support, np.array([0.5]))
    assert np.allclose([over[0], under[0], push[0]], [0.3, 0.7, 0.0])
    over, under, push = al.side_probs(P, support, np.array([-0.5]))
    assert np.allclose([over[0], under[0]], [0.7, 0.3])
    over, under, push = al.side_probs(P, support, np.array([9.5]))             # beyond the support
    assert np.allclose([over[0], under[0]], [0.0, 1.0])
    d = 100 / 110 + 1                                                            # -110 in decimal odds
    assert abs(al.edge_per_unit(0.55, 0.0, d) - 0.05) < 1e-4
    assert abs(al.edge_per_unit(0.5, 0.1, 2.0) - 0.10) < 1e-12                   # push returns the stake
    assert abs(al.kelly_fraction(0.55, 0.0, d) - 0.055) < 1e-3
    assert al.kelly_fraction(0.40, 0.0, d) == 0.0
    print("PASS  probability math: over/under/push at any threshold, edge per unit, Kelly (hand-checked)")


# ------------------------------------------------------------------ the lumps are found
def test_tilt_recovery():
    df, _ = lumpy_world()
    tr, te = df[df.season < 2024], df[df.season >= 2024]
    base = sd.DistributionModel("margin", tilt=False).fit(tr)
    til = sd.DistributionModel("margin", tilt=True).fit(tr)
    th, tt = til.theta_, true_theta()
    assert th[3] > 0.45 and th[7] > 0.3 and th[3] > th[2] and th[3] > th[4]
    assert np.corrcoef(th[:15], tt[:15])[0, 1] > 0.85, np.corrcoef(th[:15], tt[:15])[0, 1]
    s0, P0 = base.pmf(te)
    s1, P1 = til.pmf(te)
    assert np.allclose(P1.sum(axis=1), 1.0)
    ls0, ls1 = sd.log_score(P0, s0, te.margin).mean(), sd.log_score(P1, s1, te.margin).mean()
    assert ls1 - ls0 > 0.01, (ls0, ls1)
    freq3 = float((np.abs(te.margin) == 3).mean())
    assert abs(P1[:, np.abs(s1) == 3].sum(axis=1).mean() - freq3) < 0.012 < abs(P0[:, np.abs(s0) == 3].sum(axis=1).mean() - freq3) + 0.012
    print(f"PASS  key-number lumps recovered (theta[3]={th[3]:.2f}, theta[7]={th[7]:.2f}); held-out log score +{ls1 - ls0:.3f} vs a plain bell curve")


# ------------------------------------------------------------------ game-specific spread is found
def test_scale_recovery():
    rng = np.random.default_rng(3)
    n = 12000
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    sig = np.exp(2.45 + 0.25 * x1)
    base = np.floor(rng.normal(0, 5, n)) + 0.5
    df = pd.DataFrame({"season": 2016, "margin": np.round(base + rng.normal(size=n) * sig), "spread_line": base,
                       "x1": x1, "x2": x2})
    m = sd.DistributionModel("margin", scale_cols=["x1", "x2"]).fit(df)
    assert abs(m.b0_ - 2.45) < 0.08 and abs(m.w_[0] - 0.25) < 0.05 and abs(m.w_[1]) < 0.05, (m.b0_, m.w_)
    print(f"PASS  game-specific spread recovered (log-sigma intercept {m.b0_:.2f}, slope {m.w_[0]:.2f} vs true 2.45 / 0.25, noise feature {m.w_[1]:+.2f})")


# ------------------------------------------------------------------ calibration at alternate lines
def test_calibration():
    df, _ = lumpy_world(n=30000, seed=1)                 # ~9,000 held-out games (like ~30 real seasons of data)
    tr, te = df[df.season < 2023], df[df.season >= 2023]
    base = sd.DistributionModel("margin", tilt=False).fit(tr)
    til = sd.DistributionModel("margin", tilt=True).fit(tr)
    offs = np.arange(-14, 15)
    cal = {}
    for name, m in (("plain", base), ("lumpy", til)):
        support, P = m.pmf(te)
        cal[name] = al.calibration_by_line(P, support, te.spread_line, te.margin, offs, min_n=300)
    key_lines = [l for l in (2.5, 3.5, 6.5, 7.5, -2.5, -3.5, -6.5, -7.5) if l in cal["plain"].index]
    plain_max, lumpy_max = cal["plain"].loc[key_lines, "z"].abs().max(), cal["lumpy"].loc[key_lines, "z"].abs().max()
    assert plain_max > 3.5 and lumpy_max < 3.5 and lumpy_max < 0.6 * plain_max, (plain_max, lumpy_max)
    print(f"PASS  alt-line calibration: a bell curve is off by up to |z|={plain_max:.1f} around key numbers; "
          f"the lump-aware model's worst line is |z|={lumpy_max:.1f}")


# ------------------------------------------------------------------ pricing vs a book that ignores the lumps
def test_backtest_vs_naive_book():
    df, P_all = lumpy_world(n=20000, seed=5)
    keep = (df.season >= 2024).to_numpy()
    tr, te = df[~keep].copy(), df[keep].copy()
    P_true = P_all[keep]                              # the TRUE distribution of every test game (known in a simulation)
    plain = sd.DistributionModel("margin", tilt=False).fit(tr)
    lumpy = sd.DistributionModel("margin", tilt=True).fit(tr)
    support, P_book = plain.pmf(te)                  # the book prices alternate lines with a plain bell curve
    _, P_us = lumpy.pmf(te)
    vig = 1.03
    base, actual, offs = te.spread_line.to_numpy(), te.margin.to_numpy(), np.arange(-14, 15)

    def book_price(base_line, k, side):
        po, pu, _ = al.side_probs(P_book, support, base_line + k)
        return 1.0 / (np.where(side == "over", po, pu) * vig)       # 3% overround on every price

    bets = al.backtest_alt_lines(P_us, support, base, actual, offs, book_price, min_edge=0.02)
    ours = al.summarize_bets(bets)
    mimic = al.summarize_bets(al.backtest_alt_lines(P_book, support, base, actual, offs, book_price, min_edge=0.02))
    assert ours["bets"] > 500 and ours["roi"] > 0 and mimic["bets"] == 0

    # exact expected profit of the chosen bets under the TRUE distribution (no sampling noise)
    true_edge = []
    for (k, side), g in bets.groupby(["offset", "side"]):
        po, pu, pp = al.side_probs(P_true[g["game"].to_numpy()], support, base[g["game"].to_numpy()] + k)
        true_edge.append(al.edge_per_unit(po if side == "over" else pu, pp, g["odds"].to_numpy()))
    true_edge = float(np.concatenate(true_edge).mean())
    # the safety property: the chosen bets have a real edge AND the model does not overstate it
    # (it is conservative here: ridge shrinks the learned key-number weights a little)
    assert true_edge > 0.015 and ours["avg_edge"] < true_edge + 0.01, (true_edge, ours["avg_edge"])
    print(f"PASS  lump-aware model vs a bell-curve book: true expected edge {true_edge:+.1%} per bet "
          f"(model estimated {ours['avg_edge']:+.1%}, i.e. conservative); realized ROI {ours['roi']:+.1%} on "
          f"{ours['bets']} bets but its 95% interval [{ours['lo']:+.1%}, {ours['hi']:+.1%}] is wide")
    print("      (even a real 3% edge is not statistically visible in ROI over ~4,000 games: judge by calibration)")


# ------------------------------------------------------------------ the harness cannot see the future
def test_no_future():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"game_id": np.arange(400).astype(str), "season": np.repeat(np.arange(2016, 2024), 50),
                       "margin": rng.normal(0, 13, 400), "spread_line": rng.normal(0, 3, 400)})
    log = []

    class Spy:
        def fit(self, tr):
            self.train_max = tr["season"].max()
            return self
        def pmf(self, te):
            log.append((self.train_max, te["season"].min()))
            return sd.MARGIN_SUPPORT, np.full((len(te), len(sd.MARGIN_SUPPORT)), 1 / len(sd.MARGIN_SUPPORT))
    sd.walk_forward_dist(df, lambda: Spy(), [2020, 2021, 2022, 2023], 2016)
    assert len(log) == 4 and all(a < b for a, b in log)
    print("PASS  harness: every fold fits only on seasons strictly before the test season")


# ------------------------------------------------------------------ price ladder + the runner on mock data
def test_ladder():
    support = np.arange(-2, 3)
    lad = al.fair_price_ladder([0.1, 0.2, 0.4, 0.2, 0.1], support, 0.0, [0, 1])
    assert np.allclose(lad.loc[0, ["p_over", "p_under", "p_push"]], [0.3, 0.3, 0.4])
    assert abs(lad.loc[0, "fair_over"] - 1 / 0.3) < 1e-9
    assert np.allclose(lad.loc[1, ["p_over", "p_under", "p_push"]], [0.1, 0.7, 0.2])
    print("PASS  fair-price ladder: over/under/push and fair decimal odds at each alternate line (hand-checked)")


def test_runner_integration():
    import contextlib, io
    import nfl_tabfm_v3 as v3
    import run_stage34 as r34
    import test_new_features as tnf
    from targets import attach_targets

    g = tnf.make_games()
    g = g.assign(result=g["home_score"] - g["away_score"])
    src = tnf.make_sources(g)
    up = (g["season"] == g["season"].max()) & (g["week"] == g["week"].max())            # last week = upcoming
    g.loc[up, ["home_score", "away_score", "result"]] = np.nan
    g.loc[up, "gameday"] = pd.Timestamp.today().normalize() + pd.Timedelta(days=3)
    cfg = dict(v3.CFG, coordinators_csv=None, playlevel_min_weight=300.0, train_from=2018)
    df, groups, _ = v3.build_dataset(g, src, cfg)
    df = attach_targets(df, g)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = r34.run(df, [2020, 2021, 2022], 2018, 2021)
        r34.ladders(df, g, cfg)
    text = buf.getvalue()
    for must in ("=== MARGIN", "=== TOTAL", "best on the selection folds", "Calibration at alternate lines", "fair prices"):
        assert must in text, f"runner output is missing: {must}"
    assert set(out) == {"margin", "total"} and all(np.isfinite(rows["logp"]).all() for rows, _, _ in out["margin"].values())
    print("PASS  run_stage34 end to end on mock data (variants, bootstrap, calibration, fair-price ladders for upcoming games)")


if __name__ == "__main__":
    test_pmf_math()
    test_tilt_recovery()
    test_scale_recovery()
    test_calibration()
    test_backtest_vs_naive_book()
    test_no_future()
    test_ladder()
    test_runner_integration()
    print("\nAll distribution-layer tests passed.")
