"""
run_stage34.py -- Stages 3-4: the distribution around the market line, judged on alternate lines.

    python run_stage34.py

For margin and total, walk-forward by season (each test season fitted on EARLIER seasons only), compares:
    normal              plain bell curve around the line, one global spread        <- the baseline
    normal+tilt         + learned extra mass on key margins (3, 6, 7, 10, 14)        (margin only)
    +scale              + game-specific spread (total line, |spread|, weather, dome, primetime, ...)
    t8 / t5             + fatter tails (Student-t, 8 or 5 degrees of freedom)
Scores each by the log probability it gave the exact outcome (paired bootstrap vs baseline), then checks calibration
at alternate lines. It also prints a fair-price ladder for upcoming games. The centre is the market line; to add a
model view, pass a per-game shift column (e.g. the stage-2 predicted miss) via DistributionModel(shift_col=...)
ONLY if stage 2 showed the model beats the line.

Alternate-line EDGE needs PRICES, and nflverse has none: supply historical or logged alt-line odds to
alt_lines.backtest_alt_lines(price_fn=...). Calibration below needs only outcomes.
"""
import numpy as np
import pandas as pd

import alt_lines as al
import evaluation as ev
import nfl_tabfm_v3 as v3
import score_distribution as sd
from targets import attach_targets

SCALE_COLS = ["abs_spread", "total_line", "is_dome", "wx_wind", "wx_temp", "wx_precip", "primetime", "div_game", "week"]
KEY_LINES = (-14.5, -10.5, -7.5, -6.5, -3.5, -2.5, 2.5, 3.5, 6.5, 7.5, 10.5, 14.5)


def variants(kind, cols):
    DM = sd.DistributionModel
    if kind == "margin":
        return {"normal": lambda: DM("margin"),
                "normal+tilt": lambda: DM("margin", tilt=True),
                "normal+tilt+scale": lambda: DM("margin", tilt=True, scale_cols=cols),
                "t8+tilt+scale": lambda: DM("margin", kernel="t", nu=8, tilt=True, scale_cols=cols),
                "t5+tilt+scale": lambda: DM("margin", kernel="t", nu=5, tilt=True, scale_cols=cols)}
    return {"normal": lambda: DM("total"),
            "normal+scale": lambda: DM("total", scale_cols=cols),
            "t8+scale": lambda: DM("total", kernel="t", nu=8, scale_cols=cols),
            "t5+scale": lambda: DM("total", kernel="t", nu=5, scale_cols=cols)}


def run(df, seasons, train_from, selection_max, verbose=True):
    df = df.copy()
    df["abs_spread"] = df["spread_line"].abs()
    cols = [c for c in SCALE_COLS if c in df.columns]
    out = {}
    for kind in ("margin", "total"):
        res = {name: sd.walk_forward_dist(df, f, seasons, train_from, kind) for name, f in variants(kind, cols).items()}
        out[kind] = res
        if not verbose:
            continue
        base_rows = res["normal"][0]
        print(f"\n=== {kind.upper()}: mean log probability of the exact outcome (higher = better) ===")
        print(f"{'variant':20s} {'sel':>9s} {'final':>9s}   vs plain bell curve, all folds (log-loss diff, negative = better)")
        for name, (rows, P, support) in res.items():
            sel, fin = rows[rows.season <= selection_max], rows[rows.season > selection_max]
            b = ev.paired_bootstrap_values(-rows["logp"], -base_rows["logp"]) if name != "normal" else None
            tag = f"{b['diff']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]{' *' if b['significant'] else ''}" if b else "(baseline)"
            print(f"{name:20s} {sel['logp'].mean():9.4f} {fin['logp'].mean():9.4f}   {tag}")
        best = max(res, key=lambda n: res[n][0][res[n][0].season <= selection_max]["logp"].mean())
        print(f"best on the selection folds: {best}")
        offs = np.arange(-14, 15) if kind == "margin" else np.arange(-10, 11)
        for name in ("normal", best):
            rows, P, support = res[name]
            cal = al.calibration_by_line(P, support, rows["line"], rows["actual"], offs, min_n=150)
            keyed = cal.loc[[l for l in KEY_LINES if l in cal.index]] if kind == "margin" else cal
            print(f"\nCalibration at alternate lines, {name} ({int((cal.z.abs() > 3).sum())} of {len(cal)} lines with |z|>3):")
            print((keyed if kind == "margin" else cal.loc[cal.z.abs().sort_values(ascending=False).index[:6]]).round(3).to_string())
    return out


def ladders(df, games, cfg, offsets=np.arange(-10, 11)):
    """Fit the best-style margin model on all completed games and print fair-price ladders for upcoming games."""
    df = df.copy()
    df["abs_spread"] = df["spread_line"].abs()
    cols = [c for c in SCALE_COLS if c in df.columns]
    train = df[df["season"] >= cfg["train_from"]]
    m = sd.DistributionModel("margin", kernel="t", nu=8, tilt=True, scale_cols=cols).fit(train)
    up = df[(df["is_upcoming"] == 1) & df["spread_line"].notna()]
    if up.empty:
        print("\nNo upcoming games with lines found.")
        return
    support, P = m.pmf(up)
    for i, r in enumerate(up.itertuples()):
        print(f"\n{r.away_team} @ {r.home_team}   (home spread line {r.spread_line:+g}: fair prices, decimal odds)")
        print(al.fair_price_ladder(P[i], support, r.spread_line, offsets).round(3).to_string())


def main():
    cfg = v3.CFG
    games = v3.load_games(cfg)
    src = v3.load_sources(games, cfg)
    df, groups, raw = v3.build_dataset(games, src, cfg)
    df = attach_targets(df, games)
    run(df, cfg["test_seasons"], cfg["train_from"], cfg["selection_max"])
    ladders(df, games, cfg)


if __name__ == "__main__":
    main()
