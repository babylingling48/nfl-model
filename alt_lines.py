"""
Alternate lines: turn a game's discrete distribution into prices, check calibration, and backtest against prices.

Conventions (same as nflverse): margin = home - away.  A line `s` is a threshold on the outcome:
    side 'over'  wins if outcome > s   (home covers margin line s; over for totals)
    side 'under' wins if outcome < s   (away covers; under)
    push if outcome == s (only possible for whole-number s)
For a home spread of -x (home favoured by x) in book notation, s = +x here. nflverse's spread_line has that sign.

What the data can and cannot tell us
  * Calibration at alternate lines (calibration_by_line) needs only outcomes: it shows whether our probabilities are right.
  * An EDGE needs PRICES. nflverse has none for alternate lines, so backtest_alt_lines takes a price function
    you supply (historical alt-line odds from a data vendor, or prices you logged yourself).
"""
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- probabilities from a pmf
def cdf_at(P, support, s):
    """P(outcome <= s) per row; s is an array (n,) of thresholds (may be fractional)."""
    k = np.floor(np.asarray(s, float)).astype(int) - support[0]          # index of the largest support value <= s
    cum = np.cumsum(P, axis=1)
    out = np.where(k < 0, 0.0, cum[np.arange(len(k)), np.clip(k, 0, len(support) - 1)])
    return np.where(k >= len(support) - 1, 1.0, out)


def prob_equal(P, support, s):
    s = np.asarray(s, float)
    whole = np.isclose(s, np.round(s))
    idx = np.clip(np.round(s).astype(int) - support[0], 0, len(support) - 1)
    inside = (np.round(s) >= support[0]) & (np.round(s) <= support[-1])
    return np.where(whole & inside, P[np.arange(len(s)), idx], 0.0)


def side_probs(P, support, s):
    """(p_over, p_under, p_push) for threshold s per game."""
    push = prob_equal(P, support, s)
    c = cdf_at(P, support, s)
    return 1.0 - c, c - push, push


# ----------------------------------------------------------------------------- pricing / edge / Kelly
def fair_decimal(p):
    return 1.0 / np.asarray(p, float)


def edge_per_unit(p_win, p_push, decimal_odds):
    """Expected profit per 1 unit staked: win (odds-1), lose -1, push 0."""
    p_win, p_push, d = np.asarray(p_win, float), np.asarray(p_push, float), np.asarray(decimal_odds, float)
    return p_win * (d - 1.0) - (1.0 - p_win - p_push)


def kelly_fraction(p_win, p_push, decimal_odds):
    """Growth-optimal stake fraction with pushes: (p*b - q) / (b*(p+q)); 0 when there is no edge."""
    p, r, d = np.asarray(p_win, float), np.asarray(p_push, float), np.asarray(decimal_odds, float)
    b, q = d - 1.0, 1.0 - p - r
    return np.maximum((p * b - q) / (b * (p + q)), 0.0)


# ----------------------------------------------------------------------------- calibration at alternate lines
def calibration_by_line(P, support, base_line, actual, offsets, min_n=100):
    """
    Treat base_line + k (k in offsets) as alternate lines and group by the ABSOLUTE line value (key numbers are
    absolute: a margin of 3 is a 3 whatever the game's spread). For each line: predicted P(over) vs the observed
    frequency of 'over' (pushes dropped, predictions conditioned on no push) and z, the standardised gap.
    Repeated |z| > 3 at a line means that part of the distribution is mis-shaped (e.g. mass missing on a key number).
    """
    base_line, actual = np.asarray(base_line, float), np.asarray(actual, float)
    S, C, O = [], [], []
    for k in offsets:
        s = base_line + k
        po, pu, _ = side_probs(P, support, s)
        live = ~np.isclose(actual, s)
        S.append(s[live])
        C.append((po / np.maximum(po + pu, 1e-12))[live])
        O.append((actual[live] > s[live]).astype(float))
    d = pd.DataFrame({"line": np.round(np.concatenate(S) * 2) / 2, "cond": np.concatenate(C), "obs": np.concatenate(O)})
    d["var"] = d["cond"] * (1 - d["cond"])
    g = d.groupby("line").agg(n=("obs", "size"), predicted=("cond", "mean"), observed=("obs", "mean"), var=("var", "sum"))
    g = g[g["n"] >= min_n].copy()
    g["z"] = (g["observed"] - g["predicted"]) / (np.sqrt(g["var"]) / g["n"])
    return g[["n", "predicted", "observed", "z"]]


# ----------------------------------------------------------------------------- backtest against prices
def backtest_alt_lines(P, support, base_line, actual, offsets, price_fn, min_edge=0.02):
    """
    For every game and offset: price both sides with `price_fn(base_line, offset, side) -> decimal odds (n,)`,
    bet a side when our expected profit per unit >= min_edge, settle on the actual outcome.
    Returns a DataFrame of bets: game (row index), offset, side, p_win, odds, edge, profit.
    """
    base_line, actual = np.asarray(base_line, float), np.asarray(actual, float)
    out = []
    for k in offsets:
        s = base_line + k
        po, pu, pp = side_probs(P, support, s)
        for side, p in (("over", po), ("under", pu)):
            odds = np.asarray(price_fn(base_line, k, side), float)
            edge = edge_per_unit(p, pp, odds)
            take = edge >= min_edge
            if not take.any():
                continue
            win = (actual > s) if side == "over" else (actual < s)
            push = np.isclose(actual, s)
            profit = np.where(push, 0.0, np.where(win, odds - 1.0, -1.0))
            out.append(pd.DataFrame({"game": np.where(take)[0], "offset": k, "side": side, "p_win": p[take],
                                     "odds": odds[take], "edge": edge[take], "profit": profit[take]}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["game", "offset", "side", "p_win", "odds", "edge", "profit"])


def summarize_bets(bets, n_boot=1000, seed=0):
    """
    ROI per unit staked with a CLUSTER bootstrap by game (bets on the same game are correlated, so resampling
    individual bets would give intervals that are too narrow).
    """
    if bets.empty:
        return {"bets": 0, "roi": np.nan, "lo": np.nan, "hi": np.nan, "avg_edge": np.nan}
    games = bets["game"].to_numpy()
    uniq, inv = np.unique(games, return_inverse=True)
    prof = np.bincount(inv, weights=bets["profit"].to_numpy(), minlength=len(uniq))
    cnt = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    rois = prof[pick].sum(axis=1) / cnt[pick].sum(axis=1)
    lo, hi = np.percentile(rois, [2.5, 97.5])
    return {"bets": int(len(bets)), "roi": float(prof.sum() / cnt.sum()), "lo": float(lo), "hi": float(hi),
            "avg_edge": float(bets["edge"].mean())}


# ----------------------------------------------------------------------------- a weekly price ladder for one game
def fair_price_ladder(pmf_row, support, base_line, offsets):
    """
    Fair (zero-margin) probabilities and decimal odds for every alternate line base_line + k of ONE game.
    Compare these with the book's prices (edge_per_unit) before betting; a bet needs your price to beat theirs
    by more than the model's own uncertainty, so I would insist on a cushion (min_edge) well above zero.
    """
    P = np.asarray(pmf_row, float).reshape(1, -1)
    rows = []
    for k in offsets:
        s = base_line + k
        po, pu, pp = side_probs(P, support, np.array([s]))
        rows.append(dict(offset=k, line=s, p_over=po[0], p_under=pu[0], p_push=pp[0],
                         fair_over=1 / po[0] if po[0] > 0 else np.inf, fair_under=1 / pu[0] if pu[0] > 0 else np.inf))
    return pd.DataFrame(rows).set_index("offset")
