"""
Leak-safe building blocks for the NFL model.

RULE: a feature for game g may only use information that existed BEFORE g kicked off:
  * results / stats from games on strictly EARLIER dates
  * pre-game facts (schedule, rest, injury report, forecast, betting line)
Everything here enforces that by construction, and `future_perturbation_test` proves it.
"""
import numpy as np
import pandas as pd

# Columns that describe the OUTCOME of the game being predicted. Never use as features.
POST_GAME_COLUMNS = {
    "home_score", "away_score", "result", "total", "overtime", "home_win", "away_win",
    "home_qb_id", "home_qb_name", "away_qb_id", "away_qb_name",   # actual starters (post-game info)
    "pf", "pa", "margin", "win",                                  # raw current-game team results
}


def assert_no_forbidden(features, forbidden):
    bad = sorted(set(features) & set(forbidden))
    if bad:
        raise AssertionError(f"Post-game columns used as features: {bad}")


def _to_ns(s):
    return pd.to_datetime(s).astype("datetime64[ns]")


# ---------------------------------------------------------------------------
# 1. Rolling form from PRIOR games only
# ---------------------------------------------------------------------------
def lagged_rolling(df, by, cols, windows=(5, 16), date_col="gameday", min_periods=2):
    """
    Rolling mean over each entity's previous games. shift(1) happens BEFORE the window,
    so game g never sees its own value (or anything later). An entity may appear at most
    once per date, otherwise 'previous row' would not mean 'earlier date'.
    """
    df = df.sort_values([by, date_col]).reset_index(drop=True)
    if df.duplicated([by, date_col]).any():
        raise ValueError(f"'{by}' appears more than once on the same date")
    g = df.groupby(by, sort=False)
    new = {}
    for c in cols:
        for w in windows:
            new[f"{c}_r{w}"] = g[c].transform(
                lambda x, w=w: x.shift(1).rolling(w, min_periods=min_periods).mean()
            )
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


# ---------------------------------------------------------------------------
# 2. Shrunk career rating for an entity (QB, head coach, coordinator ...)
# ---------------------------------------------------------------------------
def shrunk_rating(events, queries, by, k, out, date_col="gameday", sum_col="v", n_col="n"):
    """
    rating = (sum_before + k * league_mean_before) / (n_before + k)

    events : one row per (entity, game): [by, date_col, sum_col, n_col]
             (sum_col = total of the stat, n_col = how many 'units' it covers)
    queries: rows to score; need [by, date_col]. May be the same table as events --
             matching is STRICTLY before the query date, so a game never rates itself.
    Entities with no history get the league mean. Adds `out` and `out`_n (units seen).
    """
    ev = events[[by, date_col, sum_col, n_col]].dropna(subset=[by, sum_col, n_col]).copy()
    ev[date_col] = _to_ns(ev[date_col])
    ev = (ev.groupby([by, date_col], as_index=False)[[sum_col, n_col]].sum()
            .sort_values(date_col, kind="stable"))
    ev["cum_sum"] = ev.groupby(by)[sum_col].cumsum()
    ev["cum_n"] = ev.groupby(by)[n_col].cumsum()

    lg = ev.groupby(date_col, as_index=False)[[sum_col, n_col]].sum().sort_values(date_col)
    lg["lg_sum"] = lg[sum_col].cumsum()
    lg["lg_n"] = lg[n_col].cumsum()

    q = queries.copy()
    q[date_col] = _to_ns(q[date_col])
    q["_row"] = np.arange(len(q))
    q = q.sort_values(date_col, kind="stable")

    m = pd.merge_asof(q, ev[[by, date_col, "cum_sum", "cum_n"]], on=date_col, by=by,
                      allow_exact_matches=False)
    m = pd.merge_asof(m.sort_values(date_col, kind="stable"), lg[[date_col, "lg_sum", "lg_n"]],
                      on=date_col, allow_exact_matches=False)

    mu = (m["lg_sum"] / m["lg_n"]).fillna(0.0)
    cs, cn = m["cum_sum"].fillna(0.0), m["cum_n"].fillna(0.0)
    m[out] = (cs + k * mu) / (cn + k)
    m[f"{out}_n"] = cn
    m = m.sort_values("_row").drop(columns=["_row", "cum_sum", "cum_n", "lg_sum", "lg_n"])
    m.index = queries.index
    m[date_col] = queries[date_col]            # keep caller's original date dtype
    return m


# ---------------------------------------------------------------------------
# 3. Elo ratings (rating is recorded BEFORE the game, updated AFTER)
# ---------------------------------------------------------------------------
def elo_pre_game(games, k=20.0, hfa=48.0, revert=1 / 3, base=1500.0):
    g = games.sort_values(["gameday", "game_id"]).reset_index(drop=True)
    rating, last_season, rows = {}, {}, []
    for row in g.itertuples(index=False):
        h, a = row.home_team, row.away_team
        for t in (h, a):
            if t not in rating:
                rating[t], last_season[t] = base, row.season
            elif last_season[t] != row.season:                    # off-season regression to the mean
                rating[t] = base + (1 - revert) * (rating[t] - base)
                last_season[t] = row.season
        eh, ea = rating[h], rating[a]
        rows.append((row.game_id, eh, ea))                         # pre-game values
        if pd.isna(row.home_score) or pd.isna(row.away_score):
            continue                                               # unplayed: no update
        neutral = getattr(row, "location", "Home") == "Neutral"
        dr = eh - ea + (0.0 if neutral else hfa)
        exp_h = 1.0 / (1.0 + 10 ** (-dr / 400.0))
        mov = row.home_score - row.away_score
        res = 1.0 if mov > 0 else 0.0 if mov < 0 else 0.5
        winner_diff = (eh - ea) if mov > 0 else (ea - eh)
        mult = np.log(abs(mov) + 1.0) * 2.2 / (winner_diff * 0.001 + 2.2)
        delta = k * mult * (res - exp_h)
        rating[h], rating[a] = eh + delta, ea - delta
    return pd.DataFrame(rows, columns=["game_id", "elo_home", "elo_away"])


# ---------------------------------------------------------------------------
# 4. The leak test: scramble the FUTURE, features of the past must not move
# ---------------------------------------------------------------------------
def future_perturbation_test(build_fn, inputs, perturb, feature_cols, key=("game_id",),
                             date_col="gameday", n_trials=3, seed=0):
    """
    build_fn(**inputs) -> DataFrame with `key`, `date_col`, and `feature_cols`.
    perturb: {input_name: (date_column_in_that_frame, [post-game columns to scramble])}

    For a random cut date, every post-game value dated >= cut is replaced with noise.
    Any feature of a game dated <= cut that changes depended on the future -> leak.
    (Pre-game information such as injury reports must NOT be listed in `perturb`.)
    """
    key = list(key)
    rng = np.random.default_rng(seed)
    base = build_fn(**inputs)
    dates = np.sort(base[date_col].unique())
    leaks = set()
    for _ in range(n_trials):
        cut = dates[rng.integers(len(dates) // 3, 2 * len(dates) // 3)]
        mod = {n: f.copy() for n, f in inputs.items()}
        for name, (dcol, cols) in perturb.items():
            f = mod[name]
            mask = pd.to_datetime(f[dcol]) >= cut
            for c in cols:
                col = f[c]
                if pd.api.types.is_numeric_dtype(col):
                    lo, hi = float(col.min()), float(col.max()) + 1.0
                    f[c] = col.astype(float)
                    f.loc[mask, c] = rng.uniform(lo, hi, size=int(mask.sum()))
                else:
                    f.loc[mask, c] = rng.permutation(col[mask].to_numpy())
        new = build_fn(**mod)
        a = base[base[date_col] <= cut].sort_values(key).reset_index(drop=True)
        b = new[new[date_col] <= cut].sort_values(key).reset_index(drop=True)
        assert len(a) == len(b), "row count changed after perturbation"
        for c in feature_cols:
            same = np.isclose(a[c].astype(float), b[c].astype(float), equal_nan=True)
            if not same.all():
                leaks.add(c)
    if leaks:
        raise AssertionError(f"LEAK: features changed when only the future was altered: {sorted(leaks)}")
    return True


# ---------------------------------------------------------------------------
# 5. RECENCY WEIGHTING (v3): players change fast, so recent games count most
#    but longer history still contributes.
#    half-life = games after which a game counts half as much;
#    retain    = share of old weight kept when a new season starts (rosters turn over).
# ---------------------------------------------------------------------------
HALFLIVES = (3, 8, 24)            # games: short / mid / long memory
BLEND_W = (0.5, 0.3, 0.2)         # weight on each memory
RETAIN_TEAM = 0.7                 # team-level stats (EPA, points, penalties)
RETAIN_PLAYER = 0.4               # stats driven by who is on the roster
QB_HALFLIFE_DAYS = 400
COACH_HALFLIFE_DAYS = 730
COORD_HALFLIFE_DAYS = 548


def ewma_prior(x, season, hl, retain=1.0, min_n=2):
    """EWMA over PRIOR games only: output[t] uses games 0..t-1."""
    x = np.asarray(x, dtype=float)
    season = np.asarray(season)
    out = np.full(len(x), np.nan)
    lam = 0.5 ** (1.0 / hl)
    num = den = 0.0
    cnt = 0
    for t in range(len(x)):
        if t > 0 and season[t] != season[t - 1]:
            num *= retain
            den *= retain
        if cnt >= min_n and den > 0:
            out[t] = num / den                    # state BEFORE game t
        num *= lam
        den *= lam
        if not np.isnan(x[t]):
            num += x[t]
            den += 1.0
            cnt += 1
    return out


def ewma_state(x, season, hl, retain=1.0):
    """Same recursion but INCLUSIVE of game t (for facts known at the end of game t, used for game t+1)."""
    x = np.asarray(x, dtype=float)
    season = np.asarray(season)
    out = np.full(len(x), np.nan)
    lam = 0.5 ** (1.0 / hl)
    num = den = 0.0
    for t in range(len(x)):
        if t > 0 and season[t] != season[t - 1]:
            num *= retain
            den *= retain
        num *= lam
        den *= lam
        if not np.isnan(x[t]):
            num += x[t]
            den += 1.0
        out[t] = num / den if den > 0 else np.nan
    return out


def recency_blend(x, season, halflives=HALFLIVES, w=BLEND_W, retain=RETAIN_TEAM, min_n=2):
    """Weighted blend of short/mid/long EWMAs; missing components are dropped and weights renormalised."""
    mat = np.column_stack([ewma_prior(x, season, h, retain, min_n) for h in halflives])
    wm = np.tile(np.asarray(w, dtype=float), (mat.shape[0], 1)) * ~np.isnan(mat)
    num = np.nansum(mat * wm, axis=1)
    den = wm.sum(axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def add_recency(df, by, cols, retain=RETAIN_TEAM, date_col="gameday"):
    """Adds `<col>_rw` (recency-weighted, prior games only) per entity. One row per entity per date."""
    df = df.sort_values([by, date_col]).reset_index(drop=True)
    if df.duplicated([by, date_col]).any():
        raise ValueError(f"'{by}' appears more than once on the same date")
    seasons = df["season"].to_numpy()
    idx = df.groupby(by, sort=False).indices
    new = {}
    for c in cols:
        vals = df[c].to_numpy(dtype=float)
        res = np.full(len(df), np.nan)
        for ii in idx.values():
            res[ii] = recency_blend(vals[ii], seasons[ii], retain=retain)
        new[f"{c}_rw"] = res
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def shrunk_rating_decay(events, queries, by, k, halflife_days, out, date_col="gameday",
                        sum_col="v", n_col="n"):
    """
    Career rating with CALENDAR-time decay and shrinkage, matched strictly BEFORE each query date:
        rating = (decayed_sum + k * league_mean_before) / (decayed_n + k)
    events : [by, date_col, sum_col, n_col] one row per (entity, game)
    queries: [by, date_col] (may be the same table as events: a game never rates itself)
    Adds `out` and `out`_n (decayed units of evidence). Entities with no history get the league mean.
    """
    ev = events[[by, date_col, sum_col, n_col]].dropna().copy()
    ev[date_col] = _to_ns(ev[date_col])
    ev = (ev.groupby([by, date_col], as_index=False)[[sum_col, n_col]].sum()
            .sort_values(date_col, kind="stable"))
    ev["day"] = ev[date_col].to_numpy().astype("datetime64[D]").astype("int64")

    lg = ev.groupby("day")[[sum_col, n_col]].sum().sort_index()
    lg_days = lg.index.to_numpy()
    lg_cv, lg_cn = lg[sum_col].cumsum().to_numpy(), lg[n_col].cumsum().to_numpy()

    q = queries[[by, date_col]].copy()
    qday = _to_ns(q[date_col]).to_numpy().astype("datetime64[D]").astype("int64")
    li = np.searchsorted(lg_days, qday - 1, side="right")          # league days <= day before the query
    j = np.maximum(li - 1, 0)
    mu = np.where(li > 0, lg_cv[j] / np.where(lg_cn[j] > 0, lg_cn[j], 1.0), 0.0) if len(lg_days) else np.zeros(len(q))

    rating = mu.copy()
    n_eff = np.zeros(len(q))
    state = {}
    for ent, e in ev.groupby(by):
        d = e["day"].to_numpy()
        v, n = e[sum_col].to_numpy(), e[n_col].to_numpy()
        num, den = np.zeros(len(e)), np.zeros(len(e))
        a = b = 0.0
        for i in range(len(e)):
            if i > 0:
                f = 0.5 ** ((d[i] - d[i - 1]) / halflife_days)
                a *= f
                b *= f
            a += v[i]
            b += n[i]
            num[i], den[i] = a, b
        state[ent] = (d, num, den)
    for ent, rows in q.groupby(by).indices.items():
        if ent not in state:
            continue
        d, num, den = state[ent]
        jj = np.searchsorted(d, qday[rows] - 1, side="right")      # events dated <= day before the query
        has = jj > 0
        if not has.any():
            continue
        r, jx = rows[has], jj[has] - 1
        f = 0.5 ** ((qday[r] - d[jx]) / halflife_days)
        nu, de = num[jx] * f, den[jx] * f
        rating[r] = (nu + k * mu[r]) / (de + k)
        n_eff[r] = de
    res = queries[[by, date_col]].copy()
    res[out] = rating
    res[f"{out}_n"] = n_eff
    return res
