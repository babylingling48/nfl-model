"""
Game-time weather from Open-Meteo (free, no API key): archive data for past games,
forecast data for upcoming games, one consistent source for both.

    pip install requests

Leak note: weather is not a function of the game's outcome, so using the game-time value for
past games is not target leakage. For upcoming games you only have a forecast, so training on
archive values and serving forecasts is a small, normal train/serve gap.

Results are cached in weather_cache.csv so each game is fetched once.
Indoor (dome/closed roof) games are set to 70F / 0 wind / 0 precip; neutral-site games
are left NaN (stadium unknown) and imputed by the caller.
"""
import os
import time
import numpy as np
import pandas as pd

from context_features import TEAM_COORDS

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_LAG_DAYS = 7          # archive data lags real time by several days
FORECAST_HORIZON_DAYS = 14
WINDOW_HOURS = 3              # average over kickoff .. kickoff+3h


def fetch_hourly(lat, lon, start, end, historical):
    import requests
    params = {
        "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
        "hourly": "temperature_2m,wind_speed_10m,precipitation",
        "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "precipitation_unit": "inch",
        "timezone": "UTC",
    }
    r = requests.get(ARCHIVE if historical else FORECAST, params=params, timeout=30)
    r.raise_for_status()
    h = r.json()["hourly"]
    return pd.DataFrame({
        "time": pd.to_datetime(h["time"], utc=True),
        "temp": h["temperature_2m"], "wind": h["wind_speed_10m"], "precip": h["precipitation"],
    })


def kickoff_utc(games):
    t = games["gametime"].fillna("13:00").astype(str)
    local = pd.to_datetime(games["gameday"].dt.strftime("%Y-%m-%d") + " " + t)
    return local.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")


def window_stats(hourly, kick):
    if pd.isna(kick):
        return np.nan, np.nan, np.nan
    m = (hourly["time"] >= kick.floor("h")) & (hourly["time"] < kick.floor("h") + pd.Timedelta(hours=WINDOW_HOURS))
    w = hourly[m]
    if w.empty:
        return np.nan, np.nan, np.nan
    return w["temp"].mean(), w["wind"].mean(), w["precip"].sum()


def get_game_weather(games, cache_path="weather_cache.csv", today=None, pause=0.25):
    today = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today)
    cols = ["game_id", "temp", "wind", "precip"]
    cache = pd.read_csv(cache_path) if os.path.exists(cache_path) else pd.DataFrame(columns=cols)

    g = games[["game_id", "season", "gameday", "gametime", "home_team", "roof"]].copy()
    g["location"] = games["location"] if "location" in games.columns else "Home"
    g["kick"] = kickoff_utc(g)
    indoor = g["roof"].isin(["dome", "closed"])
    neutral = g["location"].eq("Neutral")

    need = g[~indoor & ~neutral & ~g["game_id"].isin(cache["game_id"])
             & (g["gameday"] <= today + pd.Timedelta(days=FORECAST_HORIZON_DAYS))].copy()
    need["hist"] = need["gameday"] < today - pd.Timedelta(days=ARCHIVE_LAG_DAYS)

    new_rows = []
    for (team, season, hist), grp in need.groupby(["home_team", "season", "hist"]):
        if team not in TEAM_COORDS:
            continue
        lat, lon = TEAM_COORDS[team]
        start = grp["gameday"].min().strftime("%Y-%m-%d")
        end = (grp["gameday"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        try:
            hourly = fetch_hourly(lat, lon, start, end, historical=bool(hist))
        except Exception as e:                                   # network down, rate limit, ...
            print(f"[weather] {team} {season} skipped: {e}")
            continue
        for r in grp.itertuples():
            t, w, p = window_stats(hourly, r.kick)
            new_rows.append((r.game_id, t, w, p))
        time.sleep(pause)

    if new_rows:
        cache = pd.concat([cache, pd.DataFrame(new_rows, columns=cols)], ignore_index=True)
        cache.drop_duplicates("game_id", keep="last").to_csv(cache_path, index=False)

    out = games[["game_id"]].merge(cache.drop_duplicates("game_id"), on="game_id", how="left")
    in_dome = indoor.to_numpy()
    out.loc[in_dome, ["temp", "wind", "precip"]] = [70.0, 0.0, 0.0]
    return out
