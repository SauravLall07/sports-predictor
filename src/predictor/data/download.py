"""Download season CSVs from football-data.co.uk into data/raw/<season>/<league>.csv."""

from __future__ import annotations

import time
from pathlib import Path

import requests

from predictor.config import BASE_URL, LEAGUES, RAW_DIR, season_code, seasons


def raw_path(league: str, season: int, raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / season_code(season) / f"{league}.csv"


def download(
    leagues: list[str] | None = None,
    season_list: list[int] | None = None,
    raw_dir: Path = RAW_DIR,
    refresh_current: bool = True,
    pause: float = 0.5,
) -> list[Path]:
    """Fetch every league/season file. Past seasons are skipped if already on disk;
    the current season is re-downloaded (it changes weekly) unless refresh_current=False."""
    leagues = leagues or list(LEAGUES)
    season_list = season_list or seasons()
    current = max(seasons())
    session = requests.Session()
    session.headers["User-Agent"] = "predictor-research/0.1"
    written: list[Path] = []
    for season in season_list:
        for league in leagues:
            path = raw_path(league, season, raw_dir)
            if path.exists() and not (refresh_current and season == current):
                continue
            url = f"{BASE_URL}/{season_code(season)}/{league}.csv"
            resp = session.get(url, timeout=30)
            if resp.status_code == 404 or not resp.content.strip():
                print(f"  missing: {url}")
                continue
            resp.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(resp.content)
            written.append(path)
            print(f"  saved {path.relative_to(raw_dir)} ({len(resp.content) // 1024} KB)")
            time.sleep(pause)
    return written
