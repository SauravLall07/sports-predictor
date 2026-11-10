"""Project-wide constants: leagues, seasons and paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "predictor.duckdb"

BASE_URL = "https://www.football-data.co.uk/mmz4281"

# football-data.co.uk "main leagues" codes -> readable names.
LEAGUES: dict[str, str] = {
    "E0": "England Premier League",
    "E1": "England Championship",
    "E2": "England League One",
    "E3": "England League Two",
    "EC": "England National League",
    "SC0": "Scotland Premiership",
    "SC1": "Scotland Championship",
    "SC2": "Scotland League One",
    "SC3": "Scotland League Two",
    "D1": "Germany Bundesliga",
    "D2": "Germany 2. Bundesliga",
    "I1": "Italy Serie A",
    "I2": "Italy Serie B",
    "SP1": "Spain La Liga",
    "SP2": "Spain Segunda",
    "F1": "France Ligue 1",
    "F2": "France Ligue 2",
    "N1": "Netherlands Eredivisie",
    "B1": "Belgium Pro League",
    "P1": "Portugal Primeira Liga",
    "T1": "Turkey Super Lig",
    "G1": "Greece Super League",
}

FIRST_SEASON = 2012  # 2012/13


def season_code(start_year: int) -> str:
    """2012 -> '1213' (the folder name football-data uses)."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def seasons(first: int = FIRST_SEASON, last: int | None = None) -> list[int]:
    """Season start years from `first` up to `last` (default: the current season)."""
    if last is None:
        from datetime import date

        today = date.today()
        last = today.year if today.month >= 7 else today.year - 1
    return list(range(first, last + 1))
