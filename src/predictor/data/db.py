"""Build and query the DuckDB database of matches."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from predictor.config import DB_PATH, LEAGUES, RAW_DIR
from predictor.data.clean import clean, read_raw


def load_all(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    frames = []
    for path in sorted(raw_dir.glob("*/*.csv")):
        league = path.stem
        if league not in LEAGUES:
            continue
        code = path.parent.name
        season = 2000 + int(code[:2])
        frames.append(clean(read_raw(path), league, season))
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("match_id", keep="last")
    return df.sort_values(["date", "league", "home"]).reset_index(drop=True)


def build(raw_dir: Path = RAW_DIR, db_path: Path = DB_PATH) -> int:
    """(Re)build the `matches` table from every raw CSV. Returns the row count."""
    df = load_all(raw_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as con:
        con.execute("CREATE OR REPLACE TABLE matches AS SELECT * FROM df")
        con.execute("ALTER TABLE matches ALTER date TYPE DATE")
    return len(df)


def connect(db_path: Path = DB_PATH, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(db_path), read_only=read_only)


def matches(db_path: Path = DB_PATH, where: str | None = None) -> pd.DataFrame:
    sql = "SELECT * FROM matches" + (f" WHERE {where}" if where else "") + " ORDER BY date"
    with connect(db_path) as con:
        return con.execute(sql).df()
