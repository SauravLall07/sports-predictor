"""Turn raw football-data.co.uk CSVs into one tidy table with stable column names.

The raw files change layout over the years (e.g. 'BbMx>2.5' before 2019/20, 'Max>2.5'
after; Pinnacle columns disappear part-way through 2025/26). This module maps every
variant onto a single canonical schema so later code never touches raw column names.

Conventions
-----------
* Odds are decimal. `_c_` in a name means closing odds; without it, the pre-closing odds
  football-data collects on Friday / Tuesday afternoons (our "bet time" price).
* `ah_line` / `ah_c_line` are the Asian handicap applied to the HOME team
  (-0.5 = home must win). `*_ahh` / `*_aha` are the home / away prices at that line.
* Over/under columns are for the 2.5 goals line.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from predictor.config import LEAGUES

# canonical stat column -> raw column
STAT_COLUMNS: dict[str, str] = {
    "home_goals": "FTHG",
    "away_goals": "FTAG",
    "home_ht_goals": "HTHG",
    "away_ht_goals": "HTAG",
    "referee": "Referee",
    "home_xg": "HxG",
    "away_xg": "AxG",
    "home_shots": "HS",
    "away_shots": "AS",
    "home_sot": "HST",
    "away_sot": "AST",
    "home_fouls": "HF",
    "away_fouls": "AF",
    "home_corners": "HC",
    "away_corners": "AC",
    "home_yellows": "HY",
    "away_yellows": "AY",
    "home_reds": "HR",
    "away_reds": "AR",
}

# bookmaker key -> (pre-closing prefix candidates, closing prefix candidates) per market.
# The first raw column found wins, so newer names are listed before older fallbacks.
_1X2 = {
    "pin": (["PS"], ["PSC"]),
    "b365": (["B365"], ["B365C"]),
    "bfe": (["BFE"], ["BFEC"]),
    "max": (["Max", "BbMx"], ["MaxC"]),
    "avg": (["Avg", "BbAv"], ["AvgC"]),
}
_OU = {
    "pin": (["P"], ["PC"]),
    "b365": (["B365"], ["B365C"]),
    "bfe": (["BFE"], ["BFEC"]),
    "max": (["Max", "BbMx"], ["MaxC"]),
    "avg": (["Avg", "BbAv"], ["AvgC"]),
}
_AH = {
    "pin": (["P"], ["PC"]),
    "b365": (["B365"], ["B365C"]),
    "bfe": (["BFE"], ["BFEC"]),
    "max": (["Max", "BbMx"], ["MaxC"]),
    "avg": (["Avg", "BbAv"], ["AvgC"]),
}


def odds_column_map() -> dict[str, list[str]]:
    """canonical odds column -> raw column candidates, in priority order."""
    m: dict[str, list[str]] = {}
    for bk, (pre, close) in _1X2.items():
        for side, s in (("h", "H"), ("d", "D"), ("a", "A")):
            m[f"{bk}_{side}"] = [p + s for p in pre]
            m[f"{bk}_c_{side}"] = [p + s for p in close]
    for bk, (pre, close) in _OU.items():
        m[f"{bk}_over"] = [p + ">2.5" for p in pre]
        m[f"{bk}_under"] = [p + "<2.5" for p in pre]
        m[f"{bk}_c_over"] = [p + ">2.5" for p in close]
        m[f"{bk}_c_under"] = [p + "<2.5" for p in close]
    for bk, (pre, close) in _AH.items():
        m[f"{bk}_ahh"] = [p + "AHH" for p in pre]
        m[f"{bk}_aha"] = [p + "AHA" for p in pre]
        m[f"{bk}_c_ahh"] = [p + "AHH" for p in close]
        m[f"{bk}_c_aha"] = [p + "AHA" for p in close]
    m["ah_line"] = ["AHh", "BbAHh"]
    m["ah_c_line"] = ["AHCh"]
    return m


ODDS_COLUMNS = odds_column_map()
INT_COLUMNS = [c for c in STAT_COLUMNS if c not in ("referee", "home_xg", "away_xg")]
CANONICAL_COLUMNS = (
    ["match_id", "league", "league_name", "season", "date", "kickoff", "home", "away"]
    + list(STAT_COLUMNS)
    + list(ODDS_COLUMNS)
)


def read_raw(path: Path) -> pd.DataFrame:
    """Read a raw CSV, coping with BOMs, latin-1 files and trailing blank rows/columns."""
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    df = pd.read_csv(io.StringIO(text), dtype=str, skip_blank_lines=True)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df.columns = df.columns.str.strip()
    return df


def market_groups() -> list[list[str]]:
    """Columns that together make up one priced market (e.g. pin_c_over + pin_c_under)."""
    groups = []
    for bk in _1X2:
        for c in ("", "c_"):
            groups.append([f"{bk}_{c}h", f"{bk}_{c}d", f"{bk}_{c}a"])
            groups.append([f"{bk}_{c}over", f"{bk}_{c}under"])
            groups.append([f"{bk}_{c}ahh", f"{bk}_{c}aha"])
    return groups


# Sum of implied probabilities a real market can have. Exchanges sit near 1.0,
# soft bookmakers rarely above 1.25; anything outside this is a data error.
# Best-price ("max") books combine many bookmakers, so they can legitimately dip below 1.
MIN_BOOK, MIN_BOOK_MAX, MAX_BOOK = 0.97, 0.90, 1.30


def _drop_bad_odds(df: pd.DataFrame) -> None:
    """Blank out impossible prices in place: single odds <= 1 or absurdly high, and whole
    markets whose implied probabilities don't add up to a plausible book."""
    for group in market_groups():
        block = df[group]
        block = block.where((block > 1.0) & (block < 1000))
        book = (1 / block).sum(axis=1, min_count=len(group))
        lo = MIN_BOOK_MAX if group[0].startswith("max_") else MIN_BOOK
        # a market with a missing or invalid side can't be used, so blank all of it
        bad = book.isna() | (book < lo) | (book > MAX_BOOK)
        block.loc[bad] = float("nan")
        df[group] = block


def _parse_dates(s: pd.Series) -> pd.Series:
    s = s.str.strip()
    four = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    two = pd.to_datetime(s, format="%d/%m/%y", errors="coerce")
    return four.fillna(two).dt.date


def clean(raw: pd.DataFrame, league: str, season: int, played_only: bool = True) -> pd.DataFrame:
    """Map one raw league-season frame onto the canonical schema.

    With `played_only=False` unplayed fixtures (no score yet) are kept, e.g. for
    football-data's upcoming `fixtures.csv`."""
    raw = raw.dropna(subset=["HomeTeam", "AwayTeam"])
    raw = raw[raw["HomeTeam"].str.strip() != ""]
    out = pd.DataFrame(index=raw.index)
    out["league"] = league
    out["league_name"] = LEAGUES.get(league, league)
    out["season"] = season
    out["date"] = _parse_dates(raw["Date"])
    out["kickoff"] = raw["Time"].str.strip() if "Time" in raw else None
    out["home"] = raw["HomeTeam"].str.strip()
    out["away"] = raw["AwayTeam"].str.strip()

    for col, src in STAT_COLUMNS.items():
        if src not in raw:
            out[col] = pd.NA
        elif col == "referee":
            out[col] = raw[src].str.strip().replace("", pd.NA)
        else:
            out[col] = pd.to_numeric(raw[src], errors="coerce")

    for col, candidates in ODDS_COLUMNS.items():
        out[col] = float("nan")
        for src in candidates:
            if src in raw:
                vals = pd.to_numeric(raw[src], errors="coerce")
                out[col] = out[col].fillna(vals)

    _drop_bad_odds(out)
    # handicap lines must be multiples of 0.25; a few raw rows have values like -0.390625
    for col in ("ah_line", "ah_c_line"):
        out.loc[((out[col] * 4) % 1).abs() > 1e-9, col] = float("nan")
    out = out.dropna(subset=["date", "home_goals", "away_goals"] if played_only else ["date"])
    for col in INT_COLUMNS:
        out[col] = out[col].astype("Int64")
    out["match_id"] = (
        out["league"] + "_" + out["date"].astype(str) + "_" + out["home"] + "_" + out["away"]
    ).str.replace(" ", "")
    return out[CANONICAL_COLUMNS].reset_index(drop=True)
