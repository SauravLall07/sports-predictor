from pathlib import Path

from predictor.config import season_code, seasons
from predictor.data.clean import CANONICAL_COLUMNS, clean, read_raw

FIX = Path(__file__).parent / "fixtures"


def test_season_code():
    assert season_code(2012) == "1213"
    assert season_code(2099) == "9900"
    assert seasons(2020, 2022) == [2020, 2021, 2022]


def test_new_format_maps_closing_odds():
    df = clean(read_raw(FIX / "new_format_E0_2526.csv"), "E0", 2025)
    assert list(df.columns) == CANONICAL_COLUMNS
    assert len(df) == 3
    row = df.iloc[0]
    assert row["home"] == "Liverpool" and row["away"] == "Bournemouth"
    assert (row["home_goals"], row["away_goals"]) == (4, 2)
    assert str(row["date"]) == "2025-08-15"
    # every 2025/26 file has closing O/U and AH from Pinnacle, average and Bet365
    for col in [
        "pin_c_over",
        "pin_c_under",
        "avg_c_over",
        "b365_c_over",
        "ah_c_line",
        "pin_c_ahh",
        "pin_c_aha",
        "pin_over",
        "ah_line",
    ]:
        assert df[col].notna().all(), col
    assert df["referee"].notna().all()


def test_old_format_uses_betbrain_fallbacks():
    df = clean(read_raw(FIX / "old_format_E2_1314.csv"), "E2", 2013)
    assert len(df) == 3
    assert str(df.iloc[0]["date"]) == "2013-08-02"  # two-digit year
    # pre-2019 files only have Betbrain max/avg pre-closing O/U and AH, no closing O/U
    assert df["max_over"].notna().all() and df["avg_under"].notna().all()
    assert df["ah_line"].notna().all() and df["avg_ahh"].notna().all()
    assert df["pin_c_over"].isna().all() and df["ah_c_line"].isna().all()
    assert df["pin_c_h"].notna().all()  # Pinnacle closing 1X2 does exist


def _write(tmp_path, text, encoding="utf-8"):
    p = tmp_path / "x.csv"
    p.write_bytes(text.encode(encoding))
    return p


HEADER = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,PC>2.5,PC<2.5,AvgC>2.5,AvgC<2.5,MaxC>2.5,MaxC<2.5\n"


def test_latin1_and_blank_rows(tmp_path):
    text = (
        HEADER
        + "EC,01/09/2018,Dagenham & Rédbridge,Wrexham,1,0,2.0,1.9,1.95,1.85,2.1,2.0\n,,,,,,,,,,,\n"
    )
    df = clean(read_raw(_write(tmp_path, text, "latin-1")), "EC", 2018)
    assert len(df) == 1
    assert df.iloc[0]["home"] == "Dagenham & Rédbridge"


def test_bad_odds_are_blanked(tmp_path):
    rows = [
        "E0,01/09/2020,A,B,1,0,0,1.9,1.95,1.85,2.1,2.0",  # zero price -> blank
        "E0,02/09/2020,C,D,1,0,1.2,1.3,1.95,1.85,2.1,2.0",  # book of 1.60 -> blank pair
        "E0,03/09/2020,E,F,1,0,2.0,1.9,1.95,1.85,2.15,2.05",  # max book 0.95 is allowed
        "E0,04/09/2020,G,H,1,0,2.0,1.9,1.95,1.85,2.6,2.6",  # max book 0.77 -> blank
    ]
    df = clean(read_raw(_write(tmp_path, HEADER + "\n".join(rows) + "\n")), "E0", 2020)
    assert df["pin_c_over"].isna().tolist() == [True, True, False, False]
    assert df["pin_c_under"].isna().tolist() == [True, True, False, False]
    assert df["avg_c_over"].notna().all()
    assert df["max_c_over"].isna().tolist() == [False, False, False, True]


def test_unplayed_rows_dropped(tmp_path):
    text = HEADER + "E0,01/09/2020,A,B,,,2.0,1.9,1.95,1.85,2.1,2.0\n"
    assert clean(read_raw(_write(tmp_path, text)), "E0", 2020).empty


def test_match_id_unique_and_stable():
    df = clean(read_raw(FIX / "new_format_E0_2526.csv"), "E0", 2025)
    assert df["match_id"].is_unique
    assert df.iloc[0]["match_id"] == "E0_2025-08-15_Liverpool_Bournemouth"
