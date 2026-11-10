import shutil
from pathlib import Path

from predictor.data.db import build, matches

FIX = Path(__file__).parent / "fixtures"


def test_build_and_query(tmp_path):
    raw = tmp_path / "raw"
    (raw / "1314").mkdir(parents=True)
    (raw / "2526").mkdir(parents=True)
    shutil.copy(FIX / "old_format_E2_1314.csv", raw / "1314" / "E2.csv")
    shutil.copy(FIX / "new_format_E0_2526.csv", raw / "2526" / "E0.csv")
    db = tmp_path / "t.duckdb"
    assert build(raw, db) == 6
    df = matches(db)
    assert df["date"].is_monotonic_increasing
    assert set(df["season"]) == {2013, 2025}
    assert len(matches(db, "league = 'E0'")) == 3
