"""Command line entry point: `uv run predictor <command>`."""

from __future__ import annotations

import argparse

from predictor.config import DB_PATH, LEAGUES, seasons


def _summary() -> None:
    from predictor.data.db import connect

    with connect() as con:
        print(
            con.sql(
                """
                SELECT season,
                       count(*) AS matches,
                       count(DISTINCT league) AS leagues,
                       round(avg(home_goals + away_goals), 2) AS goals_pg,
                       round(avg((home_goals + away_goals > 2)::int), 3) AS over25_rate,
                       count(pin_c_over) AS pin_close_ou,
                       count(avg_c_over) AS avg_close_ou,
                       count(bfe_c_over) AS exch_close_ou,
                       count(ah_c_line) AS close_ah
                FROM matches GROUP BY season ORDER BY season
                """
            )
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="predictor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download", help="download raw CSVs from football-data.co.uk")
    dl.add_argument("--leagues", nargs="*", choices=list(LEAGUES))
    dl.add_argument("--first-season", type=int, default=min(seasons()))

    sub.add_parser("build-db", help=f"rebuild the matches table in {DB_PATH.name}")
    sub.add_parser("update", help="download new data and rebuild the database")
    sub.add_parser("summary", help="print coverage per season")
    bt = sub.add_parser("backtest", help="walk-forward backtest, writes reports/backtest.md")
    bt.add_argument("--start", default="2019-07-01")
    sub.add_parser("blend", help="market-anchored blend backtest, writes reports/blend.md")
    sub.add_parser("dashboard", help="open the Streamlit dashboard in your browser")
    up = sub.add_parser("upcoming", help="price upcoming fixtures, writes data/upcoming.csv")
    up.add_argument("--date", help="treat this date (YYYY-MM-DD) as today")

    args = parser.parse_args(argv)
    if args.cmd in ("download", "update"):
        from predictor.data.download import download

        first = getattr(args, "first_season", min(seasons()))
        download(getattr(args, "leagues", None), seasons(first))
    if args.cmd in ("build-db", "update"):
        from predictor.data.db import build

        print(f"matches table: {build():,} rows")
    if args.cmd in ("summary", "update"):
        _summary()
    if args.cmd == "backtest":
        from predictor.backtest.report import run

        print(f"report written to {run(args.start)}")
    if args.cmd == "dashboard":
        import subprocess
        import sys
        from pathlib import Path

        app = Path(__file__).with_name("dashboard.py")
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app)], check=False)
    if args.cmd == "upcoming":
        from datetime import date as _date

        import pandas as pd

        from predictor.upcoming import run as upcoming

        today = _date.fromisoformat(args.date) if args.date else None
        t = upcoming(today)
        if t.empty:
            print("No upcoming fixtures published yet (football-data updates Tue and Fri).")
        else:
            with pd.option_context("display.width", 250, "display.max_columns", 30):
                print(t.to_string(index=False))
            print(f"\n{(t['value_bet'] != '').sum()} value bets flagged (EV > 2% at best price)")
    if args.cmd == "blend":
        from predictor.backtest.blend import report
        from predictor.config import ROOT

        out = ROOT / "reports" / "blend.md"
        out.write_text(report())
        print(f"report written to {out}")


if __name__ == "__main__":
    main()
