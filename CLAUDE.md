# CLAUDE.md

Soccer goals O/U 2.5 + Asian handicap predictor, backtested against closing lines.

- Python 3.12, managed with `uv`. Run everything via `uv run ...`.
- Checks before pushing: `uv run ruff check . && uv run ruff format --check . && uv run pytest -q`.
- Data: `uv run predictor update` downloads from football-data.co.uk into `data/` (gitignored)
  and rebuilds `data/predictor.duckdb`. Never commit `data/`.
- Code never reads raw football-data column names outside `src/predictor/data/clean.py`;
  use the canonical schema (`CANONICAL_COLUMNS`). `_c_` = closing odds; `ah_line` is the home handicap.
- Backtests must be walk-forward: a prediction for a match may only use matches dated
  strictly before it. Evaluate against de-vigged closing prices (Pinnacle, or Betfair Exchange
  / market average where Pinnacle is missing), bet at pre-closing prices.
