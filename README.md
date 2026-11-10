# sports-predictor

Predicts soccer **goals over/under 2.5** and **Asian handicap** probabilities and tests
them against bookmaker closing lines. It covers 22 European leagues (the EPL down to the
National League, plus the top one or two tiers in Scotland, Germany, Italy, Spain, France,
the Netherlands, Belgium, Portugal, Turkey and Greece) from 2012/13 to today.

The goal is to find where a model gets closer to the true probability than the bookmaker
does. That is most likely in the lower leagues, where bookmakers pay less attention.

## Quick start

```bash
uv sync
uv run predictor update     # download CSVs, build data/predictor.duckdb, print coverage
uv run pytest
```

Other commands: `predictor download`, `predictor build-db`, `predictor summary`.

## Data

Source: [football-data.co.uk](https://www.football-data.co.uk) (free). Raw files go to
`data/raw/<season>/<league>.csv` and are cleaned into one DuckDB table, `matches`, with
stable column names (see `src/predictor/data/clean.py` for the full schema).

| What | Available |
|---|---|
| Results, half-time score, shots, corners, fouls, cards | all seasons (referee for UK leagues only) |
| Pre-closing O/U 2.5 and AH (max and average) | all seasons |
| **Closing** O/U 2.5 and AH (Pinnacle, average, Bet365) | 2019/20 onward |
| Betfair Exchange closing | 2024/25 onward |
| xG | 2026/27 onward |

Notes:
* Pinnacle prices stop part-way through 2025/26, so the benchmark switches to the
  Betfair Exchange and market-average closing prices from then on.
* Odds named `*_c_*` are closing prices. The others were collected on Friday or Tuesday
  afternoon before the match, and those are the prices we simulate betting at.
* Impossible prices (odds of 1 or below, or markets whose implied probabilities don't add
  up to a plausible total) are blanked during cleaning.

## Models

* `LeagueAverage`: every match gets the league's recent average home and away goals. This
  is the bar any real model has to clear.
* `DixonColes`: attack and defence ratings per team plus home advantage and a low-score
  correction, fitted with time-decay weights (half-life of about a year) and shrinkage
  towards league average.
* `walk_forward()` refits weekly on matches strictly before each week and predicts it.
* `predictor.markets` turns a scoreline matrix into P(over 2.5), Asian handicap
  win/push/loss (quarter lines included), fair odds and expected value, and removes the
  bookmaker margin from prices (power or multiplicative method).

## Roadmap

1. ~~Data pipeline~~
2. ~~Models: a league-average baseline, then Dixon-Coles, converted to O/U and AH probabilities~~
3. Walk-forward backtest: log loss and Brier score against de-vigged closing prices,
   simulated betting at pre-closing prices, and closing line value, broken down by league
4. Feature work: shots, home advantage per league, form weighting, xG
5. Dashboard of upcoming fixtures showing fair odds next to bookmaker odds
