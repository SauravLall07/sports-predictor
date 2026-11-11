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

## Backtest

`uv run predictor backtest` runs every league walk-forward from 2019/20 (about 4 minutes,
cached in `data/backtests/`) and writes [`reports/backtest.md`](reports/backtest.md).

Current result (v1 Dixon-Coles): **no edge yet.** It beats the league-average baseline
but is behind the closing line on both markets, and flat betting at pre-closing prices
loses about 5% at Pinnacle and about 3% even at the best available price, with negative
closing line value. This is the bar step 4 has to clear.

## Market-anchored blend

`uv run predictor blend` writes [`reports/blend.md`](reports/blend.md). A logistic
regression starts from the margin-free pre-closing average price and adds Dixon-Coles and
form features (shots, shots on target, rest days, promoted teams), trained walk-forward by
season from 2013.

What it shows (2019/20 onward):
* The blend is only a hair better than the pre-closing price, and still behind the
  closing price. Dixon-Coles gets a **negative** weight, so where it disagrees with the
  market the market tends to be right.
* At Pinnacle prices it roughly breaks even, and at average prices it loses.
* At the best price anywhere it makes +2.1% (EV>2%, about 21.7k bets). But a control
  with **no model at all**, which just bets when the best price beats the margin-free
  average, does better: +5.3% ROI and +3.8% CLV, though on fewer bets. Most of the
  apparent edge comes from finding outlier prices, not from predicting football, and
  those chances have shrunk every season.

## Model improvements

[`reports/model-improvements.md`](reports/model-improvements.md): cross-division ratings
(`PyramidDixonColes`, so promoted teams keep their rating) improve raw Asian handicap
accuracy from 0.7257 to 0.7127, and a shots-on-target version adds less noisy features.
Neither moves the market-anchored blend closer to the closing price, and CLV at
Pinnacle stays about -1.5%.

## Upcoming matches

`uv run predictor upcoming` downloads football-data's free `fixtures.csv` (updated around
Tuesday and Friday), fits the cross-division model on everything up to today, and prints
each fixture with expected goals, blend probabilities, fair odds next to the best
bookmaker prices, and a value flag where expected value at the best price is above 2%.
It also saves the table to `data/upcoming.csv`. `--date YYYY-MM-DD` replays a past week.
The first run builds the blend's training predictions (about 25 minutes, then cached).

Read the flags with the backtest in mind: at Pinnacle prices the blend only broke even.

## Dashboard

`uv run predictor dashboard` opens a local web app with three pages:
* **Upcoming matches**: this week's fixtures with expected goals, model probabilities,
  fair odds next to the best bookmaker prices, value flags, league filters and a
  scoreline heatmap per match. Before Friday's fixtures are published it replays the
  most recent fixture list instead.
* **Bet slip**: the exact bets to place (see below), with stakes for your bankroll.
* **Track record**: the walk-forward backtest, with profit over time for each strategy,
  ROI, closing line value, and accuracy against the Friday and closing prices.

## Bet slip

`uv run predictor bets --bankroll 1000` (or the dashboard's Bet slip page) lists what to
back this round. A bet qualifies when the best price is at least 2% above the model's fair
price **and** at least 2% above the market's average fair price (margin removed); this
combined rule was the best in the backtest (1,213 bets since 2019/20, ROI +8.3%, closing
line value +4.9%, but 2025/26 and 2026/27 were negative on small samples). Each line gives
the bet, the **minimum odds** worth taking, where the price was seen, and a fractional
Kelly stake (default quarter Kelly, capped at 2% of bankroll). At most one over/under and
one handicap bet per match. A **watch list** shows bets the model already likes whose best
price is up to 3% short of the minimum: take them only if you find the minimum odds.
The slip is saved to `data/bet_slip.csv`.

## Roadmap

1. ~~Data pipeline~~
2. ~~Models: a league-average baseline, then Dixon-Coles, converted to O/U and AH probabilities~~
3. ~~Walk-forward backtest: log loss and Brier score against de-vigged closing prices,
   simulated betting at pre-closing prices, and closing line value, broken down by league~~
4. ~~Market-anchored blend: pre-closing price + model + form features~~ (see below)
5. ~~Upcoming fixtures with fair odds vs bookmaker odds (CLI)~~; ~~dashboard~~
