# Model improvements, round 1 (2026-11-10)

Two ideas, both scored walk-forward on 2019/20 onward (about 55k matches) against
margin-free closing prices. Lower log loss is better.

1. **Cross-division ratings** (`PyramidDixonColes`): one model per country across all its
   divisions, so promoted and relegated teams keep their rating instead of being reset to
   league average.
2. **Shots-on-target ratings**: the same model fitted on shots on target, which are about
   three times as frequent as goals and so less noisy. Expected shots on target are fed to
   the blend as features.

## Raw model accuracy

| | O/U 2.5 | Asian handicap |
|---|---|---|
| Dixon-Coles per league | 0.6828 | 0.7257 |
| Cross-division Dixon-Coles | 0.6845 | **0.7127** |
| Closing market | 0.6743 | 0.6926 |

Cross-division ratings clearly improve Asian handicap accuracy and leave O/U roughly
unchanged. But the model on its own is still well behind the market.

## Inside the market-anchored blend

| Blend variant | O/U blend | O/U pre-closing | O/U closing | AH blend | AH pre-closing | AH closing |
|---|---|---|---|---|---|---|
| Dixon-Coles | 0.67602 | 0.67620 | 0.67381 | 0.69318 | 0.69340 | 0.69292 |
| Cross-division | 0.67614 | 0.67620 | 0.67381 | 0.69316 | 0.69340 | 0.69292 |
| Cross-division + shots on target | 0.67605 | 0.67619 | 0.67380 | 0.69322 | 0.69338 | 0.69294 |

| Betting at pre-closing prices | Pinnacle, EV>2% | Pinnacle, EV>5% | best price, EV>2% |
|---|---|---|---|
| Dixon-Coles | -0.1% ROI, CLV -1.6% (7,046 bets) | +0.4%, CLV -1.1% (987) | +2.1%, CLV +0.3% (21,726) |
| Cross-division | +0.5%, CLV -1.5% (4,959) | -2.5%, CLV -1.1% (580) | +1.6%, CLV +0.5% (17,417) |
| Cross-division + shots on target | -0.4%, CLV -1.7% (7,128) | -3.0%, CLV -1.0% (928) | +2.2%, CLV +0.3% (21,596) |

## Conclusion

Better football models don't translate into a better forecast than the market. Every
blend ends up a hair better than the Friday/Tuesday price and clearly worse than the
closing price, and closing line value at Pinnacle stays negative (about -1.5%). The
pre-closing price already contains what these stats say. The gap between the pre-closing
and closing prices is news that arrives in the last days before kick-off (team news,
injuries, lineups, weather), and none of that is in this dataset.

Reproduce: `predict_pyramid()` and `predict_pyramid(sot=True)` in `predictor.backtest.run`,
then `predictor.backtest.blend.run(add_market(preds), sot=sot_preds)`.
