# Pitcher strikeouts vs. the Kalshi price

**The question:** does a strikeout model know anything Kalshi's price doesn't?

I scored two forecasts of MLB pitcher strikeouts against the price on 8,284 settled Kalshi contracts. The price won.

| Forecast | Brier score (lower is better) | Worse than the price by (95% interval) |
|---|---|---|
| **Kalshi price** | **0.1558** | |
| My simulator | 0.1619 | 0.0062 (0.0036 to 0.0088) |
| My model | 0.1638 | 0.0080 (0.0051 to 0.0109) |

These are contracts like "6 or more strikeouts", covering 1,115 starts from May 24 to July 16, 2026. The model and simulator were fit only on starts through April 30.

## What I found

- **My forecasts add nothing to the closing price.** The best weight on my model when blending it with the price is about zero (-0.06, 95% interval -0.27 to 0.16).
- **They do lead early prices.** When my model and a price disagree hours before the game, the price tends to drift slightly my way. A placebo using another start's forecast shows no such drift.
- **The lead is too small to trade.** Six hours out, acting on it lost 3.4 cents a contract after the spread and fees (95% interval 1.1 to 5.7).

The [Python notebook](analysis/market_check.ipynb) recomputes the scores on the 6,112 contracts whose hourly prices I saved, matches the Rust benchmark to eight decimals, and runs the blend and placebo tests.

## What worked and what didn't

| Idea | Result | Kept? |
|---|---|---|
| Swinging-strike and called-strike rate | Better forecasts on 6,960 later starts | Yes |
| Wind and temperature | No reliable improvement on later starts | No |
| Opponent strikeout rate | Looked good until I resampled by opponent instead of by pitcher; then the interval included zero | No |
| Better fit for when a pitcher gets pulled | Matched workloads better, forecast strikeouts slightly worse | No |
| Same-game parlays | The best pairing still lost about 6% a bet to the sportsbook's cut, on only three tickets | No |

The full log, including the mistakes, is in [tasks/todo.md](tasks/todo.md).

## How the test works

- **Only the past.** Every forecast uses starts from before that date. The benchmark refuses to run if the model was trained on any part of the test window.
- **A price you could have seen.** Each contract is scored against its last usable quote at least five minutes before first pitch.
- **No live-game prices.** Eight quotes taken after first pitch once pushed my measured gap to Kalshi from 9.3 to 15.6 points on one day's games. They're now filtered out twice.
- **Starts, not contracts.** A pitcher who strikes out four loses every contract above four at once, so the intervals resample whole starts.

## How the forecasts work

- **Model:** two Bayesian regressions, one for strikeout rate and one for batters faced, combined into a probability for every strikeout total.
- **Simulator:** plays the start one batter at a time against the actual lineup, with a fitted rule for when the pitcher comes out.

## Run it

```sh
cargo test -p pns-core
cargo run --release -p pns-core --example backtest_sim       # model vs. simulator, no market data needed
cargo run --release -p pns-core --example export_forecasts   # writes the forecasts the notebook reads
```

The notebook needs pandas, numpy and matplotlib, plus a file of Kalshi prices. Kalshi's API terms don't allow sharing its prices, so that file isn't here. [build_contracts.py](analysis/build_contracts.py) explains how to rebuild it.

The desktop app shows each day's projections:

```sh
pnpm install
pnpm tauri dev
```

## Where things are

| Path | What's there |
|---|---|
| `crates/pns-core/src` | Data, features, model, simulator, scoring |
| `crates/pns-core/examples` | One program per study |
| `analysis` | The Python check and the forecasts it reads |
| `outputs` | Saved results from every study |
| `tasks/todo.md` | The research log |
| `src`, `src-tauri` | The desktop app |

## Limits

- I scored the same 54 days more than once while changing the model, and chose the swinging-strike features on data that overlaps them. It isn't a sealed test.
- 1,115 starts from part of one season is a small sample.

## Where it came from

I started from someone else's public GitHub project, which projected a pitcher's next stat line, and used its structure and base model as my starting point. The market pricing, the simulator and the studies above are my additions, built with AI coding agents.
