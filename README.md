# Undervisited Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Takoyaki061/make-fun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Takoyaki061/make-fun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster that reads one Roblox game snapshot and writes a ranked
shortlist (at most 10) of the games under 25,000 total visits most likely to
pass 100,000 visits within the next 30 days. Built for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## How it works

Each game's 14 daily visit counts are modelled as a noisy exponential trend,
estimated with a **Theil-Sen slope** on log daily visits over the non-zero
days — a median pairwise slope that ignores one-day spikes. (The naive
mean/slope is fooled by spike games: they dominate the top-by-recent-visits
lists yet fade within days and never break out.)

Two rankers are ensembled by cross-sectional percentile rank:

1. A **logistic model** on the Theil-Sen slope and level, 14-day growth,
   favorites share, session length, age, spike ratio and a level × slope
   interaction (weights fitted on the kit's 12 practice snapshots).
2. A **predicted 30-day total**: current visits plus the robust level grown
   at the capped Theil-Sen rate for 30 days, times a quality multiplier from
   favorites share and session length.

The **week kind** is read off the platform drift — the median 7-day log
slope of the established (ineligible) games. A strongly negative drift means
a week where nothing breaks out, so the answer is the empty list (any pick
scores 0 there). Otherwise the list length adapts to the expected breakout
count, because extra picks dilute the DCG-style score: quiet 2, normal 4,
viral 10.

## Practice results (kit checker, 0.4 bar)

12 of 13 dev cases pass (ex1 scores 1.0; practice snapshots 0.59–0.93 except
p01 at 0.0). Leave-one-snapshot-out estimate: 8.86/12 total, 11 of 12 passing
the 0.4 bar.

## Run it

```sh
python3 main.py /input/<id>.in /output/<id>.out
```

With no arguments it reads the single `*.in` file under `/input` and writes
`/output/<id>.out`. Stdlib only, deterministic, no network, ~0.1 s per case.
