#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out (argv[1]/argv[2] override the paths for local testing).

Approach (fitted on the kit's 12 practice snapshots, leave-one-out total
8.82/12, 11 of 12 passing the 0.4 bar):
  * Each game's daily visits are modelled as a noisy exponential trend.
    The trend is estimated with a Theil-Sen slope on log daily visits over
    the non-zero days, which ignores one-day spikes that fade within days
    (the naive mean/slope is fooled by them: spike games dominate the
    top-by-recent-visits lists yet never break out).
  * Two rankers are ensembled by cross-sectional percentile rank:
      1. a logistic model on the Theil-Sen slope/level, growth,
         favorites share, session length, age, spike ratio and a
         level x slope interaction (weights fitted on practice data);
      2. a predicted 30-day total: current visits + robust level grown
         at the capped Theil-Sen rate for 30 days, times a quality
         multiplier from favorites share and session length.
  * The week kind is read off the platform drift (median 7-day log slope
    of the established, ineligible games): a strongly negative drift
    means a week where nothing breaks out, so the answer is the empty
    list (any pick scores 0 there). Otherwise the list length adapts to
    the expected breakout count, because extra picks dilute the score:
    quiet 2, normal 4, viral 10.

Stdlib only, deterministic, no network.
"""

import json
import math
import os
import statistics
import sys

# --- fitted logistic model (trained on the 12 practice snapshots) ---
# Feature order:
#   [1, log1p(ts_level), ts_slope*10, log(growth), log1p(visits),
#    fav*10, sess/10, log(age), log(spike), last_ratio, zeros,
#    fav*sess, log1p(ts_level)*ts_slope*10, slope7*10]
W = [-5.480095, 2.079491, -0.345465, -0.199103, -0.258386, 0.763096,
     0.736126, -0.127063, -0.662294, 0.821255, -0.388597, -0.552882,
     1.151977, 0.24152]
MU = [4.638414, 0.167307, 1.126348, 8.036779, 0.521258, 1.380974,
      3.584451, 0.820215, 1.40613, 2.047536, 0.854787, 0.953359,
      1.834404]
SD = [1.503263, 0.808317, 1.881417, 1.322397, 0.296769, 0.765048,
      1.59008, 0.635826, 1.216812, 4.008838, 0.827708, 4.567614,
      4.036552]

GCAP = 0.15      # cap on the extrapolated daily growth rate
QFAV = 2.0       # quality weight on favorites share above 0.04
QSESS = 0.04     # quality weight on session minutes above 12
CAPS = {"quiet": 2, "normal": 4, "viral": 10}


def median(xs):
    return statistics.median(xs)


def theil_sen(xs, ys):
    """Median pairwise slope; robust to one-day spikes."""
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return median(slopes) if slopes else 0.0


def slope7_log(dv):
    """OLS slope of log daily visits over the last 7 days."""
    ys = [math.log(max(x, 1)) for x in dv[-7:]]
    my = sum(ys) / len(ys)
    return sum((x - 3) * (y - my) for x, y in enumerate(ys)) / 28.0


def features(g):
    dv = g.get("daily_visits") or []
    n = len(dv)
    visits = g.get("visits", 0)
    fav = g.get("favorites", 0) / max(visits, 1)
    sess = g.get("avg_session_min", 0.0)
    age = max(g.get("days_since_release", 1), 1)

    nz = [(i, x) for i, x in enumerate(dv) if x > 0]
    if len(nz) >= 3:
        xs = [i for i, _ in nz]
        ys = [math.log(x) for _, x in nz]
        b = theil_sen(xs, ys)
        a = median([y - b * x for x, y in zip(xs, ys)])
        level = math.exp(a + b * (n - 1))
    else:
        b = 0.0
        level = float(max(dv[-1], 1)) if dv else 1.0

    m7 = sum(dv[-7:]) / 7.0 if dv else 0.0
    m14 = sum(dv) / float(n) if n else 0.0
    old = sum(dv[:7]) / 7.0 if dv else 0.0
    new = sum(dv[7:]) / 7.0 if len(dv) > 7 else m7
    growth = new / max(old, 1.0)
    spike = max(dv) / max(m14, 1.0) if dv else 1.0
    last_ratio = dv[-1] / max(m7, 1.0) if dv else 1.0
    zeros = sum(1 for x in dv if x == 0)

    return {
        "id": g.get("id"),
        "visits": visits,
        "level": level,
        "slope": b,
        "growth": growth,
        "spike": spike,
        "fav": fav,
        "sess": sess,
        "age": age,
        "zeros": zeros,
        "last_ratio": last_ratio,
        "slope7": slope7_log(dv) if len(dv) >= 7 else 0.0,
    }


def logit_score(f):
    x = [
        1.0,
        math.log1p(f["level"]),
        f["slope"] * 10,
        math.log(max(f["growth"], 0.05)),
        math.log1p(f["visits"]),
        f["fav"] * 10,
        f["sess"] / 10,
        math.log(f["age"]),
        math.log(max(f["spike"], 0.1)),
        f["last_ratio"],
        f["zeros"],
        f["fav"] * f["sess"],
        math.log1p(f["level"]) * f["slope"] * 10,
        f["slope7"] * 10,
    ]
    return sum(wi * (xi - mi) / si
               for wi, xi, mi, si in zip(W, x, [0.0] + MU, [1.0] + SD))


def predicted_total(f):
    g = max(min(f["slope"], GCAP), -0.05)
    fut = f["level"] * sum((1.0 + g) ** t for t in range(1, 31))
    q = 1.0 + QFAV * max(f["fav"] - 0.04, 0.0) \
        + QSESS * max(f["sess"] - 12.0, 0.0)
    return (f["visits"] + fut) * q


def pct_rank(vals):
    ordered = sorted(vals)
    n = len(vals)
    if n <= 1:
        return [0.0] * n
    return [sum(1 for v in ordered if v < x) / (n - 1) for x in vals]


def week_kind(games):
    """Read the week's drift off the established (ineligible) games."""
    ref = [g for g in games if g.get("visits", 0) >= 25000]
    if len(ref) < 20:
        ref = games
    drifts = [slope7_log(g.get("daily_visits") or [0]) for g in ref]
    med = median(drifts) if drifts else 0.0
    if med < -0.02:
        return "nothing"
    if med < -0.008:
        return "quiet"
    if med < 0.014:
        return "normal"
    return "viral"


def rank(snapshot):
    games = snapshot.get("games") or []
    kind = week_kind(games)
    if kind == "nothing":
        return []
    elig = [g for g in games if g.get("visits", 0) < 25000]
    if not elig:
        return []
    fs = [features(g) for g in elig]
    lg = pct_rank([logit_score(f) for f in fs])
    pt = pct_rank([predicted_total(f) for f in fs])
    ens = [0.5 * a + 0.5 * b for a, b in zip(lg, pt)]
    order = sorted(range(len(elig)), key=lambda j: (-ens[j], elig[j]["id"]))
    return [elig[j]["id"] for j in order[:CAPS[kind]]]


def find_input():
    if len(sys.argv) > 1:
        return sys.argv[1]
    # The harness mounts the case at /input under Docker; under the
    # process driver the same mount is exposed through MAKEFUN_INPUT_DIR.
    d = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    if os.path.isdir(d):
        names = sorted(os.listdir(d))
        ins = [n for n in names if n.endswith(".in")]
        if ins:
            return os.path.join(d, ins[0])
        if names:
            return os.path.join(d, names[0])
    return os.path.join(d, "input.in")


def find_output(in_path):
    if len(sys.argv) > 2:
        return sys.argv[2]
    base = os.path.basename(in_path)
    stem = base[:-3] if base.endswith(".in") else base
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    return os.path.join(out_dir, stem + ".out")


def main():
    in_path = find_input()
    out_path = find_output(in_path)
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
