#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON per case from the input directory and writes a
ranked shortlist of at most 10 eligible game ids (visits < 25,000) that
are most likely to reach 100,000 visits within 30 days.

Model: a logistic regression fitted offline on the 12 public practice
snapshots shipped in the contest kit. Its central feature is "dstar":
the number of days a game's current exponential growth would have to
continue (before levelling off) for the game to gain the visits it still
needs. Supporting features describe the game's recent level and growth,
its staying power (favorites share and session length), spike shape,
age, and the platform-wide drift of the week itself, which separates
quiet, normal, viral and no-breakout weeks. The ranked list length is
chosen by maximising the contest's expected score under the fitted
probabilities, and a week whose platform drift and total breakout mass
both say "nothing breaks out" is answered with an empty list.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "model.json"), "r", encoding="utf-8") as fh:
    MODEL = json.load(fh)

WEIGHTS = MODEL["weights"]
MEAN = MODEL["mean"]
STD = MODEL["std"]
INTERCEPT = MODEL["intercept"]
GATE_DRIFT = MODEL["gate_drift"]
GATE_LAM = MODEL["gate_lam"]

# Rank weights of the contest score: a correct pick at rank i (1-based)
# earns 1 / log2(i + 1); DEN[m] is the sum of the first m weights.
W = [1.0 / math.log2(i + 2) for i in range(10)]
DEN = []
_acc = 0.0
for _w in W:
    _acc += _w
    DEN.append(_acc)


def gain_if_growth_lasts(level, q, days, total=30.0):
    """Visits gained in `total` days if daily visits keep growing by the
    factor q for `days` days and then stay flat at the level reached."""
    if level <= 0.0:
        return 0.0
    q = min(max(q, 1.0), 1.5)
    if q <= 1.0001:
        return level * total
    full = int(days)
    gained = 0.0
    if full > 0:
        gained = level * q * (q ** full - 1.0) / (q - 1.0)
    end_level = level * q ** full
    frac = days - full
    if frac > 0.0:
        gained += frac * end_level * q
        end_level *= q ** frac
    gained += max(0.0, total - days) * end_level
    return gained


def days_of_growth_needed(level, q, need):
    """Days of continued growth (then flat) needed to gain `need` visits.
    -5 when even flat growth suffices, 35 when 30 days cannot suffice."""
    if level <= 0.0:
        return 35.0
    if level * 30.0 >= need:
        return -5.0
    if gain_if_growth_lasts(level, q, 30.0) < need:
        return 35.0
    lo, hi = 0.0, 30.0
    for _ in range(30):
        mid = (lo + hi) / 2.0
        if gain_if_growth_lasts(level, q, mid) < need:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def log_fit(series):
    """Least-squares fit of log(x + 2) against time; returns (slope,
    fitted level on the last day)."""
    n = len(series)
    t_mean = (n - 1) / 2.0
    logs = [math.log(x + 2.0) for x in series]
    y_mean = sum(logs) / n
    num = 0.0
    den = 0.0
    for t, y in enumerate(logs):
        num += (t - t_mean) * (y - y_mean)
        den += (t - t_mean) ** 2
    slope = num / den if den else 0.0
    intercept = y_mean - slope * t_mean
    level = math.exp(intercept + slope * (n - 1)) - 2.0
    return slope, level


def game_features(game):
    daily = [float(x) for x in game["daily_visits"]]
    n = len(daily)
    visits = game["visits"]
    first_live = n
    for i, x in enumerate(daily):
        if x > 0:
            first_live = i
            break
    active = daily[first_live:] if first_live < n else [0.0]
    na = len(active)
    total = sum(active)
    last1 = active[-1]
    tail3 = active[-3:]
    last3 = sum(tail3) / len(tail3)
    if na >= 2:
        slope, level = log_fit(active)
    else:
        slope, level = 0.0, last1
    level = max(level, 0.0)
    q = math.exp(slope)
    m = min(7, na)
    if m >= 3:
        slope7, _ = log_fit(active[-m:])
    else:
        slope7 = slope
    peak = max(active) if active else 0.0
    spike = peak / total if total else 0.0
    fav = game["favorites"] / visits if visits else 0.0
    return {
        "id": game["id"],
        "visits": visits,
        "need": 100000 - visits,
        "fav": fav,
        "sess": float(game["avg_session_min"]),
        "age": game["days_since_release"],
        "na": na,
        "slope": slope,
        "slope7": slope7,
        "q": q,
        "level": level,
        "last3": last3,
        "spike": spike,
    }


def week_drift(games):
    """Median ratio of last-7-days to first-7-days daily visits over the
    established games (25k+ visits): the week's platform-wide drift."""
    ratios = []
    for game in games:
        daily = game["daily_visits"]
        first7 = sum(daily[:7]) / 7.0
        last7 = sum(daily[-7:]) / 7.0
        if game["visits"] >= 25000 and first7 > 20:
            ratios.append((last7 + 1.0) / (first7 + 1.0))
    if not ratios:
        return 1.0
    ratios.sort()
    mid = len(ratios) // 2
    if len(ratios) % 2:
        return ratios[mid]
    return (ratios[mid - 1] + ratios[mid]) / 2.0


def feature_vector(f, drift):
    need = max(f["need"], 1)
    lvl = f["level"]
    ds = days_of_growth_needed(lvl, f["q"], need)
    dm = drift
    launch = 1.0 if f["na"] <= 2 else 0.0
    return [
        -ds / 8.0,
        math.log((f["last3"] * 30.0 + 1.0) / need),
        math.log(lvl + 1.0),
        f["slope7"] * 5.0,
        f["slope"] * 5.0,
        f["fav"] * 12.0,
        min(f["sess"], 25.0) / 10.0,
        f["spike"] * 2.0,
        f["last3"] / max(lvl, 1.0),
        math.log(f["age"] + 1.0),
        f["na"] / 14.0,
        launch,
        (dm - 1.0) * 5.0,
        (dm - 1.0) * f["slope"] * 25.0,
        (dm - 1.0) * launch * 5.0,
        (dm - 1.0) * (6.0 - min(math.log(lvl + 1.0), 6.0)),
        f["visits"] / 25000.0,
        -ds / 8.0 * (dm - 1.0) * 5.0,
        f["fav"] * min(f["sess"], 25.0) * 0.4,
    ]


def breakout_probability(vec):
    z = INTERCEPT
    for x, w, mu, sd in zip(vec, WEIGHTS, MEAN, STD):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def choose_picks(scored):
    """scored: list of (id, probability), best first. Returns the prefix
    length that maximises the plug-in expected contest score."""
    lam = sum(p for _, p in scored)
    bhat = min(lam, 10.0)
    best_k = 0
    best_e = 0.0
    earned = 0.0
    for k in range(1, min(10, len(scored)) + 1):
        earned += scored[k - 1][1] * W[k - 1]
        m = max(k, int(round(bhat)), 1)
        e = earned / DEN[min(m, 10) - 1]
        if e > best_e:
            best_e = e
            best_k = k
    return [pid for pid, _ in scored[:best_k]], lam


def rank_snapshot(snapshot):
    games = snapshot["games"]
    drift = week_drift(games)
    scored = []
    for game in games:
        if game["visits"] >= 25000:
            continue
        f = game_features(game)
        p = breakout_probability(feature_vector(f, drift))
        scored.append((f["id"], p))
    scored.sort(key=lambda item: (-item[1], item[0]))
    picks, lam = choose_picks(scored)
    if drift < GATE_DRIFT and lam < GATE_LAM:
        return []
    return picks


def resolve_dirs():
    """The grader names the case directories in the environment
    (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR; in its container they are
    /input and /output). Fall back to those paths, then to ./input and
    ./output beside the working directory, for local runs."""
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or ""
    if not os.path.isdir(in_dir):
        in_dir = "/input" if os.path.isdir("/input") else "input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or ""
    if not out_dir:
        out_dir = "/output" if os.path.isdir("/output") else "output"
    return in_dir, out_dir


def main():
    in_dir, out_dir = resolve_dirs()
    if not os.path.isdir(in_dir):
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            picks = rank_snapshot(snapshot)
        except Exception:
            picks = []
        answer = json.dumps({"ranked": picks})
        with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as fh:
            fh.write(answer + "\n")


if __name__ == "__main__":
    main()
