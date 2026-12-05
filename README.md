[![make.fun competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/semutadv/undervisited-radar-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/semutadv/undervisited-radar-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

An entry for the make.fun competition **u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4**
("Undervisited Radar: Rank the Next Roblox Breakout"). The program reads one
snapshot of game records per test case from `/input/<id>.in` and writes a
ranked shortlist of at most 10 game ids to `/output/<id>.out`: the games
under 25,000 total visits it expects to pass 100,000 visits within the
following 30 days, likeliest first.

## Approach

The model was fitted offline on the contest's 12 public practice snapshots
(three quiet, three normal, three viral and three no-breakout weeks, with
known outcomes), then frozen into `model.json`.

- **Growth projection.** Each game's 14 daily counts get a least-squares
  log-linear fit over its active days, giving a current level and a daily
  growth factor. The central feature is *dstar*: the number of days that
  growth would have to continue (before levelling off) for the game to gain
  the visits it still needs — a direct, scale-free measure of how plausible
  a breakout is.
- **Staying power and shape.** Favorites share and average session length
  (noisy staying-power signals), spike share (one-day spikes that fade),
  recent dip versus the fitted level, age, and days of visible history.
- **Week kind.** The platform-wide drift — the median last-week/first-week
  daily-visits ratio over established games — separates viral weeks
  (drift ≈ 1.2) from normal (≈ 1.0), quiet (≈ 0.95) and no-breakout weeks
  (≈ 0.86), and interacts with growth and launch features.
- **List length and the empty answer.** A logistic regression turns the
  features into a breakout probability per game. The shortlist is the
  prefix of the probability ranking that maximises the contest's expected
  score (extra picks dilute the denominator once they outnumber the
  expected breakouts). When the week's drift and the total breakout
  probability mass both say nothing will break out, the program answers
  with an empty list — the only answer that scores on such a week.

The program is pure Python 3.13 standard library, fully deterministic, and
runs a worst-case 340-game snapshot in a few milliseconds.
