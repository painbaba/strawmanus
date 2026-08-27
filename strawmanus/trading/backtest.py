"""Measure whether a trading rule actually wins, on recorded ticks.

This module exists because the alternative is storytelling. A rationale like "9 of
the last 12 candles closed up, so the drift persists" is a *hypothesis*, and on a
synthetic instrument it is cheap to state and expensive to be wrong about. At an 85%
payout a rule must hit 54.05% to break even, so a rule that is right 52% of the time
feels like skill and loses money steadily. Nothing here is designed to make a rule
look good; the defaults are chosen to make a weak rule fail visibly.

Three properties are structural, not advisory:

  * **No lookahead.** Features at entry time `t` are computed from ticks strictly
    before `t`. The outcome is read from ticks at or after `t + horizon`. The two
    windows cannot overlap, so a rule cannot accidentally read its own answer.
  * **Overlap is reported, not hidden.** Samples spaced closer than the horizon share
    price path and are not independent; their naive confidence interval is too narrow.
    `Result.independent` says how many effectively-independent samples there were, and
    the Wilson bound is computed on *that* count, not the flattering one.
  * **Ties are ties.** A binary option that settles exactly at entry refunds the
    stake. Scoring a refund as a win is the single easiest way to manufacture a fake
    edge, so ties are counted separately and excluded from the hit rate.

The headline number is never the hit rate. It is `wilson_low` — the worst hit rate
consistent with the data at 95% confidence. If that does not clear break-even, the
rule has not been shown to work, however good the point estimate looks.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

Ticks = Sequence[tuple[float, float]]   # (epoch seconds, price), oldest first


# --------------------------------------------------------------------- statistics
def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a hit rate. Returns (low, high).

    Wilson rather than the textbook normal approximation because the normal one is
    badly wrong exactly where these decisions get made: small n and p near the 54%
    break-even boundary, where it can put the lower bound above a rate the data does
    not support.
    """
    if n <= 0:
        return 0.0, 1.0
    p = wins / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def breakeven(payout: float) -> float:
    """Hit rate at which a binary option stops losing money. 0.85 -> 0.5405."""
    return 1.0 / (1.0 + payout)


def binom_p_value(wins: int, n: int, p0: float) -> float:
    """One-sided P(X >= wins) under a fair-ish null. Guards against 'lucky streak'.

    Exact rather than normal-approximated, because n here is small enough that the
    approximation's tail error is the same size as the effect being tested for.
    """
    if n <= 0:
        return 1.0
    total = 0.0
    for k in range(wins, n + 1):
        total += math.comb(n, k) * (p0 ** k) * ((1 - p0) ** (n - k))
    return min(1.0, total)


# ------------------------------------------------------------------------ sampling
@dataclass
class Sample:
    """One hypothetical trade: what was knowable at entry, and what happened."""
    t: float
    entry: float
    exit: float
    outcome: int                        # +1 price rose, -1 fell, 0 exact tie
    feat: dict[str, float] = field(default_factory=dict)


def price_at(ticks: Ticks, when: float, *, before: bool = False) -> Optional[float]:
    """Price at a moment. `before=True` takes the last tick strictly before it.

    The direction matters and is not cosmetic: entry must use a price that existed
    before the decision, exit must use one that existed after the horizon. Getting
    this backwards is how a backtest reports 100%.
    """
    times = [t for t, _ in ticks]
    if before:
        i = bisect_left(times, when) - 1
        return ticks[i][1] if i >= 0 else None
    i = bisect_right(times, when) - 1
    if i < 0:
        return None
    return ticks[i][1]


def _window(ticks: Ticks, times: list[float], end_i: int, span_s: float
            ) -> list[tuple[float, float]]:
    """Ticks in [t_end - span, t_end], ending at index `end_i` inclusive."""
    t_end = times[end_i]
    lo = bisect_left(times, t_end - span_s)
    return list(ticks[lo:end_i + 1])


def features(ticks: Ticks, times: list[float], i: int) -> dict[str, float]:
    """Everything knowable at tick `i`, using only ticks 0..i.

    Deliberately raw: returns over several horizons, volatility, tick imbalance,
    streaks and range position. No indicator here is smarter than the others — the
    point is to let the data say which, if any, carries information, rather than to
    encode a belief about which should.
    """
    now = times[i]
    price = ticks[i][1]
    f: dict[str, float] = {}

    for span in (5, 10, 15, 30, 60, 120, 180):
        p0 = price_at(ticks[:i + 1], now - span, before=False)
        f[f"r{span}"] = (price - p0) if p0 is not None else 0.0

    w60 = _window(ticks, times, i, 60.0)
    if len(w60) >= 3:
        rets = [w60[k][1] - w60[k - 1][1] for k in range(1, len(w60))]
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        f["vol60"] = math.sqrt(var)
        ups = sum(1 for r in rets if r > 0)
        moves = sum(1 for r in rets if r != 0)
        f["imb60"] = (ups / moves - 0.5) if moves else 0.0
    else:
        f["vol60"] = 0.0
        f["imb60"] = 0.0

    w300 = _window(ticks, times, i, 300.0)
    if len(w300) >= 5:
        hi = max(p for _, p in w300)
        lo = min(p for _, p in w300)
        f["pos300"] = ((price - lo) / (hi - lo)) if hi > lo else 0.5
        n = len(w300)
        mx = sum(t for t, _ in w300) / n
        my = sum(p for _, p in w300) / n
        num = sum((t - mx) * (p - my) for t, p in w300)
        den = sum((t - mx) ** 2 for t, _ in w300)
        f["slope300"] = (num / den * 60.0) if den else 0.0   # per minute
    else:
        f["pos300"] = 0.5
        f["slope300"] = 0.0

    # Consecutive same-direction ticks. A streak is the crudest possible momentum
    # measure, which makes it a useful control: an indicator that beats it is
    # earning its complexity, and one that does not is decoration.
    streak = 0
    for k in range(i, 0, -1):
        d = ticks[k][1] - ticks[k - 1][1]
        if d == 0:
            continue
        s = 1 if d > 0 else -1
        if streak == 0 or (streak > 0) == (s > 0):
            streak += s
        else:
            break
        if abs(streak) >= 20:
            break
    f["streak"] = float(streak)

    ef, es = _ema_last(w300, 10), _ema_last(w300, 40)
    f["ema_diff"] = (ef - es) if (ef is not None and es is not None) else 0.0
    return f


def _ema_last(win: Sequence[tuple[float, float]], span: int) -> Optional[float]:
    if not win:
        return None
    a = 2.0 / (span + 1.0)
    out = win[0][1]
    for _, p in win[1:]:
        out = a * p + (1 - a) * out
    return out


def make_samples(ticks: Ticks, horizon_s: float, *, step_s: float = 5.0,
                 warmup_s: float = 300.0, latency_s: float = 0.0,
                 with_features: bool = True) -> list[Sample]:
    """Every candidate entry, spaced `step_s` apart, with outcome after `horizon_s`.

    `latency_s` models the gap between deciding and being filled. It is not padding:
    a rule that only works at zero latency is not tradeable by a human clicking a
    button, and shifting entry by a second is the cheapest way to find that out.
    """
    times = [t for t, _ in ticks]
    if not times:
        return []
    t0, t1 = times[0] + warmup_s, times[-1] - horizon_s
    out: list[Sample] = []
    when = t0
    while when <= t1:
        i = bisect_left(times, when) - 1          # last tick strictly before `when`
        if i < 1:
            when += step_s
            continue
        entry = price_at(ticks, when + latency_s, before=False)
        exit_ = price_at(ticks, when + latency_s + horizon_s, before=False)
        if entry is None or exit_ is None:
            when += step_s
            continue
        d = exit_ - entry
        out.append(Sample(t=when, entry=entry, exit=exit_,
                          outcome=(0 if d == 0 else (1 if d > 0 else -1)),
                          feat=features(ticks, times, i) if with_features else {}))
        when += step_s
    return out


# ------------------------------------------------------------------------ scoring
@dataclass
class Result:
    name: str
    n: int = 0
    wins: int = 0
    losses: int = 0
    ties: int = 0
    independent: int = 0
    horizon_s: float = 0.0
    payout: float = 0.85

    @property
    def hit(self) -> float:
        d = self.wins + self.losses
        return self.wins / d if d else 0.0

    @property
    def wilson_low(self) -> float:
        # Computed on the independent count, not the raw one. Overlapping samples
        # share price path, so crediting them all would narrow the interval by a
        # factor the data has not earned.
        d = self.wins + self.losses
        if not d:
            return 0.0
        scale = self.independent / d if d else 1.0
        return wilson(round(self.wins * scale), max(1, round(d * scale)))[0]

    @property
    def ev_per_trade(self) -> float:
        """Expected return per unit staked, ties refunded."""
        d = self.wins + self.losses
        if not d:
            return 0.0
        return self.hit * self.payout - (1 - self.hit)

    @property
    def p_value(self) -> float:
        d = self.wins + self.losses
        scale = self.independent / d if d else 1.0
        return binom_p_value(round(self.wins * scale), max(1, round(d * scale)), 0.5)

    def verdict(self) -> str:
        b = breakeven(self.payout)
        if self.wins + self.losses < 30:
            return "NOT MEASURED — too few trades to say anything"
        if self.wilson_low > b:
            return f"EDGE — 95% lower bound {self.wilson_low*100:.1f}% clears {b*100:.1f}%"
        if self.hit > b:
            return (f"UNPROVEN — point estimate {self.hit*100:.1f}% beats break-even "
                    f"but the lower bound {self.wilson_low*100:.1f}% does not")
        return f"NO EDGE — {self.hit*100:.1f}% is below the {b*100:.1f}% needed"

    def render(self) -> str:
        return (f"{self.name:28s} n={self.n:5d} ind={self.independent:4d} "
                f"hit={self.hit*100:5.1f}% low={self.wilson_low*100:5.1f}% "
                f"ev={self.ev_per_trade*100:+6.1f}% p={self.p_value:.3f} ties={self.ties} "
                f"| {self.verdict()}")


# A rule maps features to a direction: +1 buy up, -1 buy down, 0 stand aside.
Rule = Callable[[dict[str, float]], int]


def evaluate(samples: Sequence[Sample], rule: Rule, name: str, *,
             horizon_s: float, payout: float = 0.85, step_s: float = 5.0) -> Result:
    """Score a rule. Standing aside is free and is not counted as a trade."""
    r = Result(name=name, horizon_s=horizon_s, payout=payout)
    taken: list[float] = []
    for s in samples:
        side = rule(s.feat)
        if side == 0:
            continue
        r.n += 1
        taken.append(s.t)
        if s.outcome == 0:
            r.ties += 1
        elif side == s.outcome:
            r.wins += 1
        else:
            r.losses += 1
    # Effective sample size: entries closer together than the horizon overlap, so
    # count how many non-overlapping ones the taken set actually contains.
    last = -1e18
    ind = 0
    for t in taken:
        if t - last >= horizon_s:
            ind += 1
            last = t
    r.independent = max(1, ind) if r.n else 0
    return r


# ------------------------------------------------------- is it a random walk at all?
def variance_ratio(ticks: Ticks, base_s: float, k: int) -> float:
    """Var(k-step return) / (k * Var(1-step return)) on non-overlapping blocks.

    1.0 means a random walk: variance grows linearly with time, and no amount of
    indicator engineering will predict direction. Above 1.0 means trends persist
    (momentum is real); below means they reverse (mean reversion is real). This is
    the single most informative number in the module — if it sits at 1.0, every
    rule below it is noise-fitting and the correct action is not to trade.
    """
    times = [t for t, _ in ticks]
    if not times:
        return float("nan")
    t = times[0]
    grid: list[float] = []
    while t <= times[-1]:
        p = price_at(ticks, t, before=False)
        if p is not None:
            grid.append(p)
        t += base_s
    if len(grid) < k * 4:
        return float("nan")
    r1 = [grid[i] - grid[i - 1] for i in range(1, len(grid))]
    rk = [grid[i] - grid[i - k] for i in range(k, len(grid), k)]
    if len(r1) < 4 or len(rk) < 4:
        return float("nan")
    v1 = _var(r1)
    vk = _var(rk)
    return (vk / (k * v1)) if v1 > 0 else float("nan")


def autocorr(ticks: Ticks, base_s: float, lag: int) -> float:
    """Lag-`lag` autocorrelation of non-overlapping `base_s` returns."""
    times = [t for t, _ in ticks]
    if not times:
        return float("nan")
    t = times[0]
    grid: list[float] = []
    while t <= times[-1]:
        p = price_at(ticks, t, before=False)
        if p is not None:
            grid.append(p)
        t += base_s
    r = [grid[i] - grid[i - 1] for i in range(1, len(grid))]
    if len(r) <= lag + 4:
        return float("nan")
    m = sum(r) / len(r)
    num = sum((r[i] - m) * (r[i - lag] - m) for i in range(lag, len(r)))
    den = sum((x - m) ** 2 for x in r)
    return (num / den) if den > 0 else float("nan")


def _var(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def base_rate(samples: Sequence[Sample]) -> tuple[float, int, int]:
    """Unconditional up-rate. Any rule must be judged against this, not against 50%.

    A synthetic index with a slight built-in upward drift would make a naive
    "always buy up" rule look skilful, and that is worth knowing before crediting
    any indicator for it.
    """
    up = sum(1 for s in samples if s.outcome > 0)
    dn = sum(1 for s in samples if s.outcome < 0)
    return (up / (up + dn) if up + dn else 0.0), up, dn
