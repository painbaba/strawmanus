"""The math that decides whether any of this is worth doing.

Fixed-time / binary trades are asymmetric: a win pays `payout` (typically 0.70-0.92
of stake) while a loss costs the entire stake. So the break-even hit rate is
1/(1+payout) — at an 82% payout you have to be right 54.9% of the time just to
stand still, and every point below that is a straight-line transfer out of the
account, not bad luck.

Three honest questions follow, and this module answers each:

  1. What hit rate does this payout demand?      `breakeven_winrate`
  2. Does the journal show that hit rate, or noise?  `wilson`, `edge_verdict`
  3. If the edge is real, how much should be staked?  `kelly_fraction`

None of this is decoration. `risk.py` refuses to enable live trading until
`edge_verdict` reports that the lower confidence bound clears break-even, which
means the system has to earn its way off the demo account with evidence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

# 95% two-sided normal quantile — the default everywhere in this module.
Z95 = 1.959963984540054


def breakeven_winrate(payout: float) -> float:
    """Hit rate at which EV is exactly zero.

    payout is the fractional profit on a win (0.82 = +82% of stake).
    """
    if payout <= 0:
        return 1.0
    return 1.0 / (1.0 + payout)


def expected_value(winrate: float, payout: float) -> float:
    """EV per unit staked. Negative means the strategy loses money on average."""
    return winrate * (1.0 + payout) - 1.0


def edge(winrate: float, payout: float) -> float:
    """Percentage points of hit rate above break-even. Negative = no edge."""
    return winrate - breakeven_winrate(payout)


def kelly_fraction(winrate: float, payout: float) -> float:
    """Kelly-optimal stake as a fraction of the bankroll. 0 when there is no edge.

    Full Kelly is far too aggressive for an estimated (not known) win rate, so
    callers should scale this down — `risk.py` uses a quarter by default.
    """
    if payout <= 0:
        return 0.0
    f = (winrate * (1.0 + payout) - 1.0) / payout
    return max(0.0, min(1.0, f))


def wilson(wins: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a win rate.

    Preferred over the normal approximation because it stays inside [0,1] and
    behaves sanely at the small samples this system will actually have.
    """
    if n <= 0:
        return (0.0, 1.0)
    phat = wins / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def trades_needed(observed_winrate: float, payout: float, z: float = Z95,
                  cap: int = 200_000) -> Optional[int]:
    """How many trades before a win rate this good is statistically convincing.

    Returns the smallest n whose Wilson lower bound clears break-even, or None if
    the observed rate is at or below break-even (no sample size ever rescues it).
    This is the number that makes the difference between "my bot is up" and "my
    bot has an edge" concrete.
    """
    b = breakeven_winrate(payout)
    if observed_winrate <= b:
        return None
    n = 10
    while n <= cap:
        lo, _ = wilson(round(observed_winrate * n), n, z)
        if lo > b:
            return n
        n = n + 1 if n < 100 else int(n * 1.05) + 1
    return None


@dataclass
class EdgeVerdict:
    """Whether the journal justifies risking real money."""
    trades: int
    wins: int
    winrate: float
    payout: float
    breakeven: float
    lower_bound: float
    upper_bound: float
    ev_per_unit: float
    kelly: float
    proven: bool
    reason: str
    trades_needed: Optional[int] = None

    def render(self) -> str:
        lines = [
            f"trades          {self.trades}  ({self.wins} won)",
            f"win rate        {self.winrate * 100:.1f}%   "
            f"95% CI [{self.lower_bound * 100:.1f}%, {self.upper_bound * 100:.1f}%]",
            f"break-even      {self.breakeven * 100:.1f}%  (at {self.payout * 100:.0f}% payout)",
            f"EV per $1       {self.ev_per_unit:+.4f}",
            f"kelly stake     {self.kelly * 100:.1f}% of bankroll (full kelly)",
            f"edge proven     {'YES' if self.proven else 'NO'} — {self.reason}",
        ]
        if self.trades_needed:
            lines.append(f"trades needed   ~{self.trades_needed} at this rate "
                         f"for the lower bound to clear break-even")
        return "\n".join(lines)


def edge_verdict(wins: int, trades: int, payout: float, min_trades: int = 200,
                 z: float = Z95) -> EdgeVerdict:
    """The gate that stands between the demo account and real money.

    An edge counts as proven only when the *lower* bound of the confidence
    interval clears break-even. Requiring the point estimate instead would let a
    lucky 12-trade streak unlock live trading, which is precisely the failure this
    exists to prevent.
    """
    winrate = wins / trades if trades else 0.0
    b = breakeven_winrate(payout)
    lo, hi = wilson(wins, trades, z)
    ev = expected_value(winrate, payout)

    if trades < min_trades:
        proven, reason = False, (f"only {trades} of the {min_trades} trades required "
                                 f"before the sample means anything")
    elif lo > b:
        proven, reason = True, (f"95% lower bound {lo * 100:.1f}% clears break-even "
                                f"{b * 100:.1f}%")
    elif winrate > b:
        proven, reason = False, (f"win rate {winrate * 100:.1f}% is above break-even but "
                                 f"the lower bound {lo * 100:.1f}% is not — still noise")
    else:
        proven, reason = False, (f"win rate {winrate * 100:.1f}% is below break-even "
                                 f"{b * 100:.1f}%; this strategy loses money")

    return EdgeVerdict(trades=trades, wins=wins, winrate=winrate, payout=payout,
                       breakeven=b, lower_bound=lo, upper_bound=hi, ev_per_unit=ev,
                       kelly=kelly_fraction(winrate, payout), proven=proven,
                       reason=reason,
                       trades_needed=None if proven else trades_needed(winrate, payout, z))


def confidence_is_tradeable(confidence: float, payout: float,
                            margin: float = 0.05,
                            *, calibrating: bool = False) -> tuple[bool, str]:
    """Mechanical check on a model's self-reported confidence.

    A stated 55% confidence at an 82% payout is a coin flip with costs attached,
    so a margin above break-even is required rather than merely beating it. This
    runs in code because a prompt cannot be trusted to enforce it on itself.

    `calibrating` (demo) drops the margin but not the honesty requirement. The margin
    is there to keep marginal trades away from real money; applied on demo it is
    self-defeating, because it forbids exactly the trades whose outcomes would show
    whether a stated 55% actually wins 55% of the time. Real money stays gated on
    *realized* demo results, which no stated confidence can inflate — so the cheap
    place to be wrong is the right place to find out.
    """
    b = breakeven_winrate(payout)
    if calibrating:
        if confidence <= 0.5:
            return False, (f"confidence {confidence * 100:.0f}% is a coin flip or worse — "
                           f"pick a direction you actually believe, or do not trade")
        note = ("" if confidence >= b + margin else
                f" — below the {(b + margin) * 100:.0f}% real-money bar, logged for "
                f"calibration only")
        return True, (f"confidence {confidence * 100:.0f}% vs break-even "
                      f"{b * 100:.1f}% (demo){note}")
    need = b + margin
    if confidence < need:
        return False, (f"confidence {confidence * 100:.0f}% is below the "
                       f"{need * 100:.0f}% needed at a {payout * 100:.0f}% payout "
                       f"(break-even {b * 100:.1f}% + {margin * 100:.0f}pp margin)")
    return True, (f"confidence {confidence * 100:.0f}% clears the {need * 100:.0f}% bar")
