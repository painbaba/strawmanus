"""Trading layer.

Split by responsibility, deliberately:

  ev.py       the arithmetic — break-even, EV, Kelly, Wilson intervals. Pure functions,
              no state, so the numbers the reasoning is checked against are auditable.
  journal.py  the referee — records every trade with the reasoning that produced it,
              and measures whether stated confidence means anything.
  risk.py     the limits — enforced in code beneath the reasoning layer, so they cannot
              be argued with.
  olymp.py    the hands — a discovery-based adapter for one platform.

There is deliberately no signal generator here. Deciding *whether* to trade is the
model's job, done in conversation with the market view in front of it; this package
gives it accurate numbers, honest bookkeeping, and hard stops.
"""
from __future__ import annotations

from . import ev
from .journal import Stats, TradeJournal
from .olymp import CONTROLS, MarketView, OlympAdapter, parse_number, parse_payout, \
    settle_open_trades
from .risk import Decision, RiskLimits, RiskManager

__all__ = [
    "ev",
    "Stats", "TradeJournal",
    "CONTROLS", "MarketView", "OlympAdapter", "parse_number", "parse_payout",
    "settle_open_trades",
    "Decision", "RiskLimits", "RiskManager",
]
