"""Server-side risk enforcement.

This runs inside the MCP server, *below* the reasoning layer, which is the point:
the model driving the browser cannot talk its way past these checks, because they
are code that inspects the journal rather than instructions it is asked to follow.
Every limit here exists because of a specific, common way accounts die.

  stake cap          one conviction trade cannot matter that much
  daily loss cap     ends the session instead of letting it become revenge trading
  consecutive losses a losing streak is evidence the read is wrong, not overdue
  cooldown           denies the reflex to re-enter immediately after a loss
  rate limit         boredom is not a signal
  min payout         a 60% payout needs a 62.5% hit rate; not worth it
  confidence margin  beating break-even by a hair is a coin flip with costs
  no martingale      raising stake after a loss converts small losses into ruin
  live gate          real money requires a demo journal that proves an edge
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from . import ev
from .journal import TradeJournal


@dataclass
class RiskLimits:
    # Position sizing
    max_stake_pct: float = 0.02          # of current balance
    max_stake_abs: Optional[float] = None
    # Session brakes
    daily_loss_limit_pct: float = 0.06   # of the balance the session opened with
    max_consecutive_losses: int = 3
    cooldown_s_after_loss: int = 90
    max_trades_per_hour: int = 6
    max_trades_per_session: int = 20
    # Trade quality
    min_payout_pct: float = 0.70
    confidence_margin: float = 0.05      # required above break-even
    # Floor set by fill latency, not by thinking time. A fixed-time option has no
    # post-entry management — no stop to move, no exit to time — so how fast the model
    # reasons cannot affect the outcome once the click lands. What does matter is that
    # the fill arrives ~1s after the decision, and that second is a fraction of the
    # horizon: 0.6% at 180s, 1.7% at 60s, 20% at 5s. Past roughly 60s the entry price
    # still means what the analysis meant; below it the trade is a lottery on which
    # tick fills, which is why the floor exists at all.
    min_expiry_s: int = 60
    allow_martingale: bool = False
    # Live-money gate
    min_demo_trades: int = 200
    require_proven_edge: bool = True
    kelly_fraction_of_full: float = 0.25


@dataclass
class Decision:
    allow: bool
    reason: str
    stake: float = 0.0
    checks: list[str] = field(default_factory=list)

    def render(self) -> str:
        out = [("APPROVED" if self.allow else "REFUSED") + f" — {self.reason}"]
        for check in self.checks:
            # Checks may be multi-line (an edge verdict is a whole block); indent the
            # continuation so the bullet list stays readable.
            first, *rest = check.splitlines() or [""]
            out.append(f"  · {first}")
            out += [f"    {line}" for line in rest]
        return "\n".join(out)


class RiskManager:
    def __init__(self, limits: RiskLimits, journal: TradeJournal, *,
                 mode: str = "demo", session_open_balance: float | None = None):
        self.limits = limits
        self.journal = journal
        self.mode = mode
        self.session_open_balance = session_open_balance
        self.halted_reason = ""

    # ------------------------------------------------------------------ the gate
    def check(self, *, direction: str, stake: float, balance: float, payout_pct: float,
              expiry_s: int, confidence: float | None) -> Decision:
        L, checks = self.limits, []

        if self.halted_reason:
            return Decision(False, f"session halted: {self.halted_reason}")

        if direction not in ("up", "down"):
            return Decision(False, f"direction must be 'up' or 'down', got {direction!r}")

        # ---- live-money gate ------------------------------------------------
        if self.mode == "real" and L.require_proven_edge:
            verdict = self.journal.stats("demo").verdict(L.min_demo_trades)
            if not verdict.proven:
                return Decision(False,
                                "live trading is gated on demo evidence: "
                                + verdict.reason,
                                checks=[verdict.render()])
            checks.append(f"demo edge proven ({verdict.reason})")

        # ---- trade quality --------------------------------------------------
        if payout_pct < L.min_payout_pct:
            return Decision(False, f"payout {payout_pct * 100:.0f}% is below the "
                                   f"{L.min_payout_pct * 100:.0f}% floor "
                                   f"(needs a {ev.breakeven_winrate(payout_pct) * 100:.1f}% "
                                   f"hit rate)")
        checks.append(f"payout {payout_pct * 100:.0f}% -> break-even "
                      f"{ev.breakeven_winrate(payout_pct) * 100:.1f}%")

        if expiry_s < L.min_expiry_s:
            return Decision(False, f"expiry {expiry_s}s is under the {L.min_expiry_s}s "
                                   f"floor; fill latency would be too large a fraction "
                                   f"of the horizon, so the entry price would not be "
                                   f"the one the analysis was based on")

        if confidence is None:
            return Decision(False, "state a confidence — it is checked against "
                                   "break-even, not recorded for decoration")
        ok, why = ev.confidence_is_tradeable(confidence, payout_pct, L.confidence_margin,
                                             calibrating=(self.mode != "real"))
        if not ok:
            return Decision(False, why)
        checks.append(why)

        # ---- session brakes -------------------------------------------------
        streak = self.journal.consecutive_losses(self.mode)
        if streak >= L.max_consecutive_losses:
            self.halted_reason = f"{streak} consecutive losses"
            return Decision(False, f"{streak} consecutive losses — halted. A streak is "
                                   f"evidence the read is wrong, not that a win is due")
        checks.append(f"loss streak {streak}/{L.max_consecutive_losses}")

        last = self.journal.last_trade_at(self.mode)
        if last and self.journal.consecutive_losses(self.mode) > 0:
            waited = time.time() - last
            if waited < L.cooldown_s_after_loss:
                return Decision(False, f"cooldown: {L.cooldown_s_after_loss - waited:.0f}s "
                                       f"left after the last loss")

        hour_ago = time.time() - 3600
        placed = self.journal.count_since(hour_ago, self.mode)
        if placed >= L.max_trades_per_hour:
            return Decision(False, f"{placed} trades in the last hour hits the "
                                   f"{L.max_trades_per_hour} cap")
        checks.append(f"rate {placed}/{L.max_trades_per_hour} per hour")

        opened = self.session_open_balance or balance
        day_pnl = self.journal.pnl_since(time.time() - 86400, self.mode)
        loss_cap = -abs(opened * L.daily_loss_limit_pct)
        if day_pnl <= loss_cap:
            self.halted_reason = f"daily loss limit ({day_pnl:+.2f})"
            return Decision(False, f"down {day_pnl:+.2f} in 24h against a "
                                   f"{loss_cap:.2f} limit — halted for the day")
        checks.append(f"24h P&L {day_pnl:+.2f} against {loss_cap:.2f} limit")

        # ---- position sizing ------------------------------------------------
        cap = balance * L.max_stake_pct
        if L.max_stake_abs is not None:
            cap = min(cap, L.max_stake_abs)
        if stake > cap + 1e-9:
            return Decision(False, f"stake {stake:.2f} exceeds the {cap:.2f} cap "
                                   f"({L.max_stake_pct * 100:.1f}% of {balance:.2f})",
                            stake=cap)
        if stake <= 0:
            return Decision(False, "stake must be positive")
        checks.append(f"stake {stake:.2f} within {cap:.2f} cap")

        if not L.allow_martingale:
            recent = self.journal.recent(1, self.mode)
            if recent and recent[0].get("result") == "loss" \
                    and stake > (recent[0].get("stake") or 0) + 1e-9:
                return Decision(False,
                                f"stake {stake:.2f} is larger than the {recent[0]['stake']:.2f} "
                                f"that just lost — that is martingale, and it converts a "
                                f"survivable drawdown into a blown account")
            checks.append("not martingale (stake did not increase after a loss)")

        return Decision(True, "all risk checks passed", stake=stake, checks=checks)

    # -------------------------------------------------------------- suggestions
    def suggest_stake(self, balance: float, payout_pct: float) -> tuple[float, str]:
        """Fractional-Kelly stake from the demo journal's measured win rate.

        Falls back to the hard cap when there is no usable history, because Kelly
        on an unmeasured win rate is just a number with a Greek letter attached.
        """
        L = self.limits
        cap = balance * L.max_stake_pct
        if L.max_stake_abs is not None:
            cap = min(cap, L.max_stake_abs)

        stats = self.journal.stats("demo")
        decided = stats.wins + stats.losses
        if decided < 30:
            return round(cap, 2), (f"only {decided} settled demo trades — no measured "
                                   f"win rate to size from, so using the {cap:.2f} cap")
        lo, _ = ev.wilson(stats.wins, decided)
        # Size from the pessimistic end of the interval, never the point estimate.
        f = ev.kelly_fraction(lo, payout_pct) * L.kelly_fraction_of_full
        stake = min(cap, balance * f)
        if stake <= 0:
            return 0.0, (f"lower-bound win rate {lo * 100:.1f}% is below break-even "
                         f"{ev.breakeven_winrate(payout_pct) * 100:.1f}% — Kelly says "
                         f"stake nothing")
        return round(stake, 2), (f"{L.kelly_fraction_of_full:.2f} Kelly on the "
                                 f"lower-bound win rate {lo * 100:.1f}% -> {stake:.2f} "
                                 f"(cap {cap:.2f})")

    def status(self, balance: float | None = None) -> dict:
        stats = self.journal.stats(self.mode)
        demo = self.journal.stats("demo").verdict(self.limits.min_demo_trades)
        return {
            "mode": self.mode,
            "halted": bool(self.halted_reason),
            "halted_reason": self.halted_reason,
            "consecutive_losses": self.journal.consecutive_losses(self.mode),
            "trades_last_hour": self.journal.count_since(time.time() - 3600, self.mode),
            "pnl_24h": round(self.journal.pnl_since(time.time() - 86400, self.mode), 2),
            "session_open_balance": self.session_open_balance,
            "open_trades": self.journal.open_trades(self.mode),
            "mode_stats": {"trades": stats.trades, "wins": stats.wins,
                           "losses": stats.losses, "pnl": round(stats.pnl, 2)},
            "demo_edge_proven": demo.proven,
            "demo_edge_reason": demo.reason,
            "live_allowed": self.mode == "real" and (demo.proven
                                                     or not self.limits.require_proven_edge),
        }
