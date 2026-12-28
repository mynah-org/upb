"""Combined P0+P1 interface sketch with ablation switches (CPU).

Neither P0 (attention cursor) nor P1 (factorised heads) alone may stop
generation on a *declared* signal. The fusion rules, exactly:

- heads only  (cursor_enabled=False): stop iff p_end >= tau_end.
- cursor only (heads_enabled=False):  stop iff declared_complete AND
  realised_complete (both from CursorReport; declared alone NEVER
  stops -- this is the anti-conflation guard).
- both: stop iff p_end >= tau_end AND declared_complete AND
  realised_complete.
- neither: stop iff parent_eos_logit >= 0 (pass-through baseline;
  parent_eos_logit is required in this mode).

Fail-closed: an enabled signal that is missing (None) forces
stop=False with reason MISSING_SIGNAL. Every Decision records
signals_used so each ablation's contribution stays identifiable:
toggling a switch changes the decision only through the named signal.
"""
from __future__ import annotations

from dataclasses import dataclass

import cursor as cur


@dataclass(frozen=True)
class FusionConfig:
    cursor_enabled: bool = True
    heads_enabled: bool = True
    tau_end: float = 0.5
    cursor_config: cur.CursorConfig = cur.CursorConfig()


@dataclass
class Decision:
    stop: bool
    reason: str
    signals_used: tuple
    declared_complete: bool | None = None
    realised_complete: bool | None = None
    p_end: float | None = None
    parent_eos_logit: float | None = None


class CombinedPolicy:
    """Sketch of the LAN serving decision with P0/P1 ablated on/off.

    LAN note: at serving, `attn` is the per-layer/head attention over
    the IPA prefix and `head_probs` comes from the in-model P1 heads
    on the conditional CFG row (branch semantics preregistered per
    candidate D). This prototype takes both as plain inputs.
    """

    def __init__(self, config: FusionConfig = FusionConfig()):
        self.config = config

    # -- signal adapters -------------------------------------------------
    def cursor_report_from(self, attn, hidden, target, decoder):
        return cur.analyse(attn, hidden, target, decoder,
                           self.config.cursor_config)

    # -- decision --------------------------------------------------------
    def decide(self, report: cur.CursorReport | None = None,
               p_end: float | None = None,
               parent_eos_logit: float | None = None) -> Decision:
        cfg = self.config
        used = []
        if cfg.cursor_enabled:
            used.append("cursor")
        if cfg.heads_enabled:
            used.append("heads")
        if not cfg.cursor_enabled and not cfg.heads_enabled:
            used.append("parent_eos")
        base = dict(
            signals_used=tuple(used),
            declared_complete=(report.declared.declared_complete
                               if report is not None else None),
            realised_complete=(report.realised.realised_complete
                               if report is not None else None),
            p_end=p_end, parent_eos_logit=parent_eos_logit)

        if not cfg.cursor_enabled and not cfg.heads_enabled:
            if parent_eos_logit is None:
                return Decision(stop=False, reason="MISSING_SIGNAL", **base)
            return Decision(stop=bool(parent_eos_logit >= 0),
                            reason="PARENT_EOS_PASSTHROUGH", **base)

        if cfg.cursor_enabled and report is None:
            return Decision(stop=False, reason="MISSING_SIGNAL", **base)
        if cfg.heads_enabled and p_end is None:
            return Decision(stop=False, reason="MISSING_SIGNAL", **base)

        cursor_ok = True
        if cfg.cursor_enabled:
            # verified_complete == declared AND realised, by construction
            # in cursor.analyse. Re-check both fields explicitly so a
            # future edit that conflates them fails here loudly.
            cursor_ok = bool(report.declared.declared_complete
                               and report.realised.realised_complete)
            assert cursor_ok == report.verified_complete, (
                "cursor conflation: verified_complete disagrees with "
                "declared AND realised")
        heads_ok = True if not cfg.heads_enabled else bool(p_end >= cfg.tau_end)
        stop = bool(cursor_ok and heads_ok)
        if stop:
            reason = "BOTH_SIGNALS_AGREE" if (cfg.cursor_enabled and cfg.heads_enabled) \
                else ("CURSOR_VERIFIED" if cfg.cursor_enabled else "HEADS_FIRE")
        else:
            reason = "CURSOR_NOT_VERIFIED" if (cfg.cursor_enabled and not cursor_ok) \
                else "HEADS_BELOW_THRESHOLD"
        return Decision(stop=stop, reason=reason, **base)
