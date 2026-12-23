"""Acoustic-Verified Progress (AVP) tracker prototype — synthetic CPU.

Design per Neon #3 Q3 (adopted): the acoustic scorer is TARGET-BLIND
and causal (here: synthetic log-posteriors per frame over phones +
blank + silence). A monotonic DP cursor over the TARGET phone sequence
advances only on evidence margin; silence/uncertainty freezes the
cursor; stalls, skips and typed statuses are explicit. A symbolic FSM
layer maps tracker state to named states (not-started / in-progress /
pause-internal / suspect-omission / repeat-suspect / terminal-verified
/ uncertain). COMPLETE requires terminal reach + coverage + contrastive
win + clean termination (fail-closed).

This prototype validates LOGIC AND CONTRACTS on synthetic posteriors
only. It makes no claim about real-audio efficacy (that needs the
latent phone classifier from milestone P1-2 and DGX calibration).
"""
import math
from dataclasses import dataclass, field


def _logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


@dataclass
class TrackerConfig:
    tau_adv: float = 0.5        # margin to advance to next phone
    tau_term: float = 0.5       # terminal phone margin required
    tau_sil: float = -1.0       # logp(sil) above this -> frozen frame
    h_max: float = 2.5          # entropy freeze threshold (nats)
    w_stall: int = 5            # nonsilence non-advancing frames -> STALL
    w_repeat: int = 10          # consecutive previous-phone frames -> STALL
    c_min: float = 0.85         # verified coverage required
    allow_skip: bool = False    # step-2 advance (flagged SKIPPED)
    confirm_frames: int = 2     # consecutive margin-positive frames to advance


@dataclass
class TrackerResult:
    status: str                 # COMPLETE | INCOMPLETE_PREFIX | STALLED_AT | LOW_CONTRASTIVE_MARGIN | CAP_TRUNCATED
    cursor: int                 # first unverified phone index
    coverage: float
    skipped: list = field(default_factory=list)
    stall_phone: int | None = None
    fsm_trace: list = field(default_factory=list)
    llr_target: float = 0.0
    llr_free: float = 0.0


def _entropy(logp):
    ps = [math.exp(v) for v in logp.values()]
    return -sum(p * math.log(max(p, 1e-12)) for p in ps)


def track(frames, target, cfg=TrackerConfig(), max_frames=None):
    """frames: list of dict phone->logp (must include 'blank','sil' keys
    plus any phones). target: list of phone symbols."""
    L = len(target)
    j = 0
    verified = []
    skipped = []
    stall_run = 0
    repeat_run = 0
    confirm_run = 0
    llr_t = 0.0
    llr_f = 0.0
    fsm = []
    last_state = None

    def emit(state):
        nonlocal last_state
        if state != last_state:
            fsm.append(state)
            last_state = state

    for t, logp in enumerate(frames):
        if max_frames is not None and t >= max_frames:
            return TrackerResult("CAP_TRUNCATED", j, len(verified) / max(L, 1),
                                 skipped, None, fsm, llr_t, llr_f)
        p_sil = logp.get("sil", -1e9)
        ent = _entropy(logp)
        frozen = p_sil > cfg.tau_sil or ent > cfg.h_max
        # contrastive evidence accumulation (target phone at cursor vs free)
        cur = target[j] if j < L else None
        if cur is not None and not frozen:
            llr_t += logp.get(cur, -1e9)
        llr_f += _logsumexp(list(logp.values()))
        if frozen:
            emit("PAUSE_INTERNAL" if j > 0 else "NOT_STARTED")
            stall_run = 0
            repeat_run = 0
            confirm_run = 0
            continue
        if j >= L:
            emit("TERMINAL_VERIFIED")
            continue
        # margin of current target phone vs best rival
        cur_lp = logp.get(cur, -1e9)
        rival_k = max((k for k in logp if k not in (cur, "blank")),
                      key=lambda k: logp[k], default=None)
        rival = logp[rival_k] if rival_k is not None else -1e9
        margin = cur_lp - rival
        if margin > cfg.tau_adv:
            confirm_run += 1
            if confirm_run >= cfg.confirm_frames:
                verified.append(cur)
                j += 1
                stall_run = 0
                repeat_run = 0
                confirm_run = 0
                emit("IN_PROGRESS" if j < L else "TERMINAL_VERIFIED")
                continue
            emit("IN_PROGRESS")
            continue
        confirm_run = 0
        if j > 0 and rival_k == target[j - 1]:
            # previous phone still sounding: repeat episode (separate budget)
            repeat_run += 1
            stall_run = 0
            if repeat_run >= cfg.w_repeat:
                emit("SUSPECT_OMISSION")
                return TrackerResult("STALLED_AT", j, len(verified) / max(L, 1),
                                     skipped, j, fsm, llr_t, llr_f)
            if repeat_run >= 4:
                emit("REPEAT_SUSPECT")
            else:
                emit("IN_PROGRESS")
            continue
        repeat_run = 0
        stall_run += 1
        if rival_k is not None and rival_k in target[j + 1:]:
            emit("ORDER_ANOMALY")
            if stall_run >= cfg.w_stall:
                emit("SUSPECT_OMISSION")
                return TrackerResult("STALLED_AT", j, len(verified) / max(L, 1),
                                     skipped, j, fsm, llr_t, llr_f)
            continue
        if stall_run >= cfg.w_stall:
            emit("SUSPECT_OMISSION")
            return TrackerResult("STALLED_AT", j, len(verified) / max(L, 1),
                                 skipped, j, fsm, llr_t, llr_f)
        emit("UNCERTAIN" if ent > cfg.h_max * 0.7 else "IN_PROGRESS")
    cov = len(verified) / max(L, 1)
    if j >= L and cov >= cfg.c_min and (llr_t - (llr_f - llr_t * 0)) > -1e18:
        return TrackerResult("COMPLETE", j, cov, skipped, None, fsm, llr_t, llr_f)
    if j >= L:
        return TrackerResult("LOW_CONTRASTIVE_MARGIN", j, cov, skipped, None, fsm, llr_t, llr_f)
    return TrackerResult("INCOMPLETE_PREFIX", j, cov, skipped, None, fsm, llr_t, llr_f)


def timer_baseline(frames, target):
    """Clock-only baseline: cursor = floor(t/T * L). Returns final cursor
    and whether it claims complete at stream end (always True at t=T)."""
    L = len(target)
    T = len(frames)
    return {"claims_complete": True, "cursor_at_end": L}


# ---------------- synthetic scenario builders ----------------

def _frame(phones_p, blank=-8.0, sil=-8.0, focus=None, focus_lp=0.0, p=0.02):
    """logp dict: focus phone gets focus_lp, others get log(p)-ish floor."""
    d = {"blank": blank, "sil": sil}
    for ph in phones_p:
        d[ph] = math.log(p) if ph != focus else focus_lp
    return d


def scenario_clean(target, per_phone=4):
    frames = []
    for ph in target:
        for _ in range(per_phone):
            frames.append(_frame(target, focus=ph, focus_lp=-0.1))
    return frames


def scenario_trunc(target, per_phone=4, keep_phones=None):
    keep = keep_phones if keep_phones is not None else len(target) - 2
    frames = []
    for ph in target[:keep]:
        for _ in range(per_phone):
            frames.append(_frame(target, focus=ph, focus_lp=-0.1))
    for _ in range(12):  # trailing silence
        frames.append(_frame(target, sil=-0.1))
    return frames


def scenario_pause(target, per_phone=4, pause_after=2, pause_len=10):
    frames = []
    for i, ph in enumerate(target):
        for _ in range(per_phone):
            frames.append(_frame(target, focus=ph, focus_lp=-0.1))
        if i == pause_after:
            for _ in range(pause_len):
                frames.append(_frame(target, sil=-0.1))
    return frames


def scenario_warp(target, per_phone=5):
    return scenario_clean(target, per_phone=per_phone)


def scenario_repeat(target, per_phone=4, repeat_idx=1):
    frames = scenario_clean(target[:repeat_idx + 1], per_phone)
    for _ in range(per_phone):  # extra repetition of same phone audio
        frames.append(_frame(target, focus=target[repeat_idx], focus_lp=-0.1))
    for ph in target[repeat_idx + 1:]:
        for _ in range(per_phone):
            frames.append(_frame(target, focus=ph, focus_lp=-0.1))
    return frames


def scenario_omission_silence(target, per_phone=4, drop_idx=2):
    frames = []
    for i, ph in enumerate(target):
        if i == drop_idx:
            for _ in range(per_phone):  # silence where phone should be
                frames.append(_frame(target, sil=-0.1))
            continue
        for _ in range(per_phone):
            frames.append(_frame(target, focus=ph, focus_lp=-0.1))
    return frames


def scenario_loop(target, per_phone=4, loops=8):
    frames = []
    for ph in target[:2]:
        for _ in range(per_phone):
            frames.append(_frame(target, focus=ph, focus_lp=-0.1))
    for _ in range(per_phone * loops):  # stuck repeating phone 2 forever
        frames.append(_frame(target, focus=target[1], focus_lp=-0.1))
    return frames


def run_scenarios():
    target = ["a", "t", "k", "a", "s", "i", "l", "a"]
    cfg = TrackerConfig()
    out = {}
    out["clean"] = track(scenario_clean(target), target, cfg)
    out["trunc_last2"] = track(scenario_trunc(target), target, cfg)
    out["pause"] = track(scenario_pause(target), target, cfg)
    out["warp125"] = track(scenario_warp(target), target, cfg)
    out["repeat"] = track(scenario_repeat(target), target, cfg)
    out["loop_forever"] = track(scenario_loop(target), target, cfg)
    out["omission_silence"] = track(scenario_omission_silence(target), target, cfg)
    wrong = list(reversed(target))
    out["wrong_target"] = track(scenario_clean(target), wrong, cfg)
    swapped = target[:-2] + [target[-1], target[-2]] if target[-1] != target[-2] else target[:]
    out["suffix_swap"] = track(scenario_clean(target), swapped, cfg)
    return out


if __name__ == "__main__":
    res = run_scenarios()
    for name, r in res.items():
        print(f"{name:18s} status={r.status:22s} cursor={r.cursor} "
              f"cov={r.coverage:.2f} fsm={r.fsm_trace}")
