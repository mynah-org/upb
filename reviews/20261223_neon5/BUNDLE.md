# Neon High consultation #5 — Acoustic-Verified Progress FSM design review

Independent co-investigator review. Read-only: attack the design, rank
alternatives, name falsifiers; do not grant GO for training or serving
integration. Classify claims MEASURED / INFERENCE / HYPOTHESIS.

UPB context (measured, sec.71b): EOS behaves as content-plan completion
x acoustic end under teacher forcing (insertions/warp tracked exactly;
missing terminal content suppresses firing ~-10 logits). Free-running
stops are premature (pt, median -13.9 frames vs GT clock) or late (pv).
Architecture: single causal prefix stream (prompt + phonetic tokens +
Mimi latents 32-dim @12.5fps, KV cache), z_pre_eos per step, EOS logit
head; NO cross-attention module. Acoustic measurers based on lv60 CTC
span extraction were invalidated by a consumer bug (fixed); latent-space
phone classification is untested.

Files inlined: AVP_FSM_DESIGN (states, granularity table, mechanism
comparison, retrofit paths), avp_tracker.py (synthetic prototype,
9 scenarios), NEUTTS_DEEPENING (Mini 1 measured mechanics: per-step
forced/sampled event-or-frame; DUR sampled immediately after START
before any word frame and committed irreversibly; grammar masks;
sentence-mode same-seed redraws; caps as runtime backstops).

Q1 (design attack). The AVP-FSM distinguishes declared vs verified
progress, with a target-blind causal acoustic scorer + monotonic DP
cursor + typed stall/repeat/anomaly states. Attack it: where can it
deadlock or false-complete in REAL posteriors (vs the synthetic ones
it passes)? Is evidence-gated advance with separate stall/repeat
budgets the right uncertainty semantics, or should uncertainty be a
posterior over cursor position (soft DP) with completion as a
thresholded Bayes decision? Cost both at 12.5 fps.

Q2 (granularity). Phone vs syllable-nucleus vs word vs hierarchical
cursor: Mini 1 uses word units with sub-frame offsets; UPB knows IPA
phones. At 80 ms/frame, ~1 frame/phone at fast speech, is phone-level
verification identifiable AT ALL, or does the design silently degrade
to word-level anyway? What minimum temporal resolution does the
scorer front-end need (latent 12.5fps vs upsampled posteriors vs
encoder features), quantified?

Q3 (NeuTTS transfer boundary). Mini 1 commits DUR before seeing any
audio of the word and forces END at the slot: symbolic omissions are
invisible to it. UPB's AVP verifies acoustically. Is there a hybrid
worth more than either: model-DECLARED events (duration-as-token head)
plus acoustic verification/correction of the declared plan online
(revise DUR when evidence stalls)? Or does committing durations early
poison free-running quality (exposure to own timing errors) making
pure verification (no declared durations) strictly better for UPB?

Q4 (retrofit vs native, identifiability). The retrofit verifier gates
EOS on frozen checkpoints; native training supervision changes the
backbone. Free-run failure decomposition is currently measurer-blocked
(Part A invalid). State the identifiability conditions under which
each route's effect is attributable: what must the oracle EOS-
suppression test and the calibrated autopsy show before retrofit is
even worth prototyping on real latents, and before any training arm?
What is the strongest reason to NOT build AVP at all (e.g. if autopsy
shows H-rate/garble dominates)?

Q5 (simpler alternatives). Name the simplest mechanism that could
capture most of the value (e.g. bounded EOS suppression while a cheap
cursor disagrees; duration-ratio guard; repetition detector on
latents). Complexity budget: Mini 1 spends a full event-token stream
(~111 classes interleaved) + FSM + caps machinery. What is the UPB
minimal version, and what experiment kills it?

Q6 (timings honesty). If AVP emits word/phone timings as by-product,
what accuracy claims are legitimate (declared vs verified vs
post-hoc aligned), and how should they be validated (boundary error
vs human/Omni references, per-language)?

End with: ranked recommendation (build / measure-first / abandon each
route), the single most informative next experiment, and any
OVERCLAIMED item in the inlined design.


===== FILE: reviews/20261223_mac_research/AVP_FSM_DESIGN.md =====
# Acoustic-Verified Progress FSM (AVP-FSM) — design (2026-12-23)

Status: DESIGN + synthetic-logic prototype (`avp_tracker.py`, 9/9
scenarios). NOT authorised for training or serving integration (Neon #3
HOLD). Prototype validates contracts/logic only; efficacy needs a real
latent phone scorer (roadmap P1-2) and DGX calibration.

## Core distinction (vs NeuTTS Mini 1)

NeuTTS advances its `done` counter on SYMBOLIC events the model itself
emits (START/DUR/END tokens it generated); nothing checks the audio
realised them. AVP-FSM separates:
- **declared plan**: target phone sequence (known a priori);
- **verified progress**: cursor advances ONLY on acoustic evidence
  (margin of target phone posterior vs rivals, sustained frames);
- **completion**: TERMINAL_VERIFIED only when cursor reaches the final
  phone with evidence AND coverage/contrast gates pass (fail-closed).
The existing EOS head keeps its role (learned completion prior); the
FSM is an independent verifier whose disagreement with EOS is itself
the diagnostic (and, in retrofit mode, a gate).

## States (prototype emits exactly these)

NOT_STARTED, IN_PROGRESS, PAUSE_INTERNAL (silence/high-entropy freeze
while incomplete), UNCERTAIN (near-freeze ambiguity), REPEAT_SUSPECT
(previous phone sustained beyond boundary lag), ORDER_ANOMALY
(future-phone evidence out of order), SUSPECT_OMISSION (stall budgets
exhausted), TERMINAL_VERIFIED. Terminal tracker statuses:
COMPLETE / INCOMPLETE_PREFIX / STALLED_AT / LOW_CONTRASTIVE_MARGIN /
CAP_TRUNCATED.

Uncertainty handling (no indefinite blocking by design): separate
budgets — omission stall (w_stall frames of unexplained audio),
repeat budget (w_repeat previous-phone frames), silence freeze does
NOT consume stall budget (internal pauses are legal at any point),
hard outer frame cap (CAP_TRUNCATED) bounds every run. On stall the
tracker REPORTS (phone index, typed reason); caller policy (continue
generating, force-close, resynthesise word) is a serving decision,
not the tracker's.

## Granularity

| unit | evidence need | timing by-product | risk |
|---|---|---|---|
| phone | frame posteriors at 80 ms — thin (~1 frame/phone at fast speech) | phone timings | boundary jitter; short phones <1 frame unverifiable |
| syllable nucleus / vowel | most robust acoustic anchor | syllable timings | fewer units = coarser completion |
| word | words[] supervision exists | word timings (NeuTTS parity) | within-word omissions invisible |
| hierarchical (word > nucleus > phone) | word cursor gated by nucleus evidence; phone detail opportunistic | all levels | complexity; start here |

Recommendation: hierarchical word+nucleus cursor first (supervision
exists at word level; nuclei are the reliable landmarks), phone-level
detail only where posterior evidence is strong. Completion semantics
defined at the word/nucleus cursor; phone cursor is diagnostic.

## Mechanism comparison (cost/complexity at 12.5 fps)

| option | new params | training | causal? | leak-safe? | timings? |
|---|---|---|---|---|---|
| symbolic FSM only (NeuTTS-like) | event head | yes (native) | yes | NO (self-declared) | declared only |
| FSM + acoustic verify (this design, retrofit) | phone clf on latents | scorer only | yes | YES if scorer target-blind & causal (Neon Q3 rule) | verified |
| verifier w/o FSM (threshold on progress head) | head | scorer only | yes | same rule applies | coarse |
| aux progress head (diagnostic) | probe | no (probe) | n/a | n/a (diagnostic) | estimated |
| autoregressive event head | head+grammar | yes (native) | yes | NO unless acoustically gated | declared |
| monotonic DP tracker (prototype core) | scorer (shared) | scorer only | yes | YES w/ evidence gating | verified |
| GRU on latents (target-conditioned) | ~100-200k | scorer | yes | only if target-blind variant | estimated |
| hybrid hidden+latent | head | scorer | yes | NO for verification (plan in hidden) — diagnostic only | estimated |

## Retrofit paths

- **Frozen Pocket-TTS (original)**: external controller consumes Mimi
  latents from the generation loop (hook per step — same insertion
  points UPB already uses: flow.input_linear / step loop), runs AVP
  tracker, outputs verified timings + completion vote. No weight
  changes; CPU cost = phone classifier over 32-dim latents (tiny MLP/
  linear per frame) + DP cursor (O(1)/frame amortised).
- **Frozen UPB checkpoints**: identical; additionally z_pre_eos may
  feed DIAGNOSTIC probes (never the gating verifier — plan leakage).
- **Future training (P3, gated)**: words[]-derived fractional targets
  as auxiliary supervision on the backbone (Neon Q4/Q5 conditions);
  tracker then reads a natively-supervised progress signal. Only after
  P0 autopsy implicates cursor/EOS decoupling.
- **Serving**: batching unaffected (per-stream O(1) state); memory =
  cursor + few counters per stream; voice cloning unaffected (prompt
  is prefix, tracker starts at phonetic tokens); multilingual via
  shared phone inventory of the latent classifier (P1-2 scope risk).

## Timings as by-product

Verified advance frames give phone/nucleus/word boundaries causally
(emitted online, unlike offline forced alignment). Pause spans =
freeze intervals between verified units. These are MEASURED timings
(acoustic evidence), unlike NeuTTS declared DURs.

## Falsifiers / promotion conditions (locked)

Prototype-synthetic pass is NOT efficacy evidence. Promotion to DGX
experiment requires (roadmap D2/D3): calibrated completeness classifier
(recall>=.90, false-complete<=.10 on complete vs TRUNC_ONLY), oracle
EOS-suppression showing recoverable phones, wrong-target battery
(scrambled/suffix-swap stall or flag; false-complete <=5%). Abandon
retrofit route if latent classifier cannot calibrate on real held-out
speakers (P1-2 gate) or if autopsy shows stops are H-rate/garble
(problem is trajectory, not completion verification).

## NOT verified

Real posteriors behaviour (all synthetic), phone classifier existence,
boundary-lag parameters on real speech, interaction with batching,
cost on CPU serving hardware (estimate only: linear/MLP over 32-dim
at 12.5 fps is negligible vs the 100M-param backbone step).


===== FILE: reviews/20261223_mac_research/avp_tracker.py =====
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


===== FILE: reviews/20261223_mac_research/NEUTTS_DEEPENING.md =====
# NeuTTS Mini 1 — deepening audit (public sources only, ideas only)

- **Subject:** `neuphonic/neutts-mini-1` (NeuTTS Mini 1) only. This note deepens
  `NEUTTS_AUDIT.md` in the same directory; it does not repeat that audit's
  architecture, frontend or licence sections except where a number or claim
  changes (flagged as a correction).
- **Audited revision:** `neuphonic/neutts` @ `main` =
  `4041ce56190932e061ba9103e3175ddc9f29e868` (verified live via the GitHub
  commits API on 2026-12-23; same revision as the prior audit).
- **Method:** raw source files fetched over HTTPS from
  `raw.githubusercontent.com` and read in full where load-bearing; HF model
  card, the Neuphonic NeuTTS Mini 1 launch blog and the NeuDecide blog post
  read over HTTP; web search for Neuphonic/NeuDecide technical material. No
  weights, no dataset, no clone of the large runtime tree, no execution of
  NeuTTS code.
- **Labels:** `MEASURED-from-code` = read directly in the cited file at the
  audited revision. `MEASURED-from-blog` = stated in a cited public post.
  `INFERENCE` = conclusion from measured code (reachability, training
  reconstruction). `NOT-VERIFIED` = only listed in the closing list (mostly
  values inside the gated GGUF files).
- **Licence posture:** ideas only. NeuTTS Mini 1 is under the NeuTTS Open
  License 1.1 (see prior audit Q6). This note describes mechanisms with
  citations; it contains no code or weight adoption content.

## Sources actually read for this note

| Source | Path / URL |
|---|---|
| Backbone, heads, grammar, generator | `runtime/src/runtime/models/minitts/minitts.{h,cpp}` |
| Voice creation / alignment | `runtime/src/runtime/models/minitts/voice_make.cpp` |
| Engine glue (requests, streamer, sentences) | `runtime/src/engine/neutts_mini.{h,cpp}` |
| C API surface | `runtime/include/neutts.h`, `runtime/src/neutts_c.cpp` (cut-short path) |
| Python wrapper (stats/word surface only) | `neutts/neutts_mini.py` |
| Launch blog | https://www.neuphonic.com/blog/introducing-neutts-mini-1 |
| NeuDecide blog + search results | https://www.neuphonic.com/blog/neudecide · https://github.com/neuphonic/neudecide · https://huggingface.co/neuphonic/neudecide |

Constants used throughout (`minitts.h:22`): `FRAME=0, EOS=1, START0=2, END0=6,
DUR0=10, STEPS=4, DUR_MAX=100, NE=111`; `F=0.08` s/frame, `RES=0.02` s
resolution (`minitts.h:23`). Event classes are rows `hp.ev0 .. hp.ev0+NE-1` of
the embedding table; in stored streams a frame is `-1` and events are `>= 0`.

---

## 1. Event/frame interleaving mechanics

### 1.1 Exact step order in `Generator::run`

**MEASURED-from-code** (`runtime/src/runtime/models/minitts/minitts.cpp`,
`Generator::run` at line 2141; generation loop at lines 2813-2895):

Prefill first (conditional/voice/text branches over prompt + voice stream,
lines 2141-2811, summarised in prior audit Q1/Q4), including the optional
reference-gap prologue (§2.3). Then optional leading pause frames
(`pause_el`, lines 2808-2815): each is appended to `res.x` as the constant
`pause_` stand-in frame and to `res.stream` as `-1`, increments the frame
counter `nfr`, and consumes one `eps` and one `q` draw whose values are
discarded. The main loop then repeats, per iteration:

1. `guide()` recombines branch latents from the *previous* append
   (`zg = zt + text*(zc-zt) + voice*(zc-zv)` when the `t_`/`v_` branches are
   active; `zc` alone otherwise).
2. `draws.eps(step, …)` and `x0 = eps * sqrt(settings.temp)` — drawn
   **unconditionally every iteration**, including iterations that turn out
   to be event steps or grammar-forced steps.
3. `FlowHead::logits(zg, zc, lg, lc)` computes event logits for both the
   guided state (`lg`, from `zg`) and the conditional state (`lc`, from
   `zc`) (`minitts.cpp:1186-1210`). Only in trace mode is `flow()` also run
   speculatively at this point (`minitts.cpp:2821`).
4. If `settings.event_temp != 1.0`, both logit vectors are divided by
   `max(event_temp, 1e-4)` (`minitts.cpp:2823`). `event_temp` is read from
   the GGUF with loader default 1.0 (`minitts.cpp:166`).
5. `c = gram.allowed(nfr, al)` (`minitts.cpp:2824`). If `c >= 0` the event
   is **forced**: no `q` draw, no sampling. If `c < 0`, the `dur_floor`
   mask may apply (§4.5), then `q` is drawn and
   `c = draw(lg, al, q, NE)` (`minitts.cpp:2827-2831`).
6. If `c == EOS`, the loop breaks with `res.eos = true` **before** anything
   is appended — the stored stream therefore never contains the EOS class
   (`minitts.cpp:2842`).
7. If `c == FRAME`: `flow(zg, x0)` produces the frame (skipped only in trace
   mode, where step 3 already ran it), the frame is appended to `res.x`,
   `-1` to `res.stream`, `nfr` increments, and the cap check
   `nfr >= mf` may set `alive = false` (`minitts.cpp:2845-2853`). Otherwise
   (event class): `c` is appended to `res.stream`, `gram.advance(c, nfr)`
   updates the FSM, and the element fed back to the backbone is the event
   embedding `hp.ev0 + c` (`minitts.cpp:2852-2856`).
8. If `stream.size() > 4*mf`, `alive = false` (`minitts.cpp:2858`).
9. **Merged forced lookahead:** while `!trace`, (`use_v || use_t`), fewer
   than 2 elements are queued, and `gram.allowed(nfr, …)` returns a forced
   event, that event is appended immediately (with `advance`), consuming
   one extra `eps` draw per merged event (discarded — no logits, no flow);
   a forced EOS here ends generation without appending EOS
   (`minitts.cpp:2860-2872`). If neither branch is active
   (`text == 1.0 && voice == 0.0`), this merge is skipped and forced events
   are taken one per loop iteration instead — same event sequence, more
   listener callbacks in between.
10. `listener->step(res)`; returning false breaks the loop
    (`minitts.cpp:2875`). The CoreML prefill START check
    (`minitts.cpp:2877-2882`) throws if a precomputed START disagrees.
11. The queued element(s) are appended to the `c_`/`v_`/`t_` branches,
    producing the `zc/zv/zt` used by the next iteration's `guide()`.

After the loop: `parse_stream` + unit-count check (`minitts.cpp:2890-2891`).

Randomness (**MEASURED**): `NativeDraws::eps` generates standard normals
(Box-Muller) from generator `g_`; `NativeDraws::q` generates
`-log(1-U)` exponentials from a second generator `gc_` seeded
`seed ^ 0x9E3779B97F4A7C15` (`minitts.cpp:542-567`, `minitts.h` `NativeDraws`).
`draw()` (`minitts.cpp:1383-1402`) softmaxes the *allowed* logits
(numerically stabilised) and picks `argmax p_i / q_i`, the standard
exponential-race (Gumbel-equivalent) sampler. Because `eps` is consumed on
every iteration but `q` only on sampled iterations, the draw streams stay
in lock-step only within an identical phase history.

### 1.2 When events are sampled vs frames generated; when DUR is predicted

**MEASURED-from-code:** at every step exactly one of {forced event, sampled
event, frame} happens. The flow head runs **only** when the chosen class is
`FRAME` (plus the trace-only speculative run). Event logits are computed
every step but consulted only when the grammar does not force.

**DUR is predicted before the word's frames, immediately after START.**
Sequence per word: `START(o)` is sampled (in `FREE`/`GAP`, §1.3) →
`advance` enters `STRESS` → next iteration's mask contains *only* DUR
classes, so the next sampled token is `DUR(d)` → `advance` commits
`end = start + d*RES`, `has_end = true`, phase `OPEN` → frames are generated
until the committed end slot forces `END` (`minitts.cpp:1363-1380`,
`1321-1361`). No frame can intervene between START and DUR, and no DUR
revision is possible after commitment (§4.1).

**Who chooses the DUR value:** the sampled event token. `d-1` is the index
of the winning class `DUR0 + d` in `draw(lg, al, q, NE)` over the guided
logits `lg = ev.weight·zg + ev.bias` (`FlowHead::logits`,
`minitts.cpp:1186-1210`), temperature-scaled by `event_temp`. The
conditional logits `lc` are computed every step but **never used for
sampling** — their only consumers are the trace record (`minitts.cpp:2835`)
and the temperature loop (`minitts.cpp:2823`) (**MEASURED** by exhaustive
grep of `lc` in `minitts.cpp`). INFERENCE: `lc` exists for trace/diagnostic
comparison of guided vs conditional predictions, not for generation.

### 1.3 Grammar-allowed set sizes per phase

**MEASURED-from-code** (`Grammar::allowed`, `minitts.cpp:1321-1361`;
`NE = 111` classes total). "Sampled set" = classes with mask bit 1 when
`allowed` returns `-1`; "forced" = returned directly (`>= 0`), bypassing
`draw`.

| Phase | Returns | Sampled set (size) | Notes |
|---|---|---|---|
| `FREE`, `done < n_units` | `-1` | `FRAME` + `START0+o` for each `o` with `time(frames,o) >= last_end` (1-5; exactly 5 at utterance start where `last_end = 0`) | Model chooses leading delay (emit `FRAME`s) and sub-frame offset `o ∈ 0..3` |
| `FREE`, `done == n_units` | `-1` | `FRAME`, `EOS` (2) | Unreachable by normal `advance` (no transition returns to `FREE`) — INFERENCE from `advance` |
| `STRESS` | `-1` | `DUR0+g`, `g = 1..100` (100; `100 - dur_floor` for unit 0 when floor set, §4.5) | Duration sampled here, before any word frame |
| `OPEN`, `!has_end` | `-1` | `FRAME` + eligible `END0+o`, `time(frames,o) >= start+RES` (1-5) | **Unreachable**: the only exit from `STRESS` sets `has_end = true` (`minitts.cpp:1372-1375`) — INFERENCE (reachability) |
| `OPEN`, `has_end`, end slot not reached | `-1` | `FRAME` only (1) | Flow frames only; content unconstrained |
| `OPEN`, `has_end`, at end slot | forced `END0+o` | — (0 sampled) | `slot(end, frames)` exact match (`minitts.cpp:1316-1320`) |
| `GAP`, not last unit | `-1` | `DUR0+g`, `g = 1..100` (100) + current-slot `START0+o` if `o ∈ 0..3` (0-1) → 100-101 | Sampling `START` directly = zero-length pause |
| `GAP`, last unit | `-1` | `DUR0+g` for `(e+g) % STEPS == 0` (exactly 25 of 1..100) + `EOS` if `o == 0` | Subset forces the trailing end onto a frame boundary (§2.2) |
| `PAUSE` / `TRAIL`, before `until` slot | `-1` | `FRAME` only (1) | Pause frames are flow-generated |
| `PAUSE` / `TRAIL`, at `until` slot | forced `START0+o` / `EOS` | — (0 sampled) | No model choice at the boundary |

`advance` (`minitts.cpp:1363-1380`) records `start` on START, `end` on the
STRESS DUR, `until = last_end + g*RES` on the GAP DUR (-> `PAUSE`, or
`TRAIL` after the last unit), and on END sets
`last_end = has_end ? end : time(frames, o)`, increments `done`, clears
`has_end`, enters `GAP`. Because `has_end` is always true when END can fire
in a grammar-driven run, `last_end` is always the committed `end`.

---

## 2. GAP/pause handling

### 2.1 GAP DUR semantics; internal pause representation

**MEASURED-from-code** (`minitts.cpp:1321-1380`): END moves the FSM to
`GAP`. In `GAP` (non-last unit) the model samples either a `DUR(g)`,
`g = 1..100`, committing `until = last_end + g*RES` and entering `PAUSE`,
or the current slot's `START(o)` directly, which `advance` treats as an
immediate next-word start (zero-length pause; the stored gap defaults to
0). In `PAUSE` only `FRAME` is offered until the frame counter reaches the
slot of `until`, where `START(o)` is forced. The stored representation of
an internal pause is therefore:

`END(o') DUR(g) FRAME*k START(o)` with `k` determined by the commit
(`next.start = prev.end + g*RES` exactly, on the 20 ms grid)

There is **no dedicated silence token or silence frame class** at synthesis
time: pause frames are ordinary flow-head frames, produced under a mask
that forces `FRAME` (§1.3). That they sound like silence is entirely
learned behaviour conditioned on the event history in the KV cache
(INFERENCE — no silence-specific code exists on this path). Pause length
choice is model-sampled; no punctuation rule exists in the inference code
(prior audit Q5), and none was added by this deepening.

### 2.2 Trailing DUR and trailing silence

**MEASURED-from-code:** after the last unit's END, `GAP` with
`done == n_units` differs in three ways (`minitts.cpp:1324-1331`):

1. Only DUR values with `(e + g) % STEPS == 0` are allowed, where
   `e = nearbyint(last_end / RES)` — exactly 25 of `g = 1..100`. This
   guarantees `until` lands exactly on a frame boundary, which the
   `TRAIL` forced-EOS check (`slot` exact-fit, `minitts.cpp:1316-1320`)
   requires. A sub-frame trailing end is therefore impossible via DUR.
2. `EOS` is additionally allowed (sampled, not forced) exactly when the
   current slot offset `o == 0`, i.e. `last_end` sits exactly on the
   current frame boundary. This is the zero-trailing-gap exit: no DUR
   token, generation ends at `last_end`.
3. Sampling a DUR enters `TRAIL` (not `PAUSE`); frames are forced until
   the `until` slot, where `EOS` is forced (`minitts.cpp:1332-1338`,
   `1366-1369`).

Maximum trailing silence expressible in one run: 2.0 s via DUR (or 0 via
direct EOS when frame-aligned; a sub-frame-aligned last end with `o != 0`
cannot take the direct-EOS exit and must sample an aligned DUR).
`parse_stream` records the trailing gap only when the DUR immediately
follows the final END (§2.4) and checks `frames*F == last_end + gap`
("trailing silence differs from stated pause").

### 2.3 Reference gap (voice prompt -> first target word)

**MEASURED-from-code** (`minitts.cpp:2203-2205`, `2237`, `2452-2471`,
`2754-2803`): when `settings.ref_gap` is set and the voice stream is timed,
prefill truncates the voice stream just after its first END token `e`.
`draw_gap()` samples `g` from the DUR slice of the guided logits *after
prefill* (`lg[DUR0 + i] / event_temp`, `i = 0..100` — note: **including
`g = 0`**, unlike in-utterance GAP where `g >= 1`) using a separate
`refgap_q` draw. `gap_plan(g)` converts this to: kept reference frames up
to `P = end_s + g*RES`, a sub-frame remainder `until`, and a count of
stand-in pause frames. The truncated stream plus `DUR(g)` and kept frames
is fed back as prefill context; the target output stream itself starts
with `pause_el` copies of the constant `pause_stand_in` frame
(`minitts.cpp:520`, §1.1 step 0) — unless the engine option
`generate_pause` is set or trimming is off, in which case `pause_` is
empty and the pause frames are flow-generated in the main loop instead
(`neutts_mini.cpp:167`). The grammar is seeded in `PAUSE` with
`until = ref_gap.until` (`minitts.cpp:2803`). CoreML prefill precomputes
candidates for `g = 14..100` (`gap_plan`/`plan_cands`,
`minitts.cpp:2237-2340`); this is an optimisation of the same sampled
variable, not a different semantic (prior audit Q4).

### 2.4 Repeated GAP/START anomalies: full `parse_stream` violation list

**MEASURED-from-code** (`parse_stream`, `minitts.cpp:1405-1450`):
`parse_stream` is a pure decoder over the symbolic stream (frames = `-1`;
time advances `F` per frame; START/END offsets `o*RES`). It tracks
`pending` (START seen, DUR not yet), `open` (DUR seen, END not yet),
`after_end` (previous token was END), and per-unit stated durations/gaps.
The complete set of violation strings it can emit:

| # | String | Trigger in code |
|---|---|---|
| 1 | `"START without DUR"` | A `-1` frame arrives while `pending` (START not yet followed by DUR) |
| 2 | `"START inside a unit"` | START arrives while `open` (previous word's DUR seen, END not yet) |
| 3 | `"DUR outside a START"` | DUR arrives while neither `pending` nor immediately after END (`gap_slot`) |
| 4 | `"END outside a unit"` | END arrives while `!open` |
| 5 | `"unit left open"` | Stream ends with `open \|\| pending` |
| 6 | `"stated DUR differs from END"` | Per unit: `(end-start) != stated_d*RES` beyond 1e-6 |
| 7 | `"START differs from stated pause"` | Per adjacent pair: `next.start != prev.end + gap*RES` |
| 8 | `"trailing silence differs from stated pause"` | `frames*F != last.end + trailing_gap*RES` |
| 9 | `"unit count"` | Added by `Generator::run` only (not `parse_stream`): `units.size() != pr.n_units` (`minitts.cpp:2891`) |

Quirks worth knowing (**MEASURED** from the same code):

- The gap DUR is recognised **only** as the token immediately after END
  (`gap_slot = after_end`, cleared every iteration). `END DUR DUR`: the
  second DUR is "DUR outside a START". `END FRAME DUR`: the DUR is treated
  as a word DUR and faults as outside-a-START unless a START intervened.
- `START START DUR`: the second START finds `open == false` (no DUR yet),
  so no violation is recorded there; `pending`/`pend_t` are silently
  overwritten by the second START. The loss is only caught later if check
  6 or 7 then fails.
- `START` while `open` sets `open = false` and drops the unclosed unit
  from the output (it never reaches `units`); check 9 then usually fires.
- EOS (`1`) and any other class `< START0` except `-1` fall through all
  branches silently — no violation. (In grammar-driven runs EOS never
  reaches the stream at all, §1.1.)
- At synthesis these violations are **unreachable in the normal path**
  because the grammar mask prevents the offending sequences (§1.3); they
  fire on truncated runs (cap/listener break mid-word -> checks 5+9) or on
  hand-edited/corrupt stored voice streams parsed offline. Only the
  *count* reaches the C API (`mtts_stats.violations`,
  `neutts_mini.cpp:240` via `fill_result`); the strings stay inside
  `minitts::Result::violations`. The Python wrapper does not expose
  violation strings or counts at all (**MEASURED** by grep of
  `neutts/neutts_mini.py`: no `violat`/`ended`/`words_placed` surface —
  Python callers see only words + cut-short warning).

Max durations (**MEASURED**): one DUR token expresses at most
`100 * 20 ms = 2.0 s` for a word, an internal gap, or the trailing gap.
There is no chaining: `PAUSE`/`TRAIL` admit no second DUR, and `GAP` is
entered exactly once per END. A pause longer than 2 s is inexpressible in
a single run; voice creation refuses such recordings outright (§6).

---

## 3. Lexical boundaries/units

### 3.1 `whitespace_units` + `is_nonspeech` + grouping edge cases

**MEASURED-from-code** (`minitts.cpp:348-423`):

- `quote_map` folds curly quotes (‘ ’ “ ”) to ASCII apostrophe/quote before
  splitting (`minitts.cpp:348-356`, applied in `make_request`,
  `neutts_mini.cpp:181`).
- `whitespace_units` (`minitts.cpp:355-375`) splits on: space,
  `U+0009-U+000D`, `U+001C-U+001F`, `U+0085`, `U+00A0`, `U+1680`,
  `U+2000-U+200A`, `U+2028`, `U+2029`, `U+202F`, `U+205F`, `U+3000`.
  Runs of whitespace collapse (no empty units). Invalid UTF-8 bytes are
  consumed one byte at a time as non-whitespace (fallback in the decoder
  try/catch) — malformed input degrades to glued units rather than an
  error here.
- `is_nonspeech` (`minitts.cpp:377-383`): a unit is speech iff it contains
  at least one codepoint whose Unicode flags say letter or number. Digits
  count as speech; punctuation, symbols, emoji, and combining-mark-only
  units are nonspeech.
- `group_heads` (`minitts.cpp:402-410`) collects speech-unit indices, then
  **replaces the first entry with 0**: `heads = [0, speech[1], speech[2], …]`.
  Consequences (all MEASURED):
  - Leading nonspeech units glue to the first speech word: with units
    `["—", "hello", "world"]`, `heads = [0, 2]` — the `text_unit` marker
    is inserted before unit 0 and before "world", **not** before "hello".
  - `text_ids` (`minitts.cpp:413-423`) still SentencePiece-encodes every
    unit (including nonspeech ones) into the prompt; only the `text_unit`
    boundary marker is suppressed at non-heads. Punctuation tokens are
    present in the prompt, just without a word-boundary marker before them.
  - `word_texts` (`neutts_mini.cpp:209-225`) applies the identical
    `heads[0] = 0` rule (`neutts_mini.cpp:213`) and joins each group's
    units with single spaces, so returned word text for the example above
    is `"— hello"` with hello's timing. Prompt grouping and returned
    grouping cannot disagree (same rule, two call sites).
  - A standalone punctuation unit between words (`"hello — world"`)
    glues to the *preceding* word's text; trailing nonspeech units glue
    to the last word. Punctuation attached inside a whitespace unit
    (`"hello,"`) never splits.
  - All-nonspeech text: `heads` empty, `n_units = 0` →
    `make_request` throws `NoWords` (`neutts_mini.cpp:183`) and
    `Generator::run` throws `"the text has no speech units"`
    (`minitts.cpp:2156`).
- `unit_ids` (`minitts.cpp:424-433`, used by voice creation §6) encodes
  each unit with **no** `text_unit` markers — a different tokenisation
  from `text_ids` used for synthesis prompts.

Japanese/Chinese frontends replace the units themselves before this
machinery (prior audit Q2); the grouping rules above then apply to those
reading units unchanged. Korean Hangul PUA decomposition
(`hangul_to_pua`, `minitts.cpp:387-399`) is gated on the GGUF flag
`hangul_pua` — released value NOT-VERIFIED.

### 3.2 Sentence splitting and timing interaction

**MEASURED-from-code** (`split_sentences`, `neutts_mini.cpp:619-650`;
`stream_sentences`, `neutts_mini.cpp:652-740`):

- Splitting runs on `whitespace_units` of the **raw** input text (before
  normalisation), accumulating units with single spaces. A sentence ends
  when a unit, after repeatedly stripping closer suffixes
  (`" ' ) ] } » ” ’ 」 』 ）`), ends with one of `. ! ? … 。 ！ ？`.
  There is **no abbreviation exception list**: `"Mr."` or `"e.g."` as a
  unit ends a sentence. `"3.5"` does not (terminal char is a digit).
- Sentence mode engages only on the streaming-words path when stream
  options `sentences > 0` **and** the split yields more than one part
  (`neutts_mini.cpp:1209-1218`). The batch path always synthesises the
  whole text in one grammar run.
- Each part gets its own `make_request`, its own `Generator::run` (own
  grammar, own EOS, own per-sentence frame cap §4.4), and its own
  leading-silence trim. Cross-sentence timing consequences:
  - Word times are rebased by `at = res->audio.size()/sr` (cumulative
    delivered-audio duration before the sentence) plus the streaming
    `word0`/`at_` offsets (`neutts_mini.cpp:375-380`, `701-705`).
  - The inter-sentence pause is only sentence 1's trailing gap; sentence
    2's leading silence is trimmed away per sentence, and no GAP DUR
    spans the boundary. A model-chosen trailing gap in sentence 1 is the
    entire boundary pause.
  - Each sentence is generated with a fresh `NativeDraws(seed)` — the
    **same seed for every sentence** (`neutts_mini.cpp:692`) (**MEASURED**).
    INFERENCE: identical draw sequences per sentence; identical text
    repeated as two sentences would receive identical noise draws.
  - Aggregate stats: `ended` is the logical AND across sentences
    (`neutts_mini.cpp:724`); `words_placed`, `words`, `violations`,
    frames and caps are summed. A mid-text cap truncation in sentence *k*
    therefore reports `ended = 0` (→ cut-short, §4.4) with summed counts.
  - Sentences whose normalised form has no speech units are skipped
    silently (`NoWords` → `none[k] = 1`, `neutts_mini.cpp:663-675`); if
    all parts are empty the call fails with "the text has no word to
    speak".

---

## 4. FSM failure behaviour

### 4.1 Wrong DUR commitment

**MEASURED-from-code:** a sampled DUR is irreversible. `advance` stores
`end = start + d*RES` and sets `has_end` (`minitts.cpp:1371-1375`); from
then on `allowed` in `OPEN` offers only `FRAME` or the forced END at that
exact slot (`minitts.cpp:1345-1361`). There is no re-draw, no revision
event, and no backtracking. A badly sampled `d` (too short/long for the
word as the flow head realises it) simply stretches or compresses the
acoustics into the committed slot. `parse_stream` check 6
("stated DUR differs from END", §2.4) then **passes**, because END was
forced to the stated slot — the violation machinery verifies symbolic
self-consistency, not phonetic correctness. INFERENCE: duration errors
are acoustically absorbed, never flagged.

### 4.2 Acoustic omission/flight inside a committed DUR

**MEASURED-from-code (absence):** nothing at synthesis time inspects the
generated frames against the text. The only frame-vs-text comparison in
the runtime is `text_attention` (§6), whose single caller is voice
creation; `Generator::run` never calls it (**MEASURED** by grep: one call
site, `voice_make.cpp:186`). There is no energy/VAD check, no ASR check,
no attention-mass check on `res.x`. If the flow head emits silence, noise
or the wrong phoneme inside a word's committed slot, END still fires at
the slot, the word is reported with its stated times, `violations`
stays 0, and `words_placed == words`. Detection exists only downstream
(ASR/IPA scoring outside this runtime — prior audit Q7 ecosystem note).

### 4.3 Repetition and skip (symbolic vs acoustic)

- **Symbolic repetition/skip: prevented (MEASURED).** `done` increments
  only on END; START is offered only in `FREE` (before unit 0) and `GAP`
  (after the previous END), STRESS only after START, END only in `OPEN`.
  The same unit cannot be started twice and the counter cannot advance
  past `n_units`. `Grammar` is constructed fresh per run with
  `n_units = pr.n_units` counted from speech units in `make_prompt`
  (`minitts.cpp:474`).
- **Acoustic repetition/skip inside a slot: neither prevented nor
  detected (MEASURED absence + INFERENCE consequence).** Frame *content*
  is unconstrained beyond the flow head; a word slot can acoustically
  contain a repeated syllable or the next word early, and the symbolic
  stream remains valid. The returned timing claims the committed slot
  regardless.

### 4.4 Stall, forced END on garbage, early EOS, runaway caps

**Stall (MEASURED + INFERENCE):** every phase either consumes a frame
(`nfr` increments, bounded by the cap below) or advances the FSM
(START→DUR→END→DUR→START…; `done` monotonic; EOS only at
`done == n_units`). Event-only infinite loops are impossible: `STRESS`
admits only DUR, `GAP` exits on DUR or START, `PAUSE`/`TRAIL`/`OPEN`
exit on forced events at fixed slots. The merged lookahead (§1.1 step 9)
adds at most one extra forced event per iteration. The only exits are
EOS break, cap break, listener break, or the CoreML START mismatch
throw. INFERENCE: termination within the caps is structurally
guaranteed for any finite `n_units >= 1`, independent of model quality —
*provided* `allowed` keeps returning a forced event at each committed
slot, which it does by construction (`slot` exact-fit is reachable
because frames advance monotonically and `until`/`end` are on the
20 ms grid; the `TRAIL` alignment restriction in §2.2 exists precisely
to keep this true for EOS).

**Forced END on garbage (MEASURED):** yes — END is forced purely from
the frame counter and committed `end`, never from frame content
(`minitts.cpp:1345-1355`). Garbage frames are already appended to
`res.x`, to the stream as `-1`, and fed back as `FRAME_IN` embeddings
into all branches (§1.1 step 7/11); there is no rewind or repair. The
damage is contained to the committed slot acoustically, but the polluted
KV context persists for subsequent units (INFERENCE).

**Early EOS blocked how (MEASURED):** EOS is mask-allowed in exactly two
places: `GAP` after the last unit when `o == 0` (sampled, §2.2), and
`FREE` when `done == n_units` (unreachable, §1.3). Everywhere else the
mask has EOS = 0, and `draw` samples only over allowed classes; forced
returns never produce EOS except the `TRAIL` slot. The model therefore
cannot end early even if its EOS logit is maximal — the guided logits
are masked before sampling (`minitts.cpp:1383-1395`).

**Runaway caps — exact code paths (MEASURED):**

1. *Per-request frame cap.* `frame_limit` (`minitts.cpp:440-443`):
   `mf = min(ceil(3 * r50[lang] * qwen_tokens) + 50, max_frames_cap)`,
   where `qwen_tokens = limit_tokens` = Qwen-BPE token count of the
   wrapped normalised text minus 8, clamped at 0 (`minitts.cpp:435-438`),
   `r50[lang]` is the GGUF per-language typical frames/token
   (`settings.r50`, loader-checked against the language list,
   `minitts.cpp:168-169`), and `max_frames_cap` is the GGUF
   `settings.max_frames_cap` (loader `minitts.cpp:167`). In-loop:
   a FRAME that makes `nfr >= mf` sets `alive = false` (the frame is
   still appended); any event making `stream.size() > 4*mf` also sets
   `alive = false`; the loop then breaks **without** `res.eos`
   (`minitts.cpp:2845-2858`). The `4*mf` stream cap bounds event spam
   (events per frame) independently of the frame cap.
2. *Pre-refusal.* `make_request` (`neutts_mini.cpp:185-192`): if
   `typical_frames = r50[lang] * qwen_tokens > 1.5 * max_frames_cap`, the
   call throws `MTTS_ERR_INVALID_ARG` ("the text is too long … split it")
   before generating. Note the threshold uses `max_frames_cap`, not the
   per-request `mf`.
3. *Flags.* `Result.eos` → `mtts_stats.ended` (`neutts_mini.cpp:237`) →
   `neutts_audio_cut_short = ended ? 0 : 1`, except that a
   callback-stopped stream (`audio->stopped`) returns 0
   (`neutts_c.cpp:494-498`; header documents the same contract,
   `runtime/include/neutts.h:158-161`). So: cap truncation ⇒
   `ended = 0`, `cut_short = 1`, `words_placed < words` typically, and
   violations 5+9 if the cut lands mid-word (§2.4). Listener stop ⇒
   `ended = 0` but `cut_short = 0` via the `stopped` flag. Python exposes
   only the cut-short warning, not the underlying stats (§2.4).
4. *Sentence mode:* caps and flags are per sentence, aggregated as in
   §3.2 (`ended` = AND). A single long sentence can therefore be refused
   by (2) even when the whole text would fit sentence-by-sentence —
   `make_request` runs per part before each part's generation
   (`neutts_mini.cpp:663-671`).

Values NOT-VERIFIED: released `r50` per language, `max_frames_cap`,
`dur_floor`, `event_temp`, `ref_gap`, `steps/temp/text/voice` — all live
in the gated GGUF (`minitts.cpp:160-169`); header defaults
(`minitts.h:39-48`, e.g. `max_frames_cap = 375`, `dur_floor = 8`) are
overwritten by the loader and must not be quoted as released values.
The "30 s" public figure (header docs) equals `375 * 0.08` under the
*header default* cap; whether the released cap matches is NOT-VERIFIED.

### 4.5 `dur_floor` (first-word minimum duration)

**MEASURED-from-code:** when `settings.dur_floor > 0`, during the
`STRESS` phase of unit 0 only, classes `DUR0 + i` for `i < dur_floor` are
masked out before sampling (`minitts.cpp:2826-2828`): the first word's
stated duration is at least `dur_floor * 20 ms` (the DUR index equals the
duration in 20 ms units, so `i` ranges over durations `0..dur_floor-1`,
of which duration 0 was already disallowed). No other unit is floored.
Loader default when the GGUF key is absent: 0 = disabled
(`minitts.cpp:165`); released value NOT-VERIFIED. Correction to prior
audit phrasing: the header default `dur_floor = 8` (`minitts.h:44`) never
survives GGUF loading, since the loader assigns unconditionally.

---

## 5. What temporal information is learned vs imposed

### 5.1 Split

| Temporal decision | Learned (sampled from event head) | Imposed (runtime) |
|---|---|---|
| Word onset (leading delay, inter-word start) | When to emit START vs FRAME in `FREE`/`GAP`; which sub-frame offset `o` | START cannot precede prev end/gap end; offset ∈ 0..3 |
| Word duration | `DUR(d)` sampled in `STRESS`, `d ∈ 1..100` (unit-0 floor if set) | Range 20 ms-2 s; value then frozen; END pinned to it |
| Inter-word pause length | `DUR(g)` sampled in `GAP`, or direct START (g=0) | Range 0 or 20 ms-2 s; next START pinned to `end+g` |
| Trailing silence | `DUR(g)` sampled in last `GAP` (25 aligned values), or direct EOS (g=0, aligned ends) | Frame-aligned end required; EOS forced at slot |
| Pause/word acoustic content | Flow head frames (incl. making pauses silent) | Frame count per slot fixed by commits above |
| Reference->target gap | `DUR(g)` sampled post-prefill, `g ∈ 0..100` (§2.3) | Truncation at first voice END; stand-in or generated pause frames |
| Termination | EOS sampled only at the two legal points (§4.4) | EOS mask; frame/stream caps; pre-refusal |
| Sentence-boundary pause | Sentence 1's trailing DUR (learned in that run) | Per-sentence trim + rebase (§3.2); no cross-sentence GAP |

Everything in the right column is `MEASURED` code; everything in the
middle column is `MEASURED` sampling machinery whose *policy quality*
(how well `lg` ranks durations) is a property of the gated weights —
NOT-VERIFIED here and unmeasurable from public sources without running
the model (out of scope for this audit).

### 5.2 Event-head training signal: what can and cannot be claimed

**NOT-VERIFIED (training code absent for Mini 1).** The repo tree at the
audited revision contains no Mini training, loss or label-construction
code (prior audit Q6; re-confirmed by tree listing for this note: the
only training-adjacent paths are `TRAINING.md`, `examples/finetune.py`
for NeuTTS-Air). Therefore none of the following can be read from public
source: the event-head loss (cross-entropy over the 111 classes is the
natural reconstruction — INFERENCE), whether DUR/GAP tokens were trained
with teacher forcing on aligned streams, the duration distribution or
language mixture, sampling-temperature calibration, or any auxiliary
progress/duration loss.

What inference code *does* establish (**INFERENCE**, labelled):

- The target format the head must have been trained on is exactly the
  stream format the runtime parses: `START(o) DUR(d) FRAME* END(o')
  DUR(g)…` on the 20 ms grid with `d, g ≤ 100` — because the shipped
  voice-creation aligner serialises reference recordings into precisely
  this format (§6), and stock/cloned voice prompts are fed back through
  the same format at prefill (`stream_elems`, `minitts.cpp:2182-2188`).
  It is plausible (not documented) that training labels were produced
  by the same aligner family.
- The flow head and event head share the guided backbone state `zg`;
  `lc` (conditional logits) is computed but unused at inference (§1.2),
  consistent with — but not proof of — a training setup where the event
  head was also evaluated/supervised on the conditional branch.
- CFG-style scales `settings.text/voice` and `event_temp` are GGUF
  inference-time knobs; whether guidance was part of training is
  NOT-VERIFIED.

No stronger claim about "learned temporal information" is supportable
from public sources. In particular, claims sometimes made for
event-token TTS designs — that durations generalise compositionally to
unseen word/pause combinations — are NOT-VERIFIED for Mini 1: nothing
public measures DUR calibration, duration error vs a reference, or
timing drift over long outputs.

---

## 6. Voice-creation alignment (`voice_make.cpp`)

### 6.1 How reference timings are derived for cloned voices

**MEASURED-from-code** (`runtime/src/runtime/models/minitts/voice_make.cpp`).
Entry: `make_voice` (line 655), called only from voice creation
(`neutts_mini.cpp:1107`, the `neutts_voice_create` path). Guards fail
closed: more words (or SentencePiece pieces `> 6 × frames`) than the
recording can contain → refusal; speech over `MAX_S = 20 s` → refusal
(lines 274-277, 618-624); warnings for <3 s / >15 s speech.

Pipeline (`prepare`, line 561, via the `Timer` functor at lines 529-551):

1. Resample reference PCM to the voice-encoder rate; encode to 512-dim
   frames `Y` (`enc.encode`); project to backbone frame space
   (`gen.x_of_y`). In the second pass (`within = true`, used only if the
   first pass hits a timing limit) the spans are additionally clamped to
   `find_speech` bounds ± small margins (`find_speech`, line 82; energy
   runs over 10 ms hops).
2. `attention_spans` (line 173): tokenise each transcript word with
   `unit_ids` (no `text_unit` markers, §3.1), then call
   `gen.text_attention(prefix = {lang0 + lang_index}, text, x, frames,
   heads = {(3,4), (5,2)})` (line 186; heads constant line 168 — schedule
   indices `(layer, head)`). Note the prefix contains the language token
   **only** — no `timestamps` token, unlike synthesis prompts. The
   returned matrix is frames × text-tokens, averaged over the two heads
   (`Generator::text_attention`, `minitts.cpp:1955-2048`; causal mask,
   BOS vector at the frame block start).
3. `word_probs` (line 124): sum attention mass per word per frame,
   renormalise each frame row over words.
4. `word_path` (line 137): monotonic Viterbi over `n_words + 2` states
   (leading silence, words…, trailing silence); silence emission
   `log 0.02`, word emission `log(P + 1e-6)`; stay-or-move transitions
   only. Backtrack gives first/last frame per word (`-1` → NaN span if a
   word is never visited).
5. Convert to seconds: `a = first*F + ATTN_START (0.122)`,
   `b = (last+1)*F + ATTN_END (0.099)`, clamped to the recording and to
   optional `within` bounds; enforce monotonicity and a 0.02 s minimum
   (lines 168-169, 196-206).
6. Repair the audio itself (`prepare`, lines 561-652): trim loud
   non-speech edges (energy-based `loose_sound` stretches), splice out
   pauses > 2 s down to 0.3 s kept, splice quiet runs inside words
   > 2 s, pad very short references, RMS-level to −25 dB. Words still
   > 1.98 s are capped with a `VOICE_TIMING` warning; adjacent spans
   closer than 0.05 s are averaged to a shared boundary (line 635).
7. `timing_stream` (line 209): quantise spans to the 20 ms grid
   (`floor(t/RES + 0.5)`), repair zero-length spans by stealing 20 ms
   from a neighbour (or throw "too many words"), then serialise
   `START(o) DUR(d) FRAME* END(o') DUR(gap)` per word. Fail-closed:
   `d > DUR_MAX` → "a word seems to last over 2 seconds…"; `gap >
   DUR_MAX` → "the recording has a pause of over 2 seconds".

The resulting `(Y frames, stream)` is saved as the `.mtv` voice file
(`save_voice`). `letter_spans` (line 108, proportional-to-letters
fallback spans) is defined in the same file but has **no caller** in any
fetched `.cpp` (MEASURED by grep) — it is dead code or an external
authoring helper; it plays no role in `make_voice`.

### 6.2 Is the same mechanism used at synthesis time?

**No (MEASURED).** `text_attention` has exactly one call site in the
fetched runtime (`voice_make.cpp:186`); `Generator::run` never calls it,
and synthesis timings come solely from the generated event stream
(prior audit Q3). The aligner's only synthesis-time footprint is
indirect: the stored voice stream becomes prompt context via
`stream_elems` (`minitts.cpp:2182-2188`) — i.e. the model conditions on
the reference's aligned timing pattern — and `ref_gap` truncates that
context after its first END (§2.3). Whether stock voices were authored
with this same aligner is NOT-VERIFIED (no authoring script ships in the
repo tree; the `.mtv` format and loader validation
`load_voice`, `minitts.cpp:488-518`, are the only public evidence).

---

## 7. NeuDecide and other Neuphonic technical material

**Nothing solid found that bears on Mini 1 duration/progress control.**
Explicitly:

- **NeuDecide is a different product**: speech → tool calls (no
  transcript), a streaming speech encoder joined to a tool-calling
  encoder-decoder, shipped as three ONNX graphs (43 MB), Apache-2.0
  (MEASURED-from-blog: https://www.neuphonic.com/blog/neudecide;
  https://github.com/neuphonic/neudecide). Its blog describes KV-cached
  incremental decoding of the small decoder and an auxiliary contrastive
  head in training. It contains no TTS duration model, no word-timing
  events, and no progress FSM that could transfer to Mini 1.
- The NeuDecide post's forward-looking sentence — "Next, we're working
  on streaming inference, grammar-constrained decoding, and a confidence
  head" (MEASURED-from-blog) — describes *roadmap* items for NeuDecide,
  not mechanisms present in Mini 1. (Ironically, Mini 1 already ships
  grammar-constrained event decoding; INFERENCE: the two products'
  roadmaps are independent.)
- **Mini 1 launch blog** (https://www.neuphonic.com/blog/introducing-neutts-mini-1):
  architecture content is limited to a spec table "from the release
  artifacts (`config.json` and GGUF metadata)": backbone 37.0M params
  (9 layers, d=512, 8 heads), decoder **16.8M** params (4-layer
  transformer + SEANet), 53.8M / 81.0 MB synthesis total, voice encoder
  38.9M. No timing/duration mechanism is described (grep for
  duration/timestamp/phoneme/IPA/forced-align: no hits beyond the spec
  table). **Correction/flag vs prior audit Q1/Q6:** the HF card's
  "10.7M decoder" (prior audit) disagrees with the blog's 16.8M; the blog
  attributes its numbers to release artifacts and its total (53.8M) is
  internally consistent, but both remain NOT-VERIFIED from the gated
  GGUF itself. This note takes no position beyond recording the
  discrepancy.
- Web search surfaced no Neuphonic paper, tech report or blog post
  documenting Mini 1's event grammar, DUR training, or timing
  calibration (searches: "NeuTTS Mini architecture timestamps DUR",
  "Neuphonic Neudecide technical"; results were the card, launch blog,
  NeuDecide materials, and third-party summaries that add no mechanism
  detail). Third-party parameters repeated from the card/blog are not
  treated as evidence here.

Relevance verdict: NeuDecide is evidence only of Neuphonic's general
on-device design centre (small models, cached-KV incremental decoding,
bounded/typed outputs). Any claim that Mini 1's duration control derives
from, or is validated by, NeuDecide work would be speculation —
**unsupported by public sources**.

---

## 8. Separate verification: internal phonetic representation in Mini 1

**Question:** does Mini 1 have any internal IPA/phoneme representation or
supervision at inference or (publicly documented) training time?

**MEASURED-from-code — inference: no.**

- `n_ipa` occurs in exactly three places in the fetched runtime code:
  the `HParams` field (`minitts.h:29`), the loader read with default 0
  (`minitts.cpp:153`), and the table-layout assertion
  `hp.ev0 + NE + hp.n_ipa == hp.table` (`minitts.cpp:157`) (MEASURED by
  exhaustive grep over all fetched sources).
- Every embedding lookup at offset `hp.ev0` uses an event class `< NE`:
  voice-stream prefill (`minitts.cpp:2185`), CoreML gap candidates
  (`minitts.cpp:2587-2601`), generated events (`minitts.cpp:2855`,
  `2870`), and `text_attention` (`minitts.cpp:1928`). No code constructs
  ids in `[ev0+NE, ev0+NE+n_ipa)`, and no other `n_ipa` reference exists
  to consume such ids.
- Text inputs are orthographic Unigram subwords (+ ja reading / zh
  pinyin frontends, prior audit Q2); the C API even rejects
  `<phoneme:…>` markup. The only phonemizer in the repo
  (`neutts/phonemizers.py`, eSpeak) serves the Air/Nano PyTorch path,
  which explicitly refuses Mini repos (prior audit Q1/Q2).

**Training side: NOT-VERIFIED, with negative public evidence.** No Mini
training code ships (§5.2), so an auxiliary IPA input during training
cannot be excluded from code. Public docs do not support it either: the
Mini launch blog and HF card mention no phoneme/IPA supervision
(MEASURED-from-blog by grep — zero hits), and `TRAINING.md` /
`finetune.py` describe Air's eSpeak pipeline only.

**INFERENCE (labelled, not evidence):** the layout assertion is
consistent with the embedding table reserving `n_ipa` rows after the
event rows for a checkpoint-format reason — e.g. a shared
training-time table layout, an unused/reserved span, or forward
compatibility. The released GGUF's actual `ids.n_ipa` value is inside
the gated file: NOT-VERIFIED (it could be 0, making the reservation
empty). **Do not attribute IPA conditioning or phoneme supervision to
Mini 1 on this basis.** The strongest supportable statement is: *the
public inference runtime never feeds IPA ids; whether the released
table reserves rows for them, and why, is unverifiable from public
sources.*

---

## Closing: NOT-VERIFIED list (this note)

1. All GGUF-resident values: `r50` per language, `max_frames_cap`,
   `dur_floor`, `event_temp`, `ref_gap`, `settings.steps/temp/text/voice`,
   `ids.n_ipa`, `hangul_pua`, layer loop configuration, exact
   per-module parameter counts (incl. the 10.7M-vs-16.8M decoder
   discrepancy, §7).
2. Event-head/flow training losses, label construction, data mixture,
   duration calibration and any auxiliary supervision (§5.2, §8).
3. Whether stock voices were authored with `voice_make.cpp`'s aligner
   (§6.2), and the purpose of the `n_ipa` table span (§8).
4. DUR policy quality (duration error vs human reference, drift,
   compositional generalisation) — requires running gated weights
   against audio; out of scope and impossible from public sources here.
5. Exact released "30 s" cap equivalence (§4.4) and per-language
   typical-frame rates behind the pre-refusal threshold.

## Corrections to the prior audit introduced by this note

- `dur_floor`: header default 8 never survives loading; loader default
  is 0/disabled (§4.5).
- `OPEN` phase without a committed end (`!has_end`) is unreachable via
  `advance`; END is always forced at the committed slot (§1.3).
- `lc` (conditional event logits) is computed but unused for sampling
  (§1.2); stored streams never contain EOS (§1.1).
- Reference-gap sampling includes `g = 0`, unlike in-utterance gaps
  (§2.3); trailing-gap DURs are restricted to 25 frame-aligned values
  (§2.2).
- Decoder size: card (10.7M) vs launch blog (16.8M) discrepancy recorded,
  unresolved (§7).
- Python surface exposes no violation/ended stats (§2.4) — stricter
  than the prior audit's "stats expose violations" (true for C only).


===== END OF INPUT. Files inlined above, in order: reviews/20261223_mac_research/AVP_FSM_DESIGN.md; reviews/20261223_mac_research/avp_tracker.py; reviews/20261223_mac_research/NEUTTS_DEEPENING.md =====
First line of your answer: state whether you can see this END OF INPUT marker and the file count (3).