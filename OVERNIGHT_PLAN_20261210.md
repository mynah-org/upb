# Overnight campaign, 2026-12-10 → 11 (autonomous; written before any of its results)

Owner authorisation 2026-12-10 (15:40 and 16:20 UTC): corrected campaign C1 onward, second seed with matched
control, both machines working through the night without approval at intermediate milestones, within the 26
GPU-hour ceiling; ledger gates decide every release; no decision may depend on the Mac or on a session.

Release and readout eligibility: `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`. Code revision of every training:
source digest `3195989e…` (pinned in each training preflight). Entries: `experiments/r9/night/make_overnight_entries.py`.

## How the night runs without supervision

- **No decision between stages.** Every stage is queued in full now and is independent of the outcome of the
  others; inside a lane the list order makes them run one after the other. A stage = optional *stage smoke* (2 steps
  of each new option combination on the real parent) → *gate job* (budget guard, explicit-recipe check of the
  stage's training commands, ledger gate of the stage on this worker, release of exactly that stage's held entries)
  → trainings → raw and EMA readouts. A stage whose smoke or gate fails stays HELD; the next stage starts anyway
  (its smoke depends on the previous gate job being *over*, whatever its outcome).
- **Worker 1** (lane `dgx1r9x`, worker safeguards v2): all stages with a new option combination (the preflight
  evidence lives there). **Worker 2** (lane `dgx2r9z`, one active lane, previous worker): extra arms on already
  validated paths with the ledger gate computed there (`--worker w2`), then reuse panels (inference) of both
  machines' checkpoints; a worker-1 checkpoint is fetched box to box with its digest verified.
- **Recovery**: queue workers in tmux, `cron @reboot` → `power_recover.sh` (existing); new `night_keeper.sh` every 10
  minutes restarts the lane's worker if its session is gone (the worker loop ends after four 12-hour runs), keeps the
  page-cache guard and the peer synchronisation alive, snapshots the queue files for the peer (budget guard, report).
  An interrupted training is moved aside and started again by `qrecover.py`, or continued from its last complete
  checkpoint by the launcher (both validated bit-exactly on the CPU; ledger NA-D07, LO-10).
- **Budget**: `budget_guard.py` in every gate job: wall time of every `R10*` entry on both machines + the stage's
  estimate must stay ≤ 26 h, else the stage is not released. Spent before the night ≈ 3.6 h.
- **A failure never ends the night**: the failed entry keeps its verdict, its dependents are blocked (worker 1) or
  stay pending (worker 2), every other stage proceeds. Nothing is retried automatically.
- **Morning**: `night/morning_tables.sh` on each worker (last entry of each lane) writes, for every arm / control
  pair whose two evaluations exist AND pass `readout_check.py` against a checked reference, the split table and the
  paired bootstrap; missing and invalid pairs are listed. Listening pack `listening_packs/latest_r10` (worker 1)
  rebuilds itself as evaluations finish.

## Rules of reading (unchanged, restated)

Acquisition (recall), twin false alarm, preservation, frame caps / EOS, host-text transfer and cross-voice reuse
are separate gates, read separately, raw and EMA. One training run per arm unless stated: a difference between two
single runs is a direction, not an effect; two or three seeds are a replication, not a proof. An interval that
contains 0 is not equivalence. A probe cell that is not validated gives INCONCLUSIVE, never a model verdict
(ðˤ|ð is not validated: nothing is concluded from it). Intervals: paired bootstrap over panel sentences / items.
Reference numbers (flat parent, full panel): parent EMA q .06 / .00, preserve .25, caps 7/188; R10-A4K q .62 / .00,
zˤ .63 / .02, preserve .26, caps 6/188, host-text q +.25 (host voices) / +.57 (Kabyle voices); R10-A0 preserve .26.

## Experiments

Format: **question** — arms and matched control — criteria fixed now — outcomes and next branch.

### Worker 1

**S2 (running): second seed of the bridge pair.** Is the better preservation / fewer caps of the corrected donor arm
(against the historical one) reproduced, and does the donor arm again cost nothing over its own control?
`R10-FLAT-A4K-S2`, `R10-FLAT-A0-S2` (seed 20261211) against seed 1. Replicated if: q ≥ .50 / FA ≤ .06, preserve
within +.02 of its control (paired interval reported), caps ≤ 12/188. Either way: reported as a second run; a third
seed runs on worker 2 (EXT).

**C1: function-space anchor.** Does anchoring replay rows to the frozen parent remove the drift of a continuation,
and does acquisition survive it? `R10-FLAT-A0-ANC` against `R10-FLAT-A0` and the parent; `R10-FLAT-A4K-ANC` against
`R10-FLAT-A4K`. G4 for the replay-only arm: preserve within ±.010 of the parent on the mean, ≤ +.015 per language.
Donor arm: q within .08 of the control, FA ≤ .06. Positive → the anchor is a retention device to use in longer
runs (morning recommendation; C2 / C3 do not depend on it). Drift unchanged (> +.02 on sw or xh) → drift is not a
function-space effect; next suspect optimiser restart (not scheduled). q drops by more than .15 → one retry at half
anchor weight is allowed (declared 2026-12-10; decided in the morning, not automatic). Note: the bridge already
measured a drift whose interval contains 0 (+.018 [−.006, +.043]): the anchor can at most confirm "no worse".

**C5: consolidation (priority: access independent of the voice).** From the acquired checkpoint `R10-FLAT-A4K`
(raw; G5 met: q .62 / .00), 500 steps with donor voice dropout 0.8 in both passes and the anchor to that checkpoint
(`R10-FLAT-CONS`), against 500 steps without the two devices (`R10-FLAT-CONS-CTL`). Readouts: standard (raw, EMA)
and the reuse panels on worker 2 (CONS raw and EMA, CONS-CTL raw) against the reuse panel of `R10-FLAT-A4K`.
Success: q on Kabyle text with host voices + .15 over `R10-FLAT-A4K` (reuse cell K_HV) with q under Kabyle voices
within .08 and FA ≤ .06, and more than CONS-CTL (else it is the extra steps). A smaller gap obtained by a lower
Kabyle-voice q is NOT success. Negative → voice-independent access needs matched-timbre data or another device
(gated directions, owner decision). The stage smoke is the first execution of the known-language path.

**HYB: hybrid replication of the bridge pair.** The historical hybrid arm acquired less q (.38-.42) and the margin's
unsynchronised dropout was strongest there. `R10-HYBRID-A4K`, `R10-HYBRID-A0` against the historical hybrid A4K
(.38 / .00, preserve .27) and hybrid parent EMA (.14 / .03, preserve .25). q ≥ .50 with FA ≤ .06 → the defect had
limited hybrid acquisition (the "hybrid acquires less" reading was invalid evidence); q within the interval of the
historical value → the encoder difference is real under this recipe. Either result feeds the composition stage.

**C2: scope** (amended now: without the anchor, control `R10-FLAT-A4K`, so that it does not depend on C1).
`S-HEAD` (flow head + EOS head + encoder): q ≥ .50 → the head suffices; ≤ .30 → it does not. `S-BODY` (joint, flow
head frozen): q ≤ .35 → q needs the head; ≥ .50 → it does not. `S-NOSPK` (voice projection frozen): reuse panel on
worker 2; host-voice q on Kabyle text ≥ +.15 over the control → voice binding passes through the projection; no
change → elsewhere. Encoder twin cosine reported with each (a frozen-encoder effect must not be read as scope).

**C3: margin.** `M-SYM` (both directions of every pair): FA ≤ control and recall not lower by more than .05 →
symmetric margin protects plain twins at no cost; recall − .10 → it costs acquisition. `M-LOC` (margin on the 25 %
most changed frames): recall + .05 or lower FA → local margin sharper; no difference → not needed. Control
`R10-FLAT-A4K`. With FA already .00-.08 on the panel, a protective effect may be unmeasurable: then INCONCLUSIVE.

**C4: history noise** (replay-only: no contrast pass, ledger NA-I03 does not apply). `R10-FLAT-A0-HN` (σ 0.15)
against `R10-FLAT-A0`; guidance-1 preservation readouts of arm, control and parent added. Success: guidance-1
PER gap to guidance 2 smaller by .02 or fewer caps, with guidance-2 PER not worse by more than .010. Worse by more
than .015 at guidance 2 → rejected at this σ. The stage smoke proves the noise reaches the model.

**C6Z: composition screen** (replaces the ðˤ holdout of the original C6, whose probe cell is not validated: with it
the stage could only be INCONCLUSIVE). zˤ is removed from the donor rows and from the margin; sˤ, tˤ, ðˤ, rˤ, q, ħ
stay. `R10-FLAT-XZ` (seen reference `R10-FLAT-A4K` .63 / .02; parent .32 / .28) and `R10-HYBRID-XZ` (seen
reference `R10-HYBRID-A4K`). Precondition: seen emphatic sˤ recall ≥ .60 with FA ≤ .10 and seen twins separated in
the encoder (cosine ≤ .75), else INCONCLUSIVE (dose). Composition suggested if held-out zˤ recall ≥ .50 with FA ≤
.10 and above the parent's interval; absent if at the parent's level with the precondition met. **Screen only**:
19 zˤ tokens, one evaluation seed, and no atomic / shuffled control tonight: a positive result must be repeated
with those controls before it is called composition; a difference between flat and hybrid is a direction.

**EXTW: trimmed parent (EOS).** Bridge pair on `W2T-FLAT` (targets without trailing silence) with that parent's
own readout. If caps of the donor arm stay at the parent's level there (while they rise on the untrimmed parent in
every historical donor arm), the cap rise is a consequence of the untrimmed targets. Acquisition and preservation
read as in the bridge.

### Worker 2

**EXT** (one option against `R10-FLAT-A4K`, validated code path): `A4K-S3` + `A0-S3` (third seed, replication);
`A4K-VD5` (voice dropout 0.5 in both passes: the historical A5 never applied it to the contrast pass — a
hypothesis whose negative result was invalid evidence; read with its reuse panel: host-voice q on Kabyle text);
`A4K-F1` (multiplier 1: the historical A4KF had the highest q and host-text transfer; one seed there too);
`A4K-2K` (2,000 steps: dose, with preservation and caps). Each: same criteria as the bridge arm; a difference from
`R10-FLAT-A4K` is read against the spread of its three seeds.

**Reuse panels**: VD5, F1 (local), then worker-1 checkpoints as they appear: A4K-S2, A4K-ANC, CONS, CONS-CTL,
S-NOSPK, CONS (EMA). Reference panels: `R10-FLAT-A4K` raw and EMA (done), historical A4K, parent.

## Not scheduled tonight (and why)

Worker deployment on worker 2 (ledger stage `W2_DEPLOY`: 10 open findings; worker 2 runs one active lane, which
needs no serial gate); atomic / shuffled composition controls (the trainer's margin on the atomic encoder's
fallback symbols is unverified; the shuffled parent is on the other machine); invariance term, hybrid_v4, voice
conversion, multi-donor, CFG distillation (gated directions); `train3.py` (blocked); a donor arm with history noise
(ledger NA-I03).
