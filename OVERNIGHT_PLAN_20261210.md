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

---

# Addendum, 2026-12-10 17:30 UTC — second part of the night (written before any of its results)

Owner authorisation 17:00 UTC: total ceiling **36 GPU-hours** (all hours already used included); worker 2 must not
run out of gated work; remaining audit findings resolved on the CPU in parallel (isolated queues, no change to the
running workers). Entries: `experiments/r9/night/make_overnight2_entries.py`. No result of the first part had been
read when this was written (the second-seed pair was still being evaluated).

## Budget (shared, conservative)

`budget_guard.py` now reads `audit/budget_ceiling.json` on each worker (ceiling 36, who, when): queued gate commands
are not edited. With it, 0.5 h is added to the hours used (peer's unsynchronised time) and an unreadable peer queue
refuses the stage. Planned: first part ≈ 22.6 h (3.6 used before the night + 12 + 7), second part ≈ 9.4 h on
worker 2 and ≈ 1.3 h on worker 1 → ≈ 33.8 h with the margin. The remainder (≈ 2 h) is for the validation of the next
trainer revision (donor history noise, ledger NA-I03) and is not committed to any arm yet. A stage that would pass
the ceiling is refused by its gate and the next entry runs.

## Worker 2 (appended to lane `dgx2r9z`, behind the EXT arms)

**C6ZS: composition control (shuffled encoder) and a second flat held-out seed.** Question: is the held-out zˤ
realised *from its features*? Arms: `R10-SHUF-A4K` (seen reference) and `R10-SHUF-XZ` (zˤ removed from donor rows
and margin) on the shuffled parent (hybrid capacity, the parent's segment → feature mapping deranged; matched to
worker 1's `R10-HYBRID-A4K` / `R10-HYBRID-XZ`); `R10-FLAT-XZ-S3` (third seed; seen reference `R10-FLAT-A4K-S3`;
first seed `R10-FLAT-XZ` on worker 1). Stage smokes on worker 2: both shuffled combinations (first execution of the
revision-3 trainer on that encoder) and the flat held-out combination.

*Readout: the held-out panel* (`panels/acq_xz/kab_zx.jsonl`: all 146 sentences of the pre-registered Kabyle
evaluation manifest that hold zˤ; 151 tokens, 123 speakers, all disjoint from training; nothing selected by a
model). It replaces the 19 tokens of the standard panel for this question. Per system: zˤ recall AND plain-z false
alarm with sentence-bootstrap intervals; paired differences against the seen arm (`acq/xz/xz_table.py`). Systems:
parents (EMA), seen arms, held-out arms of flat (two seeds), hybrid, shuffled. The probe cell zˤ|z must be
`validated` in each scoring, else INCONCLUSIVE.

*Criteria (fixed now).* Precondition per family: seen arm zˤ recall ≥ .50 with FA ≤ .10 on this panel, and in the
held-out arm sˤ recall ≥ .50 (the trained emphatics were acquired); else INCONCLUSIVE (dose), not a negative.
Held-out zˤ "realised" in a family: recall ≥ .40 with FA ≤ .10 AND paired difference to the family's parent with an
interval above 0. "Not realised": recall within the parent's interval with the precondition met.
- flat and hybrid realised, shuffled not → **composition from the parent's feature space is supported** (still one
  held-out segment, one language; atomic control missing: ledger OWN-28).
- all three realised → the held-out segment is reachable without consistent parent features: composition among
  the donor's own emphatics (the new segments keep their true features in the shuffled encoder, ledger OWN-27) or a
  probe / acoustic shortcut; **not** evidence for feature composition from the parent. Next: atomic control with a
  vocabulary extension (next trainer revision), second held-out segment.
- none realised → no zero-shot composition at this dose; the seen-arm numbers say whether it is dose (precondition).
- flat realised, hybrid not (or the reverse) → a direction between encoders (one seed for hybrid), reported as such.
The two flat seeds are a replication, not a proof; an interval containing 0 is not equivalence.

**C5B: voice-independent access at acquisition time.** `R10-FLAT-A4K-DVD8`: the bridge arm with the donor rows'
voice dropped (p 0.8) in both passes; replay rows keep their voices. Control `R10-FLAT-A4K` (three seeds for the
spread). Readouts: standard (raw, EMA) + reuse panel. Success: q on Kabyle text under host voices (cell K_HV) ≥ +.15
over `R10-FLAT-A4K` with q under Kabyle voices within .08 of it and FA ≤ .06, preservation within +.02. A smaller
voice gap obtained by a lower Kabyle-voice q is NOT success. Negative with acquisition intact → the voice binding is
not removed by hiding the donor voice during acquisition (with C5 and VD5: three devices, three answers). Acquisition
lost (q < .40) → the donor voice carries part of the acquisition signal; dose / lower probability is a morning
decision, not automatic. Stage smoke: first execution of donor-voice dropout on a parent without the language.

**EXT2: matched controls** (validated paths). `R10-FLAT-A0-2K` (replay-only, 2,000 steps): the control the dose arm
`R10-FLAT-A4K-2K` lacked — its preservation / caps are read against this, not against the 1,000-step control.
`R10-FLAT-A0-VD5` (replay-only, voice dropout 0.5): control of `R10-FLAT-A4K-VD5`. Rule as in the bridge: arm
against its own control, paired interval; a difference between single runs is a direction. Reuse panels of
`R10-FLAT-A4K-S3` and `R10-FLAT-A4K-2K` (inference).

**Tail**: the six peer-checkpoint reuse panels of the first part, held and re-queued behind the GPU work (they wait
for a worker-1 checkpoint without GPU: ledger OWN-26), then the morning tables.

## Worker 1 (appended behind the first part)

Held-out panel of `W2-HYBRID` (EMA), `R10-HYBRID-A4K`, `R10-HYBRID-XZ`, `R10-FLAT-XZ`, `R10-FLAT-A4K` (inference,
each behind the budget guard), then a second run of the morning tables (`tables_w1b.txt`).

## Conditional branches prepared on the CPU (not queued until their gate exists)

- **Donor arm with history noise** (ledger NA-I03, stage `C4_DONOR`): needs the next trainer revision (the contrast
  pass must see the same noised history as the main pass), deployed beside revision 3 with its own source digest,
  tests, mutations, CPU resume and smoke, and an independent review. Only then: `A4K-HN` against `R10-FLAT-A4K`,
  with the criteria of C4.
- **Atomic composition control** (ledger OWN-28, stage `C6ZA`): same revision (vocabulary extension).
- **C1 retry at half anchor weight**, **C5 decomposition** (dropout only / anchor only): morning decisions.

## Engineering track (CPU, no production worker touched)

Queue-managed recovery end to end (LO-10), machine-level GPU mutual exclusion (LO-01), worker blockers LO-02 /
04 / 05 / 06 / 07 / 16 / 17 / 19 / 20, stale RUNNING entries (OWN-15), complete dry-run simulation; on isolated
queues in temporary directories; independent review before any deployment; deployment only in a window with no
active job (not tonight unless a lane is empty and the review is clean).

---

# Second addendum, 2026-12-10 18:00 UTC — donor arm with history noise (written before any of its results)

**Stage `C4_DONOR`, trainer revision 4** (`v4/` beside the pinned revision 3; revision 3 + the same history noise in
the margin pass, ledger NA-I03; with the option off revision 4 is bit-identical to revision 3 on the CPU, so
revision-3 arms are valid controls). Appended to worker 1's lane, where the revision-4 evidence lives.

Question: does history noise (σ 0.15 on the teacher-forced audio history, main AND margin pass) reduce exposure bias
in a **donor** arm — the free-running failures that every continuation shows as frame caps, now known to be
seed-dependent (second seed: 19-23/188 in arm and control) — without costing acquisition or preservation?

Arm `R10-FLAT-A4K-HN` (seed 20261209, as `R10-FLAT-A4K`). Controls: `R10-FLAT-A4K` (same seed; seeds 2 and 3 for the
spread), `R10-FLAT-A0-HN` (replay-only with history noise, stage C4), `R10-FLAT-A0`. Readouts: standard raw and EMA,
plus guidance-1 preservation of the arm and of `R10-FLAT-A4K`.

Criteria (fixed now; all read separately):
- acquisition kept: q ≥ .50 with FA ≤ .06 and q within .08 of `R10-FLAT-A4K` (paired interval reported);
- preservation at guidance 2 not worse than `R10-FLAT-A4K` by more than .010 (paired);
- benefit: caps of the arm ≤ caps of `R10-FLAT-A4K` (same seed) on every panel AND guidance-1 preservation gap to
  guidance 2 smaller by ≥ .02 than the control's, or fewer unscored / capped Kabyle files.
Outcomes: benefit with acquisition kept → history noise is a candidate default for donor arms, to be replicated on
the high-cap seed (seed 2) before any claim (one run is a direction); no benefit, no cost → not needed at this σ;
acquisition lost (q < .40) → the noise interferes with the margin at this σ (a smaller σ is a morning decision, not
automatic). Because seed 1 has few caps (2-6/188), a cap benefit may be unmeasurable on this seed: then INCONCLUSIVE
on caps, and the seed-2 replication becomes the informative run (prepared, not queued: budget).

Gate evidence (all on revision 4): tests and seven mutations on the worker, CPU equivalence with revision 3 (option
off), CPU stop / resume (option on, measured margin noise on every step), GPU resume smoke, stage smoke (measured
noise level on the margin pass of the real model; clean reference case), explicit-recipe check.

---

# Third addendum, 2026-12-10 19:10 UTC — atomic composition control, measured coverage, fallbacks (before any result)

**Coverage recalculated on measured durations** (19:00 UTC; training 1,000 steps 0.23-0.25 h, evaluation 0.20 h,
reuse panel 0.34 h — the plan's estimates were 30-50 % higher): worker 1 has work until ≈ 06:30 UTC, then stage
C4_DONOR (≈ 1.1 h) and stage C6ZA (≈ 2.5 h) if their gates pass; worker 2 until ≈ 06:00 UTC, then three fallback reuse
panels (≈ 1 h). Projected total ≈ 31-35 h of the 36 h ceiling; every stage and every fallback entry is behind the
budget guard, which refuses whatever would pass the ceiling.

**Stage `C6ZA`, trainer revision 5** (`v5/`: revision 4 + atomic vocabulary extension, ledger OWN-28; with the option
off bit-identical to revision 4). Worker 1 (atomic parent). The missing control of the composition stages: an
encoder with one independent row per segment and no features **cannot** build an unseen segment from known ones.
Arms, matched to the flat / hybrid / shuffled ones (same donor rows, row caps, steps, seed 20261209, margin):
`R10-ATOM-A4K` (seen reference: every donor segment used gets its own row, copied from `<unk>` so that the parent's
function is unchanged at step 0) and `R10-ATOM-XZ` (zˤ removed from donor rows and margin: it gets no row and stays
`<unk>` at training and evaluation time). Readouts: standard raw / EMA and the held-out panel (146 sentences) of the
parent, the seen arm and the held-out arm, with coverage and missing-sample bounds.

Criteria (fixed now). Precondition: the seen arm acquires on this encoder (panel zˤ recall ≥ .50 with FA ≤ .10; q
≥ .50 / FA ≤ .06 on the standard panel); else the control is INCONCLUSIVE (the atomic encoder did not learn the donor
at this dose), not a floor. Expected if the readout measures composition: held-out zˤ recall of `R10-ATOM-XZ` within
its parent's interval (no paired gain) with the precondition met. Then the reading of C6ZS / C6ZF / C6ZH is as
pre-registered there (flat / hybrid above their parents with atomic and shuffled at theirs → composition from the
feature space is supported, one held-out segment, one language). If `R10-ATOM-XZ` DOES gain on held-out zˤ (paired
interval above 0): the panel can be passed without composing (a `<unk>` row dragged towards the emphatics, an
acoustic / probe shortcut, context): then a gain of the feature arms is NOT evidence of composition unless it
exceeds the atomic gain by a paired margin whose interval excludes 0. Known confound, stated: `<unk>` is also what
`unk_dropout` (1 %) trains on every row, and in the held-out arm the only `<unk>` segment of the evaluation text is
zˤ itself.

**Worker 2 fallback** (evaluation of existing checkpoints, after its queue): reuse panels of `R10-FLAT-A0-S3`
(replay-only control of the third seed: the floor of every reuse cell at matched seed), `R10-FLAT-A4K-S3` (EMA) and
`R10-FLAT-A4K-DVD8` (EMA). No training is added without a new question.

**Reading rule added 19:20 UTC after the independent review of revision 5, before any atomic result** (ledger
NR5-04, NR5-07). In the atomic held-out arm zˤ is the `<unk>` row, and that row is trained on donor rows by the
parent's own `unk_dropout` (1 %, also in the margin pass). The atomic result is therefore reported with: (a) the
drift of the `<unk>` row against the parent's (norm of the difference and cosine, read from the checkpoints) in both
atomic arms; (b) the number of evaluation tokens that are `<unk>` without being zˤ (unseen geminates and the like:
they share the row); (c) as everywhere, coverage and missing-sample bounds. A held-out gain of the atomic arm with a
moved `<unk>` row is read as leakage through `<unk>`, not as composition and not as a clean floor; the ablation
(both atomic arms with `unk_dropout` 0) is then the next run (a morning decision, not queued).
