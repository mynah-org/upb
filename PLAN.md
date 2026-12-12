# UPB plan (priorities; detail and decision rules in the files named)

Everything called "prepared" below lives under `experiments/r9/next/`, is tested on CPU only and has never run on a
worker or a GPU (`STATE.md`).

Earlier plans: `docs/history/PLAN_20261205.md`, `reviews/20261211_morning/NEXT_STAGE_PLAN.md`.

## The two tracks (owner's direction, 2026-12-12)
**Track S — supervised continual learning and generational consolidation**: `docs/SUPERVISED_TRACK.md` (history
recovered from the records, plain baseline recipe, first dose-and-selection pilot on French with its rules, replay
bank and coverage engine, promotion gates). Independent review and its dispositions: `reviews/20261212_track_s/`.
Next actions of Track S, in order: (S1) the French pilot S0 / R1 / P1 / R3 from the anchor, no twin term;
(S2) a Kabyle arm without the twin term, read on the existing panels (is the twin term needed at all?);
(S3) dose and exposure separated (R10 only by the sequential rule); (S4) replay bank v1 against the stratified
pool; (S5) first promoted generation by the gates. **Track C — compositionality**: P1-P3 below, cycle NC1
(`docs/NEXT_CYCLE.md`) and the corrected objective (`docs/OBJECTIVE_R6.md`, pilot staged).
Neither track waits for the other; a release needs Track S's gates, not Track C's success.

## Execution plan: night of 12 December and Sunday 13 December (written 2026-12-12 16:40 UTC)
Budget: the owner raised the cumulative ceiling to **140 GPU-hours** (indicative: 30 Track S, 24 Track R, 6 shared
reserve; a maximum, not a target). Guard at 16:35 UTC: 76.5 used, 63.5 remain. One GPU job per worker; every arm
has its rules written before it runs; a branch that fails its gate is stopped, not extended. "Track R" is the
research track (compositionality, mechanisms, corrected objectives; called Track C in documents of this morning).
| order | worker | what | GPU-h | gate that decides the next step | value |
|---|---|---|---|---|---|
| S1 (running) | 1 | French round 1: `FS0` replay-only, `FR1` 1 h random, `FP1` 1 h coverage-selected; then `FR3` 3 h random, `FR1b` / `FP1b` second seed (`docs/SUPERVISED_TRACK.md` section 11) | 2.7 | rule 1 (is French calibrated on the recogniser), rule 2 (acquired), rule 4 (selection, two seeds) | does 1 h of plain supervised speech add a language; does coverage selection buy learning |
| S2 | 1 | `K0` verdict (Kabyle without the twin term; readouts running) | 0 (done) | section 9 rules | is plain supervision the default baseline of Track S |
| S3 | 1 | if French is acquired: dose and exposure — `FP3` (3 h selected), 20-minute arms `FR20m` / `FP20m`, and one arm at 2,000 steps on `R1` (passes against unique hours) | 2.5 | acquisition at each dose; selection gain as a function of dose | the dose curve; where selection matters |
| S4 | 1 | if S1 shows a stopping or retention cost: the stabilised recipe on `FR1` (cool-down, lower encoder rate, replay anchor on z and stop) against `FR1` | 1.0 | stopping per language and parent error rates against `FS0` | a recipe that can be repeated generation after generation |
| S5 | 1 or 2 | a second, more distant language at the best recipe and dose (candidates on the workers with IPA: German, Spanish 20 h each; Korean, Turkish, Amharic about 0.3-0.6 h in the clean pool — distant but small) | 1.5 | same rules | does the result hold beyond a Romance language |
| S6 | 1 | G2 candidate: French (+ the second language if it passed) + Kabyle rows in ONE run from G1 with the stabilised recipe, 2,000-4,000 steps, checkpoints kept as rolling recovery; then the promotion gates (matched panel, preservation, stopping, export + loader parity) | 4-6 | `docs/SUPERVISED_TRACK.md` section 6 gates | the first consolidated generation beyond G1, if and only if it keeps G1 |
| R1 (running) | 2 | revision-6 pilot, stage 1: `B6d` (twin detached), `B6` (+ local anchor), full q panel for both and for B-only (`docs/OBJECTIVE_R6.md` section 5) | 1.0 | plain h / plain k preserved; q not lost | is the corrected objective safe for the plain twin |
| R2 | 2 | stage 2 if R1 passes in one arm: `AB6n`, `AB6` (retention by edited text) | 0.8 | rule 4 of cycle NC1 with the acquisition gate | retention of an earlier capability without its audio |
| R3 | 2 | if q is lost in R1: the teacher-capped contrast (pre-registered fallback; needs a small trainer change, tests, a focused review) | 1.0 | same rules | a contrast bounded by the stage-start model |
| R4 | 2 | second seed of the R1 arm that passed, and of `K0` | 1.0 | replication by the written thresholds | one seed is not a finding |
| R5 | 2 | the weak holdout seed with the modifier's context use corrected (follow-up of the swap and strength diagnostics: section 28.4-28.5); design first, reviewed | 1.5 | joint zˤ of the holdout against the flat control | why composition fails in one seed of three |
| X1 | either, CPU | promotion measurements still missing: speaker similarity (STIT direct runner), per-phone confusion of new French sounds (a calibrated rule per sound), trailing-silence metric | CPU | — | gates 2-5 of a generation |
| X2 | Mac + workers | cold-start handover: a fresh Codex session from the canonical checkout, read-only first, then one bounded end-to-end run (smoke + gated 12-step training + readout + retention) | 0.1 | the session completes each step without help; gaps are fixed and re-tested | provider independence |
Conditional branches: French UNCALIBRATED on the recogniser → S1 is read on the legacy word-error recogniser
before any S3 arm; French not acquired at 1 h and 3 h → no S5 / S6, the recipe is examined (S4 first); selection
gives no advantage at two seeds → random selection stays the default and STIT's selector is kept for replay-bank
construction only; R1 damages the twin as revision 5 did → Track R's objective work stops and plain supervision is
the only acquisition recipe.
Reviews by the independent reviewer (high effort) before: the G2 run (S6 design and gates), any new trainer
option (R3), and the first promotion decision. Storage: every finished arm is reduced to a snapshot + FLAC after
its readouts are in the repository; full checkpoints are kept only for anchors and for the G2 run's recovery.

## PROPOSAL after `K0L` (independent review `reviews/20261213_track_allocation/NEON.md`, 12 December; NOT adopted: the allocation between the tracks is the owner's)
Recommendation recorded for the owner's decision; nothing of it is queued beyond what already runs.
1. **First, read everything that has run** (CPU): the French round, the preservation panels, `K0Lb`, `K0L`'s full
   q panel, stage 2 of revision 6, the stage-1 telemetry still owed. Then an **EMA-against-raw readout** of the
   anchor and of `K0`, `K0L`, one French arm through the same generation step (about 0.4 GPU-hours): every number
   of this cycle is on raw weights, the export contract is EMA.
2. **Test "exposure" before saying it** (about 2-3 GPU-hours, shared by both tracks): the twin-term arm at 2,000
   steps against `K0L` / `K0Lb`; plain supervision at 1,000 steps with the twin-term arm's targeted draws and no
   contrast loss; 4,000 steps on the same rows; all Kabyle rows at 2,000 steps (unique hours against passes).
3. **Track S**: suspend every contrast term in it (each tested variant is net-negative for a usable model, and the
   track's own rule asks for a matched win over plain supervision first); French dose and selection by the round's
   result; a second, more distant language; the replay bank against the stratified pool; then ONE consolidated
   plain run from the anchor, reviewed before it starts, with the promotion measurements in place first.
4. **Track R, refocused on what plain supervision cannot answer**: held-out composition from a plainly trained
   model; cross-speaker access with a validated probe; hybrid against flat encoder at equal plain data; plain
   sequential retention (A then B, 2,000 steps each). NOT funded unless a written trigger fires: a fourth contrast
   objective, ablation of the stabilised bundle, further ħ work without a valid evaluator, core-lane composition
   retries, weight merging, a chained (sequential) consolidated generation.
5. Reserve: about 20 GPU-hours unallocated, released only by a written trigger (e.g. `K0Lb` not replicating).
The review's full ordered schedule with entry gates and stopping rules is in its section 4.

## P0 — keep the evidence chain intact (always)
Ledger consistent; every result with its controls, coverage and evidence class; nothing VERIFIED without evidence.

## P1 — is the held-out result composition? (the central open claim) — STATUS 2026-12-12
Decided (details: `FINDINGS.md`, `reviews/20261211_evening/NIGHT_READOUT.md` sections 8-23):
1. Replication on seeds: DONE — held-out zˤ and sˤ replicated on three acquisition seeds by the pre-written rule.
2. Necessity and sufficiency of the modifier: DONE — necessary and sufficient; threshold response to strength.
3. Not interpolation from the nearest emphatic: joint holdouts DONE — the hybrid marks with neither sibilant
   emphatic trained; with {zˤ, ðˤ} out it still marks but the base is not z.
4. Beyond the modifier lane (held-out q): DONE, NEGATIVE — not composed.
5. Base-consonant identity: exploratory decoding only (marking / identity trade-off above the trained strength);
   a calibrated identity measure is still missing.
6. Phonetically true cores (relational parents): DONE, INCONCLUSIVE at parent level (the two maps disagree).
7. Second hybrid parent: DONE — reproduces held-out zˤ.
Anchors (owner's designation of 2026-12-12; research anchors, NOT releases): **W2-HYBRID** primary, **W2-HYBRID-P2**
independent alternative, **W2-FLAT** scientific control (`docs/GENEALOGY_AND_RELEASE_ROADMAP.md`, `docs/MODEL_REGISTRY.md`).
Open blockers before any consolidated candidate: identity-preserving composition; retention after a second
acquisition; core-lane composition; stopping; cross-speaker access.
Joint reading (marking AND base, 2026-12-12): the seed replication does not hold for zˤ once the base is required;
the seen q arm's q is unverified (FINDINGS, ledger D12-09 / D12-10).
Next: `docs/NEXT_CYCLE.md` (four stages, prepared, nothing launched; nothing large without the owner's approval).
Budget: see the execution plan above and `STATE.md` (the figure that stood here, 68.97 of 80 on 2026-12-12 12:07
UTC, is superseded: the ceiling is 140 since that evening).

## P2 — stopping (EOS) after any continuation
Frame caps rise after every tested continuation, replay-only included. Head refit on free-running states with the existing fit
tool (prepared: dumps, adapter, derivation with proof). Confirmation free-running on speakers held out of the fit.

## P3 — access to an acquired capability from other voices and languages
Apparent partial access (q marked recall 0.61-0.79 with donor-language voices, 0.26-0.47 with host voices; false
alarms and coverage in the report): INCONCLUSIVE until the probe's validity under voice shift is bounded. Before any training variant:
probe validity under voice shift on real speech and a speaker-similarity readout (`experiments/r9/next/access_gate.py`
refuses a verdict without them). Then, in order: timbre-perturbed donor data; speaker projection frozen; the
same-speaker counterfactual-shift objective (`docs/IDEA_INVENTORY.md`, section 2026-12-11).

## P4 — research without the development machine
Stages and what is untested: `docs/coordinator.md`.

## Not funded now (reasons in `docs/IDEA_INVENTORY.md`)
Representation alignment on seen-language error, one-stage anchor variants, guidance distillation, inference
schedules, language-tag-only calibration on Kabyle, multi-donor acquisition (blocked on an admitted second donor).
