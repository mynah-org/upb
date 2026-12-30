# UPB handoff — fresh-session entry point (2026-12-30, evening)

Read this first, then `STATE.md` (2026-12-30 evening section) and
`PLAN.md` §14. Detail lives in the receipts below; this file only points.

## Operational state (verified 2026-12-30T18:39Z)

- Budget: **258.681 / 380 GPU-h used, 120.819 remaining** (after 0.5 h
  stage reserve; `standalone/budget.py` on DGX1). Ceiling unchanged.
- DGX1 queue: empty. No processes from the previous session running.
  DGX2 untouched (Pocket Duplex).
- Checkpoints/artifacts on DGX1 `upb-runtime/exp/nc1/`: seed-29 arms
  `N28C2A0-S29`, `N28L2-S29` (+@485), EMA variants; uncensored captures
  `N28{A0,L2,ABS}CAP30U`. Staging scripts: `staging-next30/` (hashes in
  receipts). Private research stays local-only under `reviews/` (never
  force-add; see AGENTS.md local-only section).

## Verified (MEASURED + independent review; ledger S74-62…66)

- Keeper wake fix deployed/tested/committed (`cbb93e58`): qadd wakes the
  lane keeper; controlled recovery demonstrated. Receipt (local):
  `reviews/20261230_next/h3/KEEPER_RECEIPT.md`.
- Probe3/3d (local `reviews/20261230_next/h3/PROBE3_RECEIPT.md`): frozen
  BCE-window head ≡ native EOS at A0-calibrated τ*=−7.88 frozen transfer
  (identical cut3/trail on L2/ABS complete strata; McNemar discordant
  0–2); clock_ipa frozen worse (trail 32–35%). No KEEP gate met for any
  candidate. Helium: CONDITIONALLY CONFIRMED (offline only).
- H3 seed-29 replication (local `SEED29_RECEIPT.md`): trimming effect did
  NOT replicate (RAW frames −4.26pp CI[−10.6,+1.6]; EMA +2.66pp opposite
  sign vs seed-23 −7.98pp; aggregate INCONCLUSIVE). Single-seed evidence
  only; no permanent-contract promotion.

## Surviving positive direction — P2 G1-lite (do not overstate)

Local `reviews/20261230_next/p2/G1_RECEIPT.md`: frozen XLSR hidden states
→ ridge → 69-D fv2 features generalize to unseen phones (leave-one-
phone-out mean cos 0.844 vs global-mean 0.563, centroid-NN 0.813; 32 base
phones ≥40 frames). This is the one positive feasibility signal from the
session and justifies the compositional-verifier path below. Bounds:
cosine in feature space is NOT phone-recognition accuracy (retrieval
top-1 only 0.219, though rank ≤4 for 24/32); base inventory only —
emphatics (`sˤ` cells) and clicks/xh were NOT assessed because XLSR
alignment itself cannot map them (G0 coverage FAIL for XLSR emissions);
no host holdout, no Mimi twins, weak cells `h`/`j`/`w`. Full G1 protocol
(log-mel probes, plain-base alignment, host holdout) remains owed before
any certification language is used.

## Invalidated / retracted (do not cite as evidence)

- **Probe2 in full** (right-censoring, in-sample τ leakage, forced-
  alignment labels, broken gradcheck): all its numbers are void. The v1
  L_FP collapse was a gradient sign error (verified by finite
  differences), not a falsification of the interval-censored objective.
- **Probe3 first run** (peaks-only τ grid): native/clock AUF_box = 1.0
  was a grid artifact; "BCE-allpost harmful (trail 52–57%)" and "head
  decisively beats native" are RETRACTED (receipt CORRECTION section).
  Superseded by the exact-grid rerun + probe3d above.
- **L_FP superiority over BCE-window**: not shown (AUF diff CIs cover 0
  on all arms incl. cold K3/K4). Deprioritize L_FP on simplicity;
  equivalence is NOT established either.
- **H3 trimming as a general effect**: seed-23 measurement stands as
  single-seed MEASURED (−7.98pp EMA step-matched); any generalization or
  permanent-contract claim is retracted until F6 + replication gates pass.

## Open hypotheses → deciding tests (PLAN §14.4)

- H-A native τ retuning safe? → F6 human anchor + live shadow test.
- H-B content-vs-clock tracking? → same shadow test (pause/rate strata).
- H-C factorized emission for emphatics/clicks? → full G1 protocol.
- H-D H3 trimming real-but-variable? → F6-certified endpoints + seeds.

## Candidate next actions (independent research does NOT wait for listening)

Owner listening gates promotion/release only. It is NOT a blocker for
the independent research below; do not idle research pending the verdict.

**Candidate A — live threshold-retuning shadow test (cheapest decisive).**
Closed-loop generation with passive logging, arms τ∈{−1 (serving),
−7.9 frozen, −7.9+debounce} × frozen bce_win head shadow. Panel must
add what offline captures lacked: internal pauses ≥0.3–1.0 s, quiet
final phonemes, incomplete-prone prompts, >30 s utterances, multiple
seeds/prompts/speakers. Pre-registered gates: pause false-stop,
quiet-final clip, trail>2s, never_stop, worst-language rate — on ALL
strata incl. incomplete. Question settled: is τ retuning (or the head)
safe live, or does offline equivalence collapse closed-loop?

**Candidate B — full compositional acoustic verifier (G1→G2→G3, CPU-first).**
Only after Candidate A's prerequisites and the pre-execution gate below:
full G1 host-transfer probes (log-mel + XLSR twins, plain-base alignment
for emphatics/clicks, kill: held-out-host AUROC <0.80); then G2
calibrated-V-A rehearsal on disjoint DEV split; then G3 whole-path
latency. No large training (8–20 GPU-h) before G1–G3 pass; V-B redesign
(factorized fv2 emission incl. clicks/geminates/length) only after.

**Candidate C — F6 human anchor (parallel, owner-paced).** Double-
annotated content-end pack (spec: local
`reviews/20261230_next/h3/F6_CALIBRATION_RECEIPT.md`), stratified by
language and final-phone manner. Unblocks H3 contract decisions and
labeler certification; its absence blocks promotion, not research.

**Candidate D — H3 contract decision** only after B/C evidence +
retention gates; no silent promotion.

## Pre-execution gate (binding for every expensive run)

Post-result review is NOT a substitute. BEFORE any run costing >1 GPU-h
or >1 h CPU, all of these must pass and be recorded in the receipt:

1. **Independent mathematical review** (Helium XHigh): formulation,
   loss/estimator semantics, frontier/metric definitions, kill/keep
   criteria written before results.
2. **Independent implementation review** (Neon High or Helium) reading
   the actual code + tests (not summaries): leakage, causality,
   censoring, grid/threshold sufficiency, denominator accounting.
3. **Gradient checks** where any loss is optimized: finite-difference
   verification incl. boundary windows, extreme logits, parameter
   grads; a sign-flip mutation must fail the check.
4. **End-to-end smoke test** through the real path at tiny scale
   (entry → clone_guard → queue dispatch → readout files read back;
   exit 0 is not a pass). Label-dependent pipelines additionally need
   their audit gate (e.g. splice test) green BEFORE the full run.

A component that has not passed 1–4 is PROVISIONAL regardless of
results; expensive GPU time is never used to discover implementation
defects that CPU checks would have caught (probe2/probe3 lesson).

## Hard rules (unchanged)

DGX1 only for UPB GPU; 380 GPU-h ceiling; clone_guard-verified entries
only; CPU Python on DGX via `$STAGE/cpu.sh`; exact-PID kills only; no
default-on promotion, no HF publication, no locked-gate edits, no
listening-pack/blind-key changes without owner GO. Private R&D sync is
manifest-first with SHA-256 verification (docs/LOCAL_ONLY_RESEARCH.md).
