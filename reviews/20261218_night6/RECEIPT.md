# Night-6 receipt — autonomous session 2026-12-17 20:17 → 2026-12-18 ~04:10 UTC

Owner-authorised autonomous window (380 GPU-h ceiling). Coordinator + 10
CPU subagents + Neon #9. All GPU work through queues/gates; symmetric
deployment hash-verified; no HF publication; no checkpoint overwritten.

## Headline scientific results

1. **Cumulative retention SOLVED at step 2 (PER-level, two seeds).** The
   §37 DE-capability-replay was never actually trained (trainer default
   `--replay-languages` excluded `de`; ledger SEQ46-01 — the earlier
   falsification is INVALID). Corrected screen SEQQDEREPLAY (DE rows in
   replay + λ_vel=1.0): DE retention Δ vs parent **−0.0005 [−0.0047,+0.0036]
   (s11)** and **−0.0012 [−0.0074,+0.0049] (s23)** — vs +0.0372 control.
   Plain corrected replay without anchors: +0.0038 (attribution ~71%
   flow-replay, anchor residual −0.0043 inconclusive).
2. **Velocity distillation alone (broken replay): real but partial.**
   λ=1: −0.0226 vs SEQREP (s11), −0.0184 vs SEQREP23R (s23). λ=2 stalls
   (+0.0007); null-branch stalls (+0.0054); clean anchor_z stalls
   (−0.0035). ARCH-03 Rule-2 audited 0/4 — remains held.
3. **Three-step cumulative DE→ES→PT verified PER-level, both lineages.**
   Step-3 retains DE (s23 −0.0023, s11 +0.0005) and ES (+0.0015 / +0.0079
   marginal) while acquiring PT (0.2416 / 0.2405, §39-form PASS).
4. **PV caps remain THE promotion blocker, seed-variable and worsening
   with steps:** step2 valid-only caps s11 5 / s23 3 / λ2 0; step3 s23 5,
   s11 12, s11-λ2 11 (λ2 cure does not replicate at step 3; PV macro
   repairs but caps fail). No promotable parent under §37 as written.
5. **ç|x:** recall quotable (0.99+); absolute FA at n=70 not quotable
   (parents themselves fail; independent review
   `reviews/20261218_cxreview/`). EXP panel n=210 (locked codec primary):
   arm PASS absolute both rules (FA 4/210), paired no worsening.
6. **PT nasal:** hidden-state probes QUOTABLE on fresh eval speakers
   (AUC CI-lowers ≥0.968, codec tier PASS for probe legs); ũ identity leg
   still blocked (next measurement specified, CPU-only). Code PROVISIONAL
   pending independent review. SEQSTEP3 retains ɐ̃ marking 0.772.
7. **EOSPIPE on SEQDIST-S11:** diagnose PATHOLOGY → fit COMPLETE →
   validate FAIL (proven premature harm) → no export. Tool correctly
   fail-closed; D1 multi-regime refit rejected for this checkpoint.
   Tool stays Experimental (Neon #6c confirm re-review still owed).
8. **T3 share 0.5:** §46 FAIL (caps 2 PASS, FR +0.018 FAIL) — no
   dominating fragment-share point; line closed at tradeoff curve.

## Defects found and fixed (ledger SEQ46-01/02)
- SEQ46-01: §37 arms' DE replay slice never trained (entry bug).
  Retrospective: falsification INVALID; matched comparisons stand.
- SEQ46-02: dgx2 `run_train.sh` hard-coded replay manifest (asymmetric
  deployment). Fixed symmetric (84dcd9bf, hash-verified at idle boundary).
  SEQDIST-S23/SEQZ1 readouts re-scoped accordingly.

## Infrastructure / ops
- Storage tranche B executed with hash receipts (dgx 374→416G, dgx2
  382→443G): hash-verified duplicate checkpoints, preview stagings,
  stage-src exports, smoke checkpoints. E1-DERIVED (~37G/worker) and
  peer mirror/ROLLING/intermediates held for owner decision
  (`reviews/20261217_storage2/` plan). Disk gate blocked one train at
  22:24 (recovered same night).
- Queue template `gen_fr500e` expect-path bug fixed in all new entries.
- Budget: **163.42 / 380 GPU-h used; 216.58 remaining** (night cost
  ≈8.25 GPU-h). Both queues drained at close; both GPUs idle with exact
  blockers below.

## Hypotheses status
- CONFIRMED (tested forms): corrected DE replay (±distill) retention;
  λ1 velocity-distill partial effect on PV-only replay; 3-step PER chain.
- FALSIFIED (tested forms): λ2 escalation; null-branch; anchor_z add-on;
  T3 share-0.5 point; D1 refit on SEQDIST as configured; §37 capability
  replay falsification itself (invalid — untested, now supported at step2).
- INCONCLUSIVE: anchor residual under corrected replay; PV caps cure by
  any current lever at step 3; ũ identity cell; EOSPIPE pv29-only variant.

## Checkpoints/tools produced (all on workers, none promoted)
SEQQDEREPLAY-S11/S23, SEQQDEREPLAY2-S11, SEQSTEP3-S23/S11/L2-S11,
SEQREPLAYC-S11, SEQZ2-S11, SEQDIST23C/SEQREP23R clean controls, EXP
generations, step3 EXP manifest (sha b415a6e4), EXP274 manifest
(1880f62c), PT-nasal probe configs (PROVISIONAL).

## Next experiments (recommended order)
1. **Caps prevention on corrected recipe**: build trimmed seqrep+ES
   manifests (CPU, STIT speech_bounds; §44 rule) → SEQTRIM step-2 screen
   (draft ready, blocked on inputs — reviews/20261218_trimprep/). Owner
   decision also needed on E1-DERIVED storage class.
2. Independent review of PT-nasal probe code (PROVISIONAL→quotable for
   promotion) + ũ identity measurement (CPU export, ~12 min).
3. EOS repair Neon #6c confirm re-review; consider pv29-only fit variant
   as tool-validation completion (export stage on fresh checkpoint).
4. Fourth cumulative step only after a lineage parent passes PV caps ≤3
   + EXP ç + PT nasal legs (two-tier rule, Neon #9 Q4).
5. Third-seed (s47) replication of SEQQDEREPLAY λ1 step-2 if promotion
   pursued (caps seed-variability is the open statistical question).

## Owner actions
- **M1 prosody labelling** (24 items, `reviews/20261217_m1/` — fixture
  verified complete/blank-safe; read REPORT only AFTER labelling per
  m1prep defects D1/D2). Then boundary thresholds can be set.
- Decide E1-DERIVED/owner-tier storage classes (plan in
  reviews/20261217_storage2/REPORT.md §5) — workers at 416/443G free,
  ~2–3 training arms of margin.
- Nothing else blocks on owner input; no HF/upload actions taken.

NOT verified: listening anywhere; ç on step-3 arms (PER-level only);
PT floor receipt re-derivation; gen determinism; s23 EXP pair.
