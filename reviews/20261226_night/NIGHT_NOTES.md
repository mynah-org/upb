# Overnight window notes (2026-12-26 night, dgx1 UPB / dgx2 Pocket Duplex RO)

Incremental measured facts; consolidated into PLAN §13.36 at close-out.

## Preflight / ops
- Suspect PID 1027992 = orphaned AR×2 builder heredoc, infinite loop
  (sha() reopened the pool per iteration). SIGTERM exact PID after
  cmdline verification; receipt ~/upb-runtime/pid1027992_receipt_20261226.json.
  Successor builder had already overwritten pool+receipt (3021 rows,
  0 AR rows — the S72-07 discovery).
- dgx2 verified idle/read-only at window start; no pending UPB entries.
- Worker synced to cf47c500 then 4dfe3e5c (12 dirty files proven
  byte-identical to HEAD; worker-only patch preserved). STIT pin 8b9631f.
- Budget live diag 221.355h (snapshot-final 222.552h; non-monotonic
  recomputation known; ceiling 380 COMPLETE, no dedup guard deployed).

## Queue defects found and fixed pre-run
- PLAST run-name collision: L1/L3/L4 (both seeds) shared run names
  PLAST-S11/PLAST-S23 → same exp dirs. Renamed per arm in queue
  (backup standalone.json.bak-plastfix-*), before any PLAST start.
- PLAST readout chains inserted (24 entries, plast_readout_entries.py):
  E500/DE500 GEN+SCORE per arm, depends TRAIN->GEN->SCORE, expect paths
  corrected gen_fr500e -> gen_es500/gen_de500 (historical fr-clone bug
  behind SEQDEES11R INCONCLUSIVE/BLOCKED readouts).
- Storage reclaim: free 351G (1G over guard) -> 454G; 22 unnamed
  intermediate checkpoints removed (~110G), finals/named kept, TFATTN
  untouched. DISK_RECLAIM_RECEIPT_20261226.md.

## KABIG (389-row panel, generations on CUDA)
- PARENT PASS 21:23Z (389 wav). Rescore (ka_readout2, trio v2):
  coverage 0.578 (225/389 aligned), lab EJ 0.156 (n96), vel EJ 0.154
  (n39), cor EJ 0.468 (n158) -> staging-ka1/readout_big_parent.json.
  Vel evaluable-n still below the 50 target even at full panel:
  B1 power blocker stands (bootstrap at achieved n decides).
- FS0D1000 PASS 21:45Z (389 wav, 22 min). Rescore: coverage 0.578,
  lab EJ 0.229 (n96), vel EJ 0.154 (n39), cor EJ 0.430 (n158).
- Paired bootstrap parent->FS0 (diagnostic pair; preregistered primary
  pairs are FS0 vs dose arms): lab delta +0.073 CI95 [-0.011,+0.163]
  (includes zero); vel delta 0.000 CI95 [-0.158,+0.162] with only
  n_clusters=3 — vel power blocker confirmed at full panel. Measurer
  validation legs (FA_RTASP/FA_TTS/AUC from measurer_domain_v2) PASS on
  lab and vel. Overall vs prereg recall gates: FAIL (control arm, as
  expected; dose arms are the test).
- D1000 PASS 22:06Z (389 wav, 21 min). Rescore: lab EJ 0.656 (n96),
  vel EJ 0.308 (n39), cor EJ 0.608 (n158); coverage 0.578.
- PRIMARY paired bootstrap FS0->D1000 (reps 10000, seed 23):
  lab PASS all legs — recall 0.229->0.656, delta +0.427 CI95
  [0.292,0.552] (CI-lo > +0.20 gate met), Manski delta bounds exclude
  zero at s=0.5 [+0.046,+0.580]; ASP-FA diag 0.056->0.085.
  vel FAIL recall leg only (measurer legs PASS) — recall 0.154->0.308,
  delta +0.154 CI95 [-0.050,+0.359] includes zero, Manski includes zero;
  n_clusters=3. Recorded as INCONCLUSIVE-power for vel (point estimate
  positive, ASP-FA diag collapses 0.373->0.015), NOT negative.
  cor exploratory: recall leg PASS, delta +0.177 [0.057,0.293], rtasp
  leg FAIL (known coronal codec-tier limit).
  Overall conjunctive lab+vel: FAIL (vel leg). B1 Stage-1 condition
  (drop confirmed real at achieved n) NOT met for vel; lab drop IS
  confirmed. No frontier training queued on this basis tonight.
- AR2D1000 PASS 22:27Z. Rescore: lab EJ 0.677, vel EJ 0.205, cor 0.525.
  Bootstrap FS0->AR2: lab PASS (0.229->0.677, delta +0.448 CI
  [0.333,0.561]; Manski s=1 includes zero at cov 0.578); vel FAIL recall
  (0.154->0.205, delta +0.051 CI [-0.139,0.225] — weaker than D1000's
  +0.154; ASP-FA diag still collapsed 0.373->0.025); cor exploratory
  delta +0.095 CI includes zero. Reading: ARx2 replay buys lab marginally
  over D1000 at velar cost; D1000 is the better-balanced arm on the big
  panel. D500 dose leg pending (running 22:28Z).
- D500 PASS 22:47Z; rescore lab EJ 0.500, vel 0.231, cor 0.494.
  Bootstrap FS0->D500: lab PASS (0.229->0.500, delta +0.271 CI
  [0.143,0.400], pt>=.40 route); vel FAIL recall (+0.077 CI includes 0).
  Dose curve (lab): FS0 .229 -> D500 .500 -> D1000 .656 -> AR2 .677.
  Vel: .154 -> .231 -> .308 -> .205 (AR2). Lab acquisition confirmed
  already at 500 steps; velar stays power-limited (3 clusters).
- AR2D1000 running from 22:06Z; PLAST trains+readouts after;
  KABIG-D500 last; D250 BLOCKED-deferred.

## Stage-0 CPU (measured earlier tonight)
- Residual PT diagnostic: G1 FAIL on margins only (primary AUC 1.000,
  Z-baseline margin 0.072<0.15; active contrast margin 0.096<0.15). Diagnostic only.
- Allocator real audit: feasible pool fails pre-registered divergence/
  repetition rules -> diagnostic-only, NOT a training candidate.
- Domain-shift decisive control: RT->RT 0.868, RT->GENflow 0.446,
  RT->GENmimi 0.511, GENmimi->GENmimi 0.527. H1 (synthetic acoustic
  realization) supported; H2 (normalization path) rejected as primary.
- Tamil donor prep: FLEURS ta_in (rev 70bb2e84, CC BY 4.0), staging-ta1
  1667 donor + 704 dev rows, retroflex census rich. Token extraction
  (REAL tier, CPU fallback) running; multiclass calibration next.
- Tamil GEN contract defect 1 (fixed): panel rows self-prompted
  (prompt==target) -> 0 admissible rows; panel rewritten with one
  independent prompt donor; stale GEN dirs moved .failed_contract1.
  Defect 2 (fixed): SCORE entry brace escaping (builder .format ate one
  level; worker KeyError WORKER_EXCEPTION before launch): all 6 SCORE
  commands re-escaped + simulated-format verified; E100 SCORE reset.
- Tamil screen donor readouts (h8, GEN tokens at frozen REAL thresholds):
  stop_voiceless intervocalic JOINT_CALIBRATED @100 (lo95 .994 BA .939
  rec .880), @250 (.998/.968/.940), @500 (1.000/.994/.991) — monotonic
  dose curve; approximant MARKING_LEVEL_MAX all saves (rec .833/.889/.889,
  codec gates pass); lateral FAIL_REAL all saves (measurer-blocked, as
  calibrated). FS0 @100 (h8): stop MARKING_LEVEL_RT_FAIL rec .350 BA .672
  (donor delta rec +0.530 BA +0.267); approximant rec .778 (delta +.056);
  lateral rec .179 delta +.152 (both FAIL_REAL, measurer-blocked).
  FS0 @250: stop rec .316 (delta +0.624; FS0 flat ~.32-.35 across saves =
  weak partial parent realization, no acquisition without donor);
  approximant FS0 reaches MARKING_LEVEL_MAX rec .639 (delta +.250);
  lateral rec .170 delta +.179 (FAIL_REAL both). FS0 @500: stop rec
  .368 (delta +0.624), approximant rec .667 (delta +0.222, FS0
  MARKING_LEVEL_RT_FAIL lo95 .776), lateral rec .098 (delta +0.357,
  FAIL_REAL both). Tamil chain 14/14 PASS (03:37Z). Final Tamil
  interpretation (500->250->100): donor JOINT_CALIBRATED stop at all
  saves with monotonic dose; acquisition deltas decisive vs FS0;
  approximant marking-capped; lateral no claim (measurer).
- Tamil codec tier COMPLETE: stop_voiceless intervocalic JOINT_CALIBRATED
  (h8 AUC-lo95 .965 BA .916; h12 .967/.922; h16 .972/.931, all codec gates
  pass); approximant codec gates pass but verdict MARKING_LEVEL_MAX
  (PROVISIONAL twin route cap); lateral FAIL both tiers. Screen queued
  after PLAST (14 entries, panel 200, builder ta_screen_entries.py).
  Note: worker multiclass copy was stale/buggy (KeyError codec on small
  cells); redeployed current Mac file (bab6bd9e) then ran clean.
- dgx2 mirror: v9 tree + surgical ledger registration applied (428
  findings, final_revision preserved); dgx2 checkout trainer still matches
  r8 pin, so PLAST9 becomes usable there only after the checkout sync
  (owner-tracked). Duplex GPU work untouched (87% util, own processes).
- PLAST first readouts ES@500 (n=100 panel): L3-S11 PER 0.0881
  [0.081,0.098] hitmax 0.01; L4-S11 PER 0.0889 [0.083,0.102] hitmax 0.00;
  real floor 0.1088. Selective (L3) matches joint (L4) on ES acquisition
  at seed 11 so far. L4-S11 DE retention PER 0.1113 [0.103,0.125]
  hitmax 0.07 (SEQDEESR r7 reference DE 0.1186 [0.110,0.132] h=0.05;
  CIs overlap, cross-revision caveat applies). L3-S11 DE PER 0.1060
  [0.098,0.122] hitmax 0.06 vs L4 0.1113. Paired per-item (n=100,
  plast_paired_delta.py): ES L3-L4 −0.0026 [−0.0119,+0.0059] (NI met);
  DE L3-L4 −0.0040 [−0.0125,+0.0052] (superiority point <−0.015 NOT met,
  CI includes 0). Seed11 verdict under adopted Neon criteria:
  noninferiority shown, superiority not shown; seed23 pending. L1-S11 ES
  PER 0.1287 [0.120,0.141]: encoder-only adaptation insufficient at 500
  steps (paired vs L4 +0.0382 [+0.0280,+0.0478], vs L3 +0.0407, CIs
  exclude 0). L1-S11 DE PER 0.0835 [0.077,0.100] hitmax 0.05: best DE
  retention (paired vs L4 −0.0256 [−0.0367,−0.0143]) but ES acquisition
  fails — plasticity tradeoff quantified (encoder-only preserves parent,
  cannot acquire). Seed23: L4 ES PER 0.089 (replicates S11 0.0889), DE
  PER 0.1202 [0.113,0.137] hitmax 0.03 (seed variance vs S11 0.1113
  ~0.009). L3-S23 ES PER 0.0922; paired L3-L4 ES +0.0056
  [−0.0027,+0.0150] (NI point met, CI-hi touches the +0.015 margin).
  PLAST CHAIN COMPLETE 30/30 PASS (00:49Z). Final matrix ES/DE PER:
  L4 0.0889/0.1113 (S11), 0.089/0.1202 (S23); L3 0.0881/0.1060,
  0.0922/0.0978; L1 0.1287/0.0835, 0.1281/0.0843 (DE paired vs L4
  −0.0256/−0.0346, CIs exclude 0; ES acquisition fails both seeds).
  L1-S23 DE delta vs L3 −0.0136 [−0.0221,−0.0052].
  L3-S23 DE PER 0.0978: paired DE delta −0.0209 [−0.0312,−0.0112]
  (point ≤−0.015 and CI-hi<0 MET at seed23; seed11 DE was −0.0040, not
  met). Under adopted Neon criteria (both seeds required): L3 ES-NI met
  both seeds, DE superiority met 1/2 seeds → adoption gates NOT fully
  met; hitmax no veto either seed. L1-S23 pending (last PLAST arm).
  Tamil perm-null PASS all cells (null mean
  0.4996–0.5002, 0/1000 exceedances; ta_permnull_v1.json): stop-cell
  JOINT_CALIBRATED wording unlocked; approximant stays marking-capped
  (PROVISIONAL twin route). Codec FA numerics (probe_codec_v1.json):
  stop twin 0.045, hull 0.0025 (h8) / 0.0 (h12), OTHER 0.004 (place
  identity gate True, other-place AUC .997); approximant twin
  0.123/0.122, hull leg None (no hull negatives for the family).
- Tamil token extraction REAL COMPLETE (CPU fallback, 67m): 84529 tokens,
  receipt COMPLETE, vocab sha d732ab24... Census RET: stop_voiceless 8913,
  lateral 6867, nasal 2606, approximant 1484.
- Tamil multiclass calibration (sentence split, gates AUC>=.90 BA>=.85
  FA_twin<=.05 FA_hull<=.10): stop_voiceless intervocalic CALIBRATED_REAL_ONLY
  at h8-h20 (AUC .995, devBA .98, twinFA .013-.022, hullFA ~0); approximant
  intervocalic CALIBRATED_REAL_ONLY (AUC .982-.986, devBA .94-.95, twinFA
  .027-.044; hull leg None — no hull tokens for this family); lateral
  intervocalic FAIL_REAL all layers (BA .71-.78, AUC .85-.89; matches
  precedent medial-REJECTED); nasal FAIL_REAL (expected-fail control);
  stop_voiced BLOCKED_NO_SOURCE. selected_layer_on_dev: h8 for both
  calibrated cells. Codec RT tier running (ta_rt_audio_capture.py, CPU,
  cap 400, checkpoint sha cdcf1bf1... = ka RT lineage verified).
- Composer LOCO audit BLOCKED (PXZS caches lack h16 vectors; scores only).
  Bilinear composer stays DROPPED. words[] artefacts absent (BLOCKED-absent).

## PLAST gate defect (found live, fixed pre-restart)
- All 6 PLAST TRAIN entries cloned from SEQDEES11R pinned
  UPB_GATE_STAGE=ANCHOR28 (trainer revision r7, Dec-17). Current checkout
  upbn files differ in encoder/schema_v3/train/objective3/acquire3 ->
  upb_guard_gate refused each in <1 min (FAILED x6, readouts BLOCKED).
  No training ran; no GPU-h burned beyond seconds.
- Fix (plast_gate_fix.py, queue backup .bak-plastgate-20261226T222927Z):
  retarget stage to VELDIST8 (registered current stage; KAEJ2AR2 PASS
  under it 2026-12-26T03:47Z) and reset 30 entries to PENDING.
  Cross-revision caveat recorded: SEQDEESR reference = r7 trainer,
  PLAST arms = VELDIST8-revision trainer; arm-vs-arm unaffected,
  L4-vs-SEQDEESR comparison crosses trainer revisions.
- KABIG-D500 (queued after PLAST) started 22:28Z in the gap; PLAST chain
  resumes after D500 PASS.
- Second refusal under VELDIST8: r8 pin also stale (encoder/schema/train
  hashes photograph e58f996; grad_probe3.py extra). Registration fix:
  trainer revision r9 + stage PLAST9 (build_ledger.py, finding S72-12
  PATCHED blocks=[]; ledger consistent 461). Wholesale deploy of the
  rebuilt ledger would break TESTS-REPO evidence (tree_digest recomputed
  79cc46fa vs deployed 64cbbf6e), so the deployed ledger was patched
  surgically (r9_register_deployed.py) preserving final_revision;
  repo<->deployed ledger divergence (deployed 427 findings) recorded as
  separate debt. Gate PLAST9 test on worker: COMPLETE. dgx2 v9/ledger
  mirror pending a safe window. PLAST-L4-S11 TRAIN RUNNING on CUDA from
  22:50Z under PLAST9/r9 (gate.txt verified).
- GEN contract violation (fail-closed, correct): PLAST GEN entries pinned
  eval rev e58f996 (encoder e01aa348) vs training-time sources 0c97d8cf ->
  CONTRACT_VIOLATION rc2, 0 audio. Fix: GEN rev retargeted to the training
  checkout b43db463 (bundle materializes on demand); 12 GEN entries
  retargeted, L4-S11 GEN/SCORE reset. Tamil builder GEN route switched to
  run.sh gen with the same alignment rule.

## Git / CI
- 08d6d66a pushed (plast readout script, Tamil probe tools+tests, reclaim
  receipt). CI run 52012404173 in progress at 21:39Z; previous two runs green.
