# Night 2026-12-27→28 LAN receipt (coordinator, dgx1 only)

Budget guard snapshot 2026-12-27T23:23Z: **230.23 / 380 GPU-h used,
149.77 remaining** (pre-night 228.153; night spend ≈2.08 GPU-h).
DGX2 untouched (Pocket Duplex). STIT pin unchanged (8b9631f).

## Deliverables (Mac, date 2026-12-27)

- `~/Downloads/UPB_listening_20261227.zip` sha256
  4e8429d0f60e635c605c974db0ee7bbcb8b1d37993fa47ca3e55b7b71eae7f52 +
  extracted `index.html`: 96 rows, 12 languages (SW/XH/YO added,
  licence-clean FLEURS/mls23clean), D3b@3000-R1 identity, QA ALL_OK,
  245 emitted players (Contents count corrected), uncalibrated
  recogniser/ASR details gated to Research/Advanced (generator fix
  40a58b50; independent review PASS-WITH-NOTES, fixes applied).
  One challenge row: xh altB prompt QC-FAIL (near-silent source,
  player excluded by design, generation still scored).
- `~/Downloads/UPB_project_overview_20261227_final.pdf` 8 pp sha256
  5f3eb4aaa73df58e44eca6b1d5c7404fc0f6680fc25a0ea31ce3f3f84c88846c
  (gallery stats refreshed 9→12 languages; pages visually checked).
  Preserved: …_final_9lang.pdf (0f2f4c52…), …_20261227.pdf (bb8b8d4a…),
  …_v3rev_final.pdf.

## Scientific verdicts (separate axes)

- **PLAST step-size screen (CONFIRMED, S74-04):** L4@250 does not
  dominate L3@500 (ES S11 0.0922>0.0881, DE S11 0.1120>0.1060, ES S23
  0.0930≈0.0922, DE S23 0.1123>0.0978). EMA-space interp (L4I PERs
  ES 0.0945/0.0966, DE 0.1049/0.1062) does not beat L3@500. L3 stays
  the adoptable arm; L4-LRA not adopted.
- **Residual-content head, free-run domain (CONFIRMED, S74-05):**
  FREECAP27 screen G1 FAIL preregistered form: best plan arm
  (EOS-tap ridge) matched AUC 0.835 = raw EOS-logit baseline
  (margin 0.0), lo95 0.724<0.75, active 0.746<0.80. Completion
  signal in free-running states is carried by the existing EOS
  tap; no separate readout lifts over it. No controller claim.
- **KAVEL ejectives (CONFIRMED scoped, S74-07):** Georgian panel,
  parent FS0 EJ lab rates 0.29–0.40 → D500 0.63/0.94/0.83,
  D1000 0.83/0.81/0.75 (seeds 11/23/47); paired bootstrap labial
  EJ deltas exclude 0 (Manski@1.0 excludes 0 only seed 23).
  Velar EJ unestablished (n=17 paired; CIs include 0; D500 point
  estimates negative on 2/3 seeds, D1000 ≥0). Overall lab+vel
  verdict: D500 1/3 PASS, D1000 3/3 PASS. Claim: labial ejective
  trait acquired economically (≤500 steps); velar ejective and
  cross-host composition NOT established.
- **Gate1 Tamil retention (BLOCKED, S74-06):** GEN failed closed
  on contract (training_source_identity NOT_RECORDED for
  SEQSTEP5A2AR-S23@500; 0 wavs). AR retention vs parent 0.2648
  remains unmeasured; no gate bypass attempted.
- **A0 Tamil/Hindi-conditioning (INCONCLUSIVE-small):** both arms
  PASS generations; SSL multiclass cells all skipped-small
  (GEN retroflex tokens below min_n per cell). Descriptive only.
- **Hindi retroflex probe v2:** extraction-3 COMPLETE (12,218
  tokens); per-cell retroflex counts below min_n=20 → cells
  skipped; pooled descriptive only. Not lockable on this donor.

## Operational incidents (recovered, evidence kept)

- Interp GEN entries completed (rc 0, 100 wavs each) but wrapper
  marked INCONCLUSIVE, blocking SCORE; scoring recovered by
  stage-retry with correct {run_dir} substitution (all rc 0).
  Root cause class: wrapper expectation vs producer status —
  pipeline finding S74-03 family, worker redeploy still owed.
- Queue keeper had expired silently at night start; restarted by
  cron after first qadd; admission verified directly.

## Addendum (second tranche, 2026-12-28 02:10 CET)

- **Internal diagnostics pack built** (CPU only, canonical generator):
  `~/Downloads/UPB_diagnostics_internal_20261227.zip` sha256
  1378a490dd0f3a3cd31da1591b9e52811cc26e5663496ea441aebadb099c57b9 —
  12 rows (10 AR from base pool + EXPVAR pvLo/pvHi pair, same target/
  reference/IPA/seed), fresh diagnostics merged. Descriptive EXPVAR
  read (n=1 pair, no claim): generated F0 median follows the prompt
  direction (pvLo 142.9 Hz vs pvHi 175.8 Hz; reference 158.4) but
  compressed; speaking rate converges (~3.25 w/s both) and pause
  counts do not transfer from prompt (1–2) toward reference (4).
- **G2b TF→free diagnostic (S74-08): FAIL.** TF-carried EOS-ridge
  matched AUC 0.639 < 0.75 (lo95 0.486) vs free-run-trained 0.835.
  Teacher-forced readouts do not carry to free-running states.
- **KAVEL v1+v2 combined (219 sentences, vel/EJ paired n=34):**
  labial EJ deltas +0.49/+0.51/+0.37 (CI exclude 0, all seeds;
  Manski@1.0 still includes 0); velar EJ deltas +0.09/+0.15/−0.06
  (CI and Manski include 0) — velar ejective remains unestablished
  at doubled n. Overall lab+vel verdict FAIL/PASS/FAIL per seed.
  Panel v2 exhausted the velar-EJ donor supply (99 new sentences).
- **Gate1 identity recovery (corrects S74-06 first reading):** the
  checkpoint identity WAS recorded (config.sources hashes). The
  violation was an eval-bundle mismatch: parent A2AR@500 trained
  with upbn/encoder e01aa348 (bundle e58f996…), donor TAMIL1@500
  with 0c97d8cf (bundle b43db463…). R2 (parent side, e58) COMPLETE
  with all contract checks PASS: AR PER 0.2798 (n=60, hit_max
  0.017, valid). Two clone defects were caught and corrected en
  route: (i) R1 kept positional rev b43db463 overriding the env;
  (ii) the original clone's checkpoint substitution silently
  failed, so the first "Gate1" measurement was the parent side —
  donor/FS0 sides re-queued as R4 with bundle b43db463 in both
  env and positional slot. R4 (donor TAMIL1@500 + FS0, bundle
  b43db463 both slots) then COMPLETED all contract checks PASS
  (60 wavs each; scoring recovered by stage-retry after the
  wrapper marked GENs INCONCLUSIVE on complete artifacts).
  **R-AR verdict (preregistered form): FAIL on the aggregate leg.**
  Median paired ΔPER (donor−parent, n=60 paired) = 0.0000 ≤ +.010
  PASS; aggregate Δ = +0.0033 (donor 0.2832 vs parent 0.2798) > 0
  FAIL; FS0 sanity median −0.0125 / aggregate −0.0097 (pool alone
  does not explain damage; if anything FS0 improves on parent).
  All arms valid, hit_max 0. Reading: no material AR degradation
  is detectable, but the conjunctive preregistered gate is not
  met, so retention is NOT claimed PASS. TAMIL1 remains
  research-only; the aggregate leg would need a larger paired
  panel to resolve ±0.003.

## NOT verified

- Human listening of new SW/XH/YO rows (no ratings invented).
- KAVEL velar cell enlarged panel (n=17); Manski@1.0 lab excludes
  zero only seed 23.
- Expressive-fidelity controlled pair (EXPVAR generated; internal
  diagnostics pack not rebuilt this night).
- E1 arm (b) TF-carried residual transfer (screen ran arm (a)
  free-run captures; G2b diagnostic not run).
- dgx2 code sync (Pocket Duplex reservation; deployment pending).
