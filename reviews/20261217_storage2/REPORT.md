# Storage inventory 2 — both DGX workers, 2026-12-17 ~23:40 UTC (read-only; NOTHING deleted or moved)

Task: safe structural cleanup plan to ≥450 GB free per worker (train-admission line 375 GB).
No worker writes were made (ssh read-only commands only; `du`/`find`/`ls`/`sha256sum`/`nice sha256sum` reads).
This subagent wrote only `reviews/20261217_storage2/` (this file, `inventory.csv`, `raw/`).
Precedent receipts honoured: `reviews/20261217_storage/RECEIPT.md` (E1-DERIVED + FROM-PEER removal, dgx→545 GB),
`RECEIPT_NIGHT6.md` (6-step smoke `.pt` deleted with hash receipt, JSON kept). Pinned staging trees
(regression v3/v6/v7/v8 SOURCES + `runs/AUDIT-EVIDENCE`) were not inventoried for removal and must not be touched.

Evidence classes: **MEASURED** = taken today by the stated command; **ESTIMATE** = du-`-h` rounded / pattern extrapolation;
**PRIOR** = measured in `reviews/20261217_storage/REPORT.md` this morning, not re-measured today (executor re-verifies).

## 0. Headline (MEASURED `df -h`, 2026-12-17 23:39–23:40 UTC)

| worker | free | filesystem | needed to 450 GB | primary sequence below reaches |
|---|---:|---|---:|---:|
| dgx | **374G** | `/dev/nvme0n1p2` 3.7T, 90% | +76 GB | **≈455 GB** (D1–D6), ≈476 GB with D7 gen wavs |
| dgx2 | **382G** | `/dev/nvme0n1p2` 3.7T, 90% | +68 GB | **≈480 GB** (G1–G3) |

Both sequences avoid: intermediates of multi-hour trainings, the peer-runtime mirror, ROLLING/REPA smokes,
HF blobs, failed-attempt dirs, and every pinned/live parent. Owner-tier reserves (§5) exist if more margin is wanted.

Queue snapshot (MEASURED today, `~/upb-runtime/queues/standalone.json`): dgx 834 entries, **no RUNNING/PENDING**
(PASS 538, BLOCKED 136, FAILED 95, INCONCLUSIVE 55, SKIPPED 10). dgx2 925 entries: **RUNNING 1**
(`SA-E1-DGX2-SEQDEREPLAY23-PV500-GEN`), PENDING 1 (its SCORE), HELD 1 (`SA-R0R5-SCORE-SMOKE-FX3B`).
Executor must re-read queues immediately before acting; statuses here are a snapshot.

## 1. Top consumers (MEASURED `du -h`; full lists in `raw/nc1_depth1_*.txt`, `raw/nc1_depth2_*.txt`)

Roots (each measured separately; note `du` suppresses overlapping args, so root totals are the reliable figures):

| root | dgx | dgx2 |
|---|---:|---:|
| `~/fable-upb-staging` | 873G | 969G |
| `~/upb-runtime/exp/nc1` | 592G | 647G |
| `~/upb-runtime/exp/prosody` | 53G | 48G |
| `~/.cache/huggingface` | 24G | 127M |

**nc1 top arms** — dgx: E1-DERIVED 38G; B3DONOR25-11/B2B-SCHED-11/B1CTRL-11 29G each (6 ckpts ×4.7G);
PTA-W2/PTA-DE/FX3 24G; then many 15G arms (3 ckpts: DEACQ-S11/S23, DEFS0-S11/S23, K0Xb, K0Xc, SEQDEESR-S11,
T3FRAGQ-S11…). dgx2: E1-DERIVED 38G; B1BAL-11 29G; PTA-FR/FX3b 24G; E1-DERIVED-moved-20261217 24G;
15G arms (ESACQ-*, ESFS0-*, FRAR1*, PTACQ-*, PTFS0-*, T3FRAGQ-S23, K0X…). 410/413 top-level nc1 dirs per worker;
arm `.pt` counts per worker in `raw/nc1_pt_counts_{dgx,dgx2}.txt` (dgx: 28×1pt, 14×2pt, 8×3pt, 3×5pt, 3×6pt;
dgx2: 35×1pt, 12×2pt, 14×3pt, 2×5pt, 1×6pt — 1pt arms are mostly legit final-only continuations, §3a).

**staging top** — dgx: `regression/upb_native_r9` 764G (of which `runs/` 735G: RNG-AUDIT-HYBRID-V3-Y 45G,
RNG-AUDIT-HYBRID-V3 40G, W2-HYBRID 37G, W2-ATOMIC 37G, ROLLING-SMOKE 36G, W3R-REPA/W1-REPRO/W1-DROPFBM 31G,
W2T-FLAT/W2-HYBRID-P2 26G, REPA-SMOKE{,2} 15G, `_moved_aside` 13G (protected by name), R10/ACQ finals 11–13G);
`data/` 30G; `gap_cycle_20261211` 17G; `regression/upb_native` 16G; `checkpoints/` 14G.
dgx2: `regression/upb_native_r9` 675G (`runs/` 675G: FROM-PEER 43G, RNG-AUDIT-FLAT-V2 40G, W2-SHUF 37G,
W2-FLAT 36G, ROLLING-SMOKE 36G, W3R-ZERO/W3R-SHUF/W1-DROP 31G, RNG-AUDIT-FLAT-V2-Y 30G, `_moved_aside` 28G,
W2B-FLAT 27G…); `regression/g2p_microtrain` 61G; `gap_cycle_20261211/runs` 59G (PARENT originals — KEEP);
`run/` 26G; `regression/g2p_mit_relabel` 23G; `weekend2_dgx2` 18G. All staging parents/audit runs: **KEEP** (§5).

**prosody top** — both: one `A*-full-3870183/train` 40G + one `A*-smoke-506c7da/train` 7.1G (dgx: A0-full/A0-smoke;
dgx2: A1-full/A1-smoke); everything else ≤181M. **hf-cache** — dgx: hub/blobs 22G du (exact in §3 reserve);
dgx2: negligible (127M).

## 2. What changed since this morning's cleanup (PRIOR receipt vs today MEASURED)

The Dec-17 morning execution deleted dgx's 14 old E1 `.pt` and 24/25 FROM-PEER dirs (dgx 368→545G).
Since then ~171 GB (dgx) / ~145 GB (dgx2) of new trainings/gens landed. **E1-DERIVED has refilled on both
workers with new derived files** (dgx: 4 SWAP transplants + 4 EOS-head D1REFITs, Dec-17 14:54–19:07;
dgx2: PT50-D1REFIT added). dgx2's FROM-PEER R10 copies and nc1 peer copies were left in place this morning
("optional") and are needed now. Release-staging duplicates and `PEER-W2-FLAT` (prior verified, not taken)
are still present on dgx.

## 3. Candidate classes

### (a) Cross-worker checkpoint duplicates — 6/6 hash pairs MEASURED equal today

Executor verification used here: `nice -n 19 ionice -c3 sha256sum` on copy and origin (4.7 GiB files).

| # | copy | origin | sha256 (both) |
|---|---|---|---|
| 1 | dgx2 `runs/FROM-PEER/R10-FLAT-CONS/checkpoint_000500.pt` | dgx same arm `train/` | `e3b6fc19f13b…` |
| 2 | dgx2 `runs/FROM-PEER/R10-HYBRID-XZ/checkpoint_001000.pt` | dgx same arm `train/` | `83692833380c…` |
| 3 | dgx2 `nc1/B3DONOR25-11/train/checkpoint_002000.pt` | dgx origin arm | `9a154a10…` (= prior report) |
| 4 | dgx2 `nc1/DEACQ-S11/train/checkpoint_000500.pt` | dgx origin arm | `540bfcdb…` (= SWAP-ENC base sha) |
| 5 | dgx `nc1/ESACQ-S11/train/checkpoint_000500.pt` | dgx2 origin arm | `76c4e9ab…` |
| 6 | dgx2 `nc1/B1CTRL-11/train/checkpoint_002000.pt` | dgx origin arm | `94087b2e…` |

Class sizes (pattern = subset-copy arm on the non-origin worker; origins verified present by `ls` MEASURED):
dgx2 copies of dgx arms: FROM-PEER R10×7 ≈32.7 GiB (5 dirs not hashed today — conditional), B3DONOR25-11 copy
14.03 GiB (all 3 PRIOR-verified + #3 today), B1CTRL-11 copy 4.68 (#6), DEACQ-S11 copy 4.68 (#4),
DEACQ-S23 copy 4.68 (pattern, unhashed). dgx copies of dgx2 arms: ESACQ-S11 4.68 (#5), FRAR1R-S11 4.68
(pattern, unhashed), SEQDIST-S11 4.68 (both workers hold exactly 1pt; direction unproven — hash before any action).
Reverse-direction arms (PFZS*/PXZS*/PYZS*, A2/AB6/B/K0* on dgx2, gen-only mirrors on dgx) are **dgx2-originals — KEEP**;
only their dgx gen mirrors fall in class (b).

Exclusions (MEASURED queue scans today): dgx `FROM-PEER/R10-HYBRID-XZS-S3` (only remaining dgx FROM-PEER dir,
4.7G) is named by 12 BLOCKED entries `SA-m1a-04…08` — **KEEP**. dgx2 `FROM-PEER/W2-HYBRID` + `W2-HYBRID-P2` and
`nc1/FROM-PEER/{A,R10-HYBRID-XZS}` — pinned anchors, W2-HYBRID named by BLOCKED `SA-nc1-MERGE050-DERIVE{,-r1}` — **KEEP**.

### (b) Gen wav audio — MEASURED totals; eligibility subset is an ESTIMATE

`find nc1 -name '*.wav' -printf '%s'` totals: dgx **90,454 files / 26.13 GiB**, dgx2 **51,182 / 14.83 GiB**.
Gen dirs (`gen*/`, depth2 du): dgx 573 dirs ≈25.9 GiB, dgx2 353 ≈14.3 GiB. Every sampled gen dir retains
`results.json`, `eval_manifest.jsonl`, `eos_traces.jsonl`, `standalone_provenance.txt` beside `wav/`.
Recognition linkage: `recognition.json` usually lives in a sibling `<arm>_preserve/` dir (508K-class JSONs,
MEASURED sample AB6n), not in the gen dir (only 3/573 dgx, 0/353 dgx2 in-dir). Arms with a preserve-recognition:
dgx 248 arms → gen ≈**22.0 GiB du (ESTIMATE, wav-only slightly less)**; dgx2 109 arms → ≈**5.5 GiB**.
Remaining gen (dgx ≈3.8, dgx2 ≈8.8 GiB) has no proven recognition linkage — owner tier.
Caveat: regeneration = re-run generation from the retained checkpoint (seed in filename); bit-identical
determinism is **not proven** — the retained recognition numbers remain the evidence either way.
Prior report classed all generations KEEP; this plan only proposes the preserve-recognition subset, coordinator's call.

### (c) Smoke/test checkpoints

Night-6 precedent (6-step `.pt` deleted, hash receipt, all JSON kept). Remaining smoke payloads:
prosody `A0-smoke-506c7da` (dgx) / `A1-smoke-506c7da` (dgx2) train = ckpt0 (2.4G) + ckpt10 (4.7G) = 7.1G each,
10-step, queue refs PASS-only (MEASURED). `r9/runs/ROLLING-SMOKE` (36G both workers; `straight/train` holds
`checkpoint_000006.pt`, 6-step — exact night-6 class; subdirs first 12G/resumed 9.4G/straight{,2} 7.1G) and
REPA-SMOKE / REPA-SMOKE2 aligned+shuffled (15G dgx, 15G dgx2 for SMOKE2) were classed regenerable Dec-10
but **deliberately kept whole Dec-12** → AMBIGUOUS owner tier (§5), not in the primary sequences.
nc1 `_smoke/` dirs are ~1G/worker of small JSON records — keep. The three Dec-17 22:24 smoke deletions already executed.

### (d) Intermediate checkpoints in multi-pt arms — listed, NOT proposed (owner tier)

Arms ≥3pt (MEASURED listings, `raw/nc1_pt_counts_*.txt`): dgx B1CTRL-11, B2B-SCHED-11, B3DONOR25-11 (6pt: 100/250/500/1k/2k/4k),
FX3, PTA-W2, PTA-DE (5pt), DEACQ-S11/S23, DEFS0-S11/S23, SEQDEESR-S11, T3FRAGQ-S11, K0Xb, K0Xc (3pt);
dgx2 B1BAL-11 (6pt), FX3b, PTA-FR (5pt), ESACQ-S11/S23, ESFS0-S11/S23, DEAR2-S11, DEAR2R-S23, FRAR1-S23,
FRAR1R-S11, PTACQ-S11/S23, PTFS0-S11/S23, T3FRAGQ-S23, K0X (3pt).
Honest regeneration cost: retrain the whole arm from its parent — B-arms ≈15 min GPU to step 1000, ≈1 h to 4000
(train-timestamp evidence); SEQ/500-step arms minutes. Bit-identity of a retrain is unproven, and several
intermediates are cited E1 bases (B3DONOR25-11 500+2000, B1CTRL-11 2000, DEACQ-S11 500, SEQDEESR-S11 500 — all KEEP).
Prosody A0-full/A1-full non-final steps (0/250/500/1k/2k/4k/6k + rolling ≈30G/worker; step-8000 published):
regeneration = full G1 training, multi-hour → **must not be proposed**. None of (d) is in the primary sequences.

### (e) E1-DERIVED grafts — REGENERABLE, verified today

dgx `nc1/E1-DERIVED` = 8 new `.pt` (MEASURED bytes; total **40,170,189,372 B = 37.41 GiB**): SWAP-ENC/FLOW/L017/L1823OTH
(transplant receipts; base DEACQ-S11@500 + donor SEQDEESR-S11@500 etc. exist on dgx 4/4, `script_sha256 536544bc…`
matches the prior-verified tool) + B3500-D1REFIT{,2}/DE50-D1REFIT/T3C2-D1REFIT `checkpoint_000500.pt`
(`derivation.json` schema `upb-eos-head-derivation/2`: source ckpt + `EOSDUMP-*/fit*/head_refit.pt` (6.2K) both
exist on dgx 4/4; EQ-head replacement only, `status COMPLETE`). Equality/provenance docs are the receipt JSONs —
keep them, delete `.pt` only. Rebuild = transplant/EOS-head-apply commands in receipts (CPU, minutes; not re-run).
dgx2 `E1-DERIVED` = 8 `.pt` (**40,170,132,332 B = 37.41 GiB**): B3500S23_W2bb×2, BBI-{A25,A50,A75,A100}-S23 blends,
CTRL2k_W2cpe, PT50-D1REFIT (source PTACQ-S11@500 + head exist). Programmatic check today: base+donor inputs exist
on dgx2 for all 7 receipted files (donor = `FROM-PEER/W2-HYBRID` for six — keep that dir).
dgx2 `E1-DERIVED-moved-20261217` = 5 `.pt` (**25,106,298,857 B = 23.38 GiB**), receipts present, inputs on dgx
(prior-verified present; local `exists()` false for dgx paths as expected) — buffer tier.
Queue refs to E1-DERIVED today: PASS/INCONCLUSIVE only on both workers (MEASURED); BLOCKED `SWAP-` entries
reference prosody prompt-swap jobs, not these `.pt` paths (MEASURED snippet scan).

### (f) Failed-attempt dirs — negligible space, keep as evidence

nc1 `*.failed*` dirs are 20–100K each (MEASURED) including tonight's `SEQREP-S23C.failed-20261217T2224Z`
(disk-gate refusal evidence). Staging `gap_cycle_20261211.failed_rev*` = 9.4G + 4.7G on dgx (MEASURED du):
failed attempts are protected evidence (`docs/storage.md`, prior report) → AMBIGUOUS owner tier, not proposed.

## 4. Ranked plan to ≥450 GB (expected GiB freed; executor re-verifies before each step)

### dgx (374G → target 450G): D1–D6 ≈ +81 GiB → ≈455G; +D7 → ≈476G

| step | action (exact paths in inventory.csv) | GiB | risk / regen cost |
|---|---|---:|---|
| D1 | rm 8 E1-DERIVED `.pt` (4 SWAP + 4 D1REFIT), keep all receipt JSONs | 37.41 MEASURED | CPU rebuild minutes from on-worker inputs |
| D2 | rm `runs/PEER-W2-FLAT/train/checkpoint_008000.pt` after re-hash vs `W2-FLAT` origin | ~4.7 PRIOR-verified | none (origin + registry pin) |
| D3 | rm 4 preview.2 staging dirs (rc1/rev1/rev2/plain; keep rev3 + g11), docs preserved aside | ~9.4 PRIOR-verified | safetensors identical across stagings (prior hashes) |
| D4 | rm 5 stage/readout-src exports (NOT `cleanenv.*`) | ~8.0 du | `git archive` at pinned commits; zero queue refs today |
| D5 | rm A0-smoke 2 `.pt` (hash receipt; JSON kept) | 7.1 du | 10-step smoke, rerun ~2 min GPU |
| D6 | rm dgx nc1 copies: ESACQ-S11@500 (verified), FRAR1R-S11@500 + SEQDIST-S11@500 (hash first) | ~14.0 | none if hash-equal (origins on dgx2) |
| D7 (buffer) | rm `gen_*/wav` for the 248 preserve-recognition arms (per-arm check) | ~22.0 ESTIMATE | re-gen minutes GPU; determinism unproven (§3b) |

### dgx2 (382G → target 450G): G1–G3 ≈ +98 GiB → ≈480G (stop there; buffers listed after)

| step | action | GiB | risk / regen cost |
|---|---|---:|---|
| G1 | rm 7 FROM-PEER R10 dirs (CONS + HYBRID-XZ verified today; other 5 hash-vs-dgx-origin first) | 32.7 (2 verified pairs today) | none if hash-equal; no fetch.json in R10 dirs — executor hashes both sides, preserves sidecar json |
| G2 | rm 8 E1-DERIVED `.pt`, keep receipts (keep FROM-PEER/W2-HYBRID donor) | 37.41 MEASURED | CPU rebuild minutes from on-worker inputs |
| G3 | rm nc1 copies: B3DONOR25-11 copy 3×`.pt` (14.03, verified), B1CTRL-11@2000 (verified), DEACQ-S11@500 (verified), DEACQ-S23@500 (hash first) | ~28.1 | none if hash-equal; note ordering vs G2/moved-set (below) |

Buffers if more margin wanted (in order): dgx2 E1-moved 5 `.pt` 23.38 (cross-worker regen) → ~503G;
dgx2 A1-smoke 7.1 → ~510G; dgx2 gen subset ~5.5 → ~516G. **Ordering note:** deleting the dgx2 B3DONOR25-11
copy (G3) removes local inputs for regenerating the moved set — take G3 only if the moved set is kept as-is
or deleted first/as buffer-G4; dgx origins remain regardless.
Live-queue caution: dgx2 RUNNING `SA-E1-DGX2-SEQDEREPLAY23-PV500-GEN` — touch no SEQ* arm; re-read queue per step.

### One-command-per-step execution sketch (FOR COORDINATOR APPROVAL — not executed)

Pre-step (both workers, once): `ssh <h> 'date -u; df -h ~; python3 -c "<queue status Counter + ref scan>"'`
and create `~/upb-runtime/storage-cleanup-20261217b/` (on-worker receipt dir; worker write happens only at execution).

- D1: `ssh dgx 'cd ~/upb-runtime/exp/nc1/E1-DERIVED && sha256sum SWAP-ENC.pt SWAP-FLOW.pt SWAP-L017.pt SWAP-L1823OTH.pt B3500-D1REFIT/checkpoint_000500.pt B3500-D1REFIT2/checkpoint_000500.pt DE50-D1REFIT/checkpoint_000500.pt T3C2-D1REFIT/checkpoint_000500.pt > ~/upb-runtime/storage-cleanup-20261217b/d1_hashes.txt && rm SWAP-ENC.pt SWAP-FLOW.pt SWAP-L017.pt SWAP-L1823OTH.pt B3500-D1REFIT/checkpoint_000500.pt B3500-D1REFIT2/checkpoint_000500.pt DE50-D1REFIT/checkpoint_000500.pt T3C2-D1REFIT/checkpoint_000500.pt'`
- D2: `ssh dgx 'sha256sum ~/fable-upb-staging/regression/upb_native_r9/runs/PEER-W2-FLAT/train/checkpoint_008000.pt ~/fable-upb-staging/regression/upb_native_r9/runs/W2-FLAT/train/checkpoint_008000.pt'` (compare, then `rm` first file only)
- D3: `ssh dgx 'for d in v0.2.0-preview.2-rc1-staging-20261215 v0.2.0-preview.2-rev1-staging-20261215 v0.2.0-preview.2-rev2-staging-20261215 v0.2.0-preview.2-staging-20261215; do sha256sum ~/upb-runtime/releases/$d/candidate/model.safetensors; cp ~/upb-runtime/releases/$d/candidate/{RELEASE.json,README.md} ~/upb-runtime/storage-cleanup-20261217b/$d/ 2>/dev/null || mkdir -p ~/upb-runtime/storage-cleanup-20261217b/$d && cp ~/upb-runtime/releases/$d/candidate/{RELEASE.json,README.md} ~/upb-runtime/storage-cleanup-20261217b/$d/; rm -rf ~/upb-runtime/releases/$d; done'`
- D4: `ssh dgx 'rm -rf ~/upb-runtime/releases/stage-src.3c79df1 ~/upb-runtime/releases/stage-src.9e350a6 ~/upb-runtime/releases/stage-src.eb5df98 ~/upb-runtime/stage-src-f0153ee ~/upb-runtime/readout-src.d198c02'`
- D5: `ssh dgx 'sha256sum ~/upb-runtime/exp/prosody/A0-smoke-506c7da/train/checkpoint_000000.pt ~/upb-runtime/exp/prosody/A0-smoke-506c7da/train/checkpoint_000010.pt > ~/upb-runtime/storage-cleanup-20261217b/d5_hashes.txt && rm ~/upb-runtime/exp/prosody/A0-smoke-506c7da/train/checkpoint_000000.pt ~/upb-runtime/exp/prosody/A0-smoke-506c7da/train/checkpoint_000010.pt'`
- D6: `ssh dgx 'sha256sum ~/upb-runtime/exp/nc1/FRAR1R-S11/train/checkpoint_000500.pt ~/upb-runtime/exp/nc1/SEQDIST-S11/train/checkpoint_000500.pt'` + dgx2 counterparts (compare; then `rm` the three dgx `.pt`)
- D7: `ssh dgx 'while read a; do test -f ~/upb-runtime/exp/nc1/$a/*_preserve/recognition.json && rm -rf ~/upb-runtime/exp/nc1/$a/gen_*/wav; done < <(comm -12 <(ls ~/upb-runtime/exp/nc1) <(ls ~/upb-runtime/exp/nc1))'` — sketch only: coordinator must generate the explicit 248-arm list first (from `raw/recognition_dirs_dgx.txt` arms ∩ gen-bearing arms), dry-run it, and confirm `results.json` retention per dir.
- G1: `ssh dgx2 'nice -n 19 ionice -c3 sha256sum ~/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-CONS-CTL/checkpoint_000500.pt ~/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-A4K-ANC/checkpoint_001000.pt ~/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-A4K-S2/checkpoint_001000.pt ~/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-FLAT-S-NOSPK/checkpoint_001000.pt ~/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/R10-HYBRID-A4K/checkpoint_001000.pt'` + dgx origins (compare all; then `rm -rf` the 7 R10 dirs after copying each `checkpoint_*.json` sidecar to the cleanup dir)
- G2: `ssh dgx2 'cd ~/upb-runtime/exp/nc1/E1-DERIVED && sha256sum *.pt PT50-D1REFIT/checkpoint_000500.pt > ~/upb-runtime/storage-cleanup-20261217b/g2_hashes.txt && rm *.pt PT50-D1REFIT/checkpoint_000500.pt'` (glob is safe here only after listing shows exactly the 8 intended files)
- G3: `ssh dgx2 'sha256sum ~/upb-runtime/exp/nc1/DEACQ-S23/train/checkpoint_000500.pt'` + dgx origin (compare; then `rm ~/upb-runtime/exp/nc1/B3DONOR25-11/train/checkpoint_*.pt ~/upb-runtime/exp/nc1/B1CTRL-11/train/checkpoint_002000.pt ~/upb-runtime/exp/nc1/DEACQ-S11/train/checkpoint_000500.pt ~/upb-runtime/exp/nc1/DEACQ-S23/train/checkpoint_000500.pt'`)

After each step: `df -h ~` on that worker; stop when ≥450G confirmed with margin; write a dated receipt
(next to `RECEIPT_NIGHT6.md` pattern, listing every removed path + hash).

## 5. Owner-tier reserves (NOT in primary sequence; need explicit owner/coordinator decision)

- **Peer-runtime mirror (dgx, 337.5 GiB PRIOR):** Dec-12 full compare FAILED (13 WAV header-byte diffs, 9 dgx-only
  tmp files) → not a verified copy; sits in the protected evacuation archive. Largest single lever if ever wanted.
- **ROLLING-SMOKE + REPA-SMOKE{,2}** (dgx 66G, dgx2 51G): smoke-class but kept whole Dec-12 by decision.
- **Intermediates (d)** and **prosody non-final steps** (~30G/worker): regen = retrain; prosody = multi-hour (do not propose without owner GO).
- **HF blobs dgx** 21.59 GiB exact bytes (MEASURED `du -sb` 23,181,685,826 B, 433 files): hardlink caveat with
  `foundation/english24l` (PRIOR) — deleting a name may free 0; needed-repos undetermined.
- **Gen wavs without preserve-recognition** (dgx ~3.8G, dgx2 ~8.8G ESTIMATE) and **failed stagings** (dgx 14.1G).
- **Unclassified / cannot classify confidently (leave for owner):** `SEQDIST-S11` copy direction on dgx;
  gen-dir determinism (bit-identical regen unproven); `_moved_aside` contents (13G dgx / 28G dgx2, protected by name);
  `regression/{g2p_microtrain 61G dgx2, g2p_mit_relabel 23G, voice_inv, weekend*, power_x, cumulative3}` and
  `~/fable-upb-staging/{run/, weekend/, preserved_tmp_evidence_20261210/}` — old campaign trees whose current
  owners/refs this inventory did not determine (not UPB-nc1/prosody scope); `upb-remote-evacuation-20261129`
  dgx1/dgx2 canonical trees (KEEP, protected). If a future sequence needs >500G, these are the next questions, in that order.

## 6. Explicitly NOT verified

1. Hashes not taken today: dgx2 FROM-PEER R10 remaining 5 files + CONS-CTL, dgx FRAR1R-S11/SEQDIST-S11 copies,
   dgx2 DEACQ-S23 copy, dgx PEER-W2-FLAT + preview.2 safetensors (PRIOR this morning), dgx2 E1-moved dgx-side inputs
   (PRIOR). All are executor-verify-before-rm items above.
2. E1 rebuilds not executed (inputs + receipts + script hashes verified only; would write to workers).
3. Gen-wav subset sizes are du-`-h` ESTIMATEs; per-arm recognition linkage beyond preserve-dir presence not audited;
   generation determinism unproven. Total wav bytes/counts are MEASURED.
4. Intermediates: which steps are cited by evaluations/listening packs checked only at arm level (E1 bases named);
   per-file dependency manifest not built. Retrain bit-identity unproven.
5. Queue snapshot is instantaneous (dgx2 RUNNING gen at audit); re-read before acting. Queue-ref scans were
   string matches on the JSON, not a dependency-graph proof.
6. Trees outside the four tasked roots (evacuation archives, frankenstein-lab, mynah-s2s, disk/, other-project
   trees) not inventoried today; PRIOR totals only where cited. Staging pinned trees (v3/v6/v7/v8 SOURCES,
   AUDIT-EVIDENCE) deliberately untouched and unmeasured for removal.
7. `df` free figures are at 23:39–23:40 UTC; both workers were actively writing (dgx2 RUNNING).

## 7. Commands used (all read-only; workers) + raw outputs

Local: `inventory.csv` built from the tables above; `raw/nc1_depth1_{dgx,dgx2}.txt` (410/413 lines),
`raw/nc1_depth2_{dgx,dgx2}.txt` (1773/1528 lines), `raw/nc1_pt_counts_{dgx,dgx2}.txt`,
`raw/recognition_dirs_{dgx,dgx2}.txt` (270/109 lines) — all captured via `ssh … > raw/…` on the Mac.
Workers (bounded with `timeout`): `date -u; df -h ~`; `du -sh <roots>`; `du -h --max-depth=1|2 <tree> | sort -hr`;
`find <nc1> -name '*.wav' -printf '%s\n' | awk sum/count`; `find -maxdepth 3 -name recognition.json -printf '%h\n'`;
`find E1-DERIVED -name '*.pt' -printf '%s %p\n'`; receipt-input existence via inline `python3` (read-only);
queue Counter + ref scans via inline `python3` on `~/upb-runtime/queues/standalone.json`;
`ls`/`cat` on E1 receipts, derivations, FROM-PEER dirs, smoke/prosody train dirs;
`nice -n 19 ionice -c3 sha256sum` on the 12 files of the 6 pairs in §3a.
No `rm`, no `mv`, no worker-side file creation, no checkpoint loads at any point.
