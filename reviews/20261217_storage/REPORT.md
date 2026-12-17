# Storage inventory — both DGX workers, 2026-12-17 (read-only; nothing deleted or moved)

Owner authorisation context (tasking, 2026-12-17): selective cleanup to reach ≥450–500 GB free per DGX
(train gate needs >375 GB free). Deletions allowed only for (a) verified duplicates covered by a verified
backup manifest, or (b) regenerable derived artifacts whose inputs + exact procedure exist.
Ambiguous → keep-list. This subagent created only this file; no worker writes, no deletions, no moves,
no checkpoint was loaded (hashes only).

Classes: `DELETE-VERIFIED-DUPLICATE` · `REGENERABLE` · `MOVE-CANDIDATE` · `KEEP` · `AMBIGUOUS`.
Sizes are GiB (bytes/2³⁰) from `du -sb` where exact arithmetic matters, else `du -h` (GiB).
"Conditional" = the executor must run the stated full-hash verification immediately before removal;
any mismatch drops that item to KEEP. Spot-checks are labelled with their count — they are not a
substitute for the full pass.

## 0. Headline

| worker | host | filesystem | free at audit (2026-12-17 ~06:08 UTC) | ≥470 GB? |
|---|---|---|---:|---|
| dgx | spark-950f | 3755G, 3350G used | **368G** | **no — needs +102 GiB** |
| dgx2 | edgexpert-944a | 3754G, 3190G used | **527G** | yes |

Both filesystems already had the ext4 root reserve lowered 5 %→1 % on 2026-12-12
(`reviews/20261212_storage/operations/op1_root_reserve_machine*.json`; verified today with
`sudo tune2fs -l`: 1,000,120,145 blocks, 10,001,201 reserved on dgx; same ratio on dgx2).
That lever is spent; nothing further is available there.

Queue state at audit (read-only parse of `~/upb-runtime/queues/standalone.json`):
dgx — 670 entries: PASS 437, BLOCKED 107, FAILED 87, INCONCLUSIVE 29, SKIPPED 10; **no RUNNING/PENDING**.
dgx2 — 820 entries: PASS 570, BLOCKED 113, FAILED 88, INCONCLUSIVE 26, **PENDING 19, HELD 1, RUNNING 1**
(`SA-E1-DGX2-FR7211-TRAIN` RUNNING, plus PENDING train/gen/score chains for FR7211/FR7223/DE3H23/DE3H11,
all referencing `runs/FROM-PEER/W2-HYBRID`). An executor must re-read both queues immediately before
any removal; statuses above are a snapshot, not a standing clearance.

## 1. Task 1 — local recovery: what backup manifests actually exist

**No external volume is mounted on the development Mac** (`ls /Volumes/` shows only the
`Macintosh HD -> /` symlink; `mount` shows no external data volume). No `*evacuation*` tree exists
anywhere under `~` to depth 4. There is therefore **no externally-held backup accessible from here**,
and every class-(a) item below that would need one is downgraded as stated.

What does exist:

| where | what | coverage / hashes |
|---|---|---|
| `~/research-provenance-20261206/` on the Mac (2.0M) | `BACKUP_STATUS.md`, `DGX_SOURCE_BACKUP_STATUS.md`, `SHA256SUMS` (sha256 `0b9f0830…90d0`), `AUDIT_FINAL_SHA256SUMS` (`f4b5dabc…d47`), `TRAINING_RUNS_DGX{1,2}.csv`, `HISTORICAL_CHECKPOINTS.csv`, `PUBLIC_MODEL_HASH_MATCHES.csv`, genealogy/timeline docs | Indexes and manifests only. `source-backups/` on the Mac is **empty** — the archives live on dgx1 (next row). |
| `~/research-provenance-20261206/source-backups/` **on dgx1** (140M, seen today) | 10 Phase-2 archives + `mac/` dir: `dgx{1,2}-upb-remote-source.tar.gz` (738ebad4… / a717aa26…), `dgx{1,2}-source-baselines.tar.gz` (7e156a52… / 5334a0b3…), `dgx{1,2}-run-metadata.tar.gz` (2f2b17e8… / cfe27f0f…), `historical-pocket-tts-trainer-source.tar.gz` (1188e613…), `mixed-trainer-config-manifest-evidence{,-dgx2}.tar.gz` (a162df8f… / d18347b8…), `early-multilingual-stage-evidence.tar.gz` (ccd45704…); Mac archive `mac-sources-research.tar.gz` (6b2fe878…, 267,294,720 B) | **Explicitly excludes** datasets, WAVs, Mimi latents, HF caches, model weights, training checkpoints, full runtime trees (`BACKUP_STATUS.md`). Source/metadata only — it authorises deleting no checkpoint. |
| `~/research-provenance-20261207-final-docs.tar.gz` (535K) | final-docs tarball + sidecar | sha256 `512c909d…77e6a`, matches its `.sha256` sidecar today. Docs only. |
| `~/upb-release-20261202/` (115M) | listening-pack ZIPs, report PDF, `release/upb_SHA256SUMS` + manifests | Published-artifact copies, not checkpoints. |
| Repo (`docs/storage.md`, `reviews/20261210_storage_audit/`, `reviews/20261212_storage/`) | storage policy, Dec-10 full audit, Dec-12 lifecycle manifests/compares and the executed Dec-12 cleanups (see §5) | The operative "backup manifest" evidence for duplicates is **on-worker**: `~/storage_audit_20261212/manifest_m1_shared_peer-runtime.json` (sha256 `a8ad8b8a…c1c99f2f69cc1`) and `manifest_m2_dgx2.from_m2.json` (`1cd722a2…836197a1`) on dgx, with `compare_*.json` + `differing_13.txt`. |
| `docs/RECOVERY_CHECKPOINTS.md` | rolling-recovery trainer design (13 Dec) | **Not** a backup inventory — trainer checkpoint-resume proposal, unrelated to off-machine backups. |
| `reviews/20261205_consolidation/DISK_AUDIT_20261205.md` | Dec-05 disk audit | Historical candidate list (incl. a DGX2 `frankenstein-lab/trash-*` set, 422,100,955,136 B then). Today neither worker has any top-level `trash-*` under `~/frankenstein-lab/` (verified by `ls | grep -i trash`: empty on both). |

Conclusion for task rule (a): **no verified external/on-worker backup manifest covers checkpoints or
weights.** The only verified-duplicate evidence available is (i) the Dec-12 on-worker full-hash compare
of the peer mirror (§3, item D-AMB) and (ii) per-copy `fetch.json` sha256 records plus today's spot
full-hashes (§2). Everything else that looks like a duplicate stays AMBIGUOUS until the executor hashes it.

## 2. Per-worker inventory

Home totals today (`du -h --max-depth=1 ~`): dgx 3.2T — `fable-upb-staging` 985G, `upb-runtime` 598G,
`upb-remote-evacuation-20261129` 593G, `frankenstein-lab` 525G, `mynah-s2s` 215G, `disk` 153G, `itsnap` 34G,
`.cache` 27G. dgx2 3.1T — `fable-upb-staging` 969G, `frankenstein-lab` 719G, `upb-runtime` 553G,
`upb-remote-evacuation-20261129` 350G, `disk` 188G, `mynah-s2s` 167G. (`mynah-s2s`, `disk/`, `itsnap`,
`qwen-ft`, `omni*` are other projects' trees — out of UPB cleanup scope, listed as AMBIGUOUS/owner-only.)

### 2.1 dgx (`spark-950f`, 368G free)

| path (under `~`) | GiB | class | evidence |
|---|---:|---|---|
| `upb-runtime/exp/nc1/E1-DERIVED/*.pt` (14 files) | 65.5 (70,298,608,108 B) | **REGENERABLE** | Each file has a `.transplant.json` receipt (base path+sha256, donor path+sha256, patterns, `script_sha256 536544bc…`). All 14 base+donor inputs **exist today on dgx** (checked programmatically). Repo tool `experiments/prosody/derive_transplant.py` sha256 today = `536544bc1d43…` — exact match with every receipt. Reads already consumed: `reviews/20261215_research/E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md`; Night-2 receipt already calls this family "regenerable derived checkpoints". Delete `.pt`, keep the JSON receipts. |
| `fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/` (25 dirs × ~4.7G) | 116.9 total; **112.2 eligible** (125,537,334,782 − 5,021,331,003 B) | **DELETE-VERIFIED-DUPLICATE (conditional)** | Cross-machine copies fetched from dgx2; every dir carries `fetch.json` with the source sha256 (25/25 present today). Originals on dgx2 verified present for **25/25** (`runs/<ARM>/train/` ×23, `gap_cycle_20261211/runs/PARENT/` ×2: W2-REL1/2). **Full-hash spot-checks today: 4/4 pairs equal** — R10-FLAT-XS (`cea3282f…`), W2-SHUF (`b379c826…`), W2-REL1 (`b4f8098f…`), and reverse R10-FLAT-A4K-S2 (dgx2 copy = dgx original, `3e38e21c…`). **Not yet hashed: the other 21 files.** Executor must hash each `.pt` and compare to its `fetch.json` sha256 (and the dgx2 original) before removal; preserve `fetch.json`+sha256 in the removal manifest. **Exclusion:** `R10-HYBRID-XZS-S3` (5,021,331,003 B) is named by 12 BLOCKED (unfinished) dgx queue entries (`SA-m1a-04…08` chains) → KEEP until those entries are terminal. All other live references are PASS (historical). |
| `…/runs/PEER-W2-FLAT/train/checkpoint_008000.pt` | 4.9 (5,306,057,744 B incl. small eval dirs) | **DELETE-VERIFIED-DUPLICATE** | Full sha256 today = `43d28723…9c26`, identical to `runs/W2-FLAT/train/checkpoint_008000.pt` and to the registry pin (`docs/MODEL_REGISTRY.md`). Also proven Dec-10 (audit row 2). Delete the `.pt` only. |
| `upb-runtime/releases/v0.2.0-preview.2-{rc1,rev1,rev2}-staging-20261215`, `…-staging-20261215` (4 dirs) | 9.4 (10,140,777,414 B) | **DELETE-VERIFIED-DUPLICATE (conditional, weights)** | A0 `candidate/model.safetensors` sha256 `213c5def…ca0a` **identical in all five** preview.2 stagings (hashed today) and A1 variant `91ac6428…` identical in rc1/rev3/g11 (hashed today; rev1/rev2/staging A1 not separately hashed). rev3 is the published revision (HF, `reviews/20261215_research/RELEASE_A0_A1_PUBLICATION_20261215.md`). Whole-dir deletion also removes per-rev docs (`RELEASE.json`/`README.md`, small) — diff/preserve those first, or delete the two safetensors per dir (~2.4G each) and keep docs. Keep `…-rev3-staging-20261215` (one local published copy) and `g11-staging-20261215` (G1.1 staging, remote-verified). |
| `upb-runtime/releases/stage-src.{3c79df1,9e350a6,eb5df98}` + `stage-src-f0153ee`, `readout-src.d198c02` | ~7.9 | **REGENERABLE** (optional) | `git archive` exports of this repo at pinned commits (procedure in `docs/PINS.md`); regenerable byte-for-byte from git. Check no live entry points at the specific export before removal. |
| `upb-runtime/exp/nc1/<training arms>` — FX3 24G, B3DONOR25-11 29G, B1CTRL-11 29G, B2B-SCHED-11 29G, K0Xc/K0Xb/DEFS0-*/DEACQ-* ×15G, T3FRAGQ-S11 15G, FR*/FS0/FP* ~9.6G, ANCHOR* ~9.4G, K0/K0Lb/A0b… ~5G, plus ~150 small gen/score dirs | 493 total | **KEEP** (arms); sub-steps AMBIGUOUS | Unique training arms cited across `STATE.md`/receipts (FX3, K0*, DEACQ/ESACQ/T3FRAG per tasking; B3DONOR25-11 is an E1 base — its 500/2000 checkpoints are named in E1 receipts; B1CTRL-11's 2000 is the CTRL2k E1 base). Each full arm = 3–6 checkpoints ×4.7G (e.g. B1CTRL-11: 100/250/500/1k/2k/4k). Non-cited intermediate steps are *not* in the recommended sequence: under the Dec-12 precedent (op2) they are rerun-reproducible from the parent, but that needs a per-file dependency manifest (lifecycle tool) first → AMBIGUOUS sub-item, estimated in §4. Generations (81,202 wav/flac files under `exp/nc1`): **KEEP** — evidence; no exact-duplicate check was run and audio is not regenerable evidence. |
| `upb-runtime/exp/prosody/A0-full-3870183/train/` (+ `A0-smoke` 7.1G) | 40 + 7.1 | **KEEP** final; intermediates AMBIGUOUS | G1 A0 training: step0 2.4G + 250…8000 (7×4.7G) + `rolling_checkpoint.pt` 4.7G. Step-8000 is the published A0 source (export in releases, sha `213c5def…`). Non-final steps + rolling ≈28.5 GiB are AMBIGUOUS pending a dependency manifest; not in the sequence. Smoke 7.1G likewise. |
| `fable-upb-staging/regression/upb_native_r9/runs/` parents & long runs: W2-HYBRID 37G, W2-ATOMIC 37G, W2-HYBRID-P2 26G, W2T-FLAT 26G, W1-REPRO 31G, W1-DROPFBM 31G, W3R-REPA 31G, W2-FLAT 4.8G, RNG-AUDIT-HYBRID-V3 40G + `-Y` 45G, ROLLING-SMOKE 36G, REPA-SMOKE{,2} 15G+15G, relocated_from_dgx2 (W1-R9) 26G, _moved_aside 13G, ACQ-*/R10-* finals | 847 total | **KEEP** | W2-HYBRID/W2-HYBRID-P2/W2-FLAT are pinned parents (`docs/PINS.md`, `docs/MODEL_REGISTRY.md`) — kept whole per Dec-12 owner cleanup. RNG-AUDIT runs are resume-parent audit evidence (Dec-10 class 3). REPA/ROLLING smokes were classed "safe regenerable" in Dec-10 but were deliberately kept whole on 2026-12-12 → AMBIGUOUS, not in sequence. `relocated_from_dgx2/W1-R9` is the only copy (Dec-10). `_moved_aside` is protected by name. Intermediates of parents (≈175G per Dec-12 op8 estimate) were explicitly NOT proposed then; unchanged. |
| `upb-remote-evacuation-20261129/worker-runtime/shared/peer-runtime/` | 337.5 (362,346,057,679 B) | **AMBIGUOUS** (largest future lever; not in sequence) | Mirror of dgx2's `worker-runtime/dgx2/runs`. Dec-12 full-hash compare (`~/storage_audit_20261212/compare_*.json`): 188,682/188,695 files equal (354,340,734,801 B), **13 WAVs differ, 9 tmp files exist only on dgx** → strict status FAILED, so by `docs/storage.md` ("COMPLETE only if no file is missing or different") it is **not a verified copy**. Dec-12 Op6 resolved the 13: identical samples, only the 5 WAV-header length bytes differ (dgx copies unfinalised; dgx2 complete). Content-duplicate in substance, but inside the PROTECTED evacuation archive and the compare does not pass — needs an explicit owner exception + a fresh compare on today's trees (peer-runtime root `queue.json` is mutable). See §3. |
| `upb-remote-evacuation-20261129/worker-runtime/dgx1/` 213G + `dgx1b/` 29G | 242 | **KEEP** | Unique pre-R9 campaign of dgx1 (no second copy on dgx2 — dgx2 holds its own different tree). Protected evidence. |
| `frankenstein-lab/phon/` (v3_060 164G, recipe_eu 60G, hf 39G, fleurs_cache 21G, frozen 20G, langemb_exp 16G, pilots…), `afrique_tools_lora*` 8×7.9G, envs, `asr-bench-cache` 15G | 525 total | **KEEP** (post-Dec-12 remnants) | Dec-12 legacy-finals cleanup already removed the removable payloads (215.5 GiB on dgx1) keeping exported safetensors, frozen/published milestones (EU14 s9@15000, Mixed23 N@14250, candidates R2@13000/B2@10000 — hardlinked, e.g. `frozen/`+`candidates_20261126` inodes have >1 link, so deleting one name frees 0), lineage boundaries and all `moved_aside`. What remains is finals/exports/milestones. Any further thinning is the Dec-12 groups B/C/E/F class — owner decision per family, not authorised by duplicate/regen evidence today. |
| `fable-upb-staging/{data 30G, checkpoints 14G, gap_cycle_20261211* 31G}` | ~75 | **KEEP / AMBIGUOUS** | `data/` manifests are named by run configs. `gap_cycle_20261211.failed_rev*` (9.4G + 4.7G) are failed staging copies — failed attempts are PROTECTED evidence per `docs/storage.md` → AMBIGUOUS (14.1G). |
| `upb-runtime/audit/` (rev8a_validation 11G, b2b-decay-probe.inspected 4.7G, …) | 17 | **AMBIGUOUS** | `STATE.md` calls rev8a_validation "11 GB of scratch NOT yet cleaned" but its `evidence/` subdir holds PASS evidence for trainer validation steps 1–4 → keep evidence, scratch (`step2/step3/src/main`) is a candidate only after the validation report is written. b2b audit copy: inspected probe copy, AMBIGUOUS. |
| `upb-runtime/releases/` kept dirs (v0.2.0-preview.1 + pinned staging …092442Z, rev3-staging, g11-staging, cleanenv.*) | ~15 of 32 | **KEEP** | Published/pinned exports (`docs/PINS.md`: preview.1 safetensors `0cb301cc…`, staged dir SHA256SUMS `4d844c2b…`; rev3/G1.1 published on HF). One local copy retained per STABLE_RELEASE rule. |
| `~/.cache/huggingface/hub/blobs` 21.6 (23,181,685,826 B), `~/.cache/pip` 1.5G | ~23 | **AMBIGUOUS / REBUILDABLE-small** | Hub blobs are content-addressed and re-downloadable, but `upb-runtime/foundation/english24l` is **hardlinked** to hub-cache files (deleting a blob with 2 links frees 0 there), and which of ~30 cached repos are still needed was not determined. pip cache (1.5G) is REBUILDABLE class. Neither is needed for the target. |
| `~/backup/from-dgx2` 3.5G; `~/disk` 153G; `~/itsnap` 34G; `~/mynah-s2s` 215G; `/tmp` 1.7G (`upb-readouts-main.*`) | — | **KEEP / out-of-scope** | `backup/` is the only copy of the Nov ASR-ft results (Dec-10) → KEEP. `disk/`, `itsnap`, `mynah-s2s` are other projects (owner decision, duplicates exist across machines by size+count only — unverified). `/tmp` readout copies are small/regenerable but trivial. |

### 2.2 dgx2 (`edgexpert-944a`, 527G free — already ≥470G)

| path | GiB | class | evidence |
|---|---:|---|---|
| `upb-runtime/exp/nc1/B3DONOR25-11/train/*.pt` (1000/2000/4000) | ≈14.0 (3×5,021,277,989 B) | **DELETE-VERIFIED-DUPLICATE** | Partial copy of the dgx arm. **All 3 files full-hash-verified today** identical to dgx originals (1000 `3da12200…`, 2000 `9a154a10…`, 4000 `e09d1a75…`). No dgx2 queue entry references it (checked). Delete `.pt`, keep receipts. Optional (dgx2 needs no space). |
| `upb-runtime/exp/nc1/E1-DERIVED/*.pt` (7 files: B3500S23 grafts ×2, BBI-S23 blends ×4, CTRL2k_W2cpe) | 32.7 (35,149,409,801 B) | **REGENERABLE** | Receipts present; all 7 base+donor inputs exist on dgx2; script hashes match repo (`536544bc…` transplant, `de1f15f6…` blend_subset). Same rule as dgx E1-DERIVED. Optional. |
| `upb-runtime/exp/nc1/E1-DERIVED-moved-20261217/*.pt` (5 files: BBI-S11 ×4, B32000_W2bb) | 23.4 (25,106,846,310 B) | **REGENERABLE (cross-worker inputs) / MOVE-CANDIDATE** | Moved dgx→dgx2 hash-verified 2026-12-17 (Night-2 receipt). Receipts moved with them; bases/donors are on **dgx** (B3DONOR25-11 500/2000 + W2-HYBRID 8000, paths+sha256 in receipts, files present on dgx today) → regenerable from the pair of workers. Deleting is allowed by rule (b) but this dir is currently the consolidated derived store; moving it back to dgx would defeat the purpose. Optional. |
| `…/runs/FROM-PEER/` R10 copies (7 dirs: FLAT-A4K-ANC/S2, FLAT-CONS{,-CTL}, FLAT-S-NOSPK, HYBRID-A4K/XZ) | ≈32.7 | **DELETE-VERIFIED-DUPLICATE (conditional)** | Mirror image of the dgx item: originals on dgx. One pair full-hash-verified today (R10-FLAT-A4K-S2, `3e38e21c…`). Rest conditional on hashing vs `fetch.json`. Optional. |
| `…/runs/FROM-PEER/W2-HYBRID` + `W2-HYBRID-P2` | 9.4 | **KEEP** | Pinned dgx2-side anchor copies (`docs/PINS.md`); dgx2's W2-HYBRID copy hashed today = pin `0eedf70c…`. **Named by RUNNING + PENDING dgx2 entries today** (`SA-E1-DGX2-FR7211-TRAIN` etc.). |
| `upb-runtime/exp/nc1/FROM-PEER/{A,R10-HYBRID-XZS}` | 9.4 | **KEEP** | Parents named by PASS nc1 entries (AR/AB6/CS2/chimera chains) — historical receipt evidence. |
| `upb-runtime/exp/nc1/` arms (B1BAL-11 29G, FX3b 24G, T3FRAGQ-S23/ESACQ-*/DEAR2*/FRAR* ×15G, K0X 15G, PXZS/PYZS/PFZS ~9.5G, K0L/K0b… ~4.9G, B3DONOR25-S23 4.7G, …) + `exp/prosody/A1-full` 40G | 503 + 48 | **KEEP** | Unique arms (ESACQ/T3FRAG per tasking; A1-full is the G1 A1 parent train, step-8000 = published A1). Intermediates/rolling (A1: steps 0–6000 + rolling ≈28.5 GiB) AMBIGUOUS sub-item. Generations (44,729 wav/flac): KEEP. |
| `upb-remote-evacuation-20261129/worker-runtime/dgx2/runs/` | 331 | **KEEP** | Canonical original of the dgx peer mirror; unique pre-R9 dgx2 campaign (UPB-NATIVE-B checkpoints named by live entries). Protected. |
| `frankenstein-lab/phon/` (v3_060 124G, pilot_xhsn 77G, langemb_exp 63G, recipe_africa 51G, recipe_eu 22G, frozen 16G, hf-upload 23G, moved_aside/chat_vector 36G, …), `regression/g2p_microtrain` 61G, `gap_cycle_20261211/runs/PARENT` 59G | — | **KEEP** (remnants) | Post-Dec-12 finals/exports/milestones only (287.3 GiB of payloads already removed 2026-12-12). `gap_cycle…/PARENT` holds the W2-REL/SHUF originals behind the dgx FROM-PEER copies → KEEP. `moved_aside` protected by name. g2p_microtrain has a live-named script (Dec-10) → KEEP. |
| `/tmp/upb_takeover_cpu_20261128` 12G, `/tmp/ta{2,3}_dry` 2.6G, misc 1.6G | ~16 of 19 | **MOVE-CANDIDATE** (takeover) / REGENERABLE (dry) | Dec-10: takeover dir "looks like takeover evidence stored in /tmp; a reboot deletes it" → move to safe storage, do not delete sight-unseen. Dry-run outputs were Dec-10 class 1. |
| `~/backup` 8.2G, `~/disk` 188G, `~/mynah-s2s` 167G, caches (~0.6G) | — | **KEEP / out-of-scope** | `backup/` only copy (Dec-10). Others are other projects. dgx2 caches are negligible. |

## 3. The peer-runtime mirror (dgx, 337.5 GiB) — why AMBIGUOUS, not DELETE

`~/upb-remote-evacuation-20261129/worker-runtime/shared/peer-runtime/runs` on dgx vs
`~/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs` on dgx2: identical tree names/sizes at
top level (UPB-NATIVE-B-OVERNIGHT, LR-FORK, WKD2-B30, K1/K2/KC/B3/B11 LoRA trains…). The Dec-12
manifests (sha256 in §1) cover 188,704/188,695 files: 188,682 equal (354,340,734,801 B), 13 generated
WAVs different, 9 files only on dgx (8 tmp partials + `queue.json.tmp`). Op6 (2026-12-12) showed the
13 differ in exactly 5 header bytes (unfinalised lengths on dgx; samples identical; dgx2 complete).
Under `docs/storage.md` a verified copy requires `compare` COMPLETE (no missing/different file) — it
does not pass, and the tree sits in the PROTECTED evacuation archive. It is also **not needed** to reach
470G (§4). Classification stands AMBIGUOUS; to ever delete it: fresh `lifecycle.py manifest`+`compare`
on both current trees, owner exception for the archive, and a decision on the 9 dgx-only tmp files
(interrupted-transfer partials, ~8 GiB, no counterpart on dgx2).

## 4. Reclaimable totals and the recommended sequence for dgx

| class | dgx GiB | dgx2 GiB (optional; already compliant) |
|---|---:|---:|
| DELETE-VERIFIED-DUPLICATE (conditional on executor full-hash) | 112.2 (FROM-PEER×24) + 4.9 (PEER-W2-FLAT) + 9.4 (release stagings) = **126.5** | ≈14.0 (B3DONOR25-11 copy, fully verified) + ≈32.7 (FROM-PEER R10×7, conditional) = **46.7** |
| REGENERABLE | 65.5 (E1-DERIVED) + ~7.9 (stage/readout src exports) = **~73** | 32.7 (E1-DERIVED) + 23.4 (E1-moved, cross-worker inputs) = **56.1** |
| MOVE-CANDIDATE | — (peer mirror: ambiguous, §3) | 12 (`/tmp/upb_takeover_cpu_20261128` → safe storage; space gain only if then deleted by owner decision) |
| AMBIGUOUS (large) | peer-runtime 337.5; ROLLING/REPA smokes 66; RNG-AUDIT + parent intermediates (~175 per Dec-12 op8, not proposed); nc1/A0/A1 non-cited intermediates (per-arm 1–3 steps ×4.7G; e.g. A0-full 28.5, B1CTRL+B2B non-base steps ~28); gap failed stagings 14.1; rev8a scratch ~10; HF blobs 21.6 (hardlink caveat); other-project trees (`mynah-s2s` 215, `disk` 153, `itsnap` 34) | peer-original dgx2/runs 331 is KEEP (canonical); phon remnants; other-project trees |
| KEEP (unique/parent/genealogy) | W2-HYBRID/P2/FLAT/ATOMIC/W2T, W1/W3R, FX3, K0*, B3DONOR25-11 (dgx), DEACQ, T3FRAGQ-S11, SEQDEES, ANCHOR*, A0-full final, evac dgx1/dgx1b, frozen/candidates/milestones, published exports, all generations, `backup/` | W2-HYBRID/P2 FROM-PEER (pinned+live), FX3b, ESACQ, T3FRAGQ-S23, K0X, B1BAL, A1-full final, evac dgx2 (canonical), gap PARENT, frozen/candidates, generations |

**Recommended deletion sequence — dgx reaches ≥470G with zero unique loss (no archive exception):**

1. **E1-DERIVED `.pt` files (REGENERABLE, 65.5 GiB)** → free ≈ **433.5G**.
   Keep every `.transplant.json`/`.blend.json` receipt. Regeneration: `experiments/prosody/derive_transplant.py`
   / `blend_subset.py` with the receipt's base/donor/patterns (script hashes already match HEAD).
   (Moving them to dgx2 instead — Night-2 precedent — would leave dgx2 at ≈461G, below the 470G target; deletion-and-regenerate is preferred.)
2. **FROM-PEER copies ×24 (DELETE-VERIFIED-DUPLICATE conditional, 112.2 GiB)** → free ≈ **545.7G** ✓ (+75.7 margin over 470).
   Executor first: for each dir, `sha256sum` the `.pt` on dgx and dgx2 and compare with `fetch.json`;
   record all hashes + fetch.json contents in a removal manifest (Dec-12 `remove_allowlist.py` pattern);
   re-check the live queue (exclude `R10-HYBRID-XZS-S3` while its BLOCKED entries are unfinished).
   Any mismatch → that dir stays.
3. **Buffer only if step 2 verification shrinks the set:** `PEER-W2-FLAT` `.pt` (4.9 GiB, already hash-verified)
   and preview.2 staging safetensors (9.4 GiB) → ≈560G.

Not in the sequence: peer-runtime mirror, smoke/audit payloads, parent intermediates, nc1 intermediates,
prosody intermediates, caches, other-project trees. Each needs its own owner decision / dependency manifest.
dgx2 needs nothing (527G ≥ 470G); its optional items above are hygiene only and must not touch the
pinned/live `FROM-PEER/W2-HYBRID*`.

Training headroom after the sequence: dgx ≈546G free > 375G gate by ≈171G. Note the gate is per-launch;
re-check `df` immediately before queueing (dgx2 currently has a RUNNING train writing checkpoints).

## 5. Dependency check (task 3) — how references were checked

- Repo: `STATE.md`, `docs/PINS.md`, `docs/MODEL_REGISTRY.md`, `docs/storage.md`, `docs/dgx.md`,
  `reviews/20261215_research/*`, `reviews/20261216_eos28/*`, `reviews/20261217_night2/RECEIPT.md`,
  `reviews/20261210_storage_audit/STORAGE_AUDIT.md`, `reviews/20261212_storage/{STORAGE_PROPOSAL,APPROVAL_TABLE,CLEANUP_GROUPS}.md`
  + `operations/{CAMPAIGN_INTERMEDIATES,LEGACY_FINALS}.md` (Dec-12 executed removals: campaign intermediates
  150.5G/117.1G and legacy finals 215.5G/287.3G on dgx/dgx2, root reserve 5%→1% — all already done, hence
  today's smaller phon/legacy trees).
- Workers (read-only): queue counters and live-ref scans of `~/upb-runtime/queues/standalone.json`
  (dgx: only `FROM-PEER/R10-HYBRID-XZS-S3` has live/BLOCKED refs; dgx2: `FROM-PEER/W2-HYBRID` has
  RUNNING/PENDING refs; `B3DONOR25-11` on dgx2 has none), `fetch.json` presence for all 25 dgx
  FROM-PEER dirs, original-existence check for all 25 on dgx2, E1 receipt base/donor existence (dgx 14/14,
  dgx2 7/7 local; moved set's inputs on dgx).
- Pinned/referenced → forced KEEP regardless of size: W2-HYBRID, W2-HYBRID-P2, W2-FLAT (PINS/registry),
  preview.1 export + its pinned staging dir (PINS), foundation english24l (hardlink base), E1 base
  checkpoints (B3DONOR25-11 steps, CTRL2k) while E1 regeneration is to remain possible.

## 6. Explicitly NOT verified

1. **Full hashes of 21 of 25 dgx FROM-PEER files and 6 of 7 dgx2 FROM-PEER R10 files** — spot-checked
   4 pairs (dgx) + 1 reverse pair (dgx2), all equal; the rest rely on `fetch.json` + existence, unverified by hash.
2. **Peer-runtime mirror today** — Dec-12 manifests/compares only; no fresh compare was run (a full
   330 GiB hash pass was out of scope for a read-only inventory and would need an idle-machine window).
   Whether either tree changed since 2026-12-12 (beyond mutable queue/heartbeat files) is NOT verified.
3. **Release staging docs** — safetensors hashed; per-rev `RELEASE.json`/`README.md` diffs not read.
   A1-variant hashes for rev1/rev2/plain-staging not individually taken.
4. **E1 regeneration not executed** — inputs, receipts and script-hash identity verified; an actual
   rebuild-and-compare was not run (would write files on a worker).
5. **Dataset/cache duplication** (`disk/`, `itsnap`, `mynah-s2s` caches, HF blobs, fleurs/asr-bench caches):
   judged by Dec-10 size+count evidence only; no content comparison today. Hardlink reclaim in `phon/`
   (one-name deletion frees 0) means per-subtree `du` overstates reclaimable bytes there.
6. **Generations** (81,202 wav/flac on dgx `exp/nc1`, 44,729 on dgx2): inventoried by count only;
   exact-duplicate status and per-file scores linkage NOT verified. Classed KEEP as evidence.
7. **nc1/prosody intermediates**: which steps are cited by evaluations/listening packs was checked only
   at arm level (receipts/STATE), not per checkpoint file. The AMBIGUOUS sub-items need the lifecycle
   dependency manifest (`tools/storage/lifecycle.py refs/classify`) before any removal.
8. **Other-project trees** (`mynah-s2s`, `disk`, `itsnap`, `qwen-ft`, `omni*`): ownership/need not
   assessed — out of scope, owner decision. Totals only.
9. **External backup**: none accessible from the Mac (no volume mounted) and none covering weights
   anywhere (§1). If an external disk exists elsewhere, it is NOT verified by anything in this report.
10. Queue snapshot is instantaneous; dgx2 had a RUNNING train at audit time. Re-verify before acting.

## 7. Exact commands used (all read-only)

Local (Mac):
```
git status --short; git log -5 --oneline
ls -la /Volumes/; mount | grep -i volume; ls ~/
du -sh ~/upb-release-20261202 ~/research-provenance-20261206 ~/upb-independent-reviews ~/upb-codex-review
cat ~/research-provenance-20261206/BACKUP_STATUS.md ~/research-provenance-20261206/DGX_SOURCE_BACKUP_STATUS.md
head -n 100 ~/research-provenance-20261206/SHA256SUMS   # + AUDIT_FINAL_SHA256SUMS
shasum -a 256 ~/research-provenance-20261207-final-docs.tar.gz  # vs .sha256 sidecar
find ~ -maxdepth 4 -iname "*evacuation*" -o -maxdepth 4 -iname "*SHA256SUMS*"   # no evacuation tree locally
grep -rn "upb-remote-evacuation-20261129|E1-DERIVED|W2-HYBRID|FX3|K0L|B3DONOR25-11|peer-runtime|FROM-PEER|ROLLING-SMOKE|REPA-SMOKE|RNG-AUDIT|rev8a_validation" STATE.md docs/ reviews/…
sha256sum experiments/prosody/derive_transplant.py experiments/prosody/blend_subset.py
sha256sum ~/research-provenance-20261206/{BACKUP_STATUS,DGX_SOURCE_BACKUP_STATUS,SHA256SUMS,AUDIT_FINAL_SHA256SUMS}
```
Workers (both, `ssh dgx` / `ssh dgx2`):
```
hostname; date -u; df -h ~; df -BG ~
sudo -n tune2fs -l /dev/nvme0n1p2 | grep -iE "reserve|Block count|Free blocks"
du -h --max-depth=1 ~ | sort -hr | head -n 60
du -h --max-depth=2 ~/upb-runtime | sort -hr | head -n 80
du -h --max-depth=2 ~/fable-upb-staging | sort -hr | head -n 60
du -h --max-depth=2 ~/frankenstein-lab | sort -hr | head -n 60
du -h --max-depth=2 ~/upb-remote-evacuation-20261129 | sort -hr | head -n 80
du -h --max-depth=1 /tmp | sort -hr | head -n 30
du -h --max-depth=1 ~/upb-runtime/exp/nc1 | sort -hr | head -n 120
du -h --max-depth=1 ~/fable-upb-staging/regression/upb_native_r9/runs | sort -hr | head -n 120
du -h --max-depth=2 ~/upb-runtime/exp/nc1/E1-DERIVED{,-moved-20261217} ~/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER
du -sb <candidate dirs>   # exact bytes for §4 arithmetic
ls -lh <candidate trees>; cat <FROM-PEER/*/fetch.json>; cat <E1-DERIVED/*.transplant.json | head -c 2000>
python3 - <<PY … glob E1 receipts; print base_exists/donor_exists/script_sha256[:12] … PY
python3 - <<PY … json.load(queues/standalone.json); Counter(status); scan live entries for FROM-PEER/E1-DERIVED/B3DONOR25-11 … PY
for n in <25 FROM-PEER names>: test -d dgx2 runs/$n/train || gap_cycle_20261211/runs/PARENT/$n/train
find ~/upb-runtime/exp/nc1 \( -name "*.wav" -o -name "*.flac" \) | wc -l
find ~/frankenstein-lab/phon/frozen -type f -links +1 | wc -l
nice -n 19 ionice -c3 sha256sum <each dotted pair in §2>     # 4.7 GiB checkpoints, 1.2 GiB safetensors
ls ~/frankenstein-lab/ | grep -i trash; ls ~/research-provenance-20261206/source-backups/; ls ~/backup/
```
Reproducing the executor's pre-removal verification (not run here): per FROM-PEER dir,
`sha256sum <dgx copy>.pt <dgx2 original>.pt` and compare with `fetch.json`'s `sha256`;
for the mirror, `tools/storage/lifecycle.py manifest/compare` on both trees (see `docs/storage.md`).
