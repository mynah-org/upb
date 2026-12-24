# P0 receipt — dependency restructure screens (2026-12-24, dgx1)

Context: owner directive to decouple the PT lock failure from EOS /
progress / temporal-supervision research; Neon High review
`neon_deps/` (RESTRUCTURE-DEPENDENCIES / PROCEED-WITH-CHANGES,
reconciled in `neon_deps/RECONCILIATION.md`). PT gates unchanged;
all new scopes below are independent pre-registrations-to-come.

## P0.3 D4 Step-0 scan (384 heads, existing dump, CPU)

`d4_scan384.py` on TFATTN-S71B D3A3000 ptbase/ptslow/pttrunc
(100 items/cell, all bins n=100). Score = |collapse| + |diverge|.
Result: cumulative share K16=0.165, K32=0.275, K64=0.441, K128=0.683;
259/384 heads score > 0.05, 157 > 0.10. Top: L1H13 (0.588),
L21H13 (0.562), L5H6/L3H13 (0.486). track_r (COM~trajectory) is weak
for most top heads (collapse/diverge dominate).
Reading (descriptive): terminal-prefix signal is broadly distributed,
which predicts the single-head ablation null and justifies Neon's
layer-band value-zeroing / patching ladder over top-K head search.
Caveat NOT verified: no split-half null (BASE vs BASE halves) was
computed; absolute score levels may include a generic drift floor.
Full output: worker `~/upb-runtime/d4_scan384_out.json`
(sha256 recorded in git history via copy `d4_scan384_out.json`).

## P0.4 A0 screens

### (i) EOS prevalence — EOSDUMP invalid by design; free-running eval done

EOSDUMP dumps force generation to the 240-frame cap (100/100 DE items
at cap): they are logit-trace instruments, NOT free-running stopping
measurements. Prevalence measured with the pinned free-running
evaluator (normal stopping, D3A3000, cfg2 seed11), entry
SA-E1-DGX-A0PREV2 (v1 failed pre-flight on inline quoting, 0 GPU-h;
v2 completed, artifacts under `exp/nc1/A0PREV/{de,en,it,es}/`).
duration_ratio = generated/target duration from evaluator records
(screen only: ratio<1 can be fast rate, not proven missing content):

| lang | n | cap | median ratio | <0.8 | <0.7 | >1.25 |
|---|---|---|---|---|---|---|
| DE | 100 | 1 | 0.841 | 42% | 15% | 10% |
| IT | 28 | 0 | 0.827 | 39% | 11% | 0% |
| ES | 76 | 0 | 0.844 | 32% | 8% | 0% |
| EN | 30 | 0 | 0.976 | 10% | 3% | 20% |

Reading: early-stop failures are prevalent on DE/IT/ES (D3 early-stop
oracle powered); EN is a late-stop scope (20% >1.25, only 3/30 early).
ES combines the cleanest census with powered prevalence -> lead v4
candidate pending PER-floor re-measure (n>=100). DE backup (strongest
prevalence, reduced-final risk). IT needs the geminate equiv decision
and a larger panel first.

### (ii) Mapping census + final-phone profile (lv60, strict v3 rules)

`lang_census.py`, manifests: replay_pvdeespt_trim + pv11/de11 eval.
Measured fraction (strict: no unmapped/dropped/bad-collapsed):
ES 99.2% (finals a/o/e, 0% reduced), DE 97.9% (15.9% reduced finals),
CS 96.7% (1.9%), SW 95.3%, PT 94.4% (57.1% reduced — reproduces v3),
EN 84.6% (dz-split collapses), HI 84.4%, IT 30.1% (geminate unlength
collapses dominate), XH 19.0%, YO 13.6% (kp/gb splits).
Consequence: ES cleanest by census; IT requires a declared geminate
equiv rule in any v4 contract; EN requires a dz-split decision.
Language admissibility also needs prevalence (i) and PER-floor
re-measurement (ES floor provisional n=16 per lang_measurers audit).

### (iii) Prefix drift diagnosis (existing D2 v3 output, CPU)

`prefix_drift_diag.py` on `d2_calib_v3_out.json` (PT lv60):
AUC(COMPLETE vs DROP_LAST1) by length tertile — short 0.677 /
mid 0.711 / long 0.697 (p_complete); margin_per_phone and margin_raw
track p_complete within 0.01-0.02 in every bin; fit_full ~0.49 (no
signal). Conclusion: ranking does NOT degrade with length; drift is
absolute-calibration (global tau fails long items: 28/185
REAL<tau<=LAST2 in D2 Phase-0). v4 fix: length-stratified
pre-registered tau. No scorer redesign prerequisite.

### (iv) words[] coverage (B0)

Historical train_ipa/words[] manifests: NOT FOUND on dgx1 in bounded
search (upb-runtime, fable-upb-staging/data, evacuation labs/datasets,
mynah-s2s shallow). Omni weights/tokenizer (omni1b_v2.safetensors,
omniASR_tokenizer_written_v2.model): NOT FOUND in bounded search.
Deterministic re-join therefore has no mate files on this worker;
regeneration blocked on artifact location. PT gold panel re-join was
3/196 in the Mac-window harness (DATASET_TIMING_AUDIT.md). B0 remains
open; the TF progress probe (B) does not depend on it.

## P0.2 Track C listening pack (built, rating pending owner)

`build_listening_pack.py` run on dgx1 from Gate-0B anchors
(PTPREFILL-CAPTURE-GATE0B) + A2 C9/C1 evaluator wavs:
15 pairs, 30 comparisons, 0 missing. Delivered to owner Mac
`~/Downloads/upb_a2_listening/` (60 wavs, index.html, KEY.json).
Blind rating by owner pending; anchor comparisons (clean_mod vs
clean_host) are the session-validity check. No listening claimed
until rated. Pack audio is generated TTS on the owner machine only;
not committed to the repo.

## Keeper flake (user pt.7)

Root-caused (subagent audit `keeper_flake/REPORT.md`): TEST-RACE —
test waited on one of two singleton locks; keeper fail-safe direction
correct (refusal, never a start beside a living job); redundant
post-lock guards unaffected. No real recovery bug indicated.
Test fixed (wait both locks + pid gone; also hardened the sibling
wait in the expiry test): Mac 34 passed/3 skipped (linux tests skip),
worker linux test 5/5. Commit `b8724947`. CI run 51501816979 red was
this flake; tip green.

## OOM requirements for next extractions (user pt.7)

The two kernel OOM kills (01:51, 02:10) came from in-RAM feature
extraction (padded-batch encoder activations; VA ~172 GB on unified
memory). Binding requirements for P1 capture/extraction entries:
disk-streamed per-row extraction (no whole-dataset tensors in RAM);
bounded batch width with explicit max-items preflight; entry-level
preflight asserting free RAM/disk via worker safeguards (disk >=100 GB
already enforced; add RAM headroom check where the launcher supports
it); CPU-side jobs only via `$STAGE/cpu.sh` (ulimit-capped).
d2b_train2's disk float16 cache is the compliant pattern; the manual
encoder path (d2b_train3) remains abandoned.

## Not verified

- Content-level confirmation of early stops (ratio screen only; v4
  battery measurer required — prevalence != omission proof).
- Split-half null for scan384 score levels.
- ES PER floor re-measure; EN/IT recognizer training-overlap audit.
- Omni weights location; words[] regeneration cost on current pools.
- Listening pack ratings (owner).
- D3A3000 free-running behaviour on EN/IT/ES beyond prevalence.
