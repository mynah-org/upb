# INDEX — source excerpts for the November EOS repair recovery

Every load-bearing claim in `REPORT.md` points to one row below.
"Worker" paths are on `dgx` (spark-950f) / `dgx2` unless stated; both workers
hold identical copies of the frankenstein-lab files (md5-verified for the two
code files noted).

## A. Primary November record (mynah-s2s, branch `phon-v2`, read via `git show`)

| # | source (file:lines) | what it proves |
|---|---|---|
| A1 | `docs/phoneme-tts-training.md` §3.14.1 (in `git show phon-v2:…`, lines 1048–1067 of that file) | EOS head definition, supervision rule, eos_loss_weight 0.1, decoder CFG 2 / threshold −1.0 / countdown 1 / cap 375 |
| A2 | same, §3.14.3 table (lines 1086–1101) | Causes refuted: punctuation, supervision, head drift (cos ≥ .985), CFG-branch; threshold −1.5 mitigation only; mechanism = weak end-vs-pause discrimination, capped peak −1.4 |
| A3 | same, §3.15 (lines 1169–1196) | Upstream audit (trainer byte-identical to Kyutai `bc4d640`); external baselines (Kyutai 0 caps, AfricaTTS 18.5 %); trailing-silence data measurement; hypothesis label |
| A4 | same, §3.16 (lines 1198–1207) | Experiment X (data-only correction) negative numbers |
| A5 | same, §3.17 (lines 1209–1299) | R1 negative; D1 caps 13–16 % → 0; consolidation caps AFR 33/25 → 0, EU 7/3 → 0; E4 modest (raw ~.07 vs .10); R2 raw stays incumbent, R2h archived candidate; "E4 is the default supervision of every future phoneme training run" |
| A6 | same, §3.18 (lines 1300–1412) | R2h release validation: 0 caps, .01–.02 s wasted; contrasts through serving "no contrast lost systematically"; listening pending |
| A7 | same, §3.19 (lines 1413–1448) | Mixed23 parent = R2@13000 raw, **not R2h**; resume refuses refitted-head parents |
| A8 | `docs/phoneme-tts-eos.md` §9.2–9.3 (lines 320–363 of that file) | Design rationale for D1 (free-running states; teacher-forced AUC already .98–.99) and pre-registered success criteria |
| A9 | same, §10.1 (lines 369–430) | D1 setup: fit/calibration/eval split sizes, conservative labels, sign convention VERIFIED 560/560, frame AUC .9994, first free-running table, premature-stop blind spot |
| A10 | same, §10.3 (lines 442–463) | R1 eos_weight 0.3 table vs two controls; "Not a credible improvement" |
| A11 | same, §10.4 (lines 464–521) | Consolidation: `--neg-rejected` (+81 items, 65,988 frames), pre-registered bias rule, selected −2.8, fine-grid correction −2.6, `R2h@13000` = copy with only `out_eos` replaced, other tensors bit-identical |
| A12 | same, §10.5 (lines 522–556 + truncation/gates/long-text subsections) | Final table (caps/WER/CER/duration, n=168/group/seed), 2/1008 truncations, native-gate PASS both seeds, speaker margins, phonemic control unchanged |
| A13 | same, §11.1–11.2 (lines 587–636) | Archived candidate `candidates_20261126/R2h_13000_d1`, SHA256SUMS_ALL verified both machines; E4 defect + exposure table (3.25 %, 32 %/87 % by length, zu 12.8 %) + patch rule |
| A14 | same, §11.5–11.7 (lines 689–916) | Long-text split clean vs degraded; B2 EMA transfer (.301 → .003 AFR caps, −0.5 shift); B2h final (caps → 0, seed-6 premature FAIL, archived not promoted) |
| A15 | same, §11.6 (lines 737–883) | E4 matched A/B: 1023/1038 gained positives, caps .060/.074 vs .119/.089 raw, McNemar table, teacher-forced +.28…+.43 on 250–375-frame targets, acceptance NOT MET in full |

## B. Public STIT accounts (sibling checkout `mynah-stit`)

| # | source | what it proves |
|---|---|---|
| B1 | `docs/case-study-eos-recovery.md:1-23` | D1 vs E4 separation warning ("must not be read as one") |
| B2 | `docs/case-study-eos-recovery.md:25-68` | Experiment X and R1 negative tables |
| B3 | `docs/case-study-eos-recovery.md:70-129` | D1 method (L2 to original head, item-balanced, conservative labels), three disjoint sets, −2.8/−2.6 correction, final table, truncation, native gates, phonemic control, long-text regression |
| B4 | `docs/case-study-eos-supervision.md:22-50` | E4 defect mechanics (`n < T` only), measured exposure 1,045/32,000 reproduced by `stit eos-positives` |
| B5 | `docs/case-study-eos-supervision.md:51-66` | E4 fix rule + verification (flow loss bit-identical, 31 → 32 positives/batch) |
| B6 | `docs/case-study-eos-supervision.md:83-152` | E4 A/B results, McNemar, teacher-forced length-graded effect, verdict "not a recovery" |
| B7 | `src/stit/profiles/pocket_eos_positives.py:1-35` (also in this repo's Dec evidence trees) | Upstream EOS-positive rule stated as VERIFIED; missing-positive share is MEASURED, causation HYPOTHESIS |
| B8 | `src/stit/profiles/pocket_eos_fix.py:1-27, 43-48` | `eos-fix` proposal rule (v2 params) + MEASURED limit (did not reduce cap rate) |

## C. This repo (upb)

| # | source | what it proves |
|---|---|---|
| C1 | `docs/EOS_PLAYBOOK.md:3-6` | "procedure that fixed stopping twice: on the 21-language model in November 2026 (procedure D1, release candidate R2h) and on Mixed23 / UPB-23 on 2026-12-03" |
| C2 | `docs/EOS_PLAYBOOK.md:12-18` (symptom table) | Late-stop ≠ data-fixable; early-stop ≠ guidance-fixable; trim vs refit distinction |
| C3 | `docs/EOS_PLAYBOOK.md:24-35` | Head = 1,025 params, threshold −1; refit belongs to one backbone state; never a training parent; fit must contain served regimes |
| C4 | `docs/EOS_PLAYBOOK.md:39-64` | D1 procedure steps 1–7 (silenced-head dump, audio labels, `eos_head_refit.py fit`, offline replay ≠ result, free-running confirmation, preservation) + Dec run budget |
| C5 | `docs/EOS_PLAYBOOK.md:70-77` | Results table: 21-lang caps .29 → 0, .01–.02 s wasted; Mixed23 trailing >0.6 s 43 % → 0 %; UPB-23 words empty 53 % → 3 %; "Not adopted, nothing published" |
| C6 | `docs/EOS_PLAYBOOK.md:81-90` | Recorded mistakes incl. "−2.75 / −2.8 lesson", EOS-loss weighting on padded frames (8.5 padding positives) |
| C7 | `docs/EOS_PLAYBOOK.md:93-99` | Where the pieces are: frankenstein-lab tool paths, worker-A paths, STIT commands |
| C8 | `docs/EOS_PLAYBOOK.md:103-151` | Post-adaptation §7 (frozen head, Tamil spike, mandatory short stratum) and §8 guidance results — December, not November |
| C9 | `docs/history/memory/02_PRE_UPB_PHONEME_LINE.md:24-43, 76-82` | Lineage diagram (R2h = R2 + D1 head; Mixed23 = N from R2); stopping summary (data-only and weight arms negative, refit worked) |
| C10 | `docs/history/memory/01_TIMELINE.md:17, 56-58` | 26 Nov D1 → R2h; 9 Dec G0 abandoned, UPB-native restart |
| C11 | `docs/history/DIRECTION_20261203.md:117, 125, 154-157` | "Mixed21 D1 … VALIDATED on Mixed21 (R2h: caps .29 → 0); NOT applied to Mixed23"; A1 transfer plan + gates |
| C12 | `docs/history/NEXT_LOG.md:645-694` | A1 Dec-03 dump/fit/offline/free-running tables (1,242 trajectories; bias −.34 → 2.18; cosine .79; nyumba anecdote labelled smoke) |
| C13 | `overnight/eos_repair.md:1-7, 11-25, 34-55, 100-122, 130-171` | Dec-04 Tamil programme: arms F/R/RF definitions, TAE2 prompt-path mismatch, KC trailing-silence decomposition; "no listening" |
| C14 | `docs/history/CURRENT_STATUS.md:61-62`, `docs/history/HANDOFF_20261204.md:170-175, 228-241` | Post-adaptation EOS still open in Dec; H2/Q2 "separate text guidance + EOS recalibration" as general procedure — undecided at handoff |
| C15 | `docs/history/CONSOLIDATION_20261205.md:14, 63, 94-100` | STIT pins (`986d853` integration, `06ba2d8` public main); EOS gate provenance qualification |
| C16 | `docs/SUPERVISED_TRACK.md:1911-1964` (§33–35), `:1999-2010` (§38) | DOSE-ISO confounds; T3 pre-check (B3 FR-frag caps 8/98); T3 falsifiers; C1/C2 seconds controls |
| C17 | `FINDINGS.md:387-406` | Dose language-specific; speaker count excluded; nasal-final partially causal; T3 caps prevented at PER cost, mechanism INCONCLUSIVE |
| C18 | `reviews/20261205_overnight/evidence/workerB/g2p_microtrain/arms/NEW/eos_pad1_14250_00015000.2460144.json` | Live E4 hook receipt: 750/750 batches padded, 776 rows gaining positive, 0 fallbacks |

## D. Code — mechanism-critical lines

| # | source | what it proves |
|---|---|---|
| D1 | `tools/eos/eos_head_refit.py:1-38` (docstring) | D1 definition, branch/CFG fit, item-balancing, ≤2 % early bias rule, replay-is-not-a-result warning |
| D2 | `tools/eos/eos_head_refit.py:51-57, 73-83` | Frame label margins (neg ≤ end−0.1 s, pos ≥ end+0.3 s) and conservative label acceptance (CER<0.5, ends ≤0.5 s, no late island) |
| D3 | `tools/eos/eos_head_refit.py:145-198` | Fit implementation: weighted BCE + L2 to original head, LBFGS, bias-shift grid −6…6 |
| D4 | `tools/eos/eos_head_refit.py:299-303` | CLI defaults `--branch cfg --cfg 2 --l2 1e-3`, `--neg-rejected` flag |
| D5 | worker `~/frankenstein-lab/code-84ea639/labs/phoneme_tts/eos_pad1.py` (docstring + `patch_encode`) | E4 rule verbatim: one extra all-padding frame, all-complete batches only, crops never padded |
| D6 | worker `~/frankenstein-lab/code-84ea639/labs/phoneme_tts/eos_head_refit.py` | md5 `60dc17704eea5ee25bb078a593de6cfe` = local D1/D3 file (diff 0 lines, verified 2026-12-17 on both DGX) |
| D7 | worker `~/frankenstein-lab/phon/v3_060/candidates_20261126/R2h_13000_d1/README.md` | Exact commands as run (steps 1–7), −2.8 evaluated shift, bit-identical tensors, "Do NOT evaluate with @ema", results summary |
| D8 | `experiments/r9/next/eos_dump.py:2-21, 64-69` | Modernised silenced-head dump for UPB-native checkpoints; NOT YET RUN (2026-12-11) |
| D9 | `experiments/r9/next/eos_fit_adapter.py:2-15, 110-119, 184` | Calls D1 tool unchanged; valid_for = one checkpoint/weight-set/cfg; speaker-disjoint splits |
| D10 | `experiments/r9/next/derive_eos_ckpt.py:2-13, 19, 101-105` | Checkpoint surgery for UPB-native (raw/ema head keys separate), whole-file equality proof, never a training parent |
| D11 | `experiments/r9/next/eos_replay.py:5-17, 40-53` | Exact-replay rationale (EOS logit never feeds back), stop-rule order, rounding ambiguity |
| D12 | `upbn/train.py:180-195` | Current collate terminal EOS slot (`t_max = max_len + 1`) — E4 built in |
| D13 | `upbn/train.py:248-259`; `upbn/objective3.py:93-99, 149` | Current EOS loss (shifted mask, frame-0 forced non-EOS) and `eos_weight` default 0.1 |
| D14 | `upbn/objective3.py:111-119, 177-190`; `upbn/acquire3.py:117-118, 134` | ANCHOR-EOS (parent-logit matching, conditioned pass only — CFG combination NOT anchored); `--eos-weight` default 0.1 |
| D15 | `upbn/train.py:344-346` | `UPB_TRIM_SILENCE` guarded off for receipt-backed prosody recipe |
| D16 | `experiments/nc1/audit_entries.py:33`; `experiments/nc1/eos_trace_summary.py:93` | Current standard generation: eos_threshold −1.0, countdown 1 |

## E. Provenance indexes (development Mac)

| # | source | what it proves |
|---|---|---|
| E1 | `~/research-provenance-20261206/MIXED21_MIXED23_CREATION.md:46-47` | "R2h is an EOS-head-repair…" (release-v2/R2/R2h archives) |
| E2 | `~/research-provenance-20261206/PRE_MIXED_RESEARCH_HISTORY.md:48-49` | R2h manifest: raw R2@13K + refitted EOS head + 4006 tokenizer |
| E3 | `~/research-provenance-20261206/COMPLETE_MODEL_GENEALOGY.md:36` | Mixed21 R2h genealogy row, VERIFIED as manifest claim |
| E4 | `~/upb-independent-reviews/` (grep hits) | Nov-30/Dec interface packages only — NOT the D1 repair (negative evidence) |
