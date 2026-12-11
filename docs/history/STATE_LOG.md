# UPB research handoff state

## 2026-12-11 late afternoon — offline work for the evening (Mac off the LAN; NOTHING run, staged or queued on a worker)

**At reconnection start from `reviews/20261211_afternoon/TONIGHT_PLAN.md`** (five parts in order: today's results;
validation of the morning's package; CPU validation / preparation of this afternoon's code; new experiments, all
generated HELD; overnight conditional branches). The checklist of the block below still holds for parts 1 and 2.

- Third review round on the final revision (owner's request): `NEON_CODE_REVIEW3.md`, `LUNA_CODE_REVIEW3.md`; ledger
  NC3-01..08. Two would have blocked the evening (the preparation refused by a q|k pair; later causal cells detached
  from the core). 270 pure tests, 75 of 75 mutations.
- Ledger (`build_ledger.py`). New: NP2-01..13 (completion of the truncated final review on
  a size-checked bundle), NRA-01..08 (decisions on an independent research assessment), NFF-01..12 (focused final
  review of the scientific implementations), LI2-01..06 (independent implementation review; five points rejected with reasons). Triage of every finding not
  closed, by where it can be resolved: `reviews/20261211_afternoon/LEDGER_TRIAGE.md` (regenerate with
  `make_triage.py`). The workers still hold the 260-finding ledger.
- ORDER FOR TONIGHT after the two final reviews: necessity (minimal causal table), sufficiency (plain-z panel), joint
  holdout and q holdout, EOS dumps; core about 6.65 GPU-h with the validation. The unshared-modifier stage is
  OPTIONAL and LAST (nearly implied once necessity is shown; ledger NFF-04).
- Composition claim, controls PREPARED (none run): the **unshared-modifier** control on the existing hybrid parent
  (`next/unshared_modifier.py`, `derive_shuffle_ckpt.py from-hybrid`; 2.4 GPU-h) — each emphatic keeps its true core
  and gets a modifier no other core uses; full and **relational** shuffled-parent maps over the whole inventory with
  a launcher for the unmodified parent trainer (`next/relational_shuffle.py`, `train_parent_map.py`; a new 8,000-step
  parent each: owner decision). Reading tables are in the tools' headers and in the plan.
- Causal table: 24 specifications; panel wrapper `next/run_iv_panel.sh`; minimal table first, with a stop rule.
- Holdouts prepared: joint {zˤ, ðˤ} (XJH), core-lane q (XQH); second exposure audit (`next/exposure_audit2.py`).
- EOS: dumps wrapper, adapter to the EXISTING D1 fit tool (`next/eos_fit_adapter.py`; no second fitter).
- Reading aids: `validation/mod_norms.py` (lane against interaction path), `next/unk_drift.py` (atomic `<unk>` row).
- Corrected in place, not installed: `acq/reuse/reuse_table.py` (content column of the no-capped variant),
  `acq/interp_ckpt.py` (validation before any write). The workers' copies are the old ones.
- Tests: 256 pure tests pass on the Mac (66 of 66 afternoon mutations killed); mutation runs `reviews/20261211_gap_cycle/MUTATIONS.json` and
  `reviews/20261211_afternoon/MUTATIONS_PM.json`. Tensor tests and every shell wrapper: NEVER RUN.
- Reviews of the afternoon, with prompts, in `reviews/20261211_afternoon/`: `NEON_FINAL_PART2.md`,
  `NEON_RESEARCH_ASSESSMENT.md`, `LUNA_IMPL_REVIEW2.md`, `NEON_FOCUSED_FINAL.md` (the last two: see the ledger for
  what was accepted and rejected). Idea inventory updated (`IDEA_INVENTORY.md`, section 2026-12-11).
- Reclassified wording (ledger NRA-02, NRA-03; numbers unchanged): the symmetric margin is negative FOR THE TESTED
  FORM; head-only / body-only scopes are negative FOR q.
- Budget caution: on the morning's estimates about 10-11 GPU-h remain of 60 after today's queue; the generated
  entries total about 10.5 h, of which 6.65 h core. Read the budget guard before releasing anything.
- Still owed tonight: the 9-11 December report PDF rebuilt with the day's results and copied to the Desktop.

## 2026-12-11 afternoon — gap cycle: implemented, reviewed twice, corrected; NOT run on a worker (Mac off the LAN)

RECONNECTION CHECKLIST (in this order):
1. Reload the ledger (repository: 299 findings; the workers still hold the 260-finding ledger of commit 70fe7b3).
2. Read both queues and today's science first: `R10n-REPH/XSH/REPS/XSF`, `R10r-*`, `summaries/day_20261211/day_final.json`,
   `zx2_contrasts_all.*`, `sx2_contrasts_all.*`, budget (`v3/budget_guard.py`), disk. Shuffled results are read with
   `reviews/20261211_gap_cycle/NDR01_SHUFFLED_CONTROL.md` open (the control is not what it was believed to be).
3. Validate the new code: `reviews/20261211_gap_cycle/VALIDATION_RUNBOOK.md` (stage to its own directory, CPU runner,
   then four HELD GPU smokes). Nothing is deployed before that; PATCHED is not VERIFIED.
4. Report PDF: add replications, sˤ, the analogical atomic control, NDR-01, the 9 December part; copy to `~/Desktop`.

Done on the Mac today (all committed locally, nothing pushed):
- Reviews stored with prompts in `reviews/20261211_gap_cycle/`: Neon design review (ledger NDR-01..10), Luna
  implementation review (LIR-01..12, OWN-45), Neon final review (NFR-01..15; its input was truncated by the tool: it
  did not see the pinned evaluator, the specifications or the ledger decisions). Confirmed findings corrected with
  regression tests after each review; rejected suggestions recorded with their rationale.
- Code in `experiments/r9/next/` (isolated): `intervene.py`, `eos_replay.py`, `eos_dump.py`, `derive_eos_ckpt.py`,
  `identity.py`, `identity_extract.py`, `holdouts.py`, `build_twin_panel.py`, `access_gate.py`, `shuffle_audit.py`,
  `derive_shuffle_ckpt.py`, `validation/` (comparison tools, runners, 12 intervention specifications, queue entries).
- Tests: 165 pure tests pass on the Mac; `tests/test_intervene_torch.py` (17 tensor tests) has NEVER run; mutation run
  91 of 91 killed (`reviews/20261211_gap_cycle/MUTATIONS.json`), pure parts only.
- NDR-01 (shuffled control): measured; impact note revised after the final review: hybrid − shuffled stands as a
  measured difference with NO single-factor reading (my first reinterpretation is withdrawn, ledger NFR-05); the
  shuffled 0.22 is "judged marked at that position", not a rate of zˤ; shuffled seeds 2 / 3 share one parent and one
  map. The two map extensions are diagnostics only; the decisive control is a new parent pretrained with a
  structure-preserving derangement (owner's decision, not queued). The per-feature audit runs in the CPU validation.

## 2026-12-11 10:50 UTC — gap cycle started on the Mac (nothing deployed); owner disconnecting

- Both queues run on their own (gates REPH and REPS released without the Mac; verified 10:33 UTC). Mac-side waiters stopped.
- External design / methodology review stored: `reviews/20261211_gap_cycle/NEON_DESIGN_REVIEW.md` (+ prompt). Verified so far:
  the shuffled arm's map (158 entries, built from the parent languages) does not cover 28 of 67 Kabyle segment types
  (12.1 % of tokens: every emphatic, ħ ʕ β ç ʝ and all geminates), which therefore keep their TRUE features in the
  shuffled arm (CPU check on `FROM-PEER/R10-SHUF-XZ`). To record as a ledger finding; it changes how hybrid − shuffled is read.
- New code, isolated in `experiments/r9/next/` (NOT on the workers, NOT verified): `intervene.py` (interventions through the
  pinned evaluator), `eos_replay.py`, `identity.py`, `holdouts.py`, `build_twin_panel.py`; pure tests green (84);
  `tests/test_intervene_torch.py` not yet run (worker CPU, `UPB_MODEL_TESTS=1`).
- Still to do in this cycle: ledger entries for the review points (accepted / rejected with rationale), recogniser-side
  extractor for identity, EOS trajectory dump + derived-checkpoint tool, accessibility factorial, mutation tests,
  Codex review, corrections, final Neon review. Then the evening deliverables (readouts, ledger, report PDF to Desktop).

## 2026-12-11 09:45 UTC — atomic control read; day queues verified running without outside help

- Atomic control (panel, 150 tokens): seen arm 0.40, held-out arm (zˤ = unknown row) 0.42 [0.34, 0.50], false alarm 0.04:
  the floor for a model that cannot know the segment is 0.42, not 0.20. Hybrid held-out 0.73: +0.31 [0.20, 0.40] above it;
  flat 0.20 and shuffled 0.22 are BELOW the atomic floor. Cross checks COMPLETE (200 standard rows, 146 panel rows).
  Analogical atomic control (derived row for zˤ): 0.27 [0.20, 0.35], below the unknown-row arm (−0.15 [−0.23, −0.07]).
  Files: `summaries/morning_20261211/xz2_contrasts_final.{json,txt}` (worker 1), report rebuilt (section 5).
- `R10n-REPH-GATE` COMPLETE at 09:34 UTC with no intervention; `R10n-REPH-R10-HYBRID-A4K-S2-TRAIN` running. Worker 2:
  first hybrid reuse panel COMPLETE, second running, `R10n-REPS-GATE` next.
- Keeper defect found and corrected on both workers (ledger OWN-44): worker 1's cron keeper had been exiting at its own
  lock since 03:40 UTC. The repository ledger has 261 findings (OWN-44 added after the installation); the workers hold the
  260-finding ledger of commit 70fe7b3, whose gates are unaffected (OWN-44 blocks no stage).
- Budget at 09:35 UTC: 33.8 h used of 60. Listening: 42 word cases, second reference-retrieval pass running on worker 1
  (`listening_lab_packs/listen_v1/words_second_pass.log`); generation and pack build are queued last on worker 1.
- This evening: read `summaries/day_20261211/day_final.json` and the two contrast tables, both workers' queues, rebuild the
  PDF (also the 9 December part: R9 recovery and parents), verify OWN-39 / OWN-40 with their execution evidence.

## 2026-12-11 10:00 UTC — day queues under the 60 GPU-hour authorisation (both workers autonomous; no outside session needed)

- Owner GO (morning of 2026-12-11): total budget 60 GPU-hours inclusive. `audit/budget_ceiling.json` = 60 on both workers
  (previous file kept beside it). Ledger rebuilt on commit 70fe7b3 (260 findings; stages REPH, XSH, REPS, XSF; decision
  record OWN-43) and INSTALLED on both workers with its repository tests evidence (previous ledger and evidence kept as
  `*.before_<stamp>`); the gates of C6ZH, HYB, R10_RELEASE (worker 1) and C6ZS, EXT2 (worker 2) are COMPLETE on it.
- Generator: `experiments/r9/night/make_day_entries.py`; entries on the workers in `summaries/day_20261211/entries/`.
- Worker 1 (lane dgx1r9x), in order: rest of `R10q-*` (atomic panel readouts, cross checks, `R10q-XZ2-FINAL`, tables);
  `R10r-XZ2-ATOM-XZ-ANALOGY` (derived checkpoint `runs/R10-ATOM-XZ-ANALOGY`, record `train/derivation.json`); stage REPH
  (hybrid seen + zˤ-held-out, seeds 2 and 3, with panel readouts); stage XSH (hybrid with sˤ held out; sˤ panel
  `panels/acq_xz/kab_sx2.jsonl`, 58 rows, 60 tokens); `R10r-EOSDIAG-HYBRID-XZ-THR-M3`; `R10r-FETCH-*` + panel readouts of
  worker 2's arms (each fetch waits up to 7 h, without GPU, for the peer's checkpoint index); `R10r-DAY-FINAL`
  (CPU: `summaries/day_20261211/{zx2,sx2}_contrasts_all.{json,txt}`, EOS checks, listening pack, report HTML);
  `R10r-LAB-GEN-*` and `R10r-LAB-BUILD` (word list with verified human recordings, Simple listening view).
- Worker 2 (lane dgx2r9z), in order: `R10r-REUSE-HYBRID-R10A4K`, `-R10XZ` (cross-voice reuse of the hybrid arms); stage
  REPS (shuffled seen + held-out seeds 2 and 3, flat held-out seed 2); stage XSF (flat and shuffled with sˤ held out);
  `R10r-MORNING-W2C`.
- Every training stage is released by its own gate entry (budget guard at 60, arm-command check on the pinned revision 3,
  ledger gate, release); a failed gate leaves its arms HELD and the later entries still run.
- NOT queued (not ready, need reviewed code): inference-time feature ablations, consonant-identity analysis, D1-style EOS
  head refit, /q/ held-out arms, Mixed23 column, recovery of the invariance / REPA hypotheses (RV-06, RV-10 deferred).
- Listening laboratory: `tools/listening_lab` (Simple view = `index.html`, Research view = `research.html`; `words.py`
  reference retrieval from Wiktionary / Commons / Lingua Libre; `run_listen_pack.sh refs|build`); packs on worker 1 under
  `listening_lab_packs/{focus_20261211,listen_v1}`, served on the LAN (tmux `upb-lab`, port 8765).
- Listening candidate (explicit choice, not "the newest"): `R10-HYBRID-A4K` step 1,000 raw. Owner's listening notes of the
  morning (Italian and English very good, Swahili promising, EOS problems on African languages) are subjective and exploratory.

## 2026-12-11 09:30 UTC — night read, failed evaluations recovered, held-out panel complete for hybrid / flat / shuffled

- Start here: `reviews/20261211_morning/report/UPB_REPORT_20261209_11.pdf` (source `build_report.py`, `charts.py`; numbers of
  the held-out panel from `xz2_contrasts.json`), `reviews/20261211_morning/LEDGER_RECONCILIATION.md` (all 259 findings),
  `reviews/20261211_morning/NEXT_STAGE_PLAN.md`. Ledger first, as always: `python3 experiments/r9/v3/audit_ledger.py check
  reviews/20261210_neon_r3_audit/AUDIT_LEDGER.json` (259 findings, consistent).
- Night: both lanes finished (worker 1 05:46, worker 2 06:07 UTC). Two groups FAILED and stay failed in the queues: six atomic
  evaluations (revision-5 checkpoints queued on the revision-3 import path: evaluator refusal, OWN-39) and 13 held-out
  panel readouts (46 of 146 rows had a prompt inside the panel, OWN-40).
- Recovery (no checkpoint and no evaluator byte changed): import root `evalroots/v5` on worker 1 passed with `--cpe-root`;
  smokes `runs/AUDIT-EVIDENCE/atomeval_smoke_{A4K,XZ}` COMPLETE; replacement panel `panels/acq_xz/kab_zx2.jsonl` (146 rows,
  151 tokens, prompts without zˤ); every system read on worker 1 with one scorer into `runs/XZ2/<SYSTEM>`; peer checkpoints
  under `runs/FROM-PEER/` (verified against their index). Two independent reviews (`NEON_V5_EVAL_REVIEW.md`,
  `NEON_CHECKS_REVIEW.md`), each finding verified; ledger OWN-39..42, NEL-01..10, NCR-01..07.
- Queue of worker 1 (lane dgx1r9x, entries `R10q-*`) runs without any outside session: four standard atomic readouts, two
  atomic panel readouts, cross checks, then `R10q-XZ2-FINAL` (CPU: `summaries/morning_20261211/xz2_contrasts_final.{json,txt}`,
  listening pack rebuilt and packed, report HTML rebuilt in `report_20261211/`) and `R10q-MORNING-W1E` (tables with the atomic
  pairs). Worker 2: `R10q-EOSDIAG-FLAT-A4K-S3-THR-M3` done; nothing pending. No training is queued.
- Result so far (panel, 150 zˤ tokens, 122 speakers, coverage complete): held-out recall hybrid 0.73 [0.66, 0.80] (FA 0.04),
  flat 0.20, shuffled 0.22; hybrid − shuffled +0.51 [0.42, 0.59]. One seed. Atomic control pending at the time of writing.
- EOS: caps are mostly non-speech tails after complete content, present in replay-only controls, seed- and weights-dependent;
  threshold −3 in free running removes about 70 % of the caps with no measured truncation (`summaries/morning_20261211/eos_*`).
- Listening laboratory: tool `tools/listening_lab` (repository and worker 1 `tools/`), pack
  `listening_lab_packs/focus_20261211/pack/index.html` on worker 1, served on the LAN by tmux session `upb-lab` (port 8765).
- Budget: 31.6 h used at 07:55 UTC, about 34 of 36 when the queue ends. The next stage needs a new authorisation (plan).
- Not done: Mixed23 column of the pack (no generation with complete provenance found), free-text cases (the evaluator path
  for rows without a recording is not validated), human references other than the evaluation recordings, RTF.

## 2026-12-10 20:45 UTC — third review (quality of the fixes) reconciled; nothing installed on the workers

- Neon's review of tonight's fixes: `reviews/20261210_neon_r3_audit/NEON_FIX_QUALITY_REVIEW.md` (20 findings). Each
  read against the code, the in-use ones against the live queues and real exports. Ledger: NFQ-01..18 (238 findings,
  consistent, built in the repository; the workers keep the ledger of commit 91c665b, whose gates are unaffected).
- No damage tonight: the 22 commands rewritten by `qsave_final_only.py` are correct, the three dependencies removed
  by `qundepend.py` were order-only, the real exports have complete positions and identical real-recording scoring.
- Corrected in the repository (commits 9a4741e and the following one), with tests: `xz_table.py` (FA bound order,
  shared inventory, no coverage against the model's own tokens), `budget_guard.py` (fail closed, stale peer charged
  once), `readout_check.py` (positions, real recordings), `audit_ledger.py`, both queue editors, three edges of the
  undeployed worker tools.
- NOT INSTALLED on the workers (installing gate / readout tools on running workers needs the owner's GO). Consequence
  for the morning: the automatic tables are produced by the deployed `xz_table.py`, whose FA sensitivity range is
  printed (for, against) under a label saying (against, for). The report recomputes every coverage / sensitivity line
  with the corrected tool from a scratch copy on the worker (`/tmp/toolstrial/`, reads only).
- 20:50 UTC, owner GO: the four corrected tools (`v3/budget_guard.py`, `v3/audit_ledger.py`, `v3/readout_check.py`,
  `acq/xz/xz_table.py`, repository commit 9a4741e) INSTALLED on both workers, previous files kept beside them
  (`*.before_review3_<stamp>`). Checked after it: pinned trainer sources intact (0 of 19 differ, digest 3195989e),
  ledger consistent, the installed gate refuses C3 / C5B only for the evidence their own chains produce (as before),
  the installed budget guard returns COMPLETE on the real queues (12.17 h used). The morning tables therefore print
  the corrected FA order (against, for); the note above about recomputing applies only to tables written before 20:50.
  To add to the ledger at its next build (NFQ-01, 02, 04, 05, 07..10: installed; still PATCHED, not VERIFIED).
- 21:30 UTC, owner GO (storage maintenance, worker 2): categories A / B extended to worker 2 and the returned smoke
  tests of 2026-12-09 cleaned, checkpoint payloads only, with `ops/prune_validation_artifacts.py` (new `--tree` mode,
  tested). Manifests written before removal: `summaries/cleanup_20261210/prune_manifest_w2.json` (54 files of 29
  runs, 104.8 GiB) and `prune_manifest_w2_returned_smokes.json` (39 files of 18 sub-runs, 152.1 GiB), every file with
  the sha256 of its checkpoint index; dry-run copies kept beside them. No refusal: no RUNNING / PENDING / HELD entry
  of any of the 11 queue files, no ledger evidence and no run configuration names a removed file (the two runs the
  audit flagged are named only by finished entries and by evidence JSON files, which stay). Kept: configs,
  telemetry, results, logs, source hashes, indexes, verdicts, generated audio; 5 `.pt` files of the returned tree
  that are not finished-sub-run checkpoints (24 GiB) were not touched. Free 267 -> 512 GiB; pinned sources intact;
  gate verdict of C5B identical before and after; the running job was not touched.
- Takeover evidence of 2026-11-28 copied out of `/tmp` on worker 2 to
  `~/fable-upb-staging/preserved_tmp_evidence_20261210/upb_takeover_cpu_20261128` (13 files, 12 GiB) with
  `upb_takeover_cpu_20261128.SHA256SUMS` computed on the originals and verified on the copy. Originals not removed.
- Protected archives, the 338 GiB mirror, ASR backups, scientific checkpoints: untouched.
- Proposal for the checkpoint lifecycle: `reviews/20261210_storage_audit/CHECKPOINT_LIFECYCLE_PROPOSAL.md`
  (nothing implemented, nothing deleted).
- Open after this review: NFQ-12 (two points), NFQ-15, NFQ-16, NFQ-17, NFQ-18; W2_DEPLOY stays blocked.
- Storage audit of both machines (read-only, owner request 20:50): `reviews/20261210_storage_audit/STORAGE_AUDIT.md`
  when the background audit finishes. Nothing is deleted by it.

## 2026-12-10 19:45 UTC — overnight campaign running on both workers; R4 / R5 stages queued behind their gates

Read first: `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md` (218 findings; the ledger decides every release),
`OVERNIGHT_PLAN_20261210.md` (plan + three addenda, all written before results), `reviews/20261209_r9_recovery/ACQ_READOUT.md`
(17:05: second seed).

- **Budget**: ceiling 36 GPU-h (owner 17:00), file `audit/budget_ceiling.json` on both workers; ≈ 9 h used at 19:45;
  projected 31-35 h on measured durations (training 0.23-0.25 h, evaluation 0.20 h, reuse panel 0.34 h).
- **Worker 1** (lane `dgx1r9x`, worker safeguards v2): C1 and C5 done, HYB running, then C2, C3, C4, C6ZF, C6ZH, EXTW
  (revision 3), morning tables, held-out panel readouts, then `C4_DONOR` (revision 4, `v4/`) and `C6ZA` (revision 5,
  `v5/`). Work until ≈ 09:00 UTC if every gate passes.
- **Worker 2** (lane `dgx2r9z`, worker safeguards v1): EXT finishing, then C6ZS, C5B, EXT2, peer reuse panels, three
  fallback reuse panels, morning tables. Work until ≈ 07:00 UTC. Order-only dependencies between stages were removed
  there (ledger OWN-34): a failed stage cannot strand the later ones.
- **Trainer revisions**: 3 (`v3/`, digest 3195989e, pinned, untouched), 4 (`v4/`, b007b630: history noise in the margin
  pass; CPU evidence complete; GPU smokes are part of its stage), 5 (`v5/`, 473ee7de: atomic vocabulary extension;
  tests / mutations and CPU validation in progress at 19:45 — its stage stays held until that evidence exists).
- **Queue safeguards v3** (GPU lock, control-group supervision, recovery from checkpoint, lease rule): in the
  repository only, NOT deployed. Two review rounds say "do not deploy"; ledger stage `W2_DEPLOY` has 25 unresolved
  findings (procedure rewrite, attempt manifests, CPU-only enforcement). Draft procedure: `W2_DEPLOY_RUNBOOK.md`.
- **Readouts**: every phonetic readout carries alignment coverage, the paired difference on common scored sentences
  and missing-sample bounds (`acq/xz/xz_table.py`; morning tables). Second seed: acquisition and preservation
  replicated; frame caps and host-text transfer NOT replicated (the bridge's cap reading is withdrawn, OWN-33).
- **DISK, resolved 20:28 UTC** (owner GO for categories A and B): 187 GB of checkpoint copies of completed smoke and CPU
  validation runs removed on worker 1 (manifest `summaries/cleanup_20261210/prune_manifest_w1.json`; evidence, logs,
  configs, digests kept; scientific checkpoints untouched). Free 401 GB: the whole queue, the revision-4 and revision-5
  stages included, fits above the reserve. Stage smokes now drop their checkpoint copy after a passed verdict.
- **DISK (found 20:10 UTC, ledger OWN-38)**: worker 1 had 238 GB free; the launcher refuses a training below 125 GB.
  Unstarted trainings on both workers now keep only their final checkpoint (5.5 GB instead of 13 GB per arm). Worker
  1: the revision-3 stages fit only just (≈ 115 GB needed, 113 GB usable): the last ones may be refused by the
  free-space check; `C4_DONOR` and `C6ZA` need freed space. Nothing was deleted: which finished artifacts may be
  removed or moved (CPU validation runs, smoke run directories, intermediate checkpoints of evaluated arms, ≈ 170 GB)
  is an owner decision. Worker 2 has ≈ 80 GB of margin above the reserve.
- **Revision 5** validated on the CPU at 20:05 (first verdict failed on its own criterion, kept; ledger OWN-37): the
  gate of `C6ZA` now refuses only for the evidence its own chain produces.
- **Morning**: `summaries/overnight_20261210/tables_w1*.txt`, `tables_w2*.txt`, `morning_*.json`, `xz_*.json` on the
  workers; listening pack `listening_packs/latest_r10` (worker 1).

## Current state — 2026-12-10 16:25 UTC: autonomous overnight campaign running

Read first: `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md` (144 findings), then `OVERNIGHT_PLAN_20261210.md`
(what runs, why, criteria and branches fixed in advance), then this section. Nothing here needs the Mac or a session.

- **Worker 1**, lane `dgx1r9x` (worker safeguards v2): second-seed control running → C1 (stage smoke, gate job,
  `R10-FLAT-A0-ANC`, `R10-FLAT-A4K-ANC`) → C5 consolidation (`R10-FLAT-CONS`, `-CTL`) → hybrid pair → C2 scope
  (3 arms) → C3 margin (2) → C4 history noise (+ guidance-1 readouts) → composition screen (flat, hybrid) → trimmed
  parent pair → `R10n-MORNING-W1`. Ids `R10g-*`, `R10n-*`; 14 trainings queued, each with raw and EMA readouts.
- **Worker 2**, lane `dgx2r9z` (single active lane): stage EXT released by its own gate at 16:19 and training
  (`R10-FLAT-A4K-S3`, `A0-S3`, `A4K-VD5`, `A4K-F1`, `A4K-2K`) → reuse panels (VD5, F1, then worker-1 checkpoints
  fetched and verified: S2, ANC, CONS, CONS-CTL, S-NOSPK, CONS EMA) → `R10n-MORNING-W2`.
- **Each stage** releases itself on the worker: stage smoke → gate job = budget guard (26 h ceiling, both machines'
  `R10*` entries) + explicit-recipe check + ledger gate + `qrelease.py`. A failed stage stays held; the next starts.
- **Keeper** (`night/night_keeper.sh`, cron every 10 min on both): restarts the lane worker if its session ended,
  page-cache guard, peer sync, queue snapshots, listening-pack loop (`listening_packs/latest_r10` on worker 1).
- **Morning**: `summaries/overnight_20261210/tables_w1.txt`, `tables_w2.txt`, `morning_w*.json` on the workers
  (pairs read only if both readouts pass `readout_check.py`); then: update the ledger (promote or not the findings
  resolved by evidence only: NA-D03H, NA-D09a, NQ-F12), write the consolidated report.
- **Budget**: ≈ 3.6 h spent before the night; ≈ 12 h (worker 1) + ≈ 7 h (worker 2) queued; guard refuses above 26 h.
- **Not running**: worker deployment on worker 2 (`W2_DEPLOY`, 10 open findings), `train3.py`, gated directions.

## Current state — 2026-12-10 15:45 UTC (corrected campaign, autonomous execution)

Start from the audit ledger (`reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`, rules in `AGENTS.md`), then this
section, then `NEXT.md`. Owner authorisation 2026-12-10 15:40: corrected campaign C1 onward within the 26 GPU-hour
ceiling, second seed of the bridge arms with a matched control, worker deployment on worker 2 in a safe window;
both machines keep working without approval at intermediate milestones; ledger gates decide every release.

- **Code revision**: revision-3 acquisition trainer, source digest `3195989e…` (`v3/SOURCES.sha256` on both workers).
  `train3.py` refuses to run. Any change to a listed source = new revision = full re-validation (AGENTS.md).
- **Done**: implementation audit (two external reviews + second review, 118 ledger findings); bridge C0:
  `R10-FLAT-A4K` and `R10-FLAT-A0` against their historical counterparts, raw and EMA; **G3 PASS**
  (`reviews/20261209_r9_recovery/ACQ_READOUT.md` 14:55, 15:25).
- **Worker 1** (lane `dgx1r9x`, worker safeguards v2): second seed `R10e-FLAT-A4K-S2` → its control `R10e-FLAT-A0-S2`
  (raw + EMA readouts each) → `R10g-C1-SMOKE` → `R10g-C1-GATE` (checks the arm commands, computes the C1 gate,
  releases) → `R10g-FLAT-A0-ANC` → `R10g-FLAT-A4K-ANC` (raw + EMA readouts). The chain runs without the Mac.
- **Worker 2** (serial gate; worker still safeguards v1): reuse panel of the corrected donor arm, raw then EMA
  (`R10f-REUSE-FLAT-R10A4K`, `…R10A4KE`; checkpoint copied from worker 1, digest checked in the preflight).
  Pending there: worker deployment (independent review requested; `qdryrun.py` lists 17 historical entries to HOLD
  first; lane `dgx2r9y` has a stale RUNNING entry to examine).
- **GPU budget** (ceiling 26 h for the corrected campaign): bridge 1.3 h; second seed ≈ 1.3 h; reuse panels ≈ 2.8 h;
  C1 ≈ 1.4 h; smokes ≈ 0.3 h. Committed ≈ 7.1 h.
- **Open in the ledger** for later stages: C4 (history noise: NA-D03H, NA-I03), C5 (known-language path: NA-D09a,
  NQ-F12). Deferred with mitigation: 26. Nothing blocks C1-C3 except their own stage smokes and command checks.
- No push, no client resources, provenance archives untouched.

## Latest controllability and donor-access milestone — 2026-12-06

The corrected full-checkpoint evaluator loaded complete `flow_lm` plus UPB
state, fixing the previous CPE-only overlay contract. DGX1 completed matched
C 2K/4K/8K and reduced-LR 4K readouts; DGX2 completed Kabyle and Tamil B
access probes, and DGX1 completed the same Tamil probe with C. STIT
`observe-audio` returned operational PASS for every 64-output panel. The
calibrated Tamil `/ɖ|d/` probe is valid (held-out AUC .999), but B/C are mixed
on seen versus novel words. Kabyle `/ðˤ|ð/` remains INCONCLUSIVE because the
pooled real-speech cell is rejected and generated true/null/wrong conditions
do not separate. No acoustic winner or donor-acquisition claim is promoted.

Exact evidence and the native schema-extension blocker are in
`reviews/20261206_upb_controllability/REPORT.md` and `DONOR_READINESS.md`.
The next valid milestone is a schema-extension contract test and bounded
250/500/1K encoder-only/selective/joint pilot after donor license and
speaker/lexical-disjointness records are bound. Do not start a long donor
training run from the current fixed seven-language schema.

## New active experiment — 2026-12-05 evening

Current execution correction: the A20H hybrid arm completed successfully
(`A20H-v1-train-hybrid`, result SHA
`007fdf630bd8fcea5510c1175657d848821266f446f7e80c277917f1bc66d5e5`). The
matched permuted-placement control also completed successfully on DGX1 GPU 0;
its corrected acoustic evaluation is queued. DGX2 has started the new,
inference-only `P3A-GPU-R1` experiment on GPU 0 after B-LAYER R2 completed.
P3A is the preregistered Fable teacher-forced counterfactual access test; it
does not retrain or change weights and its result is exploratory, not a
free-running acoustic claim. Its preregistration is
`experiments/PREREG_P3A_GPU_R1.md` (SHA-256
`59c6943384cdf6b92fceadf537e4817b8600e8f074c34934a546cebf0fe7c4bf`).

P3A completed on DGX2 in 36 seconds with 220 item records and result SHA
`9071602d89e5c9f572c03d908dffc905bf9afd6f6a2ceb1bac666a724b53b869`.
The `a↔i` control was positive and localized; `t↔d` and `k↔ɡ` were the
strongest access signals. Spanish, Italian and Dutch rhotic cells were weak or
mixed, so they remain unresolved; gemination and vowel cells are exploratory.
The result is teacher-forced access/localization only. The chained P3B
free-running guidance diagnostic is now running on DGX2.

The first A20H evaluation attempt (`A20H-v1-eval-20261205T202157Z`) is
preserved as a technical `BLOCKED`/queue `FAIL`: the queue passed literal
`RUN:A20H-v1-train-hybrid` strings to `a20h_eval.sh`, whose contract expects
concrete run directories. No GPU generation or scientific readout occurred in
that attempt. Both 800-step training checkpoints are valid and hashed; the
corrected no-retraining readout `A20H-v1-eval-repair` is queued with those
absolute run directories.

The legacy parity drift is now explicitly rebased: the corrected evaluator
uses the local `A20H_REBASE_REQUIRES.sha256` manifest and records the old
`0/3` as `legacy_parity_drift`, while generating current-source `held+fac`,
`held+hyb` and `held+hybp` in one matched process. `A20H-v1-eval-rebase` is
running on DGX1 GPU 0 without retraining; its patched evaluator hashes and the
rebase preregistration are recorded in the queue.

STIT evaluator correction: the licensed, pinned speaker evaluator used on both
DGXs is RawNet3 VoxCeleb12,
`espnet/voxcelebs12_rawnet3@153240190990fb4120e0aceafaa3ef57773f830d`,
checkpoint SHA `d5a0511ab1f073f1a8c9e2e2b82776433d4ec37b0a7f2b84a105dcb00a9a508a`.
The approved STIT path excludes WavLM here because its license was not
verified. Existing DGX2 4K WAVs were rescored without regeneration: 1,232
observations, 1,206 measured, 26 low-level abstentions, 603 OLD/NEW pairs.
This is diagnostic speaker preservation, not a phonetic PASS. Readout hashes:
manifest `483f2307c705054211e348dffc3b3a4a27e2272525cd65048f17d644413d0a77`,
provenance `36517114acdf361b3c7b42fb70553dd0428b0b22c89f27a6e0a9940b2c1654af`,
observations `485ef687ab2dbb18bf1bc715eba1022d2d4747687089ecc7e0e8b0423e944579`,
summary `ffa0360164d633e46c7ef8c52e88250422771d059c8a0219597e19423116bac4`.

The queue-authorized A20H-v1 branch is now running on DGX1. This is a new,
non-A10F/non-VI-B experiment selected from the Neon/Fable/Sol/DeepSeek
roadmap: a matched hybrid segment-plus-gated-modifier lane versus a
within-context permuted-placement control, following the A20G/U3
composition signal. The preregistration is
`regression/weekend2_dgx1/a20h/PREREG_A20H.md` (SHA-256
`256f74e348249cccce5e33040bd3dbebb1d5d8c81b2d8199e9eef2a628ff223a`).
The first training arm is `A20H-v1-train-hybrid`; the permuted control and
matched acoustic evaluation are chained behind it in the canonical DGX1
queue. No result is inferred until parity, full clip coverage, calibrated
Kabyle probes and EOS/cap checks complete.

## Latest verified execution — 2026-12-05 evening

The authorized NEW G2PMT continuation reached the matched 18,250 endpoint
with verified artifacts. The separate OLD/NEW 4K readout is complete and is
recorded in `reviews/20261205_g2p_4k/matched_4k_readout.md`. The 4K retention
gate remains `FAIL` because of the Swahili gross-error regression; AM and HA
show useful but not promotion-qualified changes, while Yoruba duration/EOS
requires targeted follow-up. This does not alter the historical 2K verdict.

DGX2 then started `W2-BLAYER-INTERF-R2-live-20261205` from the existing
approved queue entry. DGX1 exposes only GPU 0; no historical artifacts or
source identities were changed.

The B-LAYER R2 interference run completed with `SELECTED` and produced
loadable LS/NMS/Sparse candidates. It is not an acoustic result. The existing
matched evaluation contract is now running as
`W2-BLAYER-EVAL-R2-live-20261205`; its output must be read with the pinned
dev/stress/DEVX and 36-clip tie checks before promotion.

That evaluation has now completed its technical contract: `COMPLETE/PASS`,
36/36 tie parity, result SHA
`d33a7639e55620785b33b51476f3b72094e26d88bad06535dbaa4d28ae37d8bd`. The
recognition readout is `PARTIAL` with no paired PER deltas; the valid-cell
exploratory dev PER is worse than base for LS/NMS/Sparse. The candidates are
therefore not an acoustic or universal-backbone win and remain research-only,
EOS-limited artifacts. Full readout and hashes are in
`reviews/20261205_blayer_r2/readout.md`.

## Continuous-research boundary — 2026-12-05

The A20G free-running follow-up is complete without retraining. The three
existing factorized/shuffled/atomic checkpoints each produced 288 outputs from
matched items, independent same-speaker prompts and seeds 11/29/47. STIT audio
integrity and timing were measured; greedy XLS-R/espeak content observations
are exploratory because the Kabyle/contrast calibration cell is absent, and
speaker preservation is UNSUPPORTED because the approved RawNet3 model is not
cached on DGX1. The bounded acoustic conclusion is INCONCLUSIVE: no coherent
factorized win over both controls, but no evidence that the hypothesis is
false. Exact report hashes and per-condition numbers are in
`reviews/20261205_compositional_a20g/free_running_readout.md`.

The canonical public source is `mynah-s2s` `main` at
`8b6cc4b959bde7f1379857ebf8abd8c00ae51ba2`. Both DGXs have a separate
immutable staging copy `source-baselines/mynah-s2s-8b6cc4b`; the historical
`c6b6f4b` archive remains in place for old lineage. Direct imports from the new
copy resolved to the expected `ipa_words.py` and phoneme frontend on both
hosts, with identical hashes; independent SW/AM v2 smoke passed on both.

The immutable Mixed23 checkpoint is identical on both hosts:
`model.safetensors` SHA-256
`08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e`;
tokenizer SHA-256 is
`d2acc81a40a124ed3030ddfc20baf96a9c817378d71e713e1f53398261f7d66f`.
STIT imports from the staged `986d853` source on both hosts, version `0.1.0`,
with identical capability JSON SHA-256
`73879a2a617497721a52eb121a7c31b9886d4be8b23c7d7e14dc6370dc3ee099`.
The five reviewed UPB coordinator scripts have identical hashes on both DGXs
and match the local canonical copies; UPB source identity remains
`daf8d3e4824ea0ce048f8ecd58d079df26aa6f53`.
The release mirror is now also aligned to the public inference source at the
next safe boundary: `upb_tts.py` `3359ec55…`, `encoder.py` `925ce3e1…`,
`phonetics.py` `de73c8d7…`, `serving_bridge.py` `2dd0c588…` and legacy
`g2p_espeak.py` `d5703cc6…` match on both DGXs. The update was doc-only and did
not touch any active training process or checkpoint.

The bounded HF model-card review is published without changing weights,
manifests or immutable revisions: UPB README commit
`821d426cee795e2548704b8d1a511f4c21d5f786`, multilang README commit
`7066fc310bd476d5ead463f5d72c27611eebced4`. The UPB strict-holdout count is
`2112` rows in the exact released encoder manifest. The multilang immutable
manifest still contains its historical external-attribution field; the current
README does not repeat it or make a current runtime attribution from it.

At this boundary, DGX1 `A20G-cpe-contextual-factorized` and its matched
`A20G-cpe-contextual-shuffled` arm both returned code 0 but queue taxonomy
`INCONCLUSIVE` because artifact completeness was not verified; neither is a
scientific negative. The shuffled result completed 800 steps with 1,090
`ɡ`-containing rows removed and checkpoint SHA `53e006bc…`; the atomic control
is now running. On DGX2 the first `G2PMT-4K-OLD-20261205T165908Z` attempt ended
without `results.json`; the worker restarted the same immutable continuation
safely from step 17250 and is now producing the 17,800 milestone. The
original 2K evidence remains authoritative until the 4K artifact and readout
are complete.
Agents may proceed with independent eligible roadmap experiments and must
append their exact source identity and findings here/`NEXT.md`.

## Live verified state — 2026-12-05 (Codex consolidation)

- Both DGX queue workers are alive and were inspected over SSH. DGX1 has completed recovered B10P generation and its
  detached CPU scoring/readout; DGX2 is idle only because its admitted queue has no runnable work, with
  the bounded idle acknowledgement and watchdog active. No local shared-file or queue-writing Claude process was found.
- A20P is complete after salvage readout: 3,488 merged records, `PASS` / `SUPPORTED`, with verified ceiling artifacts and
  3/3 identity parity. Do not restart it.
- B10P's original relative-prompt-path failure is preserved as `INCONCLUSIVE`; the corrected recovery passed destination
  preflight and an 8/8 CPU smoke with bitwise parity, then completed 2,040/2,040 GPU clips and full CPU readout. The
  preregistered readout is `FAIL`: selected `b11+raw/j2/f6` has confirm early-failure delta 0.0 [0.0, 0.0] over 42
  items and no material-loss signal. Do not treat this as a technical failure.
- G2P factorial and Amharic enrichment artifacts on DGX2 are complete and collected. The factorial interpretation remains
  diagnostic (new-trained sw/am harm, serving-new-label E4 approximately zero); AMX pooled E5 remains `INCONCLUSIVE`.
- Current Tamil real-speech calibration is cell-specific: ɖ|d, ɻ|r, and ʈ|t validate only in their reported pooled/medial
  cells; ɭ|l validates only final; ɳ|n is rejected in pooled, medial and final. Synthetic readouts must use only these
  validated cells. All five report/registry pairs are now complete; no duplicate validator was launched.
- Local v2 G2P changes add opt-in Swahili stress and conservative Amharic sixth-order handling. The committed baseline
  is worktree commit `ab7f155`; a bounded follow-up places stress before the syllable onset and runs the Amharic
  sixth-order policy before `b→β`. The follow-up passes 826 targeted tests and is preserved as patch SHA256
  `77d7707d...` because the shared worktree Git metadata is not writable. Its audit finds SW stress-free labels
  unchanged over 49,492 train rows and AM changes in 79/13,605 train rows; the existing 99-row validation panel is
  unchanged. The overnight model result remains tied to the older `3cab5b8` tables. STIT phoneme compatibility on
  the actual NEW manifest is a WARNING (148 non-NFC rows and two Hausa `j̰` byte-fallback occurrences), not a clean
  PASS. No public artifacts or model weights were modified.
- The actual overnight G2P execution is now attributed to the composite `code-phon-060` runtime plus the explicit
  `code-g2p-3cab5b8` v2 table snapshot; both DGX source captures are persistent under the dated consolidation review.
- Repository consolidation found different partial STIT trees on DGX1 and DGX2 and an unverified coordinator label
  `91fa20f`; immutable source archives and the active queue implementation are preserved under the dated
  consolidation review. Reviewed STIT `986d853` is now staged and source-identity checks pass on both workers;
  the worker enforces the manifest before a future main command. Historical queue entries remain HELD and keep
  their original incomplete provenance.

## State at 2026-12-04 midday (dated block; supersedes the morning block where they differ)

Authoritative summary: `CURRENT_STATUS.md`; review evidence `reviews/20261204/`. Changes vs the morning block:
- "corrected replay (root cause SUPPORTED)" → one cause; corrected replay-only still FAILS completeness (Tamil 1500,
  Kabyle 4000) and content (Kabyle 4000).
- H1 reuse: q|k host d .10, zˤ|z .21 (vs .72 / .87 in Kabyle); binding carried by voice, not tag; located in the adapted
  backbone. H1KV floor-controlled voice effect INCONCLUSIVE (+.184 [−.026, .385]).
- Every PASS listed above is a gate result with 5c NOT_MEASURED.
- Worker A idle at ≈10:45 UTC (H1KV, R4x, Rx9 done) → universal track; worker B: PX-ta-eval running → PX gates → CUM3.

## State at 2026-12-04 morning (dated block; supersedes the 2026-12-03 snapshot below where they differ)

Evaluator limits (apply to every line): recogniser content calibrated for cs de en es fr it only (others
exploratory); leakage detectors uncalibrated → lower bounds ("not detected", never "absent"); hidden-state probes
validated on their own language and cells only (Kabyle ħ|h probe does not transfer); contrasts of the 23 original
languages NOT MEASURED; **no listening anywhere**. One training seed per arm.

- Validated: corrected replay (root cause SUPPORTED, G9); Tamil and Kabyle acquisitions by adapter (probe cells);
  Kabyle realignment preservation PRESERVED; released UPB-23 kept (clean retrain shows no conditioning effect on
  calibrated languages, costs low-resource hours: rw +.096 exploratory).
- Open: Tamil full gates INCONCLUSIVE (short-item empties, head frozen in the trainer, spike at frames 1–2); Kabyle K1
  FAIL (h → ħ), K2 balanced INCONCLUSIVE (low power); cumulative chains blocked by design.
- Running / pending (worker B): KC eval → GKC → AGKC → costs, then TAE head-refit chain; worker A: KR4r / KR9r; agents:
  `overnight/power_and_reconnect.md` (extended sets, CUM3), `overnight/eval_recovery2.md`. No public model release.
- STIT `integration/2026-12`: local commits 698b741, 6c2f42a, 19a0c03, 06ba2d8 (not pushed; owner review + GO needed).
- Playbooks updated 2026-12-04: `ACQUISITION_PLAYBOOK.md` §6, `EOS_PLAYBOOK.md` §7–8; notes `overnight/stit_and_playbooks.md`.

## Snapshot 2026-12-03 13:00 (host clock) — supersedes the 2026-11-30 snapshot below where they differ

- Direction: two tracks (`PLAN.md` top section, `DIRECTION_20261203.md`). Live results: `NEXT.md`.
- Published and immutable: Mixed23 (`v3-mixed23-n-14250`), UPB `v0.1.0` (UPB-7, UPB-23 two seeds, strict-holdout
  research encoders). UPB card on `main` corrected 2026-12-03 (text only, commit e313f008; weights and tag unchanged).
- Frozen assets on both workers: `~/fable-upb-staging/checkpoints/20261201/{bundles,holdout}` (read-only).
- Recommended inference today: processed voice prompt (speech window + gain), guidance 2, EOS threshold −1; for short
  utterances the opt-in `SHORT_SAFE` (guidance 3, EOS floor 6 frames, prompt ended on a pause). Candidate, not adopted:
  guidance 2 for the first 4 frames, then 3.
- Queue runners: tmux `upb-queue-dgx1-morning3` (worker A, 8 h limit from 06:54) and `upb-queue-dgx2-day3` (worker B,
  from 10:52); both exit at `--max-runtime-s 28800` and must be restarted with the same arguments.
- Running: `L3-cpe18-lolo5-*` variance seeds on both workers (ends about 14:25). CPU worker B: hidden-state probe
  calibration on real Tamil (`regression/ta_acq/ssl_probe`).
- Reusable diagnostics on worker B: `regression/short_utterance_20261202/` (harnesses), `regression/short_utterance_diag/`
  (indexes, wavs, summaries), `regression/controllability/` (K2 sets), `regression/atlas/mixed23_exposure.json`
  (labelled exposure of Mixed23: 469,352 weighted rows = 112,211 unique utterances / 285.9 h).
- STIT: PUBLISHED on GitHub `main` (ed3e347, 2026-12-03, owner GO); local branch `integration/2026-12`, worktree
  `~/source/personal/mynah-stit-wt-integration`. mynah-s2s carries a versioned `AGENTS.md` (local commits on
  `lab-lexdiag` and `docs/stit-first`, not pushed). Queue helpers on worker B: `jobs/stit_preflight.sh`,
  `jobs/stit_regress.sh`. Discovery: `stit capabilities`. On worker B: `~/fable-upb-staging/cpu.sh ~/stit-integration/stit_cli.py
  <command>`; outputs under `regression/stit_integration/` (calibration registry, atlas, training-audio scan,
  short-utterance regression reports). Agents must run capability discovery before writing a diagnostic
  (`AGENTS.md`, `CLAUDE.local.md`).
- New sound not produced: follow `ACQUISITION_PLAYBOOK.md` (evaluator → labels → table-only vs adapter vs replay-only →
  encoder → realignment). Research backbone with the Tamil adapter merged: worker A `checkpoints/ta2_merged/` (not a
  release).
- EOS problems: follow `EOS_PLAYBOOK.md` (head refit on the model's own free-running states; done on the
  21-language model and on Mixed23 / UPB-23).
- Evidence rule: recogniser-only unless "owner listening" is written; recogniser disagreement alone is not a
  pronunciation defect; unmeasurable phones are INCONCLUSIVE.

Snapshot: 2026-11-30, after portable namespace normalization and C01–C30
portable evaluator, controlled-supervision and compositionality diagnostics.

## Canonical repositories

- Local authoritative path: `research/upb/`.
- Branch: `research/upb` (historical handoff branch:
  `upb-dual-dgx-research-20261129`).
- Current commit: latest committed campaign state on `research/upb`; inspect
  branch HEAD for the exact reproducibility point.
- Persistent worker implementation commit: `91fa20f`; the already-running
  workers intentionally retain that code commit and are not restarted for this
  documentation-only handoff.
- Parent release repository and release branches are untouched.
- Vast research checkout HEAD: `daf8d3e` (`finalize phase9 export reference`),
  preserved on both DGX evacuation trees under `upb-remote/.git`.
- Official Pocket-TTS source used by Vast: `9c26eb08dcdc4b2bcec88036f0e97f55db676610`.

Immutable model and tokenizer:

- Mixed23 model SHA-256:
  `08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e`.
- tokenizer SHA-256:
  `d2acc81a40a124ed3030ddfc20baf96a9c817378d71e713e1f53398261f7d66f`.
- HF snapshot: `gabrione/pocket-tts-phonemes-multilang`, `v3-wip`, endpoint
  step 14250. No public HF reference was modified.

## Machines and persistent processes

| resource slot | current role | active process |
|---|---|---|
| Worker A | `dgx` / `spark-950f` | queue worker alive; GPU 0% at audit |
| Worker B | `dgx2` / `edgexpert-944a` | queue worker alive; GPU 0% at audit |

At the initial 2026-11-30 SSH audit, both persistent queue workers were alive
in their documented tmux sessions. They subsequently owned the queued A/B
diagnostic retries; no direct GPU process or duplicate worker was launched.
The latest verified state has A16 and B18 terminal with complete result files;
their generic queue classifier reports `INCONCLUSIVE` because exploratory
entries do not declare pass statuses. All earlier loader, tokenizer-span,
serialization and variable-history failures remain in the runtime ledger.
Exact runtime roots remain external execution state, not repository identity.

Worker commands use `${UPB_PYTHON}`, coordinator path
`${UPB_COORDINATOR_ROOT}`, research root `${UPB_RESEARCH_ROOT}`, and runtime
root `${UPB_RUNTIME_ROOT}` from ignored local configuration. The worker and
collector command lines include implementation commit `91fa20f`.

## Queue and runtime state

- DGX1 historical queue remains preserved; A13–A15 are terminal failures before
  a valid final artifact, and A16 completed generation plus manifest writing.
  A16 contains 80 paired WAVs (2 voices × 10 cases × 2 seeds), with the model
  hash verified. Its original tokenizer-match boolean was false only because
  the script constant omitted the final checksum character; the measured
  digest is the canonical 64-character tokenizer hash.
- DGX2 historical queue remains preserved; B12–B17 are terminal instrumentation
  failures with causes recorded in the queue and logs. B18 completed a
  20-record per-layer/per-head attention artifact (24 layers × 16 heads, 2
  voices × 5 cases × 2 seeds). This is an alignment candidate, not phonetic or
  causal evidence.
- P0 CPU audit completed on 1,068 manifest rows: Unigram lengths p50/p90/p99/max
  `25/130/258/303`, compact gesture lengths `23/158/301/374`, 356/341 rows
  above 50 tokens; 58 observed single characters, 56 native tokenizer rows,
  and byte fallback on the zero-width joiner and rare modifier path. Artifact:
  `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared/p0_tokenizer_length_audit.json`.
- Runtime roots:
  - Worker A: `${UPB_DGX1_RUNTIME}`
  - Worker B: `${UPB_DGX2_RUNTIME}`
  - merged: `${UPB_SHARED_RUNTIME}`
- The merged `shared_registry.jsonl` contained 18 run records at handoff,
  including superseded runs with older provenance. Do not delete them.

## Checkpoint and dataset locations

Large assets are not duplicated in the local branch. They are present on both
DGX evacuation trees where applicable.

- Legacy Mixed23 checkout: `${UPB_RESEARCH_ROOT}`.
- Legacy source: `${UPB_RESEARCH_ROOT}/.work/upb-remote/`; local copy is
  `scripts/vast_phase1_9/`.
- HF model/tokenizer: `upb-remote/hf_v3/`.
- Spanish/Italian FLEURS microcorpus: `upb-remote/datasets/microcorpus/`.
- DoReCo quantity: `upb-remote/datasets/doreco_quantity/`.
- DoReCo Beja quantity: `upb-remote/datasets/doreco_beja_quantity/`.
- Vast phase artifacts: `upb-remote/artifacts/phase1...phase9*/`.
- Blind set and private mapping: `upb-remote/artifacts/blind_set/`.
- Worker A checkpoints: `worker-a/a03_flow_only/`,
  `worker-a/a06_hidden/`, `worker-a/a07_causal/`, `worker-a/context_a04/`,
  `worker-a/eos_preserve/`, `worker-a/eos_timeline/`.
- Worker B checkpoints: `worker-b/2x2/`, `worker-b/context_holdout/`,
  `worker-b/ctc_r_repair/`, `worker-b/same_speaker/`,
  `worker-b/speaker_conditioned/`, `worker-b/unseen_speaker/`.
- Important disposable full-model files on DGX2:
  `upb-remote/artifacts/phase6_full_diag/mixed23_beja_full_100.safetensors`
  and Phase 7 checkpoints at
  `upb-remote/artifacts/phase7_full_diag_long/`.
- XLSR and Allosaurus evaluator assets are under `hf_models/` and
  `evaluator-runtime/`; Parselmouth was not successfully installed on ARM64.

## Current execution block after cross-review v2

The compact P0 and the first corrected A/B integrity probes are now executed.
The next information-bearing action is to analyze the complete A16/B18
artifacts with independent transcript/acoustic/listening checks, then run the
negative-phonetic-CFG and Best-of-N accessibility controls if the decoder
matrix is usable. No phonetic promotion or training decision follows from
generation, attention, or queue completion alone. The planned 12–18 aggregate
GPU-hour envelope remains active through the persistent queues.

## Corrected diagnostic artifacts — 2026-11-30

- A16 uses the historical guided sampler (`cfg=2`, temperature `.3`, EOS
  threshold `-1`, countdown `1`, 5-second voice prompt) against explicit
  unguided `TTSModel.generate_audio`. It covers carrier-like IPA and isolated/
  OOD strings, two voices and paired seeds. The two maximum-length warnings
  are retained as an EOS finding, not hidden.
- B18 captures per-layer/per-head guided attention after contextual tokenizer
  offsets and variable generated-history lengths were handled correctly. The
  target spans are token-level; fused pieces such as `ro` can include a
  neighboring character, so no phone-level alignment claim is allowed.
- Both are complete execution baselines. Acoustic realization, surrounding
  preservation, transcript independence and held-out validation remain open.
- A18's free greedy CTC audit on A16 gives target-symbol presence `20%` guided
  versus `27.5%` unguided over 40 paired cases, with guided minus unguided
  duration median `-1.2 s`. This is a regime/EOS diagnostic only: the CTC is
  not forced to the requested transcript and is not a universal phonetic
  evaluator. The next matrix must separate CFG from EOS policy.

## Historical immediate next actions

1. Treat C01–C23 as evaluator diagnostics only: no promoted phonetic repair
   followed. The fixed-window evaluator is weak under speaker-disjoint transfer;
   C03 ratios are exploratory, and C04 does not separate local from global
   waveform effects. C05 is a synthetic duration-neutral positive control,
   not generated-speech evidence; C06 is a decoded mini-lab audit with
   timeline-placement confounds. C07 is a natural-speech representation probe
   with mixed speaker-disjoint transfer, not decoded compositionality. C08
   rejects the current resampling edit as training supervision, and C09 does
   not rescue the route with pitch-preserving stretching. C10 finds no stable
   target-local waveform change in the preserved Phase 9 decoded battery. C11
   verifies that the immutable endpoint can be regenerated portably, but its
   independent CTC localizer assigns every target to one frame, so the
   generated-speech gate still fails. C12's isolated CTC margin is a token-level
   ceiling signal only: forced occupancy and decoded duration do not show
   quantity realization.
   C13 validates the CTC margin on real and Mimi-reconstructed speech
   (speaker-disjoint AUCs remain positive), but not generated localization.
   C14's temporal localizer is calibrated on real/codec frames but produces
   multiple non-selective runs on generated audio.
   C15 validates a generated-domain Mimi acoustic positive control with exact
   80-ms edits and localized prefix/suffix behavior, but no phonetic claim.
   C16 applies the calibrated temporal localizer to those known edits; target
   and matched-control window hits remain too similar for evaluator validation
   (43/64 vs 37/64, with 31 paired hits in both), and the arbitrary edit is not
   a phonetic label.
   C17 adds an independently calibrated stop-voicing evaluator and a fresh
   /t/-/d/ endpoint battery: real/codec speaker-disjoint combined AUCs are
   `.875/.948` and `.883/.955`, and generated /d/ scores favor /t/ in 23/32
   pairs, but all generated target spans are one CTC frame and whole-output
   duration shifts remain. This is exploratory only.
   C18 specificity controls show high non-stop energy and weak/inconsistent
   `/ɡ/-/k/` shifts, so C17 is not a validated reusable voicing capability.
   C19's factorized place+voicing probe improves pooled held-out `d`/`ɡ`
   acoustic prediction but remains mixed under speaker-disjoint transfer and
   has no decoded/free-running evidence.
   C20's timestamp-free DTW counterfactual audit finds broad/nonlocal
   `/t/-/d/` differences (median best-window fraction `.247`, only 25% of
   peaks near the post-hoc center), so C17 remains unpromoted.
   C21's natural/codec-calibrated timestamp-free localizer instead selects
   generated onset-like runs (median four runs; only 2/32 within 120 ms for
   each target), confirming a generated-domain gap.
   C22's vowel spectral evaluator separates `/i/` and `/a/`, but pair-locality
   and neighbor controls fail; it is property evidence only.
   C23's matched flow hidden trajectories are broad rather than target-local,
   supporting a generated-state alignment hypothesis but no phonetic claim.
   C24's all-layer causal text-token attention is low and early-peaking, with
   no compact target-local signal; simple text attention does not resolve the
   generated-state alignment problem. C25's matched target-token ablation is
   only marginally more concentrated than context ablations and changes EOS,
   so native token influence also does not resolve it. C26's timestamp-free
   vowel localizer has positive quality classification but weak presence
   localization and zero median generated occupancy, so it does not supply
   the missing acoustic locality gate. C27 supplies a bounded positive decoded
   miniature result: factorized place+voicing beats atomic controls in matched
   held-out d/t and ɡ/k timeline counterfactuals across two seeds, but the
   result remains oracle-timeline and is not Pocket free-running evidence.
   C28 replaces annotated timing with a learned text-only duration predictor
   and retains the factorized decoded effect, but still assumes a supplied
   phoneme sequence and therefore does not close the Pocket end-to-end gap.
   C29 finds stronger inside-window than outside-window waveform effects, but
   outside changes remain substantial; preservation is not yet promotion-grade.
   C30's framewise `/d/` ablation reduces outside leakage but does not remove
   it; no `/ɡ/` framewise run was started before handoff.

## Cross-review v2 reconciliation: 2026-11-30

- All three follow-up cross-reviews were read in full. Convergence: measure the
  guided teacher first, reduce the next campaign to a compact diagnostic block,
  make the input unit and symbol meaning explicit, and defer heavyweight
  runtime machinery.
- Gesture-level and language-free input remain hypotheses. Simultaneous
  modifiers stay bundled, sequential modifiers are ablated separately, lengths
  are stratified around Pocket's 50-token limit, and a small dropout `E_lang`
  arm is compared rather than assumed.
- Negative phonetic CFG and best-of-N are accessibility/selection diagnostics,
  not proof of an independent motor primitive. C24 remains a candidate
  alignment signal requiring per-head guided validation. SPARC is not the
  default auxiliary teacher; multilingual SSL or contrastive directions are
  deferred until a probe demonstrates need.
- Review cost figures are estimates. The campaign keeps a measured 12–18
  aggregate GPU-hour envelope and records throughput, artifacts and failures
  before expanding.

## Integrity reset audit: 2026-11-30

- All three independent reviews were read in full and reconciled against the
  executable source. Confirmed: the UPB endpoint scripts call generic
  `TTSModel.generate_audio` without an explicit CFG; the historical guided
  decoder has a distinct conditional/unconditional branch, CFG, noise and EOS
  countdown path. The remote `hf_v3/model.yaml` is now verified with SHA
  `8de505b73b664b219787c5cb71dbbf7a7385109d16951ac19b520c207982c7bf`:
  float32 24-layer model, temperature `.3`, capitalization disabled, no EOS
  override (source default `-4.0`) and no CFG field. The endpoint manifests
  also pin Pocket-TTS `4.0.1`, Python `3.10.0`, Torch `2.7.1`, `max_tokens=40`,
  `frames_after_eos=3`, and the two prompt file hashes. The source checkout is
  not itself a Git repository, so its source revision remains a provenance
  item.
- Confirmed: batch-one adaptation scripts use all-valid masks; the generic EOS
  target is the first invalid frame, so those arms have no mask-derived
  positive EOS target. `train_timeline_conditioner.py` additionally zeros its
  EOS loss. `timeline_eos_conditioner.py` is an explicit terminal-target
  exception, not evidence that the ordinary arms had EOS supervision.
- Confirmed: A07 receives the current noisy/interpolated flow state plus
  recurrent state and a supplied phone/timeline sequence; it is not a
  generated-latent, end-to-end text-to-phone controller. Phase 8 repeats
  quantity features in both atomic and factorized arms and uses synthetic
  duration plans at evaluation.
- Reclassified C24 cautiously: its raw artifact is an all-layer/all-head
  aggregate with a candidate temporal pattern, not evidence for sparse heads
  or causal authority. Preserve the original negative and require per-head,
  natural-carrier, held-out reanalysis.
- Preserved C28–C30 as useful bounded evidence: C28 retains factorized
  decoded composition after learned timing; C29 shows incomplete preservation;
  C30 reduces recurrent leakage on held-out `/d/` but leaves nonzero leakage,
  no `/ɡ/` framewise run and no Pocket free-running or cross-language result.

## Session handoff: 2026-11-30

- The final short experiment, C30, finished successfully before this handoff.
  No training or evaluation command remains running from this session.
- No new GPU queue entry was created. The documented queues remain: DGX1
  A05/A08/A09/A10/A11/A12 `INCONCLUSIVE`, with A01–A04/A06/A07 preserved as
  history; DGX2 B10/B11 `INCONCLUSIVE`, with B01–B04/B06–B09 preserved as
  history and B05 `SKIPPED`.
- Live remote worker/GPU inspection was completed via `ssh dgx` and `ssh dgx2`:
  tmux sessions, worker processes, queue manifests, GPU utilization and ECC
  query results were read successfully. Both workers remain active and idle;
  no new launch is authorized merely because the GPUs are free.
- Uncommitted handoff files at the start of consolidation were C28/C29/C30
  documents, `mini_free_running_stop_composition.py`,
  `mini_framewise_stop_composition.py`, their result artifacts, duration
  checkpoints, and framewise checkpoints. They must be committed together;
  no immutable release asset is in scope.
- Resume first with review of C30 and, only if justified, a matched `/ɡ/`
  framewise ablation. Do not repeat C24–C29 or claim a promotion gate from
  miniature oracle/front-end-phone experiments.
2. Verify whether the persistent workers should be left running or stopped by
   the owner; do not duplicate them.
3. For scientific continuation, first improve/validate an independent
   generated-speech evaluator or choose a better measurable capability. The
   strongest next candidate is explicit text-derived timeline conditioning,
   but its Phase 8 signal is exploratory and Phase 9 preservation regularizer
   was negative.
4. Before any new GPU run, record a new hypothesis/control in `PLAN.md`, a
   queue entry, and `EXPERIMENTS.jsonl`; do not repeat static residuals,
   uncalibrated duration proxies or identical timeline pilots.

## Continued execution: historical parity plus interface learning — 2026-11-30

- A23 completed on DGX1 with the original generic streaming call: immutable
  Mixed23 `hf_v3`, Alba casual prompt, natural Italian carrier, seeds 11/29.
  Effective runtime was temperature `.3`, EOS `-4.0`, CFG `1`, noise clamp
  `None`, default `max_tokens=50`, and no explicit frames-after-EOS (the
  text-derived guess was 3 frames). Durations were 6.88 s and 8.32 s.
- A24 is running on DGX1 for the missing guided `CFG=1, EOS=-4` same-sampler
  factorial cell. A16–A22 remain diagnostics because they forced nonhistorical
  EOS and/or token limits.
- B19 is running on DGX2 for Unigram/compact/codepoint segmentation. B20 is
  queued behind it and trains matched zero-initialized atomic/factorized
  interface residuals with a masked dummy terminal frame, so complete rows
  receive positive EOS supervision rather than the prior all-valid defect.
- Both persistent workers and GPU child processes were verified before launch.
  No ad-hoc GPU process was started and immutable release assets are untouched.
  Decoder diagnostics and interface learning are intentionally concurrent.

### Execution update — canonical interface and live workers

- B28 is preserved as an implementation failure: the first canonical-segment
  trainer allocated a reserved-ID gap and failed before an optimizer update.
- B30 corrected that allocation and completed the actual simultaneous-segment
  training on DGX2 (48 train / 16 dev, 500 steps). Atomic, factorized and
  factorized-plus-lower-two-layer arms ran with serialized vocabularies and
  positive EOS supervision. The factorized arm reduced dev loss from
  `0.4491` to `0.4365`; this remains teacher-forced evidence only.
- The prior B24/B26 residual adapter is retained as a tokenizer-span smoke
  test, not evidence for segment-interface learning. The shared interface
  contract now tests ASCII `g`/IPA `ɡ`, NFC normalization, simultaneous
  modifiers, tone identity and boundary feature isolation. B30 itself
  predates the independent-prompt correction; subsequent training must use it.
- A25 generated its relabeling audio but failed only at JSON serialization;
  A26 recovered the manifest with 24 records. B31 produced 72 guided
  free-running records, but atomic/factorized adapters caused severe global
  duration expansion (medians 21.44/18.88 s versus 3.52 s baseline), so no
  phonetic promotion is assigned. A27 and B32 are independent direct-CTC
  diagnostics, not duration or phonetic ground truth.

### B24/B25 implementation reclassification — Fable review verified

- Fable's D1/D2/D6/D7/D8/D9/D10 findings are confirmed against the trainer,
  evaluator and remote artifacts: B24 preserved SentencePiece ids and spans,
  factorized features were computed over those spans, the arms were not
  information-matched, dev loss used fresh flow noise, and B25/B26 used one
  seed with a noncanonical guided CFG/EOS setting. These are implementation
  smoke/diagnostic artifacts, invalid for the intended migration hypothesis.
- D3/D4 are real in the executed code family, with one qualification: the
  canonical trainer used the same target row as its prompt and hard-truncated
  target audio at 8 s. The new trainer selects a different same-speaker row
  when available, truncates only prompts to 5 s, and rejects overlong targets.
- B31 is additionally harness-confounded because its supposed baseline
  overwrote `tts.tokens` with canonical base ids. It is retained as generated
  audio only, not as a valid baseline comparison.
- B34 is skipped. B35/B36 are deployment/data-preflight failures with no
  scientific result. B37 is the first active mixed-segmentation,
  frozen-teacher-distillation run; it was stopped before optimization after
  verifying that the microcorpus speaker field caused 95.5% same-text prompt
  leakage. B38 is skipped because no checkpoint exists. B39 completed on DGX2
  with an explicit independent Alba prompt fallback; it remains an interface
  diagnostic and cannot support speaker-generalization claims. B45 generated
  retention audio from that checkpoint, but compact duration expanded, so no
  phonetic promotion is assigned.

### External implementation workstreams — incremental integration

- Fable P1 is a real READY package with a stronger serialized interface
  contract, native/created-row provenance, gradient-path checks, frozen-teacher
  distillation and held-out planning. Its pure tests pass in the lab venv.
- Its torch contract test currently fails in the test double, not the Pocket
  API: the fake `Flow.loss` subtracts the callable `partial` instead of
  evaluating it. Pocket's actual `FlowType.loss(v_t, x_0, x_1)` contract was
  verified directly. Preserve this as a package implementation defect until
  corrected; do not call it a model negative.
- Fable P1's actual CPU preflight is blocked on (a) an overstrict audit that
  treats expected SentencePiece word-start marker insertion as destructive IPA
  rewriting, and (b) FLEURS-like sentence-id metadata that makes same-speaker
  prompts leak target text. Actual tokenizer probes distinguish `ɡ`, `g`, `ʃ`
  and `ː`; the normalizer finding requires a corrected audit, while the speaker
  finding requires real reader IDs or an explicit external-prompt protocol.
- DeepSeek now has three READY packages (B1 re-key gap, A interface migration,
  C checks/B2 feature directions). Local revalidation passed 56 tests with 9
  real-model skips; Fable passed 14 tests, Neon Exp1 passed 11 and Neon Exp2
  passed 10. These are implementation packages, not scientific results until
  remote artifacts pass their contracts and independent free-running gates.
- The corrected Fable DoReCo manifest has 96 train rows from `kent02` and 32
  dev/24 test rows from `kent03`, zero train/eval speaker overlap and zero
  identical-IPA prompt pairs. The independent marker-normalizer audit passes:
  observed tokenizer changes are only the expected `▁` marker and `g`/`ɡ`,
  `ʃ`/`s`, `ː`/`a` token ids remain distinct.
- B40 failed before model import because the package was given the wrong DGX1
  Pocket checkout; this is preserved as infrastructure. B41 retried with the
  verified historical checkout and passed the real CUDA dry-run: original-id
  parity max error `0.0`, nonzero embedding gradient, no frozen/teacher
  gradients and positive EOS/flow contract. B42 and B43 completed 1,000-step
  Fable P1 Stage-A control/mixed training with valid parity and gradient
  checks; both are teacher-forced interface diagnostics, not phonetic or
  free-running evidence. B44 was terminated and reclassified `SKIPPED` when
  the campaign priority changed to Neon Exp1.
- B39 completed with an external prompt and small teacher-forced loss changes;
  it is not speaker-generalization evidence. B45 completed 48 retention
  records but showed compact duration blow-up, so it remains a stability
  diagnostic with no phonetic promotion.
- DGX1 now runs Neon C01 Exp1A: historical guided CFG 2, temperature .3,
  EOS -1/countdown 1, gamma=0 parity, negative/random controls and decoupled
  EOS. The two Alba prompt files are prompt variants, not independent-speaker
  evidence. DGX2's first DeepSeek B1 attempt failed before measurement when
  `check_table_copy` compared CUDA and CPU tensors; Agent B is preparing the
  device-safe retry.
- FLEURS' first TSV column is not a trustworthy speaker identity: repeated
  IDs occur with conflicting gender metadata. It is excluded from
  same-speaker evidence. Verified DoReCo speakers (`kent02/kent03` and
  `beja1238_AA/ZH`) are used for current bounded diagnostics.

### Resume audit from handoff commit `50fe4c9`

- The nested canonical repository is at `50fe4c9` with the handoff worktree
  preserved. Remote persistent workers remain on execution commit `91fa20f`;
  no worker was restarted and no queue was manually edited.
- DGX1 replay completed as a `replay_only` control: 400 replay rows,
  `results.json` SHA-256 `49fd2788c7d2418c8fdffadc367a414aeab4735f5e5e9c965ac6326d8487d6fc`,
  delta SHA-256 `de20a21cac2b9ea94acfde3c9ba81dead823b5fa611eb16a55308dcb3a99dbf7`.
  The dependent `local_contrast` run is active; its latest audited progress
  was step 325/1500, which is not a scientific result.
- DGX2 compact P1 training completed with original-ID parity `0.0`, embedding
  gradient `0.0015349313616752625`, results SHA-256
  `bbda0ec9d5ddba97ad8eeaa6f19d2f14b6f8d3ebbe8759420259f936b49d1e44` and
  checkpoint SHA-256 `436b07a9f6bcb8336cab62162dd8d384e6c17d5ce81912f50c0eda70c2215a7c`.
  Its queued matched serving-decoder retention evaluation is active.
- The next state transition is terminal-artifact inspection and classification
  for those two active evaluations. Keep the P4 evaluation queued behind its
  contrast artifact; do not infer scientific readiness from a `PENDING` label.
- DGX1 local-contrast training then completed with 216 acquisition rows and 400
  replay rows. Its `results.json` SHA-256 is
  `3b2cdc7da1d7c0829b910ac8667a792e5ef97ad1e47cd98c0adbc9149bec51b9`, final
  delta SHA-256 is
  `e4afa495c35fce4d75f5a88b57a6630b9c22350e5bcc0798dd9df1c90b7792d5`, and
  provenance SHA-256 is
  `a1b76a8690ed4161bdb6467ed5508c816b0f258a5427134506c664794cd91a17`.
  The internal locality statistic is not scientific evidence. Its paired P4
  free-running evaluation is now active; no acquisition promotion follows
  before that artifact is independently classified.
- DGX2 retention evaluation is terminal. Its generation artifacts are complete;
  recognition remains an invalid diagnostic and must not be used for promotion.
- The P4 paired evaluation generated teacher-forced and free-running artifacts,
  but its recognition scorer returned `3` and marked `per.json` as
  `INVALID_EVALUATOR` because the Dutch real-speech contrast floor failed.
  Spanish and Portuguese floors passed, but the aggregate job is a preserved
  measurement failure, not a model negative. The local-contrast Spanish novel
  PER was `0.20297` versus base `0.14910`, and twin PER was `0.21140` versus
  base `0.11401`; these numbers are not promotion evidence while the evaluator
  is invalid.
- DGX2 P1 free-running retention completed all three generation arms with 60
  rows × 4 conditions × 2 seeds each. The retention audit is complete:
  serving defaults match, condition keys are complete and unique, no prompts
  were dropped, and all cap rates are `0.0`. Audit SHA-256:
  `9ec9ab4a6f0da714481c9b40a5a019caf5ab11afeea08d17aa1699a12e4491bd`.
  Recognition returned `3` for all arms because the Portuguese real-speech
  floor failed; preserve it as an invalid evaluator diagnostic, not a model
  negative. Compact student duration was 12.04 s versus 11.84 s base median,
  with no frame caps.
- Because this P1 `FAILED` status is measurement-only, the persistent DGX2 queue
  explicitly allows that dependency state for `DS1R3-deepseek-b1-smoke-indexguard`
  with the override reason recorded in the queue. The corrected B1 CUDA smoke is
  now `RUNNING`; its 64-row successor remains gated on smoke success.

### Incremental package corrections and current continuation — 2026-11-30

- Fable's cumulative DeepSeek audit is consumed. B1 now uses one union contract
  across `seg_seq`, `seg_comp` and `seg_base`, plus a usable-row guard that
  rejects the fill row as well as out-of-range ids. The old guard-only failure
  remains immutable as `DS1R3`; corrected sources are staged on DGX2.
- The EOS/evaluation handoff is integrated and staged: `eos_loss` supervises
  only valid frames plus the first invalid boundary, and Package-A evaluation
  exposes and matches `student_cfg2` with `teacher_cfg2`. Targeted regression
  tests pass 5/5; changed sources compile. Old DSA arms are not reinterpreted.
- Neon corrections are integrated incrementally: replay sampling audits all
  manifest languages, Exp2 reports a wrong-text reference and
  `z_mse_over_wrong_text`, and Exp3b has the fallback for the absent
  prompt-window module. No Neon learning arm was launched from these fixes.
- Corrected B1 full `DS2R4` is terminal with result SHA
  `8c854eae9223484be097e5d50763f2c353733fd649f48b3d4dbeb66d55b29e71` and
  provenance SHA `68d516b32e6a18886b261511932f64194c2f9c50b8c49a8158f64de570efe7e3`.
  It used 57 rows from `eng`/`bej` after 7 held-out OOV drops; all static,
  EOS and table-copy checks passed. Ratios: `seg_seq=.2068`, `seg_comp=.2434`,
  `seg_base=.2445`, `scramble=.9745`, `voice_pad=.3024`, `wrong=1.0`.
  This is bounded teacher-forced re-key accessibility, not free-running or
  universal phonetic evidence.
- One corrected Package-A `seg_seq_all` 400-step arm is queued as
  `DSA5-deepseek-interface-segseq-all-400-eos-fixed`, dependent on DS2R4. Its
  training is now terminal: all static/data/model checks passed, no held-out
  OOV rows were dropped, and the table-only teacher-forced gap closed only
  1.34%. `DSA6-deepseek-interface-segseq-all-eos-fixed-free-running` is queued
  for the matched CFG=2 retention test; no old DSA arm is restarted.
- Existing P1/P4 audio remains preserved. A six-pair/18-clip blinded Italian
  listening set was prepared from P1 compact-arm WAVs (seed 11), with a
  separate private mapping; no audio was regenerated. Omni ASR runtime code is
  present and a metadata-bearing v2 checkpoint was found on DGX2. The first
  post-processing attempt used a pack without safetensors config metadata and
  failed before reading audio; that implementation failure is preserved and
  `FABLE-P1-OMNI-ASR-preserved-audio-R1` is queued with the corrected checkpoint.
- DSA6 completed matched CFG=2 generation on 16 independent rows and preserved
  all WAVs. Student CFG=2 median duration is 2.32 s versus teacher CFG=2 2.24 s
  with cap rates 0.0 versus 0.03125; student CFG=1 is unstable (50% cap rate).
  The result remains `INCONCLUSIVE_NOT_MEASURED` because ASR was not attached.

## Retrospective campaign audit reconciliation — 2026-11-30

Fable's complete independent audit under
`~/upb-independent-reviews/fable-campaign-audit/` is now integrated. It
supersedes the prior R0→A→B→C→D→E control plane for new scientific work with
the focused recovery sequence R0–R4 in `PLAN.md` and `NEXT.md`.

- P1 is canonical bounded positive evidence for the segment interface. At the
  verified serving regime, zero-training compact ids cost paired PER +0.010
  Spanish, +0.036 Italian and +0.024 Dutch, with no duration/cap change;
  Portuguese is evaluator-invalid. Table training leaves pooled results near
  the zero-training level but specifically repairs compact Dutch `e`/`o`
  deletion and removes Italian `r` from the flagged list. Preserve these
  language-specific costs and table-training effects; do not rerun interface
  migration arms.
- P4 Spanish local-contrast is a valid negative for preservation at the tested
  configuration: PER deltas are +0.146 seen-word, +0.064 novel-word and
  +0.108 twin; replay is neutral. Acquisition of tap/trill is unmeasured
  because the recognizer cannot distinguish that contrast. Existing audio is
  retained for calibrated acoustics and listening.
- Withdraw D06, the old P5a GPU/CPU rankings, P5b's layer-14 interpretation,
  and C24's target-attention interpretation. The corrected P5a 300-row probe
  passes its noise/derangement nulls and shows feature organisation emerging
  around layers 3–8. The next representation probe is a 1000-row, five-shuffle
  replication with built-in nulls; its layer result is a hypothesis, not a
  premise for acquisition.
- The corrected recognition contract is per-language and per-contrast. A
  failed calibration voids only its cell. Existing P1/P4 generated audio is
  immutable and must be reused for Omni WER/CER, acoustic measures and the
  prepared six-pair Italian blind set.
- The explicit serving reference is
  `artifacts/campaign_20261130/serving_reference.json`, verified from the
  actual historical P1 `PhonemeBatchTTS` result. No future arm may silently
  infer CFG/EOS values from `model.yaml`.
- R0 identifies measurable deficits, including languages/phones outside base
  coverage and calibrated Italian length/Spanish trill acoustics. R1/R2 then
  test adequately resourced acquisition and cross-language transfer. R3
  (Neon Exp2 factorized/atomic/shuffled) and R4 (Neon Exp3b prompt
  interference) proceed independently and reuse integrated package code.

## 2026-12-06 — UPB-native morning readout

- The saved B/C free-running artifacts were scored in place with STIT
  `genaudio@1` / `acoustic@1`: 21,498 observations per primary lane, with
  audio integrity `PASS`. Matched exploratory regressions cover original
  2K/4K/6K/8K and reduced-LR cumulative 4K/6K.
- The overnight evaluator's lone Italian row had no independent prompt and was
  not silently counted. A separate two-seed 4K B/C probe using an existing
  same-speaker prompt now covers Italian in the local listening pack; it is not
  a full trajectory.
- No calibrated target-contrast observation is present in the saved B/C WAV
  records. Original XLS-R content is valid only for its recorded language
  cells; reduced-LR content remains `NOT_SCORED`. No acoustic winner is
  promoted. Held-out `rw` has no train/dev acoustic exposure but uses a target
  language prompt, so its result is exploratory composition rather than pure
  language-only zero-shot.
- The complete readout is under `reviews/20261206_upb_morning/`; the compact
  listening pack is on the Mac Desktop. The next A/B/C capability-acquisition
  design is prepared but held until Tamil/Kabyle/Arabic data and evaluator
  readiness gates pass.
