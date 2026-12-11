# CODEX HANDOFF: UPB campaign, 5 December 2026 (≈08:50 UTC)

Handover to Codex Luna (xhigh). Read this file first, then the **last five sections of `NEXT.md`** and
`reviews/20261205_overnight/CROSS_REVIEW.md`. History lives in NEXT.md and the review folders; this file only points
to it.

## Binding rules (owner)
- No datasets, audio, weights or model runs on the Mac.
- No push, tag or release without the owner's explicit GO, every time.
- **Commits.** Local only. English, imperative mood. Author is the owner's git account. No assistant/vendor references
  or co-author trailers. Stage files explicitly.
- **Process and file hygiene.**
  - Kill processes by explicit PID only; never `pkill -f` / `pgrep -f`.
  - Never `rm` under results or regression: move aside instead.
  - No busy polling.
- **Gates and frozen artefacts.**
  - Frozen gates are never weakened.
  - Mixed23 and UPB-23 are immutable.
  - Preregistered verdicts are never changed: a new metric is a new version.
- **Status taxonomy.** Use TECHNICAL_FAILURE / BLOCKED (not tested) / INCONCLUSIVE / FAIL (tested config only). Keep NI,
  material loss, "NI not established" and untested apart. Write NOT VERIFIED rather than PASS.
- **Measurement and evidence.**
  - STIT first: inventory existing tools before writing an evaluator (`AGENTS.md`, `STIT_CAPABILITY_MATRIX.md`).
  - Independent Sol review (`scripts/sol_coreview.sh`, Codex gpt-6.2-sol xhigh, network off) before expensive runs and
    major scientific decisions.
- **Listening.** Human listening only for high-information comparisons (at most about 12) and promotion. Never bulk
  listening.
- **Confidentiality.** No client, company or person names in files. No hosts, IPs or home paths in public tracked files.
  The owner's email is private.
- **CPU work** on the workers goes through `~/fable-upb-staging/cpu.sh`.

---

## A. Operational takeover

### Repositories (Mac)
| What | Path | Branch / state |
|---|---|---|
| Engine repo (public) | `~/source/personal/mynah-s2s` | checked out `lab-lexdiag`; `research/` is **untracked** (campaign notes, reviews, scripts) |
| Campaign notes | `~/source/personal/mynah-s2s/research/upb/` | HANDOFF.md, NEXT.md, PLAN.md, IDEA_INVENTORY.md, UNIVERSAL_BACKBONE_ROADMAP.md, STIT_CAPABILITY_MATRIX.md, AGENTS.md |
| G2P frontend (local only, not pushed) | worktree `~/source/personal/mynah-s2s/.work/wt-g2p` | branch `g2p-tables-relabel`, commits ec71eb0 … 3cab5b8; `labs/phoneme_tts/g2p/v1` frozen, `v2` = clean-room + reviewed packs |
| Clean-room packs | `~/source/personal/g2p-cleanroom/` | isolated authoring, REPORT.md |
| STIT | `~/source/personal/mynah-stit` (branch `mvp`); integration worktree `~/source/personal/mynah-stit-wt-integration` (`integration/2026-12`) | not pushed. The worker copy is `~/stit-integration/` (worker A has src only, no `stit_cli.py`) |
| Private provenance PDF | `~/upb-release-20261202/data-provenance/` (`build.sh`, html/pdf, EVIDENCE_PRIVATE.md); copy on `~/Desktop/` | local only |
| Local private rules | `~/source/personal/mynah-s2s/CLAUDE.local.md`, `.work/` | never pushed |

### Workers
- **Access:** worker A = `ssh dgx`, worker B = `ssh dgx2`.
- **Disk:** worker B is 94 % full; worker A has ≈600 GB free.
- **Queues:** `~/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/persistent_<lane>.json`.
  - Live lanes: dgx1 (A), dgx2 + dgx2b (B). dgx1b has no worker.
  - Ignore the stale cross-copies `persistent_dgx2.json` on A and `persistent_dgx1.json` on B: nothing serves them.
- **Dispatcher:** `…/scripts/queue_worker.py`, sha256 `0cc26748…`, identical on A and B (safeguards v1).
  - Worker per lane, kept alive by `/tmp/keep.sh` in tmux. **These survive Claude Code termination.**
  - Run dirs: `~/upb-remote-evacuation-20261129/worker-runtime/<lane>/runs/<ID>-<localtime>Z/`. The `Z` suffix is
    really local UTC+1.
- **Queue entry fields (safeguards v1):**
  - `expect`: spec for `~/fable-upb-staging/jobs/verify_artifacts.py`, comparing expected vs actual counts and keys;
  - `preflight`: `~/fable-upb-staging/jobs/preflight_dest.sh REQUIRES`, which checks sha256, paths and a smoke; a
    failure means BLOCKED;
  - `requires`: producer `artifact_state` READY, cross-lane allowed;
  - taxonomy fields on every record;
  - flock'd editors: qedit, qadd, qappend. Never use the unlocked `add_*.py`.
  - Documentation: `reviews/20261205_overnight/SAFEGUARDS_V1.md`. Tests:
    `~/fable-upb-staging/regression/smoke/qtest_safeguards/test_safeguards.py`.
- **Known safeguard limits:**
  - the B40 `GEN_BUDGET_S` clock counts from job start, so `wk_gen.py` prints DONE on an early stop (the verifier
    catches it);
  - run-ID time zone;
  - no auto-cleanup of RUNNING entries after a worker dies.
- **GPU budget:** 9.75 GPU-h per worker from Saturday 5 December morning to **Sunday 6 December 11:00 UTC**.
  - Ledgers: `~/fable-upb-staging/regression/weekend2_dgx{1,2}/GPU_LEDGER.tsv`.
  - At handover: A ≈ 35–80 min used, B ≈ 33 min.

### Watchdog (Mac side; DIES with the Claude Code session)
- Files: `research/upb/scripts/watchdog/{queue_probe.py, watch.sh, watch_selftest.sh}`.
- The probe reuses the dispatcher's `requirement_check`, so it follows the same admission rules.
- Alerts: BLOCKED / STALL / IDLEGPU / TELEMETRY / SSH. An idle acknowledgement goes in `ack_idle_<host>` (epoch, max
  60 min).
- Restart: `bash research/upb/scripts/watchdog/watch.sh` (background; it exits on an alert and writes
  `watch_alert.json`).
- One-shot check: `ssh dgx python3 - dgx1 < research/upb/scripts/watchdog/queue_probe.py`, and the same for
  `dgx2 … dgx2`.

### State at handover (append results below as they arrive)
**Worker A, `~/fable-upb-staging/regression/weekend2_dgx1/`** (RUNLOG.md, GPU_LEDGER.tsv; HANDOVER_SUN.md requested)
- **A20P-v1** (piece-level "ˤ" intervention): GPU generation running/queued as `W2A-A20P-gen`. The readout (a20p_an,
  CPU) follows. PREREG: `a20p/PREREG_A20P.md`.
- **B10-POLICY** (prompt × guidance × F on B11): queued after A20P (`W2A-B10P-gen`); readout `b10p_an` v2.
- **A20H-v1** (hybrid segment + gated modifier lane): Sol **GO-AFTER-FIXES**. Not run.
  - Findings: `reviews/20261205_impl_a1/out/`.
  - Fix the 3 BLOCKERs (parity of like with like, same-key EOS, encoder binding), then a targeted Sol re-review, then
    the GPU run.
- **B20M** (B20A mechanism): Sol **NO-GO for the full decision**.
  - The same-audio label contrast (B20A-ta vs neut) may run after fixes.
  - The replay arm is BLOCKED until a short-utterance replay pool meets ±2 % (the pool was being built).
- **Not started:**
  - A31 isolation (trunc4 / rawproj, seed 20261203);
  - A30-bridge (reuse `train_cpe_distill` and the DeepSeek re-key packages);
  - 12-donor pilot staging.

**Worker B, `~/fable-upb-staging/regression/weekend2_dgx2/`** (RUNLOG.md, GPU_LEDGER.tsv; HANDOVER_SUN.md requested)
- `preserved_candidates/` (chmod a-w, SHA256SUMS) holds sum11 76faf5a6, B30U-S e38000e2 (**FROZEN PRIMARY**, see
  `FROZEN_PRIMARY.md`) and 5f4703a6, B11 a65b2fed and KC 1a900715. The merges are in
  `weekend/shared/preserved_b25_merges/`.
- **G2P-CROSS: DONE** (diagnostic; see C).
  - The am identical-label enrichment (≈6 GPU-min) was approved; check whether it was queued.
- **B-LAYER-MERGE and B-CONFLICT-600:** Sol **NO-GO** (`reviews/20261205_impl_b2/out/`).
  - Entries `W2-BLAYER-INTERF` / `-EVAL` / `-READOUT` are HELD.
  - r2 fixes were in progress (LM1/LM4/LM5).
  - The BC5 cosine screen showed donor cosines that are mostly small and positive, so PCGrad would likely be
    inactive. Decide between dropping it and retargeting the projection to replay vs donors.
- **Scorer v2, `code/cmerge_readout_v2.py` (cmerge-readout/2), with `code/wk2_decide_v2.py` and
  `code/test_cmerge_v2.py` (21/21):**
  - fixed IPA token contract;
  - validated positions only;
  - per-pair complete-case intersection;
  - paired speaker→item bootstrap on both denominators.
  - **Use it for every new paired readout.** Rescore the past readouts as exploratory `*_v2/`. Example: B30U-S ta ɭ|l
    goes from +.13 under v1 to −.059 [−.462, .200] under v2.
- **B-TEACHER-QUAL:** PREREG only (real-frame same-noise/time teacher qualification, 0 GPU).
- **Fresh Kabyle panel: BLOCKED** (all local Kabyle clips are used). CC0 Common Voice Kabyle staging was proposed but
  not started.

**Evaluation data, worker A, `~/fable-upb-staging/data/eval_open/ta/`**
- Sources: cv17_mirror, fleurs, kathbath, slr65, with licence texts.
- `EVAL_ONLY_DENYLIST.sha256`, `panels/{dev,confirm}`; the confirm panel is sealed and **never** used for development.
- See `README_PROVENANCE.md` for what is finished. These recordings are never training, replay or teacher data.

### Pending reviews and unfinished tasks (operational)
1. Sol re-reviews: A20H / B20M fixes (worker A), B-LAYER r2 / B-CONFLICT (worker B). Template:
   `reviews/templates/IMPL_REVIEW_PROMPT.md`. Bundle the changed files plus a changelog mapped to finding IDs, then run
   `scripts/sol_coreview.sh <dir>`.
2. Readouts for A20P and B10P once generation finishes. Use the v2 scorers.
3. Safeguard follow-ups not done: F04, F05, F07, F08 and F13–F16 (`reviews/20261205_overnight/out/SAFEGUARDS.tsv`).
4. STIT pinning on worker A (no CLI there) and STIT SOURCE_COMMIT mislabel on worker B.

---

## B. Research TODO for Luna
The master plan is `reviews/20261205_overnight/out/WEEKEND_PLAN.md` plus `WEEKEND_QUEUE.tsv` (ordered and costed),
with the adjustments in `CROSS_REVIEW.md`. Ideas recovered from earlier reviews:
`reviews/20261205_overnight/PROPOSALS_RECOVERY.md`, plus `IDEA_INVENTORY.md`.

1. **Universal backbone pilot.**
   - About 12 complementary donors: Arabic, Kabyle, Tamil, Hindi, Yoruba, Luganda, Amharic, Xhosa, Shona, Czech,
     Italian, Turkish.
   - Exposure ledger by contrast, a conventional-donor matched control, and a sentinel on Mixed23 first.
   - Capability, acoustic coverage and data quality decide, not language count. See `UNIVERSAL_BACKBONE_ROADMAP.md`
     (S1/S2/S3).
2. **English 24L bridge (A30).** BLOCKED. The parent is registered in `weekend_dgx1/a30/A30_STATUS.md`. Design:
   WEEKEND_PLAN §A30, which separates the cost of the IPA interface from the initialisation effect. The s4-ancestor
   2×2 is a separate experiment.
3. **Composition and hybrid representations.**
   - A20 FAIL (factorised). Anomalies: shuffled > HO, and the table sub-piece signal.
   - Next: A20P, then A20H, with both branches preregistered. Then replicate on a second conjunction.
   - Reference: `reviews/20261205_overnight/out/A20_REPRESENTATION.md`.
4. **Encoder access.**
   - B20A: ɻ .07 → .90, INCONCLUSIVE on non-inferiority. It needs about 130 independent ɻ clusters (Tamil dev panel).
   - B20M mechanism (label vs domain), with a frame-matched replay pool.
   - KR5R replay-only realignment: PRESERVED.
5. **Voice disentanglement.**
   - A10, A31F, A31 and A40F give FAIL / INCONCLUSIVE for the tested configs.
   - The A31 identity lead was not replicated against a seed-matched neutral.
   - Next: A31 isolation of length / position / projection / pooling, then Neon E_lang.
6. **Cumulative acquisition, merging, consolidation, distillation.**
   - DEVX: sum11 is close to KC on q / ðˤ. B30U-S is the frozen primary, but its selection was post-hoc.
   - Distinct hypotheses:
     - layer-selective merge (H-layer);
     - gradient-conflict mitigation (H-conflict; likely inactive);
     - targeted consolidation (H-target);
     - real-frame distillation (B-TEACHER-QUAL → B-DISTILL);
     - minimal-pair twin loss (H-twin, Neon 6.4).
   - Confirmation needs fresh Tamil and Kabyle panels.
7. **Generation policy, EOS and integrated alpha.**
   - B10-POLICY.
   - Tamil B11 + F (six-frame floor) is the alpha listening anchor; it is not promoted.
   - Per-clip gate, plus repetition / continuation cues (uncalibrated, triage only; worker B
     `weekend_dgx2/review_repetition_detectors/`).
   - At most 12 listening comparisons from `LISTEN_PACK_SAT` (worker B HANDOVER_SAT.md).
8. **Evaluation panels and scorer audit.**
   - Finish the Tamil dev / confirm panels: speaker-clustered power; probe validity on real speech in the new domain.
   - Kabyle fresh panel (CC0 Common Voice).
   - Rescore all past paired readouts with cmerge-readout/2 (exploratory; verdicts stand).
   - Gate rule v2 (CROSS_REVIEW item 10).
9. **Untested ideas.**
   - DeepSeek E2 shared-symbol probe, which needs a calibrated VOT / aspiration STIT component.
   - Attention-alignment locator.
   - Steering with a validated acoustic endpoint.
   - The parked list in PROPOSALS_RECOVERY.md.

---

## C. G2P, provenance and publication TODO for Luna
These are TODO items only. Each needs the owner's GO for anything public.

1. **Tables and packs.**
   - `.work/wt-g2p` branch `g2p-tables-relabel`: v1 frozen, v2 = clean-room zu / yo / ha / lg / rw plus reviewed
     xh / sn / sw / am.
   - Reviews: `reviews/20261204_g2p_tables/`, `20261204_g2p_cleanroom_review/` (PACK_FIXES.tsv), `20261204_g2p_coverage*/`
     (BATCH1.tsv, 19 languages; ENGINE_DESIGN).
   - Maturity levels: experimental → structurally validated → phonologically reviewed → acoustically validated →
     training validated.
2. **Corrections needed before any v2-label model.**
   - **sw:** stress stripped; initial nasals.
   - **am:** ejectivity on ጸ/ፀ; sixth-order ɨ over-insertion.
   - **yo:** onset n→ŋ; nasal vowel + tone.
   - Routing debt: `a«b»` → `ab`; numerals emit nothing; the wrapper drops empty outputs.
   - Kabyle and Arabic G2P (experimental).
3. **Evidence so far.**
   - G2PMT matched micro-train: DECISION FAIL v1, triggered by trailing silence; duration v2 (span) 1.004, provisional.
   - G2P-CROSS (`weekend2_dgx2/g2px/`):
     - zu / ha / rw / yo: the new labels are learned in 2k steps (gain);
     - sw / am: the harm comes from training on NEW labels, while serving them is harmless;
     - trailing silence follows the labels (OLD labels have long tails).
   - Next: fix sw / am, then a matched re-test, then the migration plan (`reviews/20261204_g2p_tables/MIGRATION_PLAN.md`).
4. **Feature schema v3 and engine.**
   - Sketch: `reviews/20261204_audit/out/NEXT_TRAINING_PLAN.md` §6 and the `A20_REPRESENTATION.md` v3 table.
   - Engine: `rule_g2p.py` / `ipa_words.RuleG2P` plus per-language packs with provenance and ambiguity markers. It must
     be reusable outside Pocket TTS. Frontend versioning: v1 for released models, v2 for new ones.
5. **Data provenance.** Dataset licences and attribution are in the private PDF and `EVIDENCE_PRIVATE.md`. The new
   evaluation sources are in `eval_open/ta/README_PROVENANCE.md`. Keep historical and new checkpoint provenance
   separate: released models used v1 / older labels.
6. **PDF / addendum updates (later).**
   - Add the eval_open sources.
   - Record the G2P v2 status, the new tables and the v1/v2 split.
   - Keep the existing declaration text unchanged.
7. **Hugging Face, later, with the owner's GO only.**
   - UPB and multilingual cards: proposed diffs in `reviews/20261204_g2p_tables/proposed_cards/`.
   - Mixed23 v3 references to non-own tables.
8. **GitHub, later, with the owner's GO only.**
   - mynah-stit: merge the integration branch, plus repetition cues once calibrated.
   - mynah-s2s: the G2P branch, the serving `g2p_tables` manifest key, and AGENTS.md (reviewed).
   - Run `.work/ops/audit_public.sh` before any push.
9. **Independent G2P release.** A separate MIT repo with an engine, packs, a per-rule provenance test suite and
   maturity labels. Later.

---

## Results appended after handover
(append below: job, status category, key numbers, path)

### Worker B executor final report (≈08:55 UTC). Details: `~/fable-upb-staging/regression/weekend2_dgx2/HANDOVER_SUN.md`
- **GPU:** 33 / 585 min (G2PX 14 + 9 + 10).
  - `W2-G2PX-AMX` (am identical-label enrichment, booked 10) was running at handover.
  - Its readout `W2-G2PX-AMX-READOUT` is queued on dgx2b.
  - After AMX the GPU is idle by design ("Sol NO-GO; fixes in progress").
- **G2P-CROSS** results: `weekend2_dgx2/out/G2PX/READOUT.json`. Parity 168/168. sw / am are UNRESOLVED under the frozen
  rule; descriptively, the harm comes with the NEW-trained checkpoint.
- **B-LAYER:**
  - `W2-BLAYER-INTERF` / `-EVAL` / `-READOUT` are HELD. **Do not release them** before a Sol re-review.
  - The r2 code (LM1–LM5) is written.
  - Still to do: PREREG amendment A2, REQUIRES / EXPECT, the re-review bundle.
- **B-CONFLICT:** not queued.
  - Cosine screen (48/50 steps): ta–kab negative on 9 of 38 mixed steps (24 %), but |cos| ≤ .03, so the 5 % inactivity
    rule would not fire.
  - Next: measure the gradient change the projection makes before deciding.
  - The BC1–BC4 fixes are not done.
- **Scorer v2:** `weekend2_dgx2/code/cmerge_readout_v2.py`, `wk2_decide_v2.py`.
  - Tests: 21/21, also in the shared suite as `qtest_safeguards/case_cmerge_readout_v2.py`.
  - The v2 rescoring of past readouts has NOT started.
- **B-DISTILL:** trainer and PREREG draft; CPU dry run PASS. Needs the BC-style fixes and a Sol review.
- **Background CPU processes on B** (explicit PID only):
  - teacher-qual 1447530 → `bteacher/qual/QUAL.json`;
  - cosine screen 1450321;
  - B-LAYER r2 forced smoke 1531519 → `smoke/blayer_r2_forced.log` (look for FORCED_DONE).

### Tamil evaluation data final report (≈09:00 UTC). Details: worker A `~/fable-upb-staging/data/eval_open/ta/README_PROVENANCE.md`; next commands in §7
- **Sources**

  | Source | Licence | Size | Status |
  |---|---|---|---|
  | Kathbath ta | CC0 | 7,171 utterances / 49 speakers | USED |
  | Common Voice 17 ta (unofficial mirror fsicoli@8262c16b) | CC0 | 24,169 / 618 speakers | **CONDITIONAL**, owner may veto |
  | FLEURS ta_in | CC-BY-4.0 | no speaker IDs | descriptive only |
  | SLR65 | CC-BY-SA-4.0 | is the Tamil training corpus | not used |
  | Official Common Voice, IndicVoices / -R, Vaani | — | — | BLOCKED (login / terms) |

  Why Common Voice 17 is CONDITIONAL: the official channel now requires an account, and the steward warns that copies
  elsewhere make consent revocation hard.
- **Labels:** the exact B11 / B20A path (espeak-ng 1.51 + the mk_ta2 correction). It reproduces the existing labels
  exactly. Overlap with every training manifest, split and plan on both workers: 0. Mixed23 has no Tamil.
- **Panels:** speaker- and transcript-disjoint.
  - Dev: 1,565 items / 300 speakers, plus 249 FLEURS items (descriptive only).
  - Confirm: 1,546 / 311, **sealed** (SHA256SUMS hash 9504c12d…; never score it for development).
- **Marked units / independent speakers (dev | confirm):**
  - ɻ|r: 1,298 / 264 | 1,287 / 262. This is about 2× the ≈130-cluster target, before the design-effect correction.
  - ɭ|l final: 581 / 229 | 632 / 254.
  - ʈ|t medial: 1,262 / 241 | 1,150 / 233.
  - ɖ|d: 1,969 / 294 | 2,015 / 304.
  - ɳ|n: rejected by the probe.
- **Not done:**
  - probe validity on real speech in this domain (AUC, per-speaker AUC, usable / not-usable per cell). The STIT
    validation run was still going and will finish on its own; collect it;
  - power with design effect (`tools/analyse_probe_power.py`);
  - copy to worker B (`tools/mirror_to_B.sh`, sha-checked).

  **Until probe validity is recorded, the Tamil cells on this panel are NOT VERIFIED.**
- **Denylist:** `EVAL_ONLY_DENYLIST.sha256` (36,080 hashes), plus speaker and transcript lists. `tools/check_denylist.py`
  catches both panels and passes the ta2, ta2_realign, b20 and ta3 training manifests.
- **Kabyle (not started, apart from downloading transcripts):** Common Voice 17 kab.
  - The labelling path, kab_g2p v1 (cc84a0ce, rules e2335cc2), reproduces kab1b / kab1c / DEVX labels 100 %.
  - About 137 new speakers, ≈68 per panel, which is tight. Next commands: README §7.6.

### Worker A executor final report (≈09:05 UTC). Details: `~/fable-upb-staging/regression/weekend2_dgx1/HANDOVER_SUN.md`
- **GPU:** about 44 / 585 min, plus the running A20P-ceil job.
- **A20P: readout PENDING.**
  - The main generation was a TECHNICAL_FAILURE at the last (ceil) backbone, but all 3,328 base / held clips had been
    written. Records rebuilt on CPU match the A20 archive bitwise on 224 shared items.
  - The `A20P-ceil` completion job has been running since 08:30 UTC. It detaches scoring and readout into
    `a20p/A20P.{txt,json}`.
  - **Next agent:** verify ceil parity 3/3, read the verdict, add the ledger row.
- **B10-POLICY: TECHNICAL_FAILURE** (7.8 GPU-min). `b10p/prompts_win.json` holds relative prompt paths.
  - Fix: absolute paths, refresh `REQUIRES_B10P.txt`, re-queue under a new ID (booked 45).
  - CPU smokes passed; not reviewed by Sol.
- **A20H:** GO-AFTER-FIXES. None of the 3 BLOCKERs is fixed yet. Then a targeted Sol re-review, then the GPU run.
- **B20M:** NO-GO for the full decision.
  - **The new short-utterance replay pool now matches:** rows −0.83 %, frames +0.89 % vs the B20A Tamil arm
    (`b20m/data_rep_v2/REP_V2.json`).
  - Still needed: the analyzer / wrapper fixes, a PREREG amendment (the label contrast decides alone; the historical
    control is descriptive), and a re-review.
- **A31 isolation:** code + PREREG in `a31i/` (trunc4 / rawproj, seed 20261203). Needs a Sol bundle, together with A30.
- **A30 bridge and pilot sentinel: not started.** A source of short Mixed23-language clips for staging:
  `~/frankenstein-lab/phon/v3_060/v3B_a70/train_ipa.jsonl` (135k rows).
- **Findings to carry:**
  - The historical B20A replay control consumed +22.6 % frames (loader replica), not +11.4 %.
  - The archived A20 / B20A wavs are PCM_16: encode new renders the same way before any parity check.
- **Hygiene:** three smoke readout files were deleted instead of moved aside (logged). One broken ssh heredoc ran
  fragments locally; nothing was created.

## Closing state (coordinator, ≈09:05 UTC)
- **Running when this session ends:**
  - A: A20P-ceil (then auto scoring / readout);
  - B: W2-G2PX-AMX, then its readout on dgx2b;
  - CPU background jobs on B: teacher-qual 1447530, cosine screen 1450321, B-LAYER r2 smoke 1531519;
  - Tamil probe validation on A.

  The queue workers and keepers survive. The Mac watchdog does not; restart it as in section A.
- **HELD on B; do not release before a Sol re-review:** `W2-BLAYER-INTERF` / `-EVAL` / `-READOUT`.
- **Owner decisions pending:**
  - Common Voice 17 Tamil, which comes from an unofficial mirror (CONDITIONAL);
  - Kabyle Common Voice staging (proposed; the owner's GO covered Tamil only);
  - the public card / README diffs;
  - any push of `g2p-tables-relabel`.

## Final stop (08:45 UTC, worker clock)
- Both GPUs idle, all queues empty. A20P-ceil and W2-G2PX-AMX finished their GPU stages.
- The remaining Claude subagents and the Mac watchdog were stopped on the owner's request (handover to Codex).
- Worker-side CPU processes still alive at the stop are listed just below.
- If a Tamil `stit_cli.py contrast-validate` or an `a31i` smoke is missing, re-run it with the commands in
  README_PROVENANCE.md §7 and weekend2_dgx1/HANDOVER_SUN.md.
- A20P scoring (`kab_probe_score.py`, three shards) writes `weekend2_dgx1/a20p/A20P.{txt,json}` when it is done.
