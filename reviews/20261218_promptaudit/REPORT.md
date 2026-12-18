# Neon #11 Stage-0 gate — prompt/target trail audit, EOS trajectories, ES over-trim, DEACQ-S23 provenance (CPU only, 0 GPU-h)

Tasking: Neon #11 Q2 + Q5 items 1–3 (`reviews/20261218_neon11/NEON_RAW11_20261218.txt`).
All measurements on **existing artifacts only**, on dgx via `$STAGE/cpu.sh`
(`~/fable-upb-staging/cpu.sh`), pinned STIT `8b9631f3df872982909d914f60b2b949442844ff`
(verified by `git rev-parse HEAD` on the worker; `stit/__init__` from that tree).
No GPU job, no queue entry created or modified, no edits outside this dir, no commit.
Deliverables: this report; `prompt_audit.py` (md5 `d9bf2be4…`, identical local/worker);
`out/` CSVs + `summary.json` + `run2.log` (worker scratch `/tmp/promptaudit20261218/`,
left in place). Two script runs were made: run1 (sections A–D, plus F with a wrong
preserve-path bug and E with a wrong item mapping — both fixed, run2 supersedes;
A/B/C/D numbers are bit-identical between runs).

**Status: PROVISIONAL** (single-pass CPU audit; trainer-pool replication validated against
each arm's own config bookkeeping — see §B; EOS-margin "verified" ends are dual-energy,
not recogniser-verified — see §D caveat).

## Estimator / definition discipline (predeclared in the script)

- **Trail** = `stit.speech_bounds` `trail_s_est` (level-independent energy estimate, 20 ms frames)
  unless labelled *builder* (`stit.audio.analyze` `speech_end_est`, the trim builder's estimator).
  The two estimators disagree systematically on noisy files; both are reported where they differ.
- **Training prompt segment** = first `prompt_seconds` (5.0 in every arm config) of the resolved
  `prompt_audio`, exactly as `cache_audio_rows` truncates `pwav[..., :prompt_s*sr]`
  (`runtime/cpe/bin/train_cpe_distill.py:173`; native-sr timing, trainer resamples to 24 kHz first).
  Prompt resolution replicates `assign_independent_prompts` (verbatim copy; worker file md5
  `219180ab…`) + `T.filtered` + the `max_*_rows` hash-slice, at the arm config's seeds
  (donor `seed`, replay `seed+2`).
- **Eval prompt segment** = first 5.0 s of the panel's `prompt_audio` (evaluator `voice_sec=5.0`).
- **EOS margin** = `stit.eos_margin.item_facts/analyze` at `thr=-1.0` (every arm's
  `effective_config.eos_threshold`), frame rate 12.5, on gen `eos_traces.jsonl` logits.
  `speech_end` = `speech_bounds` end, admitted only when `stit.audio.analyze` agrees within
  0.30 s (**dual-energy agreement — NOT recogniser-verified**; this deviates from the stit
  docstring's verified-end definition and every margin number below carries that label).
  Sensitivity column uses all bounds-found items. Capped = recognition `hit_max_frames`.
- **Valid PV caps pool gen seeds 11+29** (120 valid item-rows). Measured here: at
  `STEP3TRIM2` both seeds have **zero** valid caps at gen-seed 11; all 3 (s11) / 4 (s23)
  valid caps are gen-seed-29 items. Any seed-11-only prompt correlation is therefore empty
  by construction — pooled-seed is the correct unit.

## Headline verdicts

| Hypothesis | Verdict | Evidence class |
|---|---|---|
| **H2a** inference-time eval-prompt tail conditioning | **NOT SUPPORTED on PV** (gated panel): eval prompts are clean (median trail 0.005 s, 3.2% >0.25 s) and capped items are not prompt-trail-enriched (s23 capped trails all ≤0.076 s; pooled perm. p=0.72; s11 p=0.11 driven by 1 of 3 items). **Weak item-level association on DE only**, cluster-confounded (see §C). Correlation is INCONCLUSIVE causally at n=7 capped items; the preregistered inference-only falsifier remains the decisive test if run. | MEASURED (distributions); INCONCLUSIVE (causation) |
| **H2b** training-time prompt-side silent-tail teaching | **Falsified in segment terms** (the form the trainer actually exposes): resolved prompt *segments* have median trail 0.000–0.007 s; %>0.25 s = replay 3.7–4.3%, ES donor 12.2%, PT donor 5.7% — not the 69–97% quoted from the untrimmed-lineage triage (that figure describes untrimmed *target* files, not trainer prompt segments). Residual: mate-assigned full-5 s heads end in a >0.25 s pause in 12–13% of replay rows. A both-trimmed training arm is therefore expected to have at most a small prompt-side effect. | MEASURED; NEGATIVE for the segment form tested |
| **H2c** (i) incomplete target trimming | **Estimator-dependent leak, MEASURED**: by the builder's own estimator post-trim trails are ≤0.25 s in 100% of rows (by construction). By `speech_bounds`, trim2/trim3 replay targets still have >0.5 s trails in 27.4% / 25.5% of rows (trimmed rows 9.0% / 8.2%; verbatim rows 54–57%), concentrated in noisy CV languages (hi 65%, xh 50%, yo 44%, en 42%). PT/ES donors are clean under both estimators (3.6% / 3.3% >0.5 s). Whether those speech_bounds tails are silence or low-level noise/quiet speech is **unresolved** (no listening/alignment in this audit). | MEASURED (both estimators); mechanism INCONCLUSIVE |
| **H2c** (ii) weak EOS anchor / cumulative drift | **No erosion measured on the trimmed lineage**: paired step0→2→3 `end_margin` shifts on non-capping dual-verified items have CIs containing 0 in both seeds/panels (one positive outlier cell); gen-wav trail medians flat across steps. `anchor_eos_weight=0.01` adequacy remains INCONCLUSIVE from margins alone (stopped-item margins are censored; capped items' max logits do fall — §D). | MEASURED; INCONCLUSIVE (adequacy) |
| ES donor over-trimming (§E) | **Not plausible as measured**: donor-wide cut sits a median +0.13 s *after* the speech_bounds end (only 3.6% of cuts inside the bounds span); recogniser PER on trimmed vs source real audio is unchanged even for the 15 riskiest cuts (mean Δ −0.0012, CI ∋0; 0 trailing-deletion increases). The step-2 ES worsening (0.087→0.094) is not explained by final-phone clipping in the donor audio. Note: SEQTRIM ES *eval* items are disjoint from donor rows (0/43 by filename, measured) — the check ran on donor cut-margin classes instead. | MEASURED; NEGATIVE (tested form) |
| DEACQ-S23 DE E500 baseline (§F) | **Trustworthy as an artifact; queue labels are wrong.** Root cause is a template bug in the GEN entry's `expect` spec (points at nonexistent `gen_fr500e/` paths): raw status COMPLETE/rc=0 was labelled INCONCLUSIVE, and SCORE blocked on `allow_dependency_status=["PASS"]`. Scoring was then run manually with the validated wrapper (hash chain verifies). Same bug affects DEACQ-S11 E500 and DEACQ-S23 E100/E250; PV500 entries are PASS normally. Recommendation: append a correction receipt; do not rewrite the queue history. | MEASURED |

Implication for the Neon staged screen: the prior for the inference-only
eval-prompt-trim falsifier (Stage 1) is materially weakened on PV (prompts already
clean; capped items not enriched), and a both-trimmed training arm (Stage 2a) would
test a prompt-segment exposure that measures clean. The largest *measured* residual
tail exposure in the trimmed lineage is on the **target side under speech_bounds
semantics** (verbatim replay rows, §A) — if any training-side arm is run, a
speech_bounds-consistent target trim (or verbatim-row reclassification) matches the
measured exposure better than prompt trimming. This is a measurement statement,
not a causal claim about the residual caps.

---

## A. Post-trim target trails (speech_bounds; builder estimator in brackets)

Manifests measured row-wise as stored (2824 / 3065 / 196 rows; ES donor 241 as extra context).
Builder-post trails are ≤0.25 s for 100% of rows by construction (trimmed rows: exactly
the +0.15 s pad; verbatim: builder trail ≤0.25 s) — the audit question is the independent
estimator.

| manifest | n | median | P90 | P95 | %>0.25 | %>0.5 | %>1.0 | no-speech-found |
|---|---|---|---|---|---|---|---|---|
| trim2 `replay_trim.jsonl` | 2824 | 0.19 | 1.15 | 1.95 | 40.6% | **27.4%** | 12.5% | 51 |
| trim3 `replay_dees_trim.jsonl` | 3065 | 0.19 | 1.08 | 1.86 | 37.9% | **25.5%** | 11.6% | 51 |
| trim4 `pt_dose/R1.jsonl` | 196 | 0.15 | 0.30 | 0.49 | 13.8% | 3.6% | 2.0% | 0 |
| trim2 `es_dose/R1.jsonl` (extra) | 241 | 0.15 | 0.23 | 0.32 | 7.5% | 3.3% | 0.8% | 0 |

By builder action (trim2): trimmed rows (n=1739) median 0.17 s, %&gt;0.5 = **9.0%**,
%&gt;1.0 = 3.2%; verbatim rows (n=1085) median 0.61 s, %&gt;0.5 = **56.9%** (54.7% found-only),
%&gt;1.0 = 27.6%. Trim3 nearly identical (trimmed %&gt;0.5 = 8.2%; verbatim 54.0%, 51.9% found-only).
PT donor: trimmed %&gt;0.5 = 1.6%, verbatim 6.8%.

The 51 no-speech-found rows (identical set in trim2/trim3; 40 de / 9 en / 2 it, all verbatim)
get `trail = total` from speech_bounds (peak−noise &lt; 12 dB: very noisy or very quiet files) —
they inflate the verbatim tail but do not explain it (found-only verbatim %&gt;0.5 ≈ 52–55%).

By language (trim2, %&gt;0.5 s): hi 65.5% (n=284), xh 50.0% (70), yo 43.8% (345), en 42.2% (327),
cs 19.4% (340), it 15.5% (374), sw 14.2% (360), de 12.2% (724); trim3 adds es 3.3% (241).
Pattern: the disagreement is a noisy-CV-recording phenomenon (builder's −35 dB-rel-loudest
mask counts trailing noise as speech; speech_bounds' noise+10 dB mask does not). Trimmed
rows leak only where the two estimators' ends differ by &gt;0.35 s (cut = builder_end+0.15).

**Leak check answer**: under speech_bounds, >0.5 s post-trim trails persist in 27.4% (trim2) /
25.5% (trim3) of replay rows and 3.6% of the PT donor; under the builder estimator, 0%.
H2c(i) hinges entirely on which energy semantics matches audible silence — NOT verified here.

## B. Training-prompt segment trails (trainer-resolved)

Replication validation: for all 8 arm-pools (SEQTRIM/STEP3TRIM2 × s11/s23 × donor/replay),
replicated dropped-no-mate counts and kept-row counts **match each arm config's
`dropped_prompt` and `donor_rows`/`replay_rows` exactly** (e.g. SEQTRIM `[0,0,1,0]`,
STEP3TRIM2 `[2,0,1,0]`). Pool sizes measured are assign-stage rows; the trainer's
later &gt;20 s cache-drop was counted separately in the CSV (`n_target_over_max_seconds`)
and does not affect prompt resolution.

Manifest coverage: trim2 replay has `self_prompt`+`prompt_audio` on 77.9% of rows,
trim3 71.3%, donors 0% (prompts assigned from the pool at train time). Self-kept rows keep
their manifest `prompt_audio` untouched by the trim builder — but those files are the
pre-split head segments from the pool builders (MLS23clean prompt wavs), not full recordings.

Segment-trail distribution (speech_bounds on the first 5.0 s; arm-rows pooled over both seeds):

| manifest (pool) | rows | median | P90 | %>0.25 | %>0.5 | self-kept %>0.25 (n) | mate-assigned %>0.25 (n) |
|---|---|---|---|---|---|---|---|
| trim2 replay (SEQTRIM) | 5166 | 0.006 | 0.10 | 3.7% | 2.4% | 1.2% (4028) | 12.7% (1138) |
| trim3 replay (STEP3TRIM2) | 5648 | 0.004 | 0.10 | 4.3% | 2.6% | 1.2% (4028) | 12.2% (1620) |
| es_dose donor (SEQTRIM) | 482 | 0.000 | 0.26 | 12.2% | 5.8% | — (0) | 12.2% (482) |
| pt_dose donor (STEP3TRIM2) | 388 | 0.000 | 0.12 | 5.7% | 2.6% | — (0) | 5.7% (388) |

Structure (MEASURED, from `B_training_prompt_trails_rows.csv`): self-kept segments are
short pre-split heads (1964/2014 replay self-kept segments &lt;5 s; their trails are small
because the split ends at a word boundary). Mate-assigned prompts are heads of full
recordings truncated at 5.0 s: most end mid-speech (trail 0), but 12–13% end inside a
pause with &gt;0.25 s of segment tail. Full-*file* trails of prompt files are much larger —
but the trainer never exposes the full file, so full-file numbers (the triage's 69–97%)
do not describe the training exposure. Per-arm details and per-language cuts are in
`summary.json` §B and the CSV.

## C. Eval-prompt trails and capped-item correlation

Eval manifests are byte-identical across all six lineage arms per panel (md5-verified in-script).

| panel | items | unique prompt files | median seg trail | P90 | %>0.25 | %>0.5 | max |
|---|---|---|---|---|---|---|---|
| PV500 (self-split heads) | 94 | 92 | 0.005 | 0.10 | 3.2% | 3.2% | 1.53 |
| DE500 (explicit independent mates) | 100 | 32 | 0.000 | 0.34 | 21% | 0% | 0.46 |

PV valid caps at STEP3TRIM2 (pooled gen seeds 11+29; all are seed-29 items):

- s11 (3): `en__14695089505774308` trail 0.055 · `en__16971641335479052495` **0.968** · `xh__59976144483832243` 0.010.
  Capped-vs-noncapped prompt trail: mean 0.344 vs 0.076 s, permutation p=0.11 (n=3 vs 57).
- s23 (4): trails 0.018 / 0.076 / 0.010 / 0.010. Mean 0.029 vs 0.094, p=0.72.
- Paired first-capped-step (DEACQ→SEQTRIM→STEP3TRIM2, valid intersection {cs,en,it,sw,xh}):
  items first capped at step 3 are the same sets above; never-capped items include the
  panel-max prompt trail (1.528 s, uncapped at every step in both lineages).

DE (seed 11 only): capped items' prompt trails are higher at item level (s11: 7 capped,
mean 0.311 vs 0.085, perm p=0.0003; s23: 5 capped, 0.252 vs 0.093, p=0.022) — **but items
share only 32 prompt files**: 4 of 7 s11 capped items (and 2 of 5 s23) use the single
highest-trail prompt `5424_10388_000070.flac` (0.46 s, speaker 5424). Item-level
independence fails; this is MEASURED association, INCONCLUSIVE causation (speaker/prompt
clustering confound, 1 prompt file drives the s11 signal).

EOS-margin shift vs eval-prompt trail (non-capping items, §D): Spearman |ρ| ≤ 0.29 across
cells, ≈0 in most (PV s11 seed11 ρ=−0.04; DE s11 ρ=+0.24; DE s23 ρ=+0.01) — no monotone
prompt-tail → margin-erosion relation measured.

## D. Trimmed-lineage EOS-margin trajectories (dual-energy ends; see caveat)

Per-arm `stit.eos_margin.analyze` overall (dual-verified variant; attempted = 100 DE / 188 PV):

| lineage/panel | step0 DEACQ below0 | step2 SEQTRIM below0 | step3 STEP3TRIM2 below0 | capped_max p50 (s0→s2→s3) |
|---|---|---|---|---|
| s11 PV | 0.504 (n=141) | 0.468 (141) | 0.437 (142) | −1.71 → −1.75 → −2.26 |
| s23 PV | 0.536 (138) | 0.536 (140) | 0.464 (140) | −2.25 → −2.80 → −3.11 |
| s11 DE | 0.153 (85) | 0.198 (86) | 0.204 (93) | −1.97 → −2.30 → −2.47 |
| s23 DE | 0.157 (89) | 0.244 (86) | 0.214 (84) | −2.65 → −2.79 → −3.35 |

Premature share = 0.0 in every dual-verified cell. Sensitivity (all bounds-found ends):
below-0 shares within ~0.04 of the dual values (e.g. s23 PV step3: 0.505 vs 0.464).

Paired per-item shifts, **non-capping + dual-verified at all 3 steps** (primary; PV = valid
intersection, gen-seed 11; mean [95% bootstrap CI]):

| cell | n | step0→2 | step2→3 | step0→3 |
|---|---|---|---|---|
| PV s11 | 44 | −0.11 [−0.98, +0.73] | +0.48 [−0.14, +1.16] | +0.38 [−0.33, +1.10] |
| PV s23 | 42 | +0.49 [−0.41, +1.32] | +0.08 [−0.80, +0.97] | +0.57 [−0.14, +1.27] |
| DE s11 | 73 | −0.03 [−0.89, +0.86] | −0.17 [−1.05, +0.73] | −0.20 [−1.11, +0.73] |
| DE s23 | 74 | −0.30 [−1.25, +0.67] | +0.45 [−0.30, +1.18] | +0.16 [−0.75, +1.07] |

Gen-seed-29 PV sensitivity: step2→3 = +0.44 [−0.05, +0.95] (s11, n=46), +0.90 [+0.38, +1.45]
(s23, n=40) — the only CI excluding 0 is *positive* (margin improved). **No monotonic EOS
erosion on the trimmed lineage** — this directly replaces the pre-trim triage extrapolation
flagged in Neon Q5.1 for the margin leg (caps still climbed; margins did not fall).

Trail substitute (MEASURED, labelled as such): median generated-wav speech_bounds trail on
non-capped items is flat across steps (PV ≈1.05→0.90 s s11, 1.06→0.93 s s23; DE ≈0.6 s flat;
%>0.5 s falling on PV in both seeds). Caveat: stopped items' `end_margin` is a censored
lower bound (crossing value − thr); capped_max is uncensored and *falls* across steps
(table above) — the items that do cap sit further below threshold at step 3, but capped
items are excluded from the primary paired shifts by design and n=5–14/arm-panel.

## E. ES over-trim check

Premise correction (MEASURED): the top-30 high-error SEQTRIM ES eval items per seed
(43 unique) have **zero filename overlap** with the `es_dose` donor manifest — eval and
donor rows are disjoint sets, so final-phone integrity was checked on donor rows directly.

Donor-wide (169 trimmed rows): cut − speech_bounds_end(source) median **+0.13 s** (P90 +0.15);
only 3.6% of cuts fall inside the bounds span, 2.4% more than 0.1 s inside. The single
extreme row (`es__8313_7613_000059`, margin −3.23 s) is unreadable by the recogniser in both
forms (PER 2.235 source = trimmed; bounds end likely noise-driven).

Recogniser PER on real audio (existing scorer `load_recogniser`, CPU, same CTC snapshot as
the arms' recognition files), trimmed vs source, paired:

- riskiest-15 cuts (margin −3.23…+0.09 s): mean ΔPER **−0.0012** [−0.0048, +0.0017]; 2 worse / 11 equal / 2 better; trailing-deletion run increased on **0**.
- median-margin control-15: mean Δ +0.0010 [−0.0009, +0.0029]; 0 trailing-del increases.

**Verdict: ES over-trimming is not plausible as the cause of the step-2 ES worsening**
(0.087→0.094 both seeds), at the donor-audio level tested. What this does not exclude:
training-dynamics effects of shorter targets (duration distribution shift) — that is a
different mechanism than final-phone clipping and is not measured here.

## F. DEACQ-S23 provenance audit (queue labels vs artifacts)

Queue trace (dgx `~/upb-runtime/queues/standalone.json`, entries in `F_deacq23_queue_entries.csv`):

- `SA-E1-DGX-DEACQ23-E500-GEN`: command generates DE500 into `gen_de500/`, but its `expect`
  spec requires `gen_fr500e/results.json`, `gen_fr500e/standalone_provenance.txt` and
  100 wavs under `gen_fr500e/wav/` — a stale French-template path (`gen_fr500e` does not exist).
  Verify report (`verify_artifacts.json`): stage producer/provenance missing, audio 0/100,
  result MISMATCH → entry labelled **INCONCLUSIVE / TECHNICAL_FAILURE** despite
  `raw_status=COMPLETE`, `returncode=0`, `finished 2026-12-16T22:10:41Z`.
- `SA-E1-DGX-DEACQ23-E500-SCORE`: `depends=[GEN]`, `allow_dependency_status=["PASS"]` →
  **BLOCKED / DEPENDENCY_NOT_SATISFIED** at 22:10:43Z (GEN final status INCONCLUSIVE not accepted).
- Identical template bug: `DEACQ11-E500-GEN/SCORE` (INCONCLUSIVE/BLOCKED) and
  `DEACQ23-E100/E250` GEN/SCORE. `DEACQ23-PV500-GEN/SCORE` are PASS with correct expect paths.

Artifact verification (E500): `gen_de500/results.json` status COMPLETE, step 500, 100 wavs;
checkpoint sha256 `657efc17…` appears in both `results.json` and `standalone_provenance.txt`
and equals the actual `DEACQ-S23/train/checkpoint_000500.pt` file hash. Preserve dir:
`recognition.json` status **COMPLETE**, 100 items, de valid, PER 0.0822 (matches prior
readouts), sha256 `676f0a0d…` (identical to `trim23l0`/`cleanarms` values on record);
`recognition.complete` present with `input_sha256=84d17d0f…` = sha256 of
`recognition_input.json` (100 references + 100 records); `source_hashes.sha256` 3/3 entries
re-verify (prepare script, `score_recognition.py`, gen `results.json`). PV500 s23: COMPLETE
queue PASS, recognition sha256 `1bdb701d…` (matches on-record value), PARTIAL status is the
usual hi/rw/yo-invalid PV form. E100/E250 artifacts exist in the same manually-scored form
(`gen_de100/` + preserve with `recognition.complete`); they are not lineage anchors.

Preserve mtimes (23:22–23:26 local, 2026-12-16) postdate the queue block (22:10Z) —
scoring was executed outside the queue with the same validated wrapper (cf. the R0P7
precedent in `STATE.md`), then consumed by later readouts. **Verdict: s23-lineage DE
baselines (chain: SEQTRIM-S23, STEP3TRIM2-S23 vs DEACQ-S23) are trustworthy at the artifact
level; the INCONCLUSIVE/BLOCKED labels are a verified template/dependency artifact, not a
data defect.** Remaining gap: no queue-side PASS record exists for the DE E500 scoring —
a correction receipt should be appended (labels/history not rewritten by this audit).

## NOT verified (explicit)

- Which estimator (builder vs speech_bounds) matches audible silence on the noisy verbatim
  replay rows — no listening or forced alignment was performed; H2c(i) mechanism unresolved.
- Causality for H2a on DE (prompt-file clustering) and any caps causation generally:
  correlations are descriptive, capped n=3–7 per cell. The inference-only prompt-trim
  falsifier was **not** run (0 GPU-h scope).
- EOS margins use dual-energy ends, not recogniser-verified ends (stit docstring standard);
  stopped-item margins are censored lower bounds. Anchor-eos adequacy (0.01 vs higher) is
  not decided by margins alone.
- Trainer &gt;20 s cache-drop and voice-dropout draws were not replicated (pool measured at
  assign stage; counts recorded in CSV).
- ES verdict covers final-phone clipping in donor audio only, not duration-distribution
  training effects; recogniser PER on real audio inherits the recogniser's own error floor
  (one riskiest row is unreadable in both forms).
- DEACQ-S23 E100/E250 artifact internals were existence-checked only, not hash-audited
  (not lineage anchors). Manual-scoring operator/timestamp provenance beyond mtimes +
  hash chain was not reconstructed.
- dgx2 was not needed: every measured artifact is dgx-resident (eval manifests md5-identical
  across arms incl. cross-worker ones already on dgx). No symmetric-deployment claim is made.

## Appendix — reproducibility

```
# worker (dgx), CPU only via the staging wrapper; STIT pin 8b9631f
scp prompt_audit.py dgx:/tmp/promptaudit20261218/
ssh dgx 'cd /tmp/promptaudit20261218 && PYTHONPATH=/home/gabriele/upb-runtime/stit/8b9631f/src \
  ~/fable-upb-staging/cpu.sh prompt_audit.py out2 > run2.log 2>&1'
```

Outputs in `out/`: `A_target_trails_rows.csv` (6326 rows), `B_training_prompt_trails_rows.csv`
(11684), `C_eval_prompt_trails.csv` (194), `D_eos_per_item.csv` (1728), `D_eos_summary.csv` (24),
`D_eos_paired_shifts_items.csv` (576), `E_es_overtrim_items.csv` (30 donor-class rows),
`F_deacq23_queue_entries.csv` (10), `summary.json`, `run2.log`.
Arm/panel map: step0 DEACQ-S{11,23} (E500/PV500), step2 SEQTRIM-S{11,23} (DE/PV/ES),
step3 SEQSTEP3TRIM2-S{11,23} (DE/PV/ES/PT) under `~/upb-runtime/exp/nc1/` on dgx;
manifests under `~/upb-runtime/staging-trim2|3|4/`.
