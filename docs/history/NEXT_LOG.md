# Next

## Repository action — UPB dedicated repository (2026-12-06)

- Create an official standalone UPB research repository from the current
  `research/upb` history; the local nested repository is canonical until that
  remote exists.
- First prepare a curated manifest separating reusable code and compact
  provenance from private reviews, machine/queue state, raw evidence and
  large artifacts. Do not bulk-commit the 1.6 GB workspace or publish private
  material.
- Preserve the current branch and commit hashes, then promote only validated
  trainer/encoder/frontend/inference changes to the appropriate runtime repo.
- Define the remote, access policy, artifact storage and release boundary
  before the first public push.

## Active new work — 2026-12-05 evening

- DGX1 `A20H-v1-train-hybrid` completed with queue PASS and result SHA
  `007fdf630bd8fcea5510c1175657d848821266f446f7e80c277917f1bc66d5e5`.
  The matched permuted-placement control also completed with queue PASS and
  result SHA `51a2fa5a403bfa81b78ab6b728bf8f8b25ee700914729fd4030d71d88a56845b`.
  The first evaluation attempt was a preserved wrapper-contract failure
  because literal `RUN:` references were not resolved. A no-retraining repair
  with concrete checkpoint directories is queued as `A20H-v1-eval-repair`.
  That repair then exposed the preserved historical CPE source drift (`0/3`
  legacy factorized parity). `A20H-v1-eval-rebase` is now running with an
  explicit rebase manifest: the old mismatch is retained as evidence and the
  current factorized control is generated alongside both new arms.
  This tests an alternative compositional implementation and does not promote
  the A20G loss signal to an acoustic claim.
- DGX2 B-LAYER R2 is complete (`PASS`, 36/36 tie; scientific readout
  partial/inconclusive as recorded below). The GPU is now running the new
  preregistered `P3A-GPU-R1` teacher-forced counterfactual access experiment
  from the existing Fable package. It changes no weights and is not a
  free-running acoustic claim.
- P3A has completed (`PASS`, 220 records): control and voicing access are
  strong/localized, while rhotic access is mixed and remains unresolved. The
  next chained job, `P3B-GPU-R1`, is now running the free-running guidance and
  relabelling diagnostic with matched seeds, serving parity, EOS and duration
  controls. Its saved WAVs will be scored only with a calibrated evaluator.
- STIT evaluator availability is resolved with pinned RawNet3 VoxCeleb12 on
  both DGXs. WavLM is not used because its license was not verified. The
  existing G2P 4K WAVs were rescored without regeneration; the result is
  diagnostic speaker preservation only and does not alter the 4K FAIL.
- B-LAYER R2 evaluation has completed the technical contract (`PASS`, 36/36
  tie), but the XLS-R readout is only `PARTIAL` and emits no paired deltas;
  exploratory valid-cell PER is worse than base for all three candidates.
  Keep the artifacts for evidence, do not promote them, and select the next
  UPB experiment only after a real calibrated endpoint is available.

## Current verified boundary — 2026-12-05 evening

- NEW-4K repair completed successfully without replaying the earlier steps:
  `G2PMT-4K-NEW-repair3-18250-authorized-20261205-20261205T183043Z`,
  queue status `PASS`, artifact verifier `VERIFIED (0 mismatch(es))`.
  The endpoint is 18,250 from the recorded 17,250 checkpoint and optimizer.
- The matched 4K OLD/NEW free-running panel is complete at 1,024 WAVs per arm.
  The 4K CER readout is `FAIL` under the existing retention gate because SW
  still has a gross-error regression; it is not a blanket phonological FAIL.
  AM changes from a 2K regression to a 4K favourable but inconclusive delta;
  HA improves in CER but has worse no-onset EOS rate; YO loses its small 2K
  advantage and needs targeted duration/EOS analysis. Full hashes and the
  per-language matrix are in `reviews/20261205_g2p_4k/matched_4k_readout.md`.
- The 4K speaker-sim step remains unavailable because the WavLM feature
  extractor is not cached on DGX2. No speaker-preservation claim is made.
  Duration and EOS control diagnostics were still read from the generated WAV
  headers and `eos_logits.json` at threshold `-1.0`.
- DGX2 next approved job is now actually running:
  `W2-BLAYER-INTERF-R2-live-20261205`, run directory
  `W2-BLAYER-INTERF-R2-live-20261205-20261205T193347Z`, using one GPU 0
  process. It measures the preregistered per-layer donor-interference rule;
  do not infer a merge win until `SELECTION.json` and the result are complete.
- DGX1 has one visible CUDA device (GPU 0) and is idle. A05 already has
  complete historical artifacts despite its stale queue entry; A06/A07 are
  terminal; A10F is held by its experiment-specific budget gate; VI-B is held
  by its explicit owner scientific gate. No non-duplicate DGX1 job is currently
  eligible without overriding one of those gates.
- B-LAYER R2 interference then completed and selected the preregistered
  candidate layers `A_23,A_3,A_2,A_4,A_7,HK_22`; LS/NMS/Sparse artifacts were
  loaded and hashed successfully. This is training-loss/interference evidence
  only. The existing acoustic evaluation is now running as
  `W2-BLAYER-EVAL-R2-live-20261205` and must pass its dev/stress/DEVX, tie and
  PER contracts before any scientific interpretation.

## Immediate executable boundary — 2026-12-05

### A20G matched readout and free-running follow-up — completed

- The existing factorized, shuffled and atomic `/ɡ/` holdout checkpoints are
  valid and all three artifact contracts are `READY`; factorized provenance
  was repaired without retraining. The matched readout is recorded in
  `reviews/20261205_compositional_a20g/matched_comparison.md` and on DGX1 as
  `matched_comparison.json` (SHA-256
  `55e970617068b84d4ed6599bf71228efe7b788bf2b10a4cef0947f52944b4e55`).
- Factorized held-out teacher-forced total loss is `0.082482`, versus `0.092234`
  shuffled and `0.092567` atomic. This remains a representation/objective
  signal, not an acoustic acquisition win.
- The existing checkpoints were then evaluated free-running with 24 matched
  held-out items, independent same-speaker prompts and seeds `11/29/47`.
  All three arms produced 288 readable outputs with zero generator cap-hits.
  True-language exploratory PER was `0.609` factorized, `0.619` shuffled,
  `0.593` atomic and `0.607` teacher; median durations were `2.16`, `2.20`,
  `2.24` and `2.20` seconds respectively. The full STIT readout and hashes are
  in `reviews/20261205_compositional_a20g/free_running_readout.md`.
- Content/PER and prompt-leak measures are uncalibrated for this Kabyle panel,
  so they remain exploratory. Speaker preservation is `UNSUPPORTED` because
  the approved RawNet3 model is not cached on DGX1. The acoustic conclusion is
  now a bounded, reproducible `INCONCLUSIVE`, not a missing measurement and not
  a scientific negative.
- DGX1 has no non-duplicate `PENDING/READY` roadmap job. A10F is explicitly
  `HELD` by its budget gate (~8.75 projected GPU-hours versus an 8.3 limit) and
  is a low-value repeat of a prior failed branch; do not override it silently.

- Use `mynah-s2s` `main` `8b6cc4b959bde7f1379857ebf8abd8c00ae51ba2` for new jobs
  through the staged archive `mynah-s2s-8b6cc4b`. Preserve the historical
  `mynah-s2s-c6b6f4b` identity for completed and still-running historical jobs.
- DGX1 continues the universal-backbone/compositional track. The historical
  queue status remains immutable, while the corrected A20G artifact contracts
  and the bounded free-running STIT readout are now available for downstream
  decisions. Do not retrain this exact arm merely to resolve the readout.
- DGX2 retains the overnight 2K evidence and the completed OLD 4K arm. The
  original NEW 4K attempt and two repair attempts remain immutable technical
  failures. The authorized repair `G2PMT-4K-NEW-repair3-18250-authorized-20261205`
  is running only the valid `17250→18250` continuation from the recorded
  checkpoint/optimizer hashes; do not treat it as a 4K finding until its final
  artifact and matched readout exist.
- Every new job records imports, hashes, parent model/checkpoint, tokenizer,
  feature schema, G2P/manifest identity, evaluator calibration and raw output.
  Historical verdicts stay immutable; corrected readouts are appended.

## Live execution state — Fable is coordinator (2026-11-30, takeover)

Resume from here. Queues are authoritative; append with `~/fable-upb-staging/jobs/qadd.py` on the worker.

### Two-track campaign from 2026-12-03 (owner briefs 11:30 and 12:40; plan in `DIRECTION_20261203.md`)

Track A (worker A) = consolidation / release readiness; track B (worker B) = direct acquisition, Tamil retroflexes
first; CPU = STIT, data audit, atlas. Results of this campaign are appended in this section, newest last.

- **Exposure atlas, layer "labelled coverage" (worker B `regression/atlas/mixed23_exposure.json`, script
  `regression/atlas_exposure.py`, text only):** Mixed23 training manifest 469,352 rows, 1,358 h, 23 languages, 78 phone
  types. Hours: sn 268, xh 253, sw 93, ha 88, lg 66, rw 66, yo 62, zu 54, it 52, am 46, ru 34, de 33, et 32, es 30, tr 30,
  fr 26, ko 22, nl 21, cs 19, hi 19, pl 18, en 14, pt 11. Retroflex place: 13,838 tokens, Hindi only (ʈ 7,370, ɖ 2,889,
  ɳ 2,183, ʂ 1,383); ɭ, ɻ absent; clicks 176k tokens (xh, zu); implosives 210k (sn, ha); no pharyngeal, ejective or
  tone label. So for Tamil the backbone has weak retroflex stops / nasal from one language and no retroflex lateral
  or approximant at all.
  CORRECTIONS (STIT `atlas` and `scan` on the same manifest, 2026-12-03 afternoon): (1) the 469,352 rows / 1,358 h are
  WEIGHTED repeats; unique audio is 112,211 utterances / 285.9 h. Shona is 1,880 files repeated 37.4× (7.1 h unique,
  not 268 h), Xhosa 2,598 files repeated 27.1× (9.3 h unique, not 253 h), ha 9.9×, yo 8.3×. Hours above are exposure,
  not data. (2) "no ejective label" is WRONG: the throwaway script dropped ʼ; the labels carry 84,404 ejective tokens
  (am 46,337, xh 25,172, ha 11,274, zu 1,617), with some label noise (e.g. iʼ). Pharyngeals and tone remain absent.
  Phone types are 201 when length and modifiers are kept (78 was after stripping them).
- **B0 probe smoke (40 training / 30 held-out real Tamil utterances, worker B CPU, `regression/ssl_probe_calib.py`):**
  linear discriminant on recogniser hidden states at the timed position, held-out AUC by layer 12: ʈ / t 1.00, ɖ / d
  .998, ɳ / n .86, ɭ / l .84; band-energy probe .77 / .89 / .81 / .75. Smoke only (tokens 13–26 per class); full
  calibration (700 training utterances, all 132 held-out) running → `regression/ta_acq/ssl_probe/calibration.json`.
- **B2 Tamil set v2 (worker B `run/ta2/`, scripts `r1_newlang/prepare_newlang.py` + `regression/mk_ta2.py`):** whole
  corpus on disk, 3,447 training rows / 5.77 h / 39 speakers, 257 evaluation rows / 11 speakers (speaker-disjoint; the
  corpus has 50 speakers in all). LABEL DEFECT found and fixed in the manifest: the G2P writes the alveolar geminate
  (doubled alveolar-r letter, e.g. "pattri") as retroflex ʈ + r; 714 tokens in 630 training rows (18 %) rewritten
  to `tr` where a word has more retroflex stops than retroflex-stop letters (original kept as `ipa_g2p`). ɭ, ɻ, ɳ
  agree with the orthography (3 mismatches in 1,548 rows checked). Training tokens after the fix: ʈ 3,134, ɖ 4,771,
  ɳ 2,055, ɭ 4,032, ɻ 1,099; t 8,678, d 7,049, n 9,455, l 6,072. Replay: 1,350 rows from the 23 languages (about
  58 each, processed-prompt manifests); Tamil rows removed from the replay role so that `replay_only` is clean
  (the R1tb replay arm had 15 Tamil rows). Plan `run/ta2/plan.json` PASS (target ɭ, twin l; 1,246 + 1,025 Tamil
  training rows after removing 871 rows that contain a novel word; 389 novel word types). Earlier runs (`run/ta`,
  R1tb) trained on the uncorrected ʈ labels.
  Design note: almost every Tamil sentence contains a retroflex (ɖ in 74 % of rows), so "targeted vs ordinary"
  cannot be made by row selection; the first comparison is acquisition vs replay-only vs table-only, and a
  targeted arm (span-weighted loss or density-ranked rows) follows only if the first readout leaves room.
- **B3 queued on worker B (13:17, after the L3 readout):** `B3-ta2-lora` (4000 steps, checkpoints every 500,
  trimmed, CPU dry-run PASS) → `B3-ta2-eval-1` (base, 500 / 1500 / 4000) → `B3-ta2-replay_only` → `B3-ta2-table_only`
  → `B3-ta2-eval-2`. Probe scoring on CPU with `regression/ssl_probe_score.py` (cells: model × symbol × seen / novel
  word; pairs calibrated below AUC .90 are INCONCLUSIVE).
- **STIT S0–S1 (subagent, local branch `integration/2026-12`, worktree `~/source/personal/mynah-stit-wt-integration`;
  438 tests pass; nothing pushed).** Verified by the subagent, not re-run by me:
  - Tamil label audit (`stit inventory --orthography cases/inventory/ta_orthography.json`): alveolar-geminate → ʈ
    defect in 262 of 1,416 (`run/ta`) and 635 of 3,447 (`run/ta2` before the fix) training rows; the fixed manifest is
    clean except 23 residual words of a SECOND G2P defect (ʈ written for the alveolar l letter before the dental stop,
    e.g. "kaaval-thurai"); not fixed yet, B3 trains with them (23 words in 3,447 rows).
  - Probe validity (`stit contrast-validate`, 257 held-out utterances, 11 speakers, fixed layer 12, bar = lower bound of
    the 95 % interval ≥ .90): ɖ / d 1.000 and ɻ / r .999 validated; ʈ / t validated per context only (medial .991; pooled
    rejected by a position confound); ɭ / l pooled .93 [.905, .95] validated, word-final .986 validated, medial .878
    rejected; ɳ / n .90 [.859, .935] REJECTED. My script chose the best layer on the held-out set (inflated AUC): use
    layer 12 and only the validated cells for the B3 readout.
  - Recogniser UNSUPPORTED for ǃ ǀ ǁ (not in its vocabulary) and ɬ (emitted 0 of 21 in xh, 2 of 36 in zu on real
    speech). Its content measures have no calibration cell in any language (fewer than 20 real references each);
    exploratory Swahili check rejects `content_missing` (real-speech false-positive rate .22) and `first_phone_bad`
    (.11) at the current thresholds → first-phone numbers of the short-utterance study stay relative, not absolute.
  - `stit regress` on the onset set (7,029 generations), UPB-23 seed 1 vs Mixed23: integrity PASS; Hausa empty
    outputs 27 % [19.5, 36.4] (FAIL, paired +.27); cap hits ha 14.5 %, yo 17.2 % (candidate better than baseline on
    the paired part); long trailing silence de 78 %; content gates INCONCLUSIVE (no real references).
  - Training-audio scan and atlas: see the corrections in the atlas entry above.
- **B1 RE-READ of the 2026-12-01 Tamil acquisition (R1tb: 1500 steps, 2.4 h, uncorrected ʈ labels) with the calibrated
  probes (worker B `regression/ta_acq/reread_R1tb.json`, `ssl_probe_score.py`, probes `ssl_probe_v2`; held-out speakers,
  all generated tokens of each symbol, two generation seeds; rate = share of tokens the probe classes as retroflex;
  this first pass used the best held-out layer per pair, the fixed-layer-12 pass is running).** Seen word / novel word:
  - ɻ (validated cell; absent from Mixed23): base .09 / .20, table-only .10 / .00, replay-only .43 / .10, LoRA 500 steps
    .75 / .71, LoRA 1500 .67 / .75; real speech .91 / 1.00; twin r ≤ .05 in every arm. n is small (16–22 seen, 7–10
    novel tokens).
  - ɖ (validated; present through Hindi): base .68 / .58, replay-only .79 / .78, table-only .88 / .84, LoRA 500 .96 / .94,
    LoRA 1500 .95 / .98; real speech .94 / .91; twin d ≤ .05 after training (base novel .15). n 48–133.
  - ɭ (pooled cell validated, medial rejected; no token in Mixed23): base .65 / .53, table-only .66 / .67, LoRA 500
    .74 / .82, LoRA 1500 .83 / .88; real .78 / 1.00; twin l .16–.18 → .07–.10. Novel n = 17.
  - ʈ: NOT READABLE here (requested text and probe training of that run include the mislabelled alveolar geminate).
    ɳ: probe not validated (INCONCLUSIVE); shown values base .46 / .23 → LoRA .73 / .57.
  Reading: the acquisition run of two days ago DID teach the backbone the missing retroflex approximant and sharpened
  ɖ and ɭ, on held-out speakers and on words absent from training, in 500 steps (about 8 GPU-minutes); the text table
  alone does not do it for ɻ (the backbone is needed); the earlier "not shown on novel words" came from the weak
  band-energy probe, not from the model. Also: Mixed23 already produces a retroflex-like ɖ in about 6 of 10 cases
  (competence from Hindi) and a ɭ-like lateral in about half despite having no token for it. Caveats: small novel-word
  n for ɻ and ɭ; one training seed; one probe family; no listening. B3 (5.8 h, corrected labels, 4000 steps, clean
  replay control) is the proper test and gives the dose curve.
- **L3 RESULT, part A (worker A `runs/L3-cpe18-lolo5-eval-a-*`; zero rows, extra factorized seeds 3 and 4; recogniser
  only).** Spanish PER on four factorized zero-row seeds: .132 (seed 1, L1), .180 (seed 2), .130 (seed 3), .113 (seed 4);
  shuffled .115; teacher .112. Other languages, seeds 2 / 3 / 4 vs teacher: pl .428 / .423 / .436 vs .415; sn .309 / .292 /
  .284 vs .332; ko .612 / .620 / .640 vs .669; yo .396 / .389 / .394 vs .465 (shuffled .593, as in L2). Reading: the .180
  was the outlier; zero-row Spanish is .11–.13 on three of four seeds, i.e. at or just above the teacher, and the
  "25 rows close the gap" result of Q2 / Q3 (.118 / .117) is NOT distinguishable from zero rows. Unseen-language
  transfer needs no rows on the five languages tested; run-to-run spread on Spanish is about ±.03. Part B (seed 5 and a
  second shuffled seed): see next item.
- **L3 RESULT, part B (worker B `runs/L3-cpe18-lolo5-eval-b-*`).** Factorized seed 5: es .129, pl .415, sn .301, ko .621,
  yo .391. Second shuffled seed: es .205, pl .437, sn .331, ko .648, yo .522. Totals, zero rows: Spanish factorized
  .132 / .180 / .130 / .113 / .129 (five seeds), shuffled .115 / .205 (two seeds), teacher .112 → no feature effect, same
  spread in both. Yoruba factorized .386–.396 on five seeds, shuffled .593 / .522, teacher .465 → on Yoruba the
  factorized encoder is consistently better than the shuffled one (and than the teacher's number), so the earlier
  summary "the shuffled control transfers equally" holds for es, pl, sn, ko but NOT for yo. Not explained yet (tone
  marks / nasal vowels in the Yoruba inventory are candidates; one evaluation set, recogniser only). L3 closed.
- **STIT, second round (subagent; branch `integration/2026-12` at ed3e347, 444 tests pass, public-content audit done).**
  PUBLISHED 15:05 after the owner's second GO: `git push origin main`, fast-forward 0014fdf → ed3e347, no force; remote
  tag `v0.1.0` unchanged (`ls-remote` before / after differ only in `main` / `HEAD`). Fresh clone VERIFIED: 444 passed, 4
  skipped; `stit capabilities` 87 entries; `pip install git+…@main` contains `capabilities`. The lab copy
  `~/stit-integration/` is at the same commit. Reported by the subagent, not re-run:
  - Preflight helper on worker B: `jobs/stit_preflight.sh RUN_DIR [OUT]`. `run/ta2`: exit 0, WARNING (5,057 / 487 rows,
    no missing audio, plan PASS; 191 evaluation rows share a transcript with a training row; ɳ / n and pooled ʈ / t
    readouts INCONCLUSIVE in advance). A deliberately broken copy: exit 1 (missing audio, one training speaker in eval).
  - Regression helper: `jobs/stit_regress.sh EVAL_DIR CANDIDATE BASELINE` writes `stit_regress.json` next to the eval.
  - Recogniser content measures calibrated on real read speech (25 recordings per language, registry
    `regression/stit_integration/calib/recogniser_registry_real23.json`): `content_missing` valid only for cs, de, en,
    es, fr, it (false-positive rate on real speech am .96, ko 1.0, hi .88, pl .84); `first_phone_bad` valid for de, en,
    es, fr, ha, it; `gross_content` for 12 languages; `extra_material` for 22. Consequence: PER-style content readouts
    outside those languages are relative comparisons only, and first-phone rates are absolute only in those six.
  - Prompt-leak flag: 0 false positives but sensitivity .17–.83 on planted 3 s echoes → UNSUPPORTED (valid only for
    lg); the echo counts of the short-sentence studies are lower bounds.
  - Energy estimates vs Silero VAD on 575 Mixed23 rows: speech-share correlation .51; 37 of 39 "near-silent" rows
    contain speech per the VAD → the energy flag marks QUIET speech, not silence (affects the Xhosa "48 % below −45
    dBFS" reading: quiet, not empty).
  - New permanent cases: configuration chosen on held-out data rejects the calibration; an effect gate without a
    usable calibration cell returns UNSUPPORTED, "no effect" is refused.
  - Speaker-similarity calibration: no speaker model on the host, NOT DONE.
- **Tamil text overlap (found by the STIT preflight, measured 15:10).** 174 of 257 evaluation rows have the same text
  as some training row (114 as a row actually used after the novel-word filter). Text-disjoint subset: 83 rows, 11
  speakers, retroflex tokens ɖ 130, ʈ 95, ɭ 83, ɳ 50, ɻ 16; median share of novel words per row .33. Queued:
  `B3-ta2-eval-disjoint` (plan `run/ta2_disjoint/`, 55 items × 2 seeds, base + 500 / 4000 steps + both controls) after
  `B3-ta2-eval-2`. `B3-ta2-lora` DONE 13:59 queue time (4000 steps in 35 min, Tamil-row flow loss .572 → .409, replay
  rows .311 → .285, drift on replay rows .018); `B3-ta2-eval-1` running.
- **B3 RESULT, staged readout of the acquisition arm (worker B `runs/B3-ta2-eval-1-*/gen`, probe scores
  `regression/ta_acq/B3_eval1_L12.json`; corrected labels, 5.8 h, 11 held-out speakers, two generation seeds, probes at
  the layer fixed in advance; rate = share of generated tokens classed retroflex; seen word / novel word relative to
  the rows actually trained on; controls and the text-disjoint readout still to come).**

  | phone (probe cell) | Mixed23 | 500 steps | 1500 | 4000 | real speech | twin after training |
  |---|---|---|---|---|---|---|
  | ɻ (valid) | .09 / .00 | .68 / .75 | .86 / .75 | .97 / .50 | .95 / 1.00 | r ≤ .03 |
  | ɖ (valid) | .64 / .63 | .95 / .92 | .96 / .90 | .94 / .95 | .96 / .94 | d ≤ .04 |
  | ʈ (valid word-medially; pooled shown) | .68 / .58 | .84 / .86 | .85 / .89 | .90 / .84 | 1.00 / .96 | t ≤ .03 |
  | ɭ (valid pooled) | .63 / .74 | .74 / .82 | .77 / .89 | .74 / .87 | .71 / .87 | l .13–.19 (base .19–.21) |
  | ɳ (NOT valid) | .61 / .64 | .77 / .67 | .75 / .59 | .82 / .73 | .74 / .55 | n ≤ .12 |

  n per cell: ɻ 37–47 seen, 4 novel (novel cell unreadable); ɖ 177–200 / 72–84; ʈ 84–113 / 50–60; ɭ 109–119 / 61–69.
  Preservation in the same job (70 replay generations over 23 languages): voice cosine .985 → .982–.983, cap 0 at 1500
  and 4000 steps (2 of 70 at 500); recogniser PER on replay is exploratory outside six languages. Tamil output length
  80 → about 50 frames (the base leaves long trailing silence on Tamil; not yet split into speech span vs silence).
  Reading: (1) the backbone ACQUIRES the missing ɻ (from .09 to the real-speech level on seen words) and sharpens ɖ, ʈ
  and ɭ to the real-speech level, on speakers never heard, with the dental / alveolar twins untouched; (2) most of the
  gain is there at 500 steps (about 5 GPU-minutes), ɻ keeps rising to 4000; (3) novel words follow seen words wherever
  n allows (ɖ, ʈ, ɭ); for ɻ the novel-word cell has 4 tokens and says nothing; (4) it replicates the re-read of the
  2026-12-01 run with corrected labels, more data and a pre-fixed probe. Not yet shown: that the gain is due to Tamil
  data and not to training itself (replay-only arm running), text-disjoint sentences (queued), listening, a second
  training seed. ɳ stays INCONCLUSIVE.
- **A1 echo check with the refitted head (worker A CPU, `regression/eos_refit_mixed23/cand_refit/`; the 66-per-cell
  short-sentence set, prepared prompt, 3 seeds; echo flag = lower bound).** Echo (leak > .2) Mixed23 + UPB of 132 /
  content failures (PER > .5) / empty: `SHORT_SAFE` 0 / 13 / 1; guidance 2 with floor 7 / 17 / 0; REFIT guidance 2, no
  floor 7 / 18 / 1; REFIT 2×4-then-3, no floor 0 / 16 / 0; REFIT guidance 3, no floor 0 / 12 / 1. Mean trailing silence
  .14–.18 s with the refit (.18–.28 before). Reading: the refitted head does not change the echo; echo depends on the
  guidance after the first frames (guidance 2 brings it back, 3 or the schedule remove it). Current best candidate
  configuration: refitted head, no floor, guidance 2 for 4 frames then 3 (echo 0 of 132, empty 0, onset benefit of the
  schedule kept). Not adopted. Whether separated text / voice guidance does better with two branches is test A7.
- **STIT third round (subagent): orthographic ASR backend, PUBLISHED** — GitHub `main` 5f0a405 (fast-forward from
  ed3e347, 448 tests pass, my private-pattern scan clean). The multilingual CTC ASR on the lab hosts (1B / 3B) is an
  optional backend (`stit.asr/0`, `observe-asr`, `calibrate-asr`, `asr-cascade`, `asr-consistency`, `regress --asr`),
  kept apart from phone recognition (text-derived phones are refused). Reported by the subagent, not re-run:
  calibration of the 1B model on 10 real recordings per language + planted faults: `tail_missing` usable for sw, am,
  zu, xh, sn, lg; inserted-material flag usable for ha, am, zu, xh, sn, rw, ta; repeated-tail and text prompt-leak
  flags REJECTED everywhere (insensitive); Tamil gross-error flag rejected (real-speech CER .64); Nigerian Pidgin NOT
  TESTED (no local set, nothing downloaded); European languages not tested. Cascade: 24.5 % of items uncertain for
  1B; 3B changes a flag on 10 of 40 uncertain and 2 of 15 certain items (difference not established). CPU cost:
  1B about 0.07 items / s per 3-thread process, 3B 0.057 at 6 threads; GPU NOT MEASURED. Open: prompt leak has no
  valid detector in either family (phone-based: low sensitivity; text-based: rejected) → it remains the least
  measurable defect; a calibrated echo detector is a priority for track S.
- **Documentation (subagent): `docs/upb/` written on local branch `docs/upb` (worktree
  `~/source/personal/mynah-s2s-wt-upbdocs`, 5 local commits from `main`, not pushed; repository public-content audit
  OK).** Ten files: README, architecture, phonetic-encoder, backbone, training, inference, evaluation, limitations,
  maintenance/eos-repair, maintenance/adding-a-capability. Findings of the review to act on: (1) the published UPB
  card lists the UPB-7 languages wrongly ("it, es, fr, de, en, pt, sw"; the manifest says de es fr it nl pl pt) → card
  fix needs the owner's GO, with the ɲ correction; (2) UPB-23 has no recorded listening (only the 7-language
  prototype) → fixed in `DIRECTION_20261203.md`; (3) strict ʒ seed 3 = .922 equals the earlier segment-level value:
  checked against the run, it is the measured value, not a copy error; (4) the strict-holdout row count is 2,185 in
  the notes and 2,112 `train_rows` in the release manifest (trainer split, unverified); (5) not documented anywhere:
  optimiser / learning rate / batch size of encoder training → to recover from the run configs.
- **CORRECTION, B3 / B5 preservation: the Tamil adapter DAMAGES the other languages (found 20:30 from the pairing
  run; I had reported preservation from voice similarity and cap rate only and had not read the paired phone error).**
  - Pairing run on 16 languages, 128 sentences, processed prompts (worker A `runs/B5c-preserve23-pairings-*`): mean
    phone error Mixed23 + table .357, + released encoder .362, + realigned encoders .347 / .355; ADAPTED backbone + table
    .492, + released encoder .527, + realigned .499 / .506; paired vs Mixed23 + encoder +.130 [.102, .158] to +.164
    [.134, .195]; share with error > .5 from .13–.19 to .48–.58; in the six calibrated languages (n 20) .15–.18 → .28–.32.
    Empty, cap and trailing silence do not get worse. The realigned encoders on unmodified Mixed23 cost nothing
    (−.015 [−.038, +.003], −.007).
  - The original readout already contained it (worker B `runs/B3-ta2-eval-all-r1-*/gen/per.json`, 400 replay
    generations): adapter 4000 steps +.068 [.048, .087], 500 steps +.060 [.044, .076], replay-only +.225 [.199, .253],
    table-only −.017 [−.024, −.009]. By language, Mixed23 → adapter: de .09 → .12, es .11 → .12, fr .12 → .12, it .21 →
    .20, nl .40 → .41, pl .44 → .46, pt .23 → .22 (languages with speaker ids: unchanged) against xh .32 → .66, sw .31 →
    .54, sn .29 → .49, rw .43 → .62, lg .29 → .44, ru .42 → .58, cs .22 → .38, am .51 → .69, et .31 → .44, yo .51 → .67, zu
    .43 → .56, tr .50 → .60, ko .69 → .77, ha .45 → .54, en .15 → .21, hi .53 → .59.
  - Probable cause (HYPOTHESIS, test queued): a defect in my replay rows. For the 16 languages without speaker ids
    the rows use the SAME recording as voice prompt and as target (`self_prompt`), so the target begins with the
    prompt audio; the backbone's own training used prompt = start of the recording, target = the REST. Harmless for
    encoder training (frozen backbone, teacher under the same prompt), harmful when the backbone itself is trained.
    The split by language matches exactly: only self-prompt languages degrade, and the replay-only arm is the worst.
  - Consequences: (1) the adapter results on Tamil phones stand (probes, two seeds, text-disjoint), but the adapted
    backbone is NOT preservation-safe and must not be used for cumulative work or called a candidate; (2) table-only
    and encoder-only routes are not affected (no backbone weight changes); (3) the Kabyle adapter arms would inherit
    the defect: held until fixed; (4) "preservation: voice cosine and cap unchanged" in the earlier B3 entries is true
    but was the wrong check — paired phone error on the other languages is now a mandatory line of every adapter
    readout (STIT regression case to add); (5) evaluations of the 16 languages that use the recording itself as prompt
    are also outside the training contract (retention readouts): to re-check with split prompts.
  - Fix prepared: `regression/mk_replay_split.py` → `run/ta3/` (self-prompt rows split at an inter-word pause from the
    word times of the original manifest: prompt wav = start … pause, target wav and text = the rest; 1,045 of 1,248
    training replay rows split, 203 dropped for missing alignment or pause, mean prompt 3.45 s, mean pause 0.35 s;
    Tamil rows and evaluation roles identical to `run/ta2`; plan PASS, preflight WARNING, dry run PASS). Queued on
    worker B after the table-only continuation: `B9-ta3-lora` (1500 steps), `B9-ta3-replay_only` (control: must no
    longer degrade), `B9-ta3-eval` (Tamil probes + paired phone error on the 23 languages with contract-conforming
    prompts, 120 items per role).
- **SEGMENTATION AUDIT, result (STIT subagent; PUBLISHED as GitHub `main` 440efd3, 457 tests; contract
  `stit.ipa-seg/1`, command `stit rescore-recognition`; evidence reported by the subagent, reports on worker B under
  `regression/stit_integration/{segmenter,rescore}/`).** The lossy segmenter affects SCORING and SELECTION, not the
  model:
  - backbone training labels: NOT affected (lab front end); backbone tokenization: NOT affected (every mark changes
    the token ids, none is unknown; the velarisation mark goes through byte fallback);
  - UPB encoder input: PARTLY. The released encoder reads phonetic features and its output does differ for marked
    phones (cosine marked vs plain: breathy .52, ejective .56, palatalised .60, labialised .69, aspirated .76, nasal
    .78, click accompaniments .91), but only weakly for pharyngealised (.977), dental (.976) and the voiceless raised
    trill (.970); under feature version 1 ç is encoded as a palatal STOP and the nasal / voiced click prefixes are a
    separate unknown segment (fixed in feature version 2); prenasalisation attaches to the preceding vowel in every
    version (ⁿd: no difference at d). Relevant now: the encoder barely separates pharyngealised from plain
    consonants, so Kabyle emphatics will need realignment even if the backbone acquires them;
  - holdout / planning: PARTLY. Row selection is by exact segment (holding out X keeps Xʲ / Xʰ rows: by design, now
    stated); target and control INDICES in the readouts were chosen on base letters, so marked variants were counted
    as the target or the neighbour: retention held-out `k` 19 of 606 (kʼ, kʰ, kʲ); strict ɲ 4 of 94 were ɲʲ; strict ʒ
    "seen ʃ" control 10 of 145 were affricate releases; click readout 15 of 26 alveolar-click targets were
    accompanied variants; controllability targets plain except 2;
  - exposure atlas: my script affected (78 base types), STIT's not (201);
  - evaluation scorers: AFFECTED (`score_recognition.py`, `phone_competence.py`, `acoustic_contrast.py`,
    `listening_pack.locate`, my probe scripts; the short-utterance tools use their own mark-dropping normaliser).
  RESCORING without the forgiveness (retention readouts of the released encoders, 10 exposed languages, one
  generation seed, 1,124 + 843 wavs): absolute phone error rises (teacher: hi .524 → .613, yo .463 → .600, ru .461 →
  .547, pt .229 → .305, pl .411 → .469, xh .332 → .368, zu .345 → .392, am .523 → .543, ha .442 → .458, fr .109 → .110;
  the real-speech floor rises alike, hi .544 → .636), while encoder − teacher moves by ≤ .01 in every language: the
  RETENTION CONCLUSION STANDS, the absolute numbers on the public cards for those languages are optimistic. The
  recogniser cannot emit breathy voice, ejectives, labialisation, velarisation, clicks, prenasal marks, implosives
  at all, and the marks it has tokens for are almost never right on real speech outside French nasal vowels (hi
  aspirates 0, pl ɲʲ 0, ru palatalised .03–.41): claims about marked contrasts are UNSUPPORTED with this evaluator,
  whatever the scorer. Not done: rescoring of the deficit scans, substitutions and strict holdouts on worker A
  (static check only: targets plain apart from the cases above; "target cells do not move" NOT VERIFIED).
  **Korean `q`:** origin = espeak-ng 1.51 Korean (reproduced on the host): `q` for the plain velar outside
  word-initial position and for the tense stop; serving uses the same backend (code reading, not run). Recogniser
  posterior mass at the token: Korean `q` onset ɡ .68 / k .19 / q .002, coda k .48 / ɡ .25; real Kabyle `q` (n 51)
  uvular .68. Established: acoustically velar, unlike a true uvular. Recommendation: change nothing (the learned row
  encodes the Korean lax velar), document, decide relabelling only with a matched retrain.
  OWED by me in the research code: scorers and selectors moved to the contract (new readouts must use
  `stit rescore-recognition` or the contract segmenter; `phone_string` kept only where a past result is reproduced),
  and the card note on absolute error rates when the cards are next edited (owner GO needed).
- **A7 RESULT 3, three-branch guidance on the short-sentence set (worker A CPU, `regression/dual_guidance/cand_dual2/`;
  66 per cell, refitted EOS head, no floor; `vt` = text measured against the null branch WITHOUT voice, then voice
  given text: z = z_null + t·(z_text − z_null) + v·(z_text+voice − z_text); three branches).** Mixed23 / UPB-23, content
  failures (PER > .5) · echo · empty · mean PER · voice cosine. Prepared prompt: joint 3: 5 / 7 · 0 / 0 · 0 / 1 ·
  .281 / .301 · .979 / .974; `vt` t 3, v 1: 0 / 0 · 0 / 0 · 0 / 0 · .200 / .205 · .970 / .971; `vt` t 2, v 1: 1 / 4 · 1 / 1 ·
  0 / 0 · .210 / .220 · .979 / .981; `vt` t 1.5: 3 / 11 · 0 / 8; `vt` t 2, v 1.5: 3 / 12 · 2 / 6; two-branch text 4:
  3 / 6 · 0 / 1 · 0 / 6 (empty) · .252 / .297 · .957 / .961. Echo-prone prompt (first 5 s as served): `vt` t 3, v 1:
  1 / 1 · 0 / 0 · 0 / 0 · .196 / .213 · .968 / .970 (joint 3 on the same prompt: 9 / 8 · 0 / 0 · .309 / .308 · .973).
  Reading: `vt` with text strength 3 removes every content failure on this set (0 of 132 against 12 for joint 3 and 9
  for the two-branch rule), with no flagged echo and no empty output, on both prompt types, and lowers mean phone
  error by about a third; voice similarity is slightly lower than joint 3 (−.004 to −.009), speech slightly shorter
  (1.35–1.43 s vs 1.41–1.44). It is the best rule measured so far on content and it is robust to the unprepared
  prompt; its cost is a third branch per frame (about 1.5× the transformer compute of today's two branches). Raising
  the two-branch text strength to 4 does not reach it and brings empties and lower voice similarity. One set, 22
  sentence-voice pairs, recogniser-based, six calibrated languages for absolute values; NOT adopted. Its onsets are
  being measured (`onset_dual2`, restarted after a script error of mine). Selection will be on the joint table
  (onset, echo, completeness, speaker, EOS, normal sentences); if `vt` holds, distillation of the three-branch target
  into two branches (or into the encoder) is the option to keep serving cost flat.
- **Owner priorities 20:20 and what was started.** (1) Segmenter: trace of every use (labels, backbone tokenization,
  encoder features, planning / holdout selection, atlas, evaluation), a shared lossless segmentation contract in
  STIT with regression tests and an audit against the released encoder's own text path, rescoring of existing audio
  (retention readouts first, then clicks, deficit scans, substitutions and strict holdouts with their control groups),
  and the origin of the Korean `q` rule with a comparison against real Kabyle uvulars — all with the STIT subagent,
  CPU only, no label / manifest / tokenizer change. (2) `B8-ta2-table_only-to16000` RUNNING on worker B (table-only arm
  resumed from 4000 to 16000 steps, checkpoints every 2000; `jobs/ta2_resume.sh`) then `B8-ta2-table_only-long-eval`
  (6000 / 8000 / 12000 / 16000 against table 4000 and adapter 4000): slow access or a ceiling of the frozen backbone?
  GPU time on record for the comparison: adapter 4000 steps 35 min, 500 steps about 5 min; table-only 4000 steps 26
  min. (3) Milestone C amended: degradation is tracked against the ORIGINAL acquisition checkpoint of each
  capability, with twin-phone confusion and cumulative forgetting, not only against the previous stage.
- **B3 RESULT, SECOND TRAINING SEED (worker B `runs/B3s2-ta2-{lora,table_only,eval}-*`, `regression/ta_acq/B3s2_L12.json`;
  1500 steps, seed 20261202 against seed 20261201; same items, speakers and probes; seen / novel word).** Adapter +
  table, seed 1 / seed 2: ɻ .85 / .75 and .91 / 1.00 (novel n = 4); ɖ .95 / .91 and .96 / .95; ʈ .85 / .91 and .88 / .87;
  ɭ .80 / .90 and .74 / .91; real speech ɻ .92, ɖ .95 / .94, ʈ .96 / .96, ɭ .73 / .87; Mixed23 ɻ .13, ɖ .62, ʈ .66 / .58, ɭ
  .65 / .74. Table only, seed 2 at 1500 steps vs seed 1 at 4000: ɻ .32 / .33 vs .58 / .33; ɖ .82 / .79 vs .90 / .89; ʈ
  .82 / .79 vs .91 / .78; ɭ .71 / .88 vs .71 / .84. Twins ≤ .04 (l .11–.14).
  Reading: the acquisition result REPLICATES on a second training seed (adapter arm within .06 of the first seed on
  every validated cell). Refinement of the access / acquisition split: the table-only route is SLOWER, not only
  weaker on ɻ — at 1500 steps it is at about .8 on the stops (adapter .9+ from 500 steps) and reaches the real-speech
  level only by 4000; on ɻ it is .32 at 1500 and .58 at 4000 (not saturated: a longer table-only run is the cheap
  way to find its ceiling; added to B7 follow-ups). Tamil is now validated on two training seeds, on text-disjoint
  sentences and with a clean replay control; listening is still missing.
- **STIT fourth round (subagent), PUBLISHED: GitHub `main` b48ea48 (fast-forward from 5f0a405; 452 tests pass; my
  private-pattern scan of the diff clean).** New: `segmenter-check` (any segmenter against a label inventory; fails on
  collapsed contrasts), atlas with the three coverage levels kept apart (label `present` / acoustic `not_verified` /
  generative `not_measured` unless a validated registry cell is cited; `label_value_suspect` flag), `--filter` for
  scoring-time subsets, `--cross-backbone` required for cross-base comparisons. Evidence reported by the subagent
  (not re-run by me):
  - **Korean `q`.** 30,373 `q` tokens in the Mixed23 manifest, 95.7 % Korean. From the data (G2P source not found):
    it is the front end's spelling of the plain velar in every non-initial position and coda (initial is written ɡ,
    the tense stop comes out `qq`). On 410 real Korean tokens the phone recogniser emits ɡ / k (66 % in onsets, 44 %
    in codas) and never `q`. Consistent with a velar, not a uvular; no true uvular exists in the lab data for the
    other side of the comparison (NOT VERIFIED); recogniser not calibrated for Korean velars. So `q` is level (a)
    only, and the uvular is probably absent from the backbone. NO label or manifest was changed. Recommendation
    (owner decision): in FUTURE Korean manifests write the lax velar as k / ɡ; audit the few sn / ha / yo / rw `q`
    separately.
  - **Project segmenter `upb_iface.ipa.phone_string`.** Confirmed: it collapses 52 contrast groups (1.15 M label
    tokens, weighted counts): aspiration 282k, palatalisation 203k, diaeresis 161k, labialisation 144k, nasalisation
    136k, breathy voice 90k, ejective 84k, ç → c 27k, syllabic 12k, Czech ř → r 7k, pharyngealisation 6.5k (tˤ → t); it
    deletes ᵑ, ᶢ, ᵻ entirely; affricates are split; length is kept. Report on worker B
    `regression/stit_integration/segmenter/phone_string_check.json`. Consequence: every readout built on it scores
    these marked phones as their plain twins. Results whose SUBJECT was a plain segment (ɡ, ɲ, ʒ holdouts; s / ʃ, l / r,
    p / b substitutions; Tamil retroflexes) are not affected in their target cell; PER-style content numbers are
    lenient on marked phones in hi, xh, zu, am, ha, ru, pl, fr, pt, yo; any future readout on aspirates, ejectives,
    nasal vowels, palatalised or pharyngealised consonants must not use it. FIX OWED in the research code (mine):
    modifiers kept as part of the phone, merges as declared equivalences, then re-score where a collapsed contrast
    was the subject (candidates: the click readouts with aspirated / breathy clicks, the feature-version-2 ç readout).
  - Lab-host incident reported by the subagent: a wrong `rsync --delete` removed part of its own `~/stit-integration/`
    copy; restored and re-checked (preflight helper works); nothing outside that directory was touched.
- **B7 queued on worker A (19:45, after A8): access-first on the UNMODIFIED backbone.** Motivation: the encoder
  realigned to the adapted backbone gave ɻ .55 on plain Mixed23 (released encoder .12), and table-only training gave
  .58–.64. `checkpoints/ta2_merged/hf_v3_ta_table4000` = Mixed23 with only the text table replaced by the table-only
  arm (verified: one tensor differs, 1,425 table rows changed — table-only training moves many shared rows, not just
  the new symbols). `B7a-access-realign-tableteacher800`: released encoder realigned against it (two stages, no
  backbone change); `B7b-access-encoder-flowonly800`: released encoder adapted directly with the flow loss on Tamil +
  replay audio (one stage, no teacher); `B7-access-eval` (probes) and `B7-access-preserve23`. Decision it serves: how
  much of a new sound can be had with the released backbone untouched, and when the adapter is really needed.
  Milestone C (cumulative acquisition) is written in `PLAN.md`; it starts after Kabyle and the Tamil second seed.
- **A7 RESULT 2, first phone under the two-branch rule (worker A CPU, `regression/dual_guidance/onset_dual/`; the 31
  carrier words at the START of the utterance, prepared clean prompts, refitted EOS head, no floor, 3 seeds, 93 per
  cell; first-phone measure is absolute only in de, en, es, fr, ha, it, relative elsewhere).** First-phone mismatch
  Mixed23 / UPB s1 / UPB s2: joint 3 .484 / .441 / .441; joint 2 .161 / .204 / .215; joint 2×4-then-3 .183 / .247 /
  .247; two-branch (voice-only branch as baseline + text strength) text 2: .108 / .161 / .161; text 3: .151 / .204 /
  .161; text 4: .215 / .226 / .194; text 3 for the first 4 frames then joint 2: .129 / .172 / .129; first 8 frames:
  .151 / .172 / .151. Paired against joint 3, two-branch text 3: −.333 [−.48, −.18] / −.237 [−.38, −.10] / −.280
  [−.42, −.14]. No empty output in any cell; word-level failures ≤ .10.
  Reading: with the SAME text strength 3, taking the voice-only branch as the baseline instead of the null branch
  removes the onset damage of guidance 3 (first-phone errors fall to the guidance-2 level or below). So the wrong
  first phone came from amplifying the VOICE term at the start (it dominates the joint direction at frame 0), while
  the echo depends on text strength: the two defects separate, and one rule addresses both — two branches, no extra
  serving cost: z = z_voice + s · (z_text+voice − z_voice), s = 3. On the short-sentence set with prepared prompts it
  had 0 flagged echo and the lowest phone error (A7 RESULT 1), with 4 empty UPB outputs because the EOS head had never
  seen these states. Candidate, NOT adopted. Queued on worker A (`A8-twobranch-guidance-refit-confirm`,
  `jobs/a8.sh`): EOS trajectories under the rule (text 2 and 3) → head refit on the union with the earlier
  trajectories → free-running confirmation on held-out short items (2 seeds) and on new normal sentences in 23
  languages, against `SHORT_SAFE` and the previous candidate with both heads. Three-branch variants (`vt`) and their
  onsets are still running on CPU.
- **K1 PREPARATION, next acquisition case: pharyngeals and emphatics from Kabyle (subagent, worker B CPU; nothing
  enqueued; reported, not re-run by me).** Files: `data/kab_raw/` (6.1 GB), `run/kab1/`, `regression/kab_acq/`.
  - Target check (STIT atlas): ħ, ʕ and every pharyngealised consonant are ABSENT from Mixed23's labels; χ is 81
    tokens (Hindi); q is 30k tokens but 96 % Korean, used for a Korean dorsal stop, so the uvular is probably absent
    acoustically (NOT VERIFIED). Twins present: h, x, ʔ, ʁ (65k, French: the positive control), ɣ, t, s, z, k, ð, and ɫ
    (velarisation, a possible route to pharyngealisation). Tokenizer: ħ, ʕ, ˤ have their own (never trained) tokens;
    no byte fallback for any target.
  - Source: Common Voice 17 Kabyle, CC0; subset 10.0 h / 144 speakers train, 1.5 h / 288 speakers eval; 0 shared
    speakers, 0 shared sentences (460 test rows dropped for text overlap). Rule G2P from three secondary sources
    (primary sources not read: NOT VERIFIED); the letter proposed as dˤ is ðˤ in all three sources and is labelled so;
    spirantised stops, tt / zz, geminate glides and some ḍ contexts are flagged and never used as targets.
  - STIT: scan (quality filter proposed, would cost 38 target tokens; not applied), orthography audit 0 findings
    (partly circular: rules and G2P share a table), preflight WARNING explained (14 replay rows shared with Tamil's).
  - Probes on real speech (layer 12 fixed, 3,000 training-speaker utterances, held-out speakers; `contrast-validate`):
    validated ħ|h .973, ħ|χ 1.000, ʕ|ħ .999, sˤ|s .928, zˤ|z .976, q|k 1.000; ʕ|ʁ and ðˤ|ð valid by position only (pooled
    rejected for a position confound); tˤ|t INCONCLUSIVE (plain t occurs in other positions). Open validity risk: the
    alignment uses the labelled phone where the recogniser has both members (ħ|h, q|k, ħ|χ): label-independent timing
    control requested before any readout. The phone recogniser cannot judge emphatics at all.
  - DEFECT in our tooling found: the project segmenter drops the pharyngealisation mark, so `ssl_probe_calib.py` /
    `ssl_probe_score.py` would score emphatics as their plain twins; the Kabyle probe code keeps it. STIT case to add.
  - Expectations written BEFORE any generation (`regression/kab_acq/baseline_expectations.md`): ʁ access (positive
    control), χ access through x, ħ and ʕ acquisition, q acquisition or nothing, emphatics undecided.
  - Caveat: the trainer feeds only rows with the spec target or twin; with ħ|h that is 2.3 h. Decision: train with the
    ðˤ|ð plan (6.6 h, every target ≥ 206 tokens) in a second directory `run/kab1b/`. Follow-ups requested from the
    subagent before I enqueue: kab1b plan + preflight + dry run + queue entries, the timing control, a scorer for
    generated audio that prints unvalidated cells as INCONCLUSIVE, and a CPU pass of the evaluation job path on the new
    language. GPU estimate for the four arms and two readouts: about 2.6–2.9 h on worker B after the Tamil second seed.
- **B5b RESULT: cheap encoder realignment (worker A `runs/B5b-realign-{ta800,replayonly800,eval}-*`,
  `regression/ta_acq/B5b_L12.json`; the released UPB-23 encoder continued for 800 steps = 16 GPU-min by distillation
  against the merged research backbone; same 147 items, 11 held-out speakers, one seed; seen / novel word).**
  ɻ on the adapted backbone: table .88 / .50, released encoder .18 / .00, realigned with Tamil + replay rows .92 / .50,
  realigned with replay rows only (control) .11 / .00; real speech .92 / 1.00 (n 25–28 seen; novel n = 2). ɖ on the
  adapted backbone: table .96 / .94, released .95 / .94, realigned .93 / .94, control .90 / .92. ʈ: .92 / .85, .92 / .91,
  .92 / .89, .94 / .90. Twins ≤ .05. Side check on UNMODIFIED Mixed23: the Tamil-realigned encoder gives ɻ .55 / .50
  (released .12, table .10), ɖ .76 / .72, ʈ .70 / .58.
  Reading: (1) 800 steps of realignment make the acquired sound reachable through the feature encoder at the level
  of the adapter's own table and of real speech; (2) the realignment needs the new language's rows: exposure to the
  new backbone alone does nothing for ɻ (.11); (3) the stops, already reached, are not disturbed; (4) the realigned
  encoder obtains about half of ɻ even from the unmodified backbone, the same level as table-only training (.58–.64):
  the "access" part of ɻ is available to either text-side component, the rest needs the backbone. One seed each; ɻ
  novel-word cells unreadable. Preservation on the 23 languages queued on worker A: `B5c-preserve23-adapted-backbone`
  (adapted backbone: table, released encoder, both realigned encoders) and `B5c-preserve23-mixed23` (reference).
  Recipe so far for a NEW sound, all on a frozen released model: adapter 500–4000 steps (5–35 GPU-min) + encoder
  realignment 800 steps (16 GPU-min), with the new language in both batches.
- **B3 RESULT, TEXT-DISJOINT subset (worker B `runs/B3-ta2-eval-all-r1-*/gen` filtered at scoring time,
  `regression/ta_acq/B3_all_disjoint_L12.json`; evaluation sentences whose text occurs in no training row, 11 held-out
  speakers, two generation seeds; seen / novel word).** ɖ: Mixed23 .65 / .61, adapter 500 steps .96 / .88, adapter 4000
  .98 / .90, table only .97 / .89, replay only .50 / .46, real .98 / .87 (n 86–93 / 50–57). ʈ: .72 / .58, .86 / .86,
  .97 / .91, .90 / .85, .54 / .53, real 1.00 / .92. ɭ: .62 / .60, .81 / .67, .89 / .81, .74 / .54, .76 / .47, real .77 / .67
  (n 46–50 / 13–16). ɻ: .00, .69, .79, table .64, replay .38, real 1.00 (n 13–16 seen; novel n = 2, unreadable).
  Twins ≤ .06 for d, t, r in the adapter and table arms; replay-only twins .17–.60. Reading: the acquisition result
  HOLDS on sentences never seen as text, with the same access / acquisition split (stops: table = adapter = real
  speech; ɻ: adapter above table, small n). On this subset ɭ also shows adapter above table (.89 / .81 vs .74 / .54;
  n small on novel words), so ɭ is "mostly access" rather than purely access. Still one training seed (second seed
  running).
- **B5 RESULT: the RELEASED UPB-23 encoder, untrained, on the Tamil-adapted backbone (worker A
  `runs/B5-ta2-upb23-on-adapted-backbone-*/gen`, `regression/ta_acq/B5_L12.json`; 147 Tamil evaluation items, 11 held-out
  speakers, one generation seed; probe rate seen / novel word).**

  | phone | Mixed23 + table | Mixed23 + encoder | adapted + table | adapted + encoder | adapted (500 steps) + encoder | table-only + table | real |
  |---|---|---|---|---|---|---|---|
  | ɖ | .59 / .68 | .78 / .56 | .96 / .94 | .95 / .94 | .86 / .72 | .88 / .85 | .95 / .94 |
  | ʈ | .64 / .52 | .76 / .59 | .92 / .85 | .92 / .91 | .91 / .73 | .93 / .76 | .96 / .96 |
  | ɭ | .67 / .74 | .71 / .81 | .74 / .88 | .79 / .88 | .73 / .87 | .71 / .90 | .73 / .87 |
  | ɻ | .10 / .00 | .12 / .00 | .88 / .50 | .18 / .00 | .15 / .00 | .62 / .00 | .92 / 1.00 |

  Twins ≤ .07 everywhere except l (.11–.24). Reading: (1) what the backbone gained on the retroflex stops is reached
  by the released encoder with NO encoder training (adapted + encoder = adapted + table = real speech): a capability
  taught to the backbone is reusable through features when the encoder already composes those features. (2) The
  acquired ɻ is NOT reached by the frozen encoder (.18 vs .88 with the adapter's table): the new sound was learned
  together with new table rows, and the encoder's "retroflex + approximant" vector does not land on it. (3) On
  unmodified Mixed23 the encoder is level with the table on the stops and on ɭ, which has no token (.71 / .81): the
  backbone's capabilities extend beyond its token inventory, by combination of place and manner it knows separately.
  (4) ɭ is near its real-speech ceiling in every condition, so it does not discriminate arms. ɻ novel cells have 1–2
  tokens. Next (queued on worker A): `B5b-realign-ta800` (the released encoder continued for 800 steps by
  distillation against the merged research backbone `checkpoints/ta2_merged/hf_v3_ta_lora4000` on Tamil + replay rows;
  CPU dry run PASS), `B5b-realign-replayonly800` (control without Tamil rows), `B5b-realign-eval`. Second training
  seed of the Tamil arms queued on worker B (`B3s2-*`, 1500 steps). Methodology written as `ACQUISITION_PLAYBOOK.md`.
  Next acquisition case (pharyngeals / emphatics, candidate source Kabyle from Common Voice) in preparation by a
  subagent, CPU only: data, labels, probes, plan; no GPU until reviewed.
- **A7 RESULT 1, separated text / voice guidance on the short-sentence set (worker A CPU,
  `regression/dual_guidance/cand_dual/`; 66 generations per cell = 22 sentence-voice pairs × 3 seeds, refitted EOS head,
  no floor; echo flag is a lower bound; PER exploratory outside six languages; sanity: `tv` with equal strengths
  reproduces the served rule exactly).** Mixed23 / UPB-23, echo (leak > .2) · content failures (PER > .5) · mean PER ·
  voice cosine:
  - echo-prone prompt (first 5 s as served): joint 2: 9 / 11 · 14 / 20 · .379 / .452 · .978; joint 3: 0 / 0 · 9 / 8 ·
    .309 / .308 · .973; two-branch "voice baseline + text" (owner's rule, `tv` v 1) with text 2: 8 / 13 · 11 / 18 ·
    .359 / .444; with text 3: 4 / 8 · 4 / 14 · .254 / .396 (UPB empty 4); `tv` text 3, voice 1.5: 2 / 5 · 5 / 18;
    three-branch "text against null, then voice given text" (`vt`, text 2, voice 1): 0 / 3 · 4 / 9 · .222 / .308 ·
    .980 / .983.
  - prepared prompt (ended on a pause): joint 2: 3 / 4 · 7 / 11 · .298 / .328; two-branch text 3: 0 / 0 · 2 / 7 ·
    .228 / .248 · .973 / .970 (UPB empty 4 of 66); reference from the earlier run, joint 3 with the refit: 0 / 0 · 5 / 7 ·
    .280 / .301.
  Per-frame norms (served rule, mean over items): |text+voice − null| 7.6 at frame 0 then 5–6; |voice − null| 7.1 then
  4.4–5.4; |text+voice − voice| 3.9 then 3.0–3.9; cosine between the text-given-voice and voice directions −.14 to −.23.
  Reading: (1) the simple hypothesis is REFUTED: lowering the voice strength to 1 at text strength 2 does not reduce
  the echo (21 vs 20 of 132); echo falls with TEXT strength, whatever the voice strength. (2) The two-branch rule
  with text 3 on prepared prompts gives the lowest phone error so far on Mixed23 and UPB-23 (.228 / .248 vs .280 /
  .301 for joint 3) with no flagged echo and no extra branch, but 4 empty UPB outputs (the EOS head was not fitted
  on these states). (3) Measuring the text direction WITHOUT voice (`vt`) is the best on the echo-prone prompt:
  fewest content failures and the highest voice similarity, at the cost of a third branch. Voice dominates the guided
  direction at frame 0. Not adopted. Follow-ups running on the same CPU: onsets for the `tv` family incl.
  first-frames-only variants (`onset_dual`), then `vt` on prepared prompts and on onsets (`cand_dual2`,
  `onset_dual2`). If a variant survives: EOS head refit including its states, normal sentences in 23 languages on
  GPU, and for the three-branch form offline distillation into two branches as a later option.
- **B3 RESULT, three arms at 4000 steps (worker B `runs/B3-ta2-eval-2-*/gen`, `regression/ta_acq/B3_eval2_L12.json`;
  same items, speakers, seeds and probes as the staged readout; seen word / novel word).**

  | phone | Mixed23 | adapter + table | table only | replay only (no Tamil) | real speech |
  |---|---|---|---|---|---|
  | ɻ (valid) | .09 / .00 | .97 / .50 | .58 / .33 | .43 / .25 | .95 / 1.00 |
  | ɖ (valid) | .64 / .63 | .94 / .95 | .93 / .86 | .48 / .50 | .96 / .94 |
  | ʈ (pooled; valid medially) | .68 / .58 | .91 / .86 | .93 / .80 | .46 / .34 | 1.00 / .96 |
  | ɭ (valid pooled) | .63 / .74 | .74 / .87 | .69 / .84 | .72 / .52 | .71 / .87 |
  | twins after training (d / t / l / r judged retroflex) | .08 / .07 / .19 / .05 | ≤ .03, l .15 | ≤ .04, l .15 | .48 / .32 / .47 / .15 | ≤ .01, l .09 |

  Reading: (1) the gain needs Tamil data: training without Tamil rows does not help and DAMAGES the contrast (twins
  judged retroflex rise from under .1 to .3–.5; a language whose tokens are byte fallback is not protected by replay
  of other languages). (2) For the retroflex STOPS, which the backbone already has through Hindi, re-mapping the text
  table alone reaches the real-speech level: that is ACCESS, not acquisition; the adapter adds nothing measurable
  there. (3) For ɻ, which the backbone lacks, the table alone gets about half way (.58) and the adapter reaches the
  real-speech level (.97): that is ACQUISITION and it needs the backbone. (4) ɭ behaves like the stops (table ≈
  adapter), although Mixed23 has no token for it: the lateral seems reachable from existing capability (pooled probe
  cell only; medial cell not valid). ɻ novel-word cells have 3–4 tokens and are unreadable. One training seed.
  The earlier re-read of the 2026-12-01 run showed the same split (table-only ɖ .88 / .84, ɻ .10 / .00).
- **A2 RESULT, refitted EOS head on new normal sentences (worker A `runs/A2-eos-confirm-sentences23-*/confirm`; 89
  sentences in 23 languages that were in neither the fit nor the first confirmation, one seed).** Trailing silence
  > 0.6 s Mixed23 / UPB-23: as served .393 / .056, `SHORT_SAFE` .258 / .000, refit (any guidance) .000 / .000. "Last phone
  not reached": as served .157 / .180, `SHORT_SAFE` .112 / .157, refit guidance 2 .180 / .169, guidance 3 .135 / .146,
  schedule .124 / .112; paired vs `SHORT_SAFE` no difference excludes 0 except refit guidance 3 on Mixed23 +.022
  [.000, .056]. The flag fires on 11–18 % of items even with the original head, so it is mostly recogniser noise; the
  early-stop cost suspected in step 3 is NOT confirmed. Empty outputs: 1 of 89 (Mixed23, refit guidance 2). Share of
  PER > .5 lower or equal with the refit. The six calibrated languages (18 sentences) show the same pattern. Reading:
  the refitted head passes the normal-sentence preservation check; candidate configuration unchanged (refit, no floor,
  guidance 2 for 4 frames then 3). Still open before any release candidate: listening, and a larger calibrated-language
  sample for the truncation question.
- **B5 queued on worker A (17:10): `B5-ta2-upb23-on-adapted-backbone`** (`regression/ta_upb.py`, CPU smoke PASS; Tamil
  evaluation assets, probes and adapter deltas copied to worker A). The RELEASED UPB-23 encoder, untrained, on Mixed23
  and on Mixed23 + adapter (500 and 4000 steps), against the backbone's own table, with table-only adaptation as the
  access-only reference; probe scoring follows on CPU. Question: does an acquired sound (ɻ) become reachable through
  features with no encoder training, and does the encoder already reach the existing retroflex stops on unmodified
  Mixed23 (never measurable before with a valid probe)?
- **Public card correction (owner GO 2026-12-03 17:00; text only).** `gabrione/pocket-tts-upb` `main`: 155e5a7c →
  e313f008, only `README.md` changed (verified by file hashes before / after; tag `v0.1.0` untouched, so the tagged
  revision keeps the original card). Four corrections: UPB-7 language list (de, es, fr, it, nl, pl, pt, as in its
  `info.json`); strict-holdout ɲ stated as seed-dependent (three further seeds .40–.45; ʒ .86–.92; the released
  encoder is the best of four); the Tamil limitation reworded as inconclusive (the evaluator could not measure the
  contrast); recogniser reliability limited to six languages for absolute values. No new result of 2026-12-03 was
  published (no Tamil acquisition, no EOS refit, no guidance work). `gabrione/pocket-tts-phonemes-multilang`: card
  checked, no factual error found (it already says its error rates include the recogniser's errors and compare
  systems, not languages); NOT changed. Files: worker B `release/card_fix_20261203/{before.json,result.json,cardfix.py}`.
- **A7 dual guidance, design and first run (worker A CPU; `regression/short_utterance_20261202/{dualcfg,dual_cand}.py`
  → `regression/dual_guidance/cand_dual/`).** Fact from the training code: text and voice prefixes are dropped
  independently (20 % each), so four branches are in-distribution: text+voice, voice only, text only, null. Serving
  uses only two (text+voice against null) with one strength, i.e. it amplifies voice and text together.
  `dualcfg.generate_dual` (derived from the audited serving bridge) runs the four branches and combines them as
  `joint` (served rule), `tv` (voice against null with strength v, then text given voice with strength t) or `vt`
  (text against null, then voice given text). Running: the 66-per-cell short-sentence set, refitted EOS head, no
  floor; settings joint 2 and 3 with the echo-prone "as served" prompt (positive control) and the prepared prompt,
  tv (t 3, v 1), (2, 1), (3, 1.5), (2, 2), vt (2, 1); per-frame norms of the branch differences are logged. First
  logged frame (one item): |text+voice − null| 7.6, |text+voice − voice| 3.0 → at frame 0 the guided direction is
  mostly voice. PENDING RESULT. Also running: `A2-eos-confirm-sentences23` (GPU) and `cand_refit` (echo with the
  refitted head).
- Ledger: `scripts/sync_ledger.py` appended 234 finished queue entries (2026-11-30 → 12-03) to `EXPERIMENTS.jsonl`.
  Documentation: subagent writing `docs/upb/` on local branch `docs/upb` (worktree `mynah-s2s-wt-upbdocs`).
- **A1 RESULT, step 3: FREE-RUNNING confirmation (worker A `runs/A1-eos-confirm-refit-*/confirm/{index_0.jsonl,
  summary.json}`, `eos_confirm_an.py`; 65 items never used in the fit × 2 seeds = 130 generations per cell; the refitted
  head is used with NO frame floor).** Mixed23 / UPB-23:

  | setting | empty | last phone not reached | trailing silence > 0.6 s | cap | mean duration s |
  |---|---|---|---|---|---|
  | original head, guidance 2 (as served) | .000 / .162 | .046 / .185 | .292 / .046 | .015 / .000 | 2.90 / 2.08 |
  | original head, `SHORT_SAFE` | .000 / .031 | .015 / .092 | .177 / .031 | 0 / 0 | 2.31 / 2.04 |
  | refit, guidance 2 | .000 / .015 | .062 / .046 | .000 / .000 | 0 / 0 | 2.14 / 2.18 |
  | refit, guidance 3 | .000 / .038 | .015 / .069 | .000 / .000 | 0 / 0 | 2.02 / 2.03 |
  | refit, 2×4-then-3 | .000 / .015 | .031 / .023 | .000 / .000 | 0 / 0 | 2.09 / 2.13 |

  Isolated words, UPB-23 (n 32): empty .531 as served, .125 `SHORT_SAFE`, .031 refit at guidance 2, .156 refit at
  guidance 3, .031 refit with the schedule. Normal sentences, Mixed23 (n 42): trailing silence > 0.6 s .429 as served,
  .357 `SHORT_SAFE`, .000 with the refit; mean duration 5.28 → 3.44 s. Phone error unchanged in every comparison
  (share above .5: .19–.22 everywhere; exploratory outside six languages; the six calibrated languages show the same
  pattern on 22 generations per cell). Paired against `SHORT_SAFE` (bootstrap over items): trailing silence Mixed23
  −.177 [−.26, −.09] in all three refit settings; UPB-23 with refit + schedule: last phone not reached −.069 [−.138,
  −.015], empty −.015 [−.062, +.023].
  One cost to check: Mixed23 with refit at guidance 2, "last phone not reached" +.046 [+.008, +.092] vs `SHORT_SAFE`
  (.119 vs .048 on normal sentences, 5 vs 2 of 42); not present at guidance 3 or with the schedule. That flag is
  recogniser-based; it needs the calibrated-language subset at larger n, or listening, before it is called truncation.
  Reading: the refitted head replaces the frame floor (the floor is a workaround, the head is a model-level fix that
  changes 1,025 parameters and no acoustic weight), removes the over-long tails and caps of Mixed23, and makes
  guidance 2 usable on short utterances, which removes the reason for guidance 3 and with it the cause of the wrong
  first phone, IF guidance 2 does not bring the prompt echo back. That is the next test (running on worker A CPU:
  `cand_refit.py`, the 66-per-cell short-sentence set with the refitted head at guidance 2 / schedule / 3 against
  `SHORT_SAFE`, → `regression/eos_refit_mixed23/cand_refit/`). Not adopted; no published weight changed.
- **A1 RESULT, steps 1–2 (worker A; dump `runs/A1-eos-dump-mixed23-upb23-*/eos`, fit and replay
  `regression/eos_refit_mixed23/fit_l2_1e-3/{head_refit.pt,replay.json}`, scripts `eos_dump.py`, `eos_fit.py`).** Dump:
  207 items × 3 guidance regimes × 2 systems = 1,242 trajectories, 901 labelled (299 rejected for recogniser mismatch,
  42 for an unaligned last phone; labels depend on the recogniser, so they favour its calibrated languages). Fit with
  the 21-language D1 tool on 603 fit-split trajectories (cosine to the original head .79, bias −.34 → 2.18).
  OFFLINE replay on the 298 eval-split trajectories (items never used in the fit), original → refitted head, first
  crossing of the production threshold relative to the content end: early (more than 0.1 s before the end) .08 → .02;
  late (more than 0.6 s after, or never) .17 → .00. By kind: words early .25 → .00, late .11 → .00; carriers .04 → .01,
  .10 → .00; normal sentences .00 → .00, .31 → .00; short sentences early .18 → .29 (n = 17: WORSE, to watch). By
  system: UPB-23 early .15 → .03; Mixed23 late .31 → .00. Same pattern in each guidance regime. Offline replay is not
  a free-running result. Step 3 RUNNING: `A1-eos-confirm-refit` (free-running, eval split, two seeds, original head as
  served / `SHORT_SAFE` vs refitted head with NO floor at guidance 2, 3, 2×4-then-3; the head is replaced in memory,
  no weight file is changed; CPU smoke PASS). Smoke anecdote (one word, not a result): "nyumba" with UPB-23 at guidance 2
  is empty (2 frames) with the original head and complete (10–14 frames) with the refitted head and no floor.
  Worker A runner restarted as tmux `upb-queue-dgx1-pm3` (15:36).
- **A1 queued on worker A (13:11, after the L3 readout): `A1-eos-dump-mixed23-upb23`** (`jobs/eos_dump.sh`,
  `regression/short_utterance_20261202/eos_dump.py`; harness inputs copied from worker B to worker A). The states the EOS
  head reads are recorded with the head silenced past the expected length, for Mixed23 and UPB-23 seed 1 under
  guidance 2, 3 and 2×4-then-3, on isolated words, carriers, short sentences and 6 normal sentences per language;
  labels from audio (content end = time of the last reference phone; fit / eval split by item). CPU smoke PASS (4
  items). Next: `eos_head_refit.py fit` (the 21-language D1 tool, reused unchanged), then free-running confirmation.
  First observation from the smoke (2 items): the original head fires 0.3–0.6 s after the content end on these items.

### Day campaign, 2026-12-01 (workers restarted 08:42, window 6.5 h; watcher `watch3.sh`)

- Worker A: `C2-cpe7-full-factorized` (no holdout, prototype candidate) → `P5C3-steering-relations` (12 parallel
  relations from the single-token inventory, cross-relation / random / wrong-position controls) →
  `C2-cpe7-multi-factorized-seed2` (ɡ, ɲ, ʒ held out together) → `C2-cpe7-full-eval-probe-g` → three seed-2 evals.
- Worker B: `C2-cpe7-multi-factorized` → `R1ta-base-scan` → `P5C4-ta-retroflex-recombination` →
  `R1ta-{lora,replay_only,table_only}` → `R1ta-eval` → `C2-cpe7-multi-shuffled` → three multi evals.
- Tamil (OpenSLR 65, outside Mixed23): `run/ta/` on worker B — 39 training / 11 evaluation speakers, IPA from
  libespeak-ng (`fable-experiments/r1_newlang/`). ɭ, ɻ, ʉ have no token (byte fallback); the recogniser has them.
  Plan target ɭ, twin l (PASS; novel-word items only 16 → read per-phone competence, not the plan's primary).
- Evaluator: `eval_cpe_heldout.py --probe` (no holdout required) and multi-phone holdouts; steering:
  `--auto-relations`, explicit donors, `reverse` items (real recording has the target), byte-fallback aware mapping.
- Second recogniser (Allosaurus, `bin/second_opinion.py`) on existing audio: never emits ʎ on real speech (0/36);
  ɡ/ɣ position-free detection has 33-58 % false alarms in real speech. Neither case is rescued; needs a
  segment-aligned acoustic measure.

- Prototype (CPU, no training): `fable-experiments/upb_prototype/upb_tts.py` = frozen Mixed23 + encoder run dir
  (`C2-cpe7-full-factorized`, 3.5 MB); 24 sentences x 13 languages generated, no cap; listening packs on the owner's
  Mac under `~/upb-listening-packs/20261201/` (`bin/listening_pack.py`, hash-selected items, recogniser-timed excerpts).
- **Owner listening feedback (2026-12-01, preliminary, not a per-contrast validation):** all 48 prototype samples
  heard — encoder variant practically identical to Mixed23, sometimes slightly better; Italian and Spanish good
  including the hard sentences; Swahili promising although outside encoder training; no termination problems.
  `en_02_booking` with the encoder: the extra duration is an internal pause between words, sentence completes.
  P5c it/pt steering samples (incl. random and L4/L6 variants) stay intelligible and natural. Requested later
  today: a more complete checkpoint, possibly all 23 languages, with further inference and listening tests.

- **P5C3 steering, 12 parallel relations (worker A `runs/P5C3-*/p5c/`; 10 items x 2 seeds each, control gate met:
  cross-relation, random, wrong-position all present).** Realised rate base / text rewrite / donor L4 / donor L6 /
  other relation / random / elsewhere: t→d .00/.45/.45/.55/.00/.00/.00; p→k .00/.95/.70/.70/.00/.00/.00;
  t→k .00/.85/.65/.60/.00/.00/.00; n→m .15/.75/.50/.75/.20/.20/.15; s→ʃ .00/.85/.20/.40/.00/.05/.00;
  x→k .00/.90/.50/.65/.05/.10/.00; n→d .00/.50/.30/.40/.00/.00/.00. Layer 16 ≤ .35 in these.
  Not usable: i→y, ɣ→ŋ, ɹ→j (text rewrite itself ≤ .25), ɑ→a (base .55), t͡ʃ→ʃ (wrong-position control .85 → unspecific).
  Reading: voicing, four place shifts and two manner shifts are causal and relation-specific at layers 4-6.
- **Tamil base scan (worker B `runs/R1ta-base-scan-r1-*/gen/`):** the recogniser is blind to Tamil retroflexes on REAL
  speech (ʈ ɖ ɳ ɭ ɻ ʉ: 100 % error; real PER .48 > .40 gate) → recognition cannot judge Tamil acquisition or
  recombination. Acoustic probe `bin/acoustic_contrast.py` (LDA on band energies, trained on real speech of training
  speakers, recogniser used for timing only): held-out real ɭ vs l AUC .73; p(ɭ) real ɭ .59 [.52,.65], real l .43
  [.38,.48], base ɭ .49-.54, base l .45. Weak but usable as a relative measure.

- **23-language encoder (queued on worker A after its evals, id `C3-cpe23-full-factorized`, script
  `jobs/cpe23_all.sh`: preflight → 6000 steps → retention probe vs teacher on all languages → listening samples).**
  Data `data/mls23/` sampled from the Mixed23 training manifest (`phon/pilot_xhsn/data_N/train_ipa.jsonl`, IPA as
  trained): 8718 train rows, ~400 per language (pt 131, zu 206). Only MLS-style sources carry speaker ids; the other
  16 languages use the row's own recording as prompt (`self_prompt`; trainer and `assign_prompts` patched), so
  results there are retention on training material, not unseen-speaker generalisation. CPU dry-run on a 23-language
  sample: DRY_RUN_OK. Feature coverage: unknown symbols only ç (parsed as c + unknown, de 2 %), ᵻ (en 1.3 %),
  ᵑ ᶢ (xh .65 %, zu .3 %); these three share one vector. Not fixed (would change the 7-language encoder's inputs).

- **Simultaneous holdout ɡ+ɲ+ʒ, 7 languages, ɡ readout (worker B `runs/C2-cpe7-multi-eval-g-*/cpe/`).** Only 928
  training rows survive the holdout (nl 480, es 244, fr 78, it 60, de 47, pt 19, pl 0). Usable de/fr/it/pl/pt:
  teacher 1.00/.96/.88/1.00/.88, factorized 1.00/1.00/.79/.96/.96, shuffled .25/.08/.00/.00/.04. Polish had no
  training row at all. Seen rows at teacher level. ɲ and ʒ readouts pending.
- **Tamil recombination (worker B `runs/P5C4-…-r1/p5c/acoustic_{ll,nn,rr}.json`): no credible effect.** p(ɭ) base .51
  [.45,.56], donor L4 α2/α3 .59/.61 [.55,.65], random .54, other relation .55, wrong position .54, real ɭ .55 (n 24);
  ɳ probe fails its own calibration (real .49, n 11); ɻ: donor ≤ .52 vs real .62, base .46. The recogniser only shows
  that l stops being heard (.77 → .06 at L4 α3), which is not evidence of retroflexion. Examples are in the
  listening pack (`Tamil_recombination_retroflex`).

- **Full-inventory 7-language encoder, retention vs teacher (worker A `runs/C2-cpe7-full-eval-probe-g-*/cpe/`,
  unseen readers, 12 items x 2 seeds per language and role):** paired PER delta between −0.016 and +0.020 in all 14
  cells (it −0.016 [−.030,−.003], es +0.018 [.004,.036], de-seen +0.019, pl-seen +0.020; others include 0), cap 0,
  voice cosine equal to the teacher's (.98-.99), length +0 to +7 %. Multi-holdout ɲ readout: es teacher .96,
  factorized .83, shuffled .04; pl .46/.50/.00 (fr, it, pt not usable).

- Multi-holdout ʒ readout (`runs/C2-cpe7-multi-eval-zh-*/cpe/`): fr teacher 1.00, factorized 1.00, shuffled .00;
  pl .79/.83/.08; pt .96/.83/.00. Italian is not a test (its ʒ is inside d͡ʒ, never held out: shuffled also 1.00).
  All three simultaneously held-out phones are composed; seed 2 readouts pending on worker A.

- Multi-holdout seed 2 (worker A `runs/C2-cpe7-multi-seed2-eval-*/cpe/`): ɡ de/fr/it/pl/pt 1.00/1.00/.92/.92/.96
  (replicates); ɲ es .62 (seed 1 .83, teacher .96), pl .50 (teacher .46) → ɲ under simultaneous holdout is partial
  and seed-dependent in Spanish, with n heard instead in .17-.21.

- Multi-holdout seed 2, ʒ: fr 1.00, pl .88, pt .88 (teacher 1.00/.79/.96) → replicates.
  `C3-cpe23-full-factorized` started on worker A at 14:32, CUDA preflight OK.

- **Tamil acquisition R1tb (worker B `runs/R1tb-eval-*/gen/`; 39 training speakers, 11 held-out, 1500 steps, trimmed).**
  Recogniser PER (language formally invalid, real floor .48): base .62-.64; LoRA .45-.49; table-only .46-.50;
  replay-only .49-.54 (its replay set contained 15 Tamil rows). Paired vs base: LoRA −.15…−.22, table −.14…−.16,
  replay −.11…−.13. Replay languages: |ΔPER| ≤ .03, cap 0. Stopping: trailing silence base 1.72 s, LoRA .59, table 1.55,
  replay 1.50; speech span base 4.37 s, LoRA 3.21.
  Acoustic probe for ɭ (`acoustic_ll.json`, held-out AUC .72): real ɭ .59 [.52,.65], real l .42; seen-word ɭ —
  base .55, LoRA **.65 [.60,.69]**, replay .52, table .50; novel-word ɭ — base .50, LoRA .54 [.48,.59], replay .52,
  table .49; twin l stays .47-.48 in every arm. Reading: LoRA strengthens the ɭ/l contrast on new speakers for words
  seen in training (needs the backbone, needs target data); not shown for novel words (34 items, weak probe).
- Worker B restarted 15:20 (window 5 h): `C2-ta-probe-{tt,nn,ll}` → `C3-cpe23-full-factorized-seed2`.

- **23-language encoder DONE (worker A `runs/C3-cpe23-full-factorized-20261201T143253Z/{enc,retention,samples_*}`):**
  6000 steps in 72 min, 8718 rows, none dropped. Retention vs teacher, 454 generations (8 items x 2 seeds per language
  and role; mostly training material, self-prompt): pooled PER teacher .379, encoder .374; cap rate .037 → .004
  (teacher caps in cs, ha, ko, lg, xh, yo, zu; encoder only yo .12). Per language |ΔPER| ≤ .04 except sw .310 → .389
  (18 items, check), rw .465 → .399, ha .465 → .425. Voice cosine equal (ko .988 → .957). Recogniser invalid for
  am, ha, hi, ko, pl, ru, tr, zu. Listening samples on the owner's Mac (`prototype_23lang_*`): no cap in the 24
  sentences; corpus set has outliers (rw_corpus_2 encoder 28 s; xh_corpus_2 teacher capped).
- Worker A restarted 16:25 (window 4.5 h): `C3-cpe23-multi-factorized` (ɡ, ɲ, ʒ held out at 23 languages) →
  early ɡ readout → shuffled control → three readouts.

- **Evaluation confound found by the owner's listening, confirmed by measurement (2026-12-01 evening).** The serving
  code takes the first 5 s of the reference (mono, resampled, no gain, no speech-window selection). On the 32
  corpus samples (`run/audit23_corpus/` on worker A, `bin/audio_audit.py`): output active level tracks prompt level,
  r = .98 for Mixed23 and UPB-23, output ≈ 2-3 dB below the prompt; 11 of 32 prompts near-silent or quiet.
  `rw_corpus_2` UPB-23: speech ends at 2.5 s (Mixed23 2.3 s), then 25.8 s of silence, no cap → EOS failure, not babble.
  Controlled intervention (`run/prompt_test/`, 12 sentences en/sw/rw/xh/zu/am, same IPA / seed / settings; prompts A
  original, B same recording speech window + gain, C other clean recording of the language, D clean Italian):
  near-silent outputs 5/12 with A in every model, 0 with B, C, D; all flags gone with C/D for UPB-23 and UPB-7.
  PER (same recogniser; loudness-normalised copies give the same PER within .005 → low level is not what inflates
  PER): Mixed23 A .435, B .376, C .354, D .336; UPB-23 .430/.385/.357/.262; UPB-7 .387/.307/.296/.263. So prompt
  quality changes intelligibility of BOTH models; it pre-dates the encoder. The corpus retention table above was
  measured with original (self) prompts and is confounded by this; redo with quality-controlled prompts before
  reading per-language differences (sw in particular). C is not a verified different speaker (no ids).

- **UPB-23 seed 2 (worker B `runs/C3-cpe23-full-factorized-seed2-*/`):** pooled PER teacher .379, seed 2 .374 (seed 1
  .374); cap .037 → .007; sw .31 → .34 (seed 1 .39): the Swahili rise is not stable across seeds.
- **7-language encoders on Tamil, zero-shot (`runs/C2-ta-probe-*/cpe/`):** PER full7 .46-.51, multi .48-.51, teacher
  .61-.67, with shorter output (52-66 vs 72-90 frames); retroflexes unreadable by the recogniser (real rate 0).
- Quality filter on the 23-language test rows (`data/mls23qc/prompt_audit.json`; effective prompt ≥ −30 dBFS active,
  SNR ≥ 25 dB, speech share ≥ .6): 376 of 666 pass (am 3/30, ko 7, tr 7, yo 7, sn 9, hi 10, ha 10, xh 11).
  Running on worker B: `C3-cpe23-retention-qc-prompts` (both seeds vs teacher on the passing rows).

- **UPB-23 retention with quality-controlled prompts (worker B `runs/C3-cpe23-retention-qc-prompts-*/retention/`,
  514 generations per model):** PER teacher .325, seed 1 .321, seed 2 .321; cap teacher .012, seed 1 .000, seed 2
  .004; Swahili .26 / .25 / .25 (the rise seen with original prompts is gone). Largest per-language gaps: ha
  .47 → .41/.42, rw .45 → .40/.42, it .20 → .23/.20, am .56 → .59 (6 items).
- Running on worker B: `C3-cpe23-prompt-preprocessing` — all 666 test rows, own recording as prompt, as served vs
  speech-active window + safe gain (`data/mls23prompt/`; gain median +3 dB, p90 +17, max +41), teacher + both seeds.

- **23-language encoder with ɡ+ɲ+ʒ held out (worker A `runs/C3-cpe23-multi-eval-g-fact-*/cpe/`), early ɡ readout,
  factorized only:** 5929 of 8718 training rows removed, 2789 left. In the 15 languages where the contrast is usable
  (4 items x 2 seeds each, original prompts) the encoder is at teacher level: am .69/.50, cs .80/.80, de .94/.88,
  en .81/.88, et .38/.38, fr 1.00/1.00, ha .56/.56, it .88/1.00, lg .88/.88, pt .94/.88, ru .75/.88, sn .81/.69,
  sw .75/.75, tr 1.00/.90 (encoder/teacher). Shuffled control and ɲ, ʒ readouts still running.

- **Prompt preprocessing at scale (worker B `runs/C3-cpe23-prompt-preprocessing-*/{raw,proc}/`, 227 generations per
  model, one seed, own recording as prompt):** PER as served → speech window + gain: teacher .374 → .351, seed 1
  .372 → .354, seed 2 .370 → .354; cap teacher .035 → .004, encoders ≤ .009 → .000. Largest gains am .61 → .49,
  xh .50 → .33, tr .55 → .50 (both models). Swahili here: teacher .30, seed 1 .40 in both conditions (about 10
  items) while the quality-controlled run gave .26 / .25 → not settled; `C3-cpe23-retention-proc-full` (all 666 rows,
  two generation seeds, processed prompts) is running on worker B to settle per-language numbers.
- **Full retention with processed prompts (worker B `runs/C3-cpe23-retention-proc-full-*/retention/`, 1310
  generations per model, two generation seeds, one training seed per encoder):** pooled PER teacher .349, UPB-23
  seed 1 .345, seed 2 .344; cap .014 / .002 / .004. Per language |ΔPER| ≤ .02 except ha (.446 → .401 / .413) and
  rw (.444 → .396 / .426) in favour of the encoder, tr against (.485 → .504 / .514). Swahili .293 / .306 / .297
  (58 generations): the .40 seen earlier was small-sample noise. Teacher caps remain in yo .12, sn .10, ko .05.
- **23-language multi-holdout, ɡ readout with control (worker A `runs/C3-cpe23-multi-eval-g-2*/cpe/`, 14 usable
  languages, 212 generations per model, one training seed):** ɡ realised teacher .778, factorised .792, shuffled
  features .071; seen-phone role equal for all three (.84 / .83 / .86). ɲ and ʒ readouts follow (successor queue
  worker `upb-queue-dgx1-next`, 4 h window, starts when the current worker exits).
- **23-language multi-holdout, ɲ readout (worker A `runs/C3-cpe23-multi-eval-nj-2*/cpe/`, 7 usable languages, 98
  generations):** ɲ realised teacher .724, factorised .592, shuffled .051; n heard instead .10 / .19 / .01. Per
  language factorised/teacher: es .88/.81, sw .83/1.00, sn .67/.75, lg .62/.75, pl .56/.75, cs .44/.69, rw .31/.50.
  Seen role equal (.86 / .86 / .87). ɲ is composed but below the teacher, as at 7 languages. Worker handover
  verified 21:06: successor worker running `C3-cpe23-multi-eval-zh`.
- **Evening, owner GO:** worker B restarted 20:36 (7 h window): `C3-cpe23-multi-seed2-factorized` (seed 20261202) →
  `-shuffled` → `-eval-g` → `-eval-nj` → `-eval-zh`. Consolidated report: `REPORT_20261201.md`. All 23 encoder
  checkpoints preserved read-only on both workers under `~/fable-upb-staging/checkpoints/20261201/{bundles,holdout}/`
  (`MANIFEST.json`; copy in `artifacts/checkpoints_20261201.json`); add the seed-2 holdout pair when trained
  (`fable-experiments/bin/preserve_checkpoints.py`: needs `chmod u+w` on `holdout/` first). Owed after the replication: overnight
  plan (contrastive guidance, selected-rollout distillation, re-keying, missing features, targeted acquisition).

### Prompt-echo and early-stop failure on short utterances (found by owner listening, 2026-12-02; CPU-only study)

Owner report: the four Italian minimal-pair files of the listening pack (`B1_voicing_{k,g}`, `B4_length_{short,long}`,
UPB-23) all sound like "Buongiosti". Everything is under worker B
`~/fable-upb-staging/regression/short_utterance_20261202/`; the original failing files, their index and the voice
prompt are kept read-only in `original_failing/` (regression cases, not to be replaced).

Findings so far (phone recogniser transcripts, `phones.py`):
- The voice prompt `it_store_0.wav` (4.0 s, synthetic store-demo prompt) says "buongiorno, avete un divano a tre
  posti e quanto costa". The four failing files all transcribe as `mondolosti`: the start and the word "posti" of
  the prompt, not the requested text. My clean-clone smoke files have the same defect (`mondʒolosti`,
  `wondɹoːsti`): the smoke proved loading, not content.
- Not a packaging or encoder-input bug (`segcheck.py`): the encoder receives 13 distinct segments per sentence,
  cara / gara differ at the expected segment, embeddings are far from those of the greeting.
- Reproduction (`repro.jsonl`, 270 generations: Mixed23, UPB-7, UPB-23 × seeds 11–13 × 5 voices × 3 short and 2
  long Italian sentences; `repro_scored.json`; failure = PER > .5 against the requested IPA). Short sentences,
  failures of 12: voice `it_store_0`: Mixed23 5, UPB-7 9, UPB-23 12; voice `fr_store_0`: 6, 9, 9 (empty output, 0.3
  s: immediate end of speech); voices `it_restaurant_0`, `es_store_0`: 0, 0, 0; English `alba`: 0, 0, 1. Long
  carrier sentences: `it_store_0` 0 failures in every system; `fr_store_0` UPB-23 4 of 6 empty; `alba` UPB-23 2 of 6.
- Two failure modes: (1) prompt echo with one specific prompt, on short texts, already present in Mixed23 (which
  on the greeting says the echoed fragment and then the right text) and stronger with the encoders, which stop
  after the echo; (2) immediate end of speech with a cross-language voice. Both depend on the voice prompt and on
  utterance length; neither is specific to Italian text.
- Classification so far: prompt leakage plus a short-utterance stopping weakness; not a harness bug. Cause of the
  echo for this prompt not yet known.
- Inference-only remedies on the failing prompt (`fix.sh`, `phones_fix.txt`; Mixed23 + UPB-23, 3 short sentences,
  2 seeds = 12 per row; correct = requested text recognisable). As served 3; 1 s of silence appended 10 (one
  Mixed23 output ran 29 s); guidance 3.0 instead of 2.0: 11; prompt looped to 5 s: 6; first 2.5 s only: 2 (output
  repeats "buongior…"); middle 2.5 s: 4 (output says "avete un divano a tre posti"); last 2.5 s: 2 (output says "e
  quanto costa"). So: a prompt cut in mid-speech makes the model speak the words of that piece of prompt
  (causal evidence of content leakage, both systems); silence after the prompt and stronger guidance prevent the
  echo in most cases without an echoed prefix; cropping makes it worse. My earlier guess that guidance amplifies
  the leak was wrong.
- Audit of the 30 original pack files (`policy.py audit`, `policy_audit/audit.json`; metric in `leak.py`: share of
  the output's phone 3-grams found in the prompt transcript and not in the requested text): the four Italian
  files score leak .38 and PER .92; the other 26 score leak ≤ .11 and match the requested text (PER ≤ .34 except
  the two examples meant to fail). Side findings: `C1_strict_zh__features` realises two of its four ʒ as ʃ (PER
  .42), so it is a weak illustration; `C2_nj`: before = "nino pekeno", distilled = "niɲo pekeɲo sweɲa montaɲa".
- Running (CPU, chained after the historical matrix): `policy.py` sets S (silence 0 / 250 / 500 / 750 / 1000 ms on
  the failing prompt, with the number of silence milliseconds that survive the 5 s window recorded), C (complete
  sentences vs mid-speech crops, with and without 500 ms of silence, three prompts), G1 / G2 (seven languages, eight
  voice combinations incl. cross-language and known-good, short and long sentences, guidance 2 and 3, silence 0 and
  500 ms, both systems, 2 seeds; content, leak, empty output, length limit, trailing silence, coarse timbre cosine
  against the prompt). `official.py`: upstream English Pocket TTS with the failing prompt and three others.
  Historical matrix `hist.py` (EU14 s9, Mixed21 R2 exported to `hist_models/mixed21_r2`, Mixed21 R2h, Mixed23,
  UPB-23 × 2 voices × 3 sentences incl. "dico ancora due volte" × 5 guidance / EOS settings × 2 seeds).
- Upstream English Pocket TTS (`official.py`, `official_en/index.jsonl`; default English model, text input, its own
  prompt and generation code): 36 of 36 correct with the failing Italian prompt and three other voices (short,
  greeting, long × 3 seeds), leak 0–.03, no empty output. Confounds: different inference path, and prompt and text
  in different languages. Owner follow-up 14:20: test the official Italian 24-layer model (current revision
  `3e82814a`, 2026-10-01, "YODAS v3 polish and full-length voice prompts", and the previous one `2dd944b0`,
  2026-09-24) on the exact failing sentences and prompts: `official_it.py`, running.
- Official Italian 24-layer model DONE (`official_it/index.jsonl`, 90 generations: revisions 2026-10-01 and
  2026-09-24 × prompts `it_store_0` whole, the same cut in mid-speech (0.9–3.4 s), `it_restaurant_0` × the five
  exact sentences × seeds 11–13; upstream text input and generation code). No prompt echo in any of the 90 (leak >
  .2: 0; mean leak ≤ .02), including the failing prompt and its mid-speech crop. Content failures (PER > .5): 0 of 45
  for the current revision; 2 of 15 for the previous revision with the mid-speech crop, and they are extra words
  appended after the requested text ("…adeso apeto", "…volte prendi"), not prompt content. The current revision
  tends to drop the final vowel of short sentences ("…ades"). Reading: with language matched, upstream does not
  echo; the newer revision (full-length prompts) is also cleaner on a cut prompt than the older one, in line with
  its changelog. Remaining confound: upstream runs through its own inference code; the official Italian weights
  have not been run through our serving code (open control).
- Upstream history (read from the public repository log): 2026-09-17 "english_2026-09: robustness fine-tune
  (mid-word prompt cuts, unpunctuated text)"; 2026-10-01 retraining of the language models with "full-length voice
  prompts"; 2026-10-17 "restore the pause-ended voice states". Upstream treated prompt cuts and prompt endings as
  robustness issues of its own models. Our backbone derives from `english_2026-09_24l`.
- VERIFIED implementation differences, upstream inference (`pocket_tts/models/tts_model.py`, clone at `9c26eb0`)
  against our serving path (`hybrid/tts/phonemes/batch.py`, same in the encoder bridge):
  1. Prompt ending. Upstream passes every audio prompt through `end_on_pause()`: trailing silence cut, 20 ms
     fade-out, exactly 80 ms of zeros appended. Its docstring states the reason: "Training prompts end inside the
     pause between two words. A prompt that stops on speech makes the model continue that utterance (… or a wrong
     first word), and one that ends on a long silence delays the onset." Our path does none of this.
  2. Prompt length. Upstream uses the whole recording (optional cap 30 s). Ours keeps the first 5.0 s, wherever
     that falls (possibly inside a word).
  3. End of speech. Upstream ignores EOS before frame 6 (`_MIN_FRAMES_BEFORE_EOS`), default threshold −4.0, and
     keeps generating 1–3 frames after EOS (3 for texts of ≤ 4 words). Ours: threshold −1.0, countdown 1, no minimum
     (so a 0.3 s empty output is possible).
  4. Guidance. Upstream has no classifier-free guidance in this path. Ours runs guidance 2.0 with an unconditional
     branch that drops both voice and text.
  5. Text preparation. Upstream capitalises, guarantees terminal punctuation and can pad very short inputs with
     spaces ("the model does not perform well when there are very few tokens"; off in the Italian config). Our
     phoneme input has no punctuation.
  Not compared line by line: positional / cache handling and flow steps (both use one flow step by default).
- VERIFIED: the training loader we used is byte-identical to the one in the upstream clone
  (`training/dataloader/loader.py`), and our run arguments equal upstream's defaults (`max_voice_prompt_sec 5.0`,
  `prompt_trim_max_sec 0.5`, `final_punct_dropout 0.3`, text and voice dropout 0.2). So our prompt sampling is the
  upstream recipe, not a deviation of ours. What upstream changed for its 2026-10-01 language models ("full-length
  voice prompts") is not in the public defaults: NOT RECOVERABLE from the clone.
- VERIFIED pair statistics (`pairs.py`, 6 % sample = 19,731 rows of the Mixed21 training manifest, cuts
  re-derived with the trainer's rule): prompt = start of the utterance, median 2.7 s (p10 1.4, p90 4.5), median 4
  words; it ends inside an inter-word pause of median 100 ms (p10 60, p90 360; 19 % ≥ 200 ms); the target is always
  the continuation of the same utterance (median 8 words; 33 % of targets have ≤ 4 words, 73 % in Kinyarwanda). So
  short targets were common in training; what was never seen is a prompt that is a finished sentence, a prompt
  followed by a long silence, or a target unrelated to the prompt.
- Revised reading (HYPOTHESIS, test running): the training regime is speech continuation by construction, for
  upstream too; upstream compensates at inference with `end_on_pause` and full prompts, we do not. The echo would
  then be mainly a serving-path omission, aggravated by whatever in our fine-tuning made EU14 → Mixed21 more
  sensitive. `xpath.py` (running): official Italian weights with their text tokenizer through our path, and our
  models with the upstream prompt ending.
- RUNTIME CONFOUND CLOSED (`xpath.py`, `xpath/index_*.jsonl`, 360 generations, 10 per cell). Official Italian
  24-layer weights with their own text tokenizer through OUR generation path: prompt echo (leak > .2) in 0 of 120,
  with the prompt as we serve it or with the upstream ending, at guidance 2 / threshold −1 or guidance 1 /
  threshold −4; content failures 0 of 60 at guidance 1 and 5 of 60 at guidance 2 (not echoes). Same code, prompts
  and sentences, our weights: Mixed23 on the failing prompt 4 of 10 (guidance 2) and 6 of 10 (guidance 1). VERIFIED:
  the echo is a property of our fine-tuned weights, not of our serving code. The "mainly a serving-path omission"
  reading above is REFUTED as the cause; the serving differences remain relevant as mitigations.
- Upstream prompt ending applied to our models (same file): failing prompt, guidance 2: Mixed23 4 → 0 of 10,
  UPB-23 8 → 3 of 10; at guidance 1 little change (6 → 3, 7 → 6); on a prompt cut in mid-speech no help (Mixed23 2
  → 6, UPB-23 8 → 8). Known-good prompt: unchanged (0), one empty UPB output.
- Silence sweep on the failing prompt (`policy_S`, guidance 2, 9 per cell; the appended silence does survive the 5
  s window: 50 → 54 / 57 / 60 / 63 voice frames). Failures Mixed23 / UPB-23: 0 ms 4 / 9; 250 ms 7 / 9; 500 ms 5 / 8;
  750 ms 3 / 3; 1000 ms 0 / 3. Not monotone; only ≥ 750 ms helps, and Mixed23 then ends late (mean output 5–6 s with
  3–4.5 s of trailing silence for a 1.5 s sentence). Silence is not a clean acoustic boundary here.
- Complete sentence vs mid-speech crop, ± 500 ms silence (`policy_C`, 12 per cell, both systems): known-good
  prompts get WORSE with silence: `es_store_0` complete 0 → 4 failures (all echoes); `es_store_0` mid-crop 0 → 12 of
  12; `it_restaurant_0` mid-crop 2 → 11 of 12. Without silence a mid-speech crop of a good prompt is mostly fine
  (0 and 2 of 12). Appended silence is REJECTED as a general policy: it induces the echo on prompts that were fine.
- General grid (`policy_G1`, `policy_G2`: 7 languages, 11 language / voice combinations, short and long sentence,
  guidance 2 / 3, silence 0 / 500 ms, 2 seeds; 345 of 352 generations done when read): LONG sentences: 0 failures in
  all eight policy × system cells (20–22 each). SHORT sentences, failures / echoes / empty of 22: guidance 2
  Mixed23 7 / 4 / 1, UPB-23 10 / 6 / 4; guidance 3 Mixed23 6 / 0 / 1, UPB-23 8 / 0 / 6; with 500 ms silence worse in
  every cell (echoes 7, 13, 2, 4). So guidance 3 removes the echo completely in this grid but leaves empty outputs
  (UPB) and some non-echo content errors; one UPB output ran 14.9 s. The echo is NOT specific to the Italian
  prompt: at guidance 2 the English store prompt echoes on a short English sentence in both systems (2 of 4, PER
  .92–.95) and the Turkish one too; German, the Kyutai voice and `it_restaurant_0` do not. Timbre cosine against
  the prompt stays .95–.99 in every policy (coarse proxy).
- Leakage metric (`leak.py`, share of the output's phone 3-grams found in the prompt transcript and absent from
  the requested text; flag at > .2). Calibration so far: known negatives = outputs of the upstream models, 0 flagged
  of 246; pack audit: the 4 known positives .38, the 26 others ≤ .11; known positives = mid-speech crops with
  silence on good prompts, 23 of 24 flagged. It needs the prompt transcript and a phone recogniser; a candidate
  for STIT as a regression gate together with empty-output and trailing-silence checks.
- Running (CPU): `cand.py`, short sentences only, 11 language / voice combinations × 2 sentences × 3 seeds × both
  systems, policies A as served + guidance 2; B upstream prompt ending + guidance 2; C as served + guidance 3 +
  no EOS before frame 6; D upstream ending + guidance 3 + no EOS before frame 6; E upstream ending + guidance 2 +
  frame-6 rule; F as served + guidance 3. The frame-6 rule is applied by a test wrapper around the EOS head; the
  engine is not modified.
- Candidate policy RESULT (`cand/index_*.jsonl`, 792 generations, short sentences, 11 language / voice
  combinations × 2 sentences × 3 seeds = 66 per cell; failures / echoes / empty). A as served, guidance 2: Mixed23
  12 / 7 / 1, UPB-23 25 / 11 / 9. B upstream prompt ending only: 7 / 3 / 0, 19 / 4 / 9. F guidance 3 only: 11 / 0 / 2,
  18 / 0 / 10. C guidance 3 + no EOS before frame 6: 9 / 0 / 0, 9 / 0 / 0 (UPB ends late: 1.0 s trailing silence).
  E upstream ending + guidance 2 + frame-6 rule: 7 / 3 / 0, 10 / 4 / 0. D all three: Mixed23 4 / 0 / 0, UPB-23 9 / 0 /
  1, mean PER .28 / .31 (A: .37 / .52), duration 1.45 s and trailing silence 0.2 s (normal), timbre cosine .97–.98.
  Each rule does one thing: guidance 3 removes the echo, the frame-6 floor removes empty outputs, the prompt
  ending lowers the remaining errors and keeps the end on time. Residual failures under D are not echoes (not
  yet inspected one by one). Long sentences: `cand_long.py` running (A, D, E).
- PATCH PREPARED, NOT APPLIED (owner asked for it 15:55): `.work/reviews/2026-12-02_short-safe-prompt-guard/`
  (`short_safe.patch` against the public engine `origin/main` `b060fcb`, README with evidence and open points).
  Opt-in `min_frames_before_eos`, `voice_end_on_pause`, preset `SHORT_SAFE` (guidance 3, floor 6, prompt ended on
  a pause) and the matching server / build flags; defaults unchanged. Checked in a patched clean clone on CPU: 4
  new tests and 75 existing phoneme tests pass; default-setting waveforms bit-identical before / after; preset on
  the failing prompt 9 of 9 correct against 5 of 9. GPU, continuous-sampler and in-process paths NOT run.
  Applying it to the engine needs the owner's GO and the promotion gates.
- Owner direction 16:10: GPUs stay on the UPB research; this issue is a CPU-only side stream; the patch stays
  isolated, opt-in and unapplied; no GPU training for it now; no change to published weights, public repositories or
  the production engine without separate approval.
- Patch v2 (same folder): adds a configurable voice-prefix budget (`voice_budget_sec`, default 10 s, flags
  `--voice-budget-sec` / `--phoneme-voice-budget-sec`): a prompt longer than the budget is cut at the start of the
  last natural pause (≥ 100 ms, after the first second) inside the budget, then ended on a short pause; no
  unlimited reference length. 6 new tests + 75 existing pass in the patched clean clone (CPU). The budget rule on a
  long real prompt has unit tests only; not yet measured on audio.
- Long-sentence validation (`cand_long/`, 176 of 396 generations when read, 11 language / voice combinations × 2
  long sentences × 3 seeds): as served Mixed23 0 failures of 31 (PER .162), UPB-23 2 of 30, both empty (PER .222);
  preset Mixed23 0 of 30 (PER .181), UPB-23 0 of 30 (PER .191); prompt ending + frame floor at guidance 2:
  0 of 28 (PER .157), 0 of 27 (PER .160). Paired PER change against as-served: preset Mixed23 +.017 (2 items worse
  by > .1, none better), UPB-23 −.031; guidance 2 variant −.004 and −.073. Reading so far: no failure introduced on
  long sentences; guidance 3 costs Mixed23 a little phone accuracy there, the guidance-2 variant costs nothing
  but does not remove the echo on short sentences (4 of 66).
  FINAL (17:05, 396 of 396, 66 per cell, failures / echoes / empty / length limit, mean PER): as served Mixed23
  0 / 0 / 0 / 0, .155; UPB-23 3 / 0 / 3 / 0, .188. Preset Mixed23 0 / 0 / 0 / 0, .173; UPB-23 0 / 0 / 0 / 0, .179.
  Guidance-2 variant Mixed23 0 / 0 / 0 / 0, .151; UPB-23 0 / 0 / 0 / 0, .151. The interim reading holds: the preset
  introduces no failure on long sentences, removes the three empty UPB-23 outputs, and costs Mixed23 +.018 PER.
  Long-sentence validation COMPLETE (CPU, recogniser-scored, no listening). The private PDF section 8.1 still
  carries the interim numbers (owner: no further report work for now).
- All 30 pack items regenerated with the preset through the local guarded copy of the standalone script
  (`fable-experiments/release_upb/local_short_safe/`: `prompt_guard.py`, `upb_tts.py --short-safe`, `regen.py`;
  same IPA, voice file, seed, encoder; worker B `run/release_pack_20261202_short_safe/after.json`). The four
  Italian files: PER .92 → .23, leak .38 → .00, transcripts "nikokaradeso", "nikoɡaradeso", "nikopaladeso" (×2).
  Not free: `B3_fric_sh` goes from correct to garbled (PER .10 → .90, ʃ heard as s), `A_fr` Mixed23 .03 → .24, the
  two Spanish minimal pairs .27 → .40 and .20 → .33, `C2` distilled loses one of four ɲ; the Tamil Mixed23 example
  now ends (2.6 s instead of the 30 s limit). Recogniser verdicts over 30: 4 echo removed, 2 better, 2 worse, 22
  similar. One generation per item.
- Listening pack v2: `~/upb-release-20261202/UPB_Research_Listening_Pack_v2.zip` (originals untouched in `audio/`
  and `index_original.html`; `audio_short_safe/`; before / after page with recogniser transcripts; manifest v2 with
  both settings). Private.
- PROMOTION GATES still open before the preset may enter the engine (owner GO needed for each outward step):
  1. CUDA path: batch sampler on GPU with the new arguments; CUDA-graph decode step unchanged?
  2. Continuous batching (`SlotEnds`, the live server path): floor honoured per slot; latency and KV capacity with
     prefixes longer than 5 s (budget 10 s = up to 125 prefix frames instead of 63).
  3. In-process talker (`inproc_build.py` flags) end to end.
  4. Multilingual quality at scale: the FLEURS gate and the 23-language recogniser set at guidance 3 vs 2, short and
     long, incl. cross-language voices; speaker similarity with a real speaker-verification measure.
  5. Mixed repeats / soak, and the corpus + ASR promotion gate of the RUNBOOK.
  6. Decide the default: preset on for short texts only (≤ N tokens) or always.
- OWNER LISTENING 2026-12-02 16:45: the regenerated Italian samples in `audio_short_safe/` speak the requested
  sentences; pronunciation slightly different; the echo is gone in the samples heard. DECISION: `SHORT_SAFE` stays
  as the temporary inference mitigation. PARKED: no further investigation and no GPU time on this issue now; no
  further release or report work. Both workers stay on UPB research.
- Owner request 17:20 (CPU only): report second edition = `~/upb-release-20261202/UPB_Research_Report.pdf`, 10 pages
  (first-page repository links, consolidated sections, baseline vs `SHORT_SAFE` settings table, final long-sentence
  numbers, listening confirmation); first edition kept in `archive/`. Pack v2 extended with `extra.html` +
  `audio_extra/`: 10 held-out corpus sentences (sw ×3, ha, yo, zu, rw, hi, tr, ko) × Mixed23 / UPB-23, `SHORT_SAFE`, seed 11,
  unselected (worker B `run/release_pack_20261202_extra/extra.json`). Recogniser: Swahili PER .25–.49 (UPB-23 lower
  on all three), Turkish fails in both (Mixed23 0.64 s and flagged as echo, UPB-23 1.6 s), Yoruba .79 / .82, Korean
  .71 / .67; most outputs are much shorter than the real recording (e.g. 2.6–3.8 s against 5.7 s), not yet
  explained (speaking rate or dropped words: NOT VERIFIED, needs listening).
- Owner request 17:25 (CPU only): pack v2 now has ONE listening page (`index.html`, builder `build_pack_index_v3.py`):
  25 single words with links to real-speaker recordings on Wikimedia Commons (sw 5, ha 3, yo 3, fr 3, es 4, de 3, tr 4; no Zulu
  recording found; all 25 files verified to exist), Africa TTS (public AfriSpeech model, CPU, default voices; env
  `envs/f2` + `africa-pylibs`, weights cached under `~/mynah-s2s/hf-v3`) for African words and the 7 African extra sentences,
  Mixed23 and UPB-23 (`SHORT_SAFE`, seed 11). Worker B: `run/release_pack_20261202_extra2/`. Recogniser on single words:
  Mixed23 fails 4 of 5 Swahili words (0.5–0.6 s outputs, PER 1.0), UPB-23 2 of 5; es / de / tr words mostly fine in both;
  "bonjour" wrong in both. Single words are a hard short-utterance case: NOT a listening result. D1 ŋ readout
  (17:31): no deficit (teacher .696, UPB-23 .688 / .714, 12 usable languages).
- UPB REGRESSION CANDIDATE (owner listening 18:10): Turkish "merhaba" (IPA mˈɛrhaba, isolated word, `SHORT_SAFE`, seed 11,
  voice `tr_store_0`): Mixed23 sounds very close to the native recording (recogniser "merhaba", PER .14); UPB-23 seed 1
  sounds like "feraba" (recogniser "firhaba", PER .29): wrong initial consonant, listening and recogniser agree. One seed,
  one voice: CANDIDATE, not a confirmed deficit. Stored in the reusable phonetic regression set on worker B,
  `~/fable-upb-staging/regression/phonetic_set/` (`cases.jsonl`, `audio/`, README; case `tr_merhaba_initial_m`). LATER, no GPU
  now: clean references, ≥ 5 seeds, isolated word and full sentences, both UPB-23 seeds, other word-initial m words and
  languages, to separate a systematic phonetic-interface deficit from short-utterance instability.
- PHONETIC REGRESSION CANDIDATES from owner listening with the clean voices (18:40; improvement "substantial"), all in
  `~/fable-upb-staging/regression/phonetic_set/cases.jsonl` on worker B with audio and hashes, one seed each, no GPU now:
  (1) `sw_chakula_stress`, PROSODY: segments right (UPB-23 PER .00), stress pattern differs from the native; the input IPA
  has the correct penultimate stress. (2) `sw_rafiki_initial_r`, ROUTING or SHORT-UTTERANCE (undecided): weak initial
  rhotic in both systems, recogniser hears "afiki". (3) `sw_maji_palatal_stop`, G2P CONVENTION + ROUTING: VERIFIED the
  input is not j but ɟ (our Swahili training IPA: ɟ 225 tokens, d͡ʒ 0, ʄ 0); native is an affricate; Mixed23's ɟ token was
  learned from Swahili audio and sounds closer; UPB composes ɟ literally (voiced palatal stop) and lands near a hard g.
  First test when opened: d͡ʒ vs ɟ input with both systems, before any training. (4) `tr_merhaba_initial_m` (above).
  Common factor to test in (2) and (4): utterance-initial consonants. Principle (owner): reuse acoustic capabilities the
  backbone already has across languages, do not retrain known sounds. Target home: STIT phonetic regression tests.
- VOICE REFERENCE BANK v1 (reusable infrastructure, owner brief 18:00): worker B `~/fable-upb-staging/voicebank/v1/`
  (`wav/<lang>.wav` for all 23 languages, `bank.json` with metrics, gates, provenance, licence, hashes; `SHA256SUMS`);
  metrics module `regression/short_utterance_20261202/vb_metrics.py` (numpy + soundfile: active speech level, noise
  floor, SNR, clipping, speech coverage, leading silence, trailing pause, longest internal pause, PASS / WARN / FAIL gates;
  candidate for `stit voice-ref`). All 23 PASS. African voices (sw ha yo zu rw am lg sn xh) = Africa TTS default voices,
  CC-BY-NC-4.0: private research and listening with attribution only, NOT for published samples; a publishable African
  voice needs another source (CC0 / consented). European voices: existing `<lang>_store_0.wav`, origin still to be
  confirmed. Effect measured by the recogniser on Swahili sentences (UPB-23 PER .41 / .27 / .22 with corpus voices →
  .20 / .18 / .14 with the clean voice) and confirmed by owner listening.
- "maji" ROUTING TEST (owner request 19:00; CPU, inference only; worker B `run/release_pack_20261202_maji/maji.json`; pack
  section "maji: ɟ or d͡ʒ"): input mˈaɟi vs mˈad͡ʒi, Mixed23 and UPB-23 seed 1, clean Swahili voice from the bank, `SHORT_SAFE`,
  seeds 11–13, 12 files. Recogniser: native Wikimedia recording = "madʒi"; an affricate is heard in 11 of 12 files
  (UPB-23 with ɟ: 2 of 3, seed 12 "madi"; UPB-23 with d͡ʒ: 3 of 3; Mixed23 3 of 3 with either input). The recogniser
  does not separate the two inputs well, so the verdict is the owner's listening: PENDING. If d͡ʒ sounds right in UPB-23,
  record it as PRELIMINARY evidence of phonetic routing through a corrected / language-specific IPA representation
  (access to an existing capability, not acquisition). Do NOT change the Swahili G2P globally on one word. Side
  observation: initial m wrong or missing in 5 of 12 (Mixed23 4 of 6: "radʒi", "ladʒ", "adʒi"; UPB-23 2 of 6), i.e. the
  utterance-initial consonant problem is not UPB-specific on single words.
- FUTURE EXPERIMENTS recorded at the owner's request (no GPU now): (a) language-specific phonetic realisations (same
  symbol, different realisation per language: ɟ in Swahili vs Hungarian-type stops; how the language conditioning of the
  encoder could carry it); (b) canonical vs narrow IPA as model input (per language: which transcription level reuses
  backbone capabilities best); (c) utterance-initial consonant instability (m, r; isolated words vs sentences; both
  systems; with and without `SHORT_SAFE`; effect of the prompt ending); (d) stress realisation and control (Swahili
  penultimate stress on isolated words); (e) rhotic control (prominence of initial r). All start from the regression
  set `regression/phonetic_set/` and the voice bank, with the recogniser used only where it reads real speech correctly.
- SEPARATE SCORING of the word / sentence comparisons (worker B `run/release_pack_20261202_scores/scores.json`): volume
  normalisation does not change the recogniser's score (mean PER change +.001 over 106 files, max .11: the recogniser
  normalises its input), so low level alone does not explain high PER; the voice reference does (clean voices: see the
  bank entry). Old corpus prompts: 7 of 10 WARN (do not end on a pause), Hausa FAIL (SNR 17.8 dB). Recogniser on REAL
  recordings: Swahili words 4 of 5 at PER .00, "maji" .50 (it hears the affricate, our IPA says ɟ); Hausa words .50 and
  1.00, French "grenouille" .83, German "Mädchen" .50: not reliable there; real sentences sw .17 / .49 / .41, yo .59, ko
  .67, hi .46. After the retry 24 of 25 Wikimedia recordings are scored (W_tr_3 missing); recogniser reliable (PER ≤ .35) on 16 of 24:
not on sw maji, ha wannan / fashi / tsaki, yo Yoruba / ati awọn abule, fr grenouille, de Mädchen. Denoising not done.
  The pack page labels each generation "matches" / "no verdict" (recogniser also misreads the human) / "recogniser
  disagrees" (to be checked by ear); nothing is marked as a model failure on PER alone.
- VARIETY SET (owner request 19:30; CPU; worker B `run/release_pack_20261202_variety/{ours.json,africatts.json}`; pack section
  "Variety set"): 24 words with human recordings on Wikimedia Commons (sw 12, ha 4, rw 3, am 3, yo 2), chosen for their
  phonetics; Africa TTS, Mixed23, UPB-23 seed 1 with the bank voices, `SHORT_SAFE`, seed 11, one take, unselected.
  Recogniser-only notes (no listening yet; human recordings scored for 12 of 24): (1) "mjadala": UPB-23 with ɟ →
  "ɲetana" (PER .71), with d͡ʒ → "mendʒadaːla" (.25); Mixed23 .29 → .12; human heard as "mdʒaːdala". Second word where
  d͡ʒ helps UPB more than Mixed23 (PRELIMINARY, recogniser only, one seed). Kinyarwanda "kuryama" (ɾɟ → ɾd͡ʒ): Mixed23
  .42 → .15, UPB-23 .25 → .31 (no gain). (2) "manyunyu" fails in both (PER ≥ 1.0) although the human reads at .17.
  (3) Syllabic nasal "nchi" and Hausa "ɗauko": UPB-23 empty or one phone. (4) Amharic ejectives weak in both; note
  africa-g2p writes ’ and ɛ where our Amharic training IPA has ʼ and ə (1132 / 0 and 5360 / 5 tokens): mapped before
  generation; a G2P-convention mismatch to remember when comparing with Africa TTS. (5) UPB-23 better on "fyonya",
  "ushuzi", "tingisha", "rago"; Mixed23 better on "kitindamlo", "twanga", "wancan".
- RECLASSIFICATION (owner, 20:15): Swahili "maji" is NOT a confirmed UPB regression. Further native recordings heard by the
  owner are closer to UPB's ɟ variant, and the literature describes legitimate variation of Swahili j between a palatal
  stop, a palatal implosive and a postalveolar affricate (references in the regression case; supplied by the owner, not
  re-read here). The case is now "phonetic variation + explicit control". The earlier reading above ("UPB lands near a
  hard g" as a defect) is withdrawn; the d͡ʒ result is control, not correction. Swahili G2P unchanged.
  Extended test (CPU; 24 files; `run/release_pack_20261202_maji/maji.json`; pack section "maji: ɟ, d͡ʒ, ʄ, ɡ"): inputs ɟ, d͡ʒ,
  ʄ, ɡ × Mixed23 / UPB-23 × seeds 11–13, clean Swahili voice, `SHORT_SAFE`. Feature support VERIFIED: ʄ and ɡ each differ
  from ɟ in 2 feature dimensions, d͡ʒ in 5; ʄ has 0 tokens in the 23-language training data (ɟ 1220, ɗ 550, ɓ 374); the
  Mixed23 tokenizer has ʄ as one untrained piece. Recogniser: ʄ → Mixed23 breaks ("ahidi", "ah", "akuli"), UPB-23 gives
  "maɡi", "maɡi", "maːdʒi"; ɡ → both give a g (UPB-23 3 of 3 "maɡi"); d͡ʒ → affricate in both; ɟ → affricate-like in both by
  the recogniser. Reading, PRELIMINARY (one word, 3 seeds, recogniser only, listening pending): UPB-23 follows the
  requested phone for all four inputs, including a phone absent from all training data, where the token model fails:
  possibly successful explicit phonetic control (composition of an unseen phone), not a pronunciation failure.
- EVALUATION PRINCIPLE (owner, 20:15; for STIT): a single native recording is not a universal phonetic ground truth.
  Future evaluations must support several legitimate pronunciations per item (a set of accepted IPA variants, scored
  against the closest), dialect / region metadata for every reference, and several native speakers per item; a
  mismatch with one speaker is "differs from this reference", never "error" by itself. The regression set and the voice
  bank should carry these fields (accepted_variants, dialect, speaker count).
- DEDICATED FUTURE TASK (owner, 16:45) — "voice-cloning robustness under phoneme fine-tuning": find why our
  fine-tuning loses the robustness of official Pocket TTS. Owner hypotheses to test later, none established:
  (a) we update backbone parts that should stay frozen (voice-prefix path, speaker projection, early layers);
  (b) the balance between voice and text conditioning is disturbed; (c) training data or objectives introduce it.
  Long-term goal: keep upstream robustness during training itself, ideally at guidance 1, without losing the
  multilingual and phonetic capabilities. First cheap steps when it is opened: per-module weight drift of each
  checkpoint against official weights, and the guidance-1 leakage gate along the checkpoint history (item 1 below).
- FUTURE RESEARCH on the cause (recorded at the owner's request; none of these is assumed to be the cause):
  1. When and why does our phoneme fine-tuning degrade voice-cloning robustness relative to official Pocket TTS?
     Locate the onset across checkpoints (EU8 s5, EU14 s7 / s9, Africa a6, Mixed21 R2 / R2h, Mixed23) with the
     leakage gate at guidance 1.
  2. Candidate factors to test separately: data quality (prompt / target overlap, alignment errors, trailing
     silence); prompt sampling (always the start of the same utterance; upstream's later "full-length voice
     prompts"); text-conditioning strength (phoneme tokens without punctuation, text dropout 0.2); tokenizer
     replacement and reset of the text table; backbone forgetting during multilingual stages.
  3. Recover robust guidance-1 generation instead of relying on guidance 3 (guidance doubles the work per frame in
     serving and the UPB encoder is less protected by it).
  4. Regression gates for STIT and for every future training checkpoint: prompt leakage (`leak.py`), premature
     EOS / empty output, content preservation (PER against the requested IPA on short and long texts), voice
     conditioning (timbre / speaker similarity), each calibrated on known positive and negative cases.
  5. Voice-prefix disentanglement (Neon exp3b): the R4 diagnostic exists and was inconclusive; rerun it with the
     failing and the good prompts once the gates exist.
- Earlier wording, kept for the record: VERIFIED training fact (trainer `dataloader/loader.py`; `v3R2_def/train_ipa.jsonl`, 328,546 rows, all with word
  alignments): in every fine-tuning stage the voice prompt was the START OF THE SAME UTTERANCE, cut at a word
  boundary inside the first 5 s, and the target was the rest of that utterance (text = the remaining words). The
  model never saw a prompt that is a complete sentence followed by an unrelated one, a prompt ending in a pause, or
  a prompt from another recording. HYPOTHESIS: this "continue the prompt's sentence" regime is why a
  complete-sentence prompt plus a short unrelated text is out of distribution, and why appended silence (an
  acoustic boundary) helps. Not yet tested causally; it would be a training-recipe matter (prompt sampling), not an
  encoder matter.
- Historical matrix DONE (`hist_a/`, `hist_b/index.jsonl`, 300 generations; same serving code and IPA for every
  model; 3 short Italian sentences × 2 seeds = 6 per cell; failure = PER > .5). Problematic voice `it_store_0`,
  failures of 6 at guidance / EOS threshold (2, −1) | (1, −4) | (1, −1) | (3, −1) | (2, −4): EU14 s9 0 | 2 | 1 | 0 | 0;
  Mixed21 R2 0 | 5 | 4 | 0 | 0; Mixed21 R2h 0 | 5 | 5 | 0 | 0; Mixed23 1 | 3 | 3 | 0 | 1; UPB-23 4 | 4 | 4 | 2 | 6 (the UPB
  failures at guidance 3 and at threshold −4 include empty outputs). Known-good voice `it_restaurant_0`: 0 in every
  token model and setting; UPB-23 0 | 0 | 0 | 1 | 2 (empty outputs). "dico ancora due volte" at the default setting:
  correct in every model including UPB-23, which matches the owner's memory of the earlier stress experiments.
  Reading: (1) the echo is already in EU14 and in both Mixed21 checkpoints as soon as guidance is off (failures say
  "mondɔsti", "…korsti"), so it was introduced by our phoneme fine-tuning recipe, not by Mixed23 or UPB; (2) it
  grew from EU14 to Mixed21 at guidance 1; the EOS correction (R2 → R2h) changes nothing; (3) classifier-free
  guidance ≥ 2 suppresses it in the token models, guidance 3 completely; (4) the UPB encoder is less protected by
  guidance (4 of 6 at guidance 2) and stops early when pushed (empty outputs at guidance 3 or threshold −4);
  (5) a lower EOS threshold (−4) shortens outputs and truncates text, it does not prevent leakage; (6) the
  historical serving setting recorded in the ledger (guidance 1, threshold −4) is the most exposed one.
- Owner follow-up 14:00: add a historical comparison (official Pocket TTS 24L with English text, EU14 s9, Mixed21
  R2, Mixed21 R2h with the EOS correction, Mixed23, UPB-23) with the problematic voice and a known-good one, to tell
  whether the echo is inherited from upstream, introduced or amplified by multilingual fine-tuning, or amplified
  by the UPB interface and EOS; explore prompt cropping, prompt duration, CFG and EOS settings, separating real
  prevention from merely delaying EOS; connect to the voice-prefix disentanglement proposal (Neon exp3b). CPU only.

### Release and consolidation workstream (owner brief 2026-12-02 12:40; research queues must not stop)

Owner decisions so far: both HF repos public; the ZIP and the PDF are for the owner only (not published); UPB
inference = the minimum (existing prototype, one standalone script, a smoke test), no engine integration; reuse the
current evaluation / training stack. "Request my approval before public uploads" (brief, step 5): nothing is
uploaded without a GO for each outward step.

Deliverables (Mac, accessible directory): `UPB_Research_Report.pdf` + editable source (12–18 pages, English);
`UPB_Research_Listening_Pack.zip` (20–30 WAV: A multilingual Mixed23 vs UPB in 8–9 languages; B 3–4 audible
phonetic contrasts; C strict holdout factorised vs shuffled, composition, guidance distillation if validated, one or
two limitations; offline `index.html`, manifest, optional blind A/B, feedback template; licensed clean voices);
Mixed23 release on the existing repo `gabrione/pocket-tts-phonemes-multilang` (23 becomes `main` / latest, older
revisions kept, card updated); new public repo `gabrione/pocket-tts-upb` (UPB-7, UPB-23, strongest validated
variants, recommended checkpoint by evidence, feature definitions, exact backbone dependency, research-preview
positioning, stable tags); minimal inference script; release manifest; updated state and roadmap.

Facts found 12:45 (public repo, read-only inspection):
- `main` = commit `a76c91dc` = the 14-language model `eu14-s9-15000` (its manifest says so) plus word tables and
  rules for 21 languages. Tag `v2` points at the same commit. So the 21-language model (Mixed21) was never moved to
  `main`; its staged release exists only on the lab host (`phon/release_v2`).
- Mixed23 is already public on branch and tag `v3-wip` (commit `56a57cfc`, step 14250, model sha256 `08d0698a…`,
  the same bytes as the UPB backbone). A complete staging directory exists: `phon/hf_upload_v3_wip_20261129`
  (model, tokenizer, `FRONTEND.json`, `g2p/`, `lexicon/`, `rules/`, `SHA256SUMS`).
- Moving `main` to Mixed23 changes frontend 1 → 2 and the tokenizer for anyone who downloads `main` unpinned (the
  public engine's setup does not pin a revision). RUNBOOK rule: tag the previous commit immutably, upload and verify
  the new tag, pin in code, move `main` last and only after the owner accepts the compatibility break
  (`hf_release.py` implements this order, `rollback-main` is the way back).
- Local document tooling: pandoc and Chrome (HTML → PDF); matplotlib is broken on the Mac, so charts are inline SVG.

Owner decision 12:40: **option A** (Mixed23 as an immutable tag, card promotes it, `main` keeps the 14-language
weights until the engine pins revisions).

**PUBLISHED 2026-12-02 12:55–13:00 (owner GO for all five steps).** Exact refs in
`~/upb-release-20261202/release/RELEASE_MANIFEST.json`:
- `gabrione/pocket-tts-phonemes-multilang`: tag `v1-eu14-s9-15000` = `a76c91dc…` (previous, 14 languages); branch
  `v3` and tag `v3-mixed23-n-14250` = commit `ebb705dbc77a81ec9cc59cdb121852c38ac5ee68` (Mixed23, weights identical
  to `v3-wip`); default branch = `95c7076a…` (card notice only, 14-language weights unchanged). `v2`, `v3-wip`
  untouched.
- `gabrione/pocket-tts-upb` (new, public): tag `v0.1.0` = commit `155e5a7c63ac3bb7872c93f0f35d5dbd0e9bc122`.
- Verified: every file of both tagged revisions downloaded again, 0 hash mismatches; inference smoke repeated with
  anonymous downloads of both tags (`run/release_smoke_published`), WAV produced on CPU, content not scored.
- Report rebuilt with the real links and commits; references 2–11 checked online (titles, authors, identifiers,
  venues). ZIP and PDF stay private. Owner will read and listen later and may ask for corrections.
- Follow-ups: move the default branch to Mixed23 once the engine pins revisions; `pip install pocket-tts` path
  untested; confirm the origin of the pack's reference voices; recogniser check of the 30 pack files.

State at 12:55 before publication (kept for the record):
- Delivery directory on the Mac: `~/upb-release-20261202/` (`README.md` there lists the content).
- Listening pack: `UPB_Research_Listening_Pack.zip` (30 WAV: A 8 languages × Mixed23 / UPB-23; B four minimal
  pairs; C strict-holdout features vs shuffled, ɲ before / after guidance distillation, Tamil limitation), offline
  `index.html` with blind A/B, manifest with per-file level / occupancy / trailing-silence checks, feedback
  templates. Generated on worker B's CPU (`run/release_pack_20261202`, inputs `run/release_pack_in`). Voices:
  synthetic store-demo prompts from the lab voice set (source to confirm before wider sharing). The 30 files were
  not scored by the recogniser.
- Report: `UPB_Research_Report.pdf` (11 pages, draft), source `report/` (`report_body.html`, `build_report.py`,
  `links.json`; PDF through headless Chrome). References are recalled, not checked online.
- UPB repo staged on worker B: `~/fable-upb-staging/release/pocket-tts-upb` (25 files, 18 MB; `encoders/upb-23`
  recommended, `upb-23-seed2`, `upb-7`, `research/strict-holdout-{factorized,shuffled}`, `upb_encoder/`,
  `upb_tts.py`, `g2p_espeak.py`, card, manifest, checksums). Builder `fable-experiments/release_upb/stage_upb.py`.
  Private-pattern and path scans clean.
- Clean-clone smoke (`release_upb/smoke_clean.sh`): public engine clone + upstream pocket-tts at `9c26eb0` + public
  backbone download (`v3-wip`) + staged repo → three WAV on CPU (text, baseline, direct IPA with UPB-7). Return
  code and file sizes checked; content NOT VERIFIED by a recogniser. `pip install pocket-tts` path not tested.
- Mixed23 release staged: `release/mixed23_v3_commit/` (new card, manifest with status `release`, updated
  `SHA256SUMS`); plan = new branch `v3` from commit `56a57cfc`, one commit with those three files, tag
  `v3-mixed23-n-14250`; tag `v1-eu14-s9-15000` at `a76c91dc`; default-branch card gets a notice only.
- Gated script `fable-experiments/release_mixed23/hf_publish.py` (`status`, `plan`, `tag-v1`, `mixed23-release`,
  `upb-create`, `main-card`, `verify`); `status` and `plan` were run (read-only).
- Research encoders copied for the pack: worker B `checkpoints/20261202-research/{G4b-nj-gd-g2,G5-nj-gd-s2-g2}`.
- Not included in the release: guidance-distilled encoders (preliminary), the 21-language model (never published;
  owner has not asked for it).

### Overnight campaign 2026-12-01 → 02 (owner GO 21:30, full autonomy, 8–10 h per worker, handoff by morning)

#### Morning handoff (written 06:30, updated as the remaining jobs end; details in the dated entries below)

All results are free-running generation, scored by the phone recogniser with its real-speech floor; processed voice
prompts unless stated. Two training seeds where stated, otherwise one. Nothing was published; Mixed23, UPB-7, both
UPB-23 seeds and the holdout encoders are untouched (read-only tree, now with the two seed-2 holdout encoders).

1. **Implemented and tested.** Contrastive phonetic guidance for the encoder (`p6_guidance/eval_cpe_contrastive.py`:
   positive / negative / unconditional branches, random-direction and wrong-phoneme controls); selected-rollout
   distillation (`prep_rollout_source.py`, `build_distill_manifests.py`, `jobs/roll_gen.sh`, `roll_distill.sh`);
   guidance distillation in the trainer (`--guide-gamma`, `jobs/gd_distill.sh`); trainer `--init-from`; feature
   version 2 (opt-in); strict holdout data (`mls23strict`, `mls23strict3`); palatal-coverage curriculum data
   (`mls23pal`, `mls23palctl`).
2. **Confirmed (replicated).** Compositional access to held-out ɡ, ɲ, ʒ in 23 languages over two training seeds:
   factorised .79/.80, .59/.59, .88/.86 against shuffled .07/.04, .05/.07, .41/.41 and teacher .78, .72, .89. Strict
   holdout (all variants removed) leaves ɡ unchanged (.844 = .844) and ɲ within noise (.704 → .663): the validity
   limit found on 2026-12-01 did not carry the result. Contrastive guidance repairs the ɲ deficit on two independent
   encoders (.69 → .75 and .53 → .74; teacher .765) with no PER cost; random direction hurts, wrong phoneme does
   nothing.
3. **Did not improve.** Selected-rollout distillation, first recipe: no gain on ɲ, losses on seen phones; the cause
   is recipe drift (replay-only arm is the worst), not the rollouts. Guidance on phones without a deficit (ʒ, ɡ)
   lowers the target rate: guidance is a targeted repair, not a general improvement. Tamil retroflexes with UPB-23:
   no ʈ / t separation, ɳ at teacher level, a small unexplained ɭ shift on a weak probe.
4. **Composed, transferred, acquired.** Composed (access to phones the backbone already produces, reached through
   features): ɡ, ɲ (partial), ʒ. Transferred: nothing new tonight. Genuinely acquired: nothing tonight; Tamil ɭ / ʈ
   remain not acquired. No acquisition experiment (direction C training) was run; only the probe baseline.
5. **Integrable into UPB.** Feature version 2 is retention-neutral (PER .346 vs .345) and removes 1,507 unknown
   symbols; its audible benefit on ç is NOT VERIFIED (readout harness limit). Guidance is usable today as an opt-in,
   per-phone serving option at three branches per frame; internalising it is the open G4 question.
   Update 08:50: guidance distillation (G4b) gives the first internalised gain: ɲ .704 → .796 at γ2 with no
   serving-time cost, PER flat, γ0 control unchanged; one encoder, 98 generations, so promising and not confirmed.
   Replication on the seed-2 encoder and a random-direction control are queued (G5).
6. **Uncertain.** Whether the guidance-distillation gain replicates (G5 queued); whether the strict result
   holds for ʒ and with a strict shuffled control (N3 running; its training set is small and unbalanced); why ɲ is
   partial (B1 queued); the ɭ shift.
7. **Not done tonight.** Direction C training (Tamil adaptation, novel-word and cross-language reuse readouts),
   direction D (re-keying, multi-teacher), velocity-space guidance, wrong-phoneme control on the seed-2 encoder,
   version-aware readout for ç.
   Update 11:15: N3 finished. Strict three-phone holdout (no token of the phones or variants, 2185 rows, one seed):
   ɡ .797, ɲ .633, ʒ .880; strict shuffled .066, .000, .006; teacher .816, .765, .892. Now running: worker A `G5-*`
   (seed-2 replication, γ3, random-direction control; readouts by about 13:00) then `B1-*` (to about 16:30); worker
   B `G1e`, `H1-*` (guidance distillation on the strict encoder, to about 14:30).
8. **Still running at 06:30.** Worker A: `G4b-nj-gd-*` (four arms + two readouts, to about 08:40), then
   `B1-cpe23-pal-*` (two trainings + ɲ readout, to about 12:20). Worker B: `N3-cpe23-strict3-*` (two trainings +
   three readouts, to about 10:30).
9. **Next, by value.** (a) If G4b internalises: repeat on the seed-2 encoder and check ʒ / ɡ preservation, then a
   per-phone deficit list for UPB-23 to target. (b) If not: anchored selected-rollout distillation (hidden-state
   anchor on replay rows). (c) Direction C with the acoustic probe strengthened first. (d) Version-aware readout,
   then ç. (e) Second strict seed only if N3 is ambiguous.

Owner brief: preserve today's assets; no polished reports / packs tonight; directions A contrastive guidance +
internalisation, B encoder composition (why ɡ full and ɲ partial, feature coverage, curricula, diversity), C genuine
acoustic acquisition (novel words, unseen speakers, cross-language reuse), D re-keying / multi-teacher, E data quality
(processed prompts everywhere). Keep ACCESS vs ACQUISITION explicit. Morning handoff: implemented / improved / not /
composed-transferred-acquired / integrable / uncertain / still running / next.

Workers: A current `upb-queue-dgx1-next` (to 01:06) then `upb-queue-dgx1-night` (12 h, starts when the previous one
exits); B `upb-queue-dgx2` (to 03:36) then `upb-queue-dgx2-night` (12 h). Watcher `watch3.sh` fires on ids containing
`eval`. Queue helpers in the session scratchpad (`mk.py`, `qadd.py`, `qins.py`); job scripts in
`~/fable-upb-staging/jobs/`; new code `fable-experiments/p6_guidance/`. Frozen assets:
`~/fable-upb-staging/checkpoints/20261201/` (read-only). Processed-prompt data on both workers:
`data/mls23prompt/{proc,raw,prompts}`.

Queue A (in order): `C3-cpe23-multi-eval-zh` → `N1-cpe23-multi-eval-nj-procprompt` (ɲ readout, processed prompts) →
`G1-cpe23-contrast-eval-nj` (contrastive guidance pos ɲ / neg n on the holdout encoder, γ 1/3/6, random-direction
control γ 3/6, 7 languages, 56 items × 2 seeds; `p6_guidance/eval_cpe_contrastive.py`, CPU smoke OK) →
`N1-cpe23-multi-eval-g-procprompt`.
Queue B: seed-2 triple holdout chain (factorised → shuffled → ɡ, ɲ, ʒ readouts), ends about 01:45.

**G2 queued on A (21:39), after the four jobs above:** `G2-nj-rollouts` (`jobs/roll_gen.sh`: 464 training-split
rows with ɲ and without ɡ/ʒ, `data/roll_src_ɲ/` with processed prompts; conditions `enc` and `enc_g3`, 2 seeds,
scored per record) → `G2-nj-distill-{selected,guided,random,replay}` (`jobs/roll_distill.sh`: encoder continued from
`C3-cpe23-multi-factorized` with `--init-from` (trainer patched on both workers, backup `.pre_initfrom.bak`), flow 1.0
+ EOS 0.1 only, no teacher distillation, 800 steps, lr 3e-4, 600 replay rows without ɡ ɲ ʒ; selected = recogniser heard
ɲ, not capped, error ≤ .6; guided = selected from γ3 rollouts; random = same count regardless of outcome; replay = no
rollouts) → `G2-nj-distill-eval-nj` (five encoders + teacher, no guidance, processed prompts, `--probe`) →
`G2-nj-distill-eval-g`. Expected end about 03:40. Read with `rd3.py` (scratchpad) on `<run>/cpe/`. CPU checks done:
guidance smoke (γ0 = plain encoder length, relative push .11–.13 at γ3), trainer dry-run with `--init-from`.
Caveat to state in results: this internalises ACCESS to a phone the backbone already has (self-distillation), it
is not acquisition; flow-only gradient is small (norm .04 at step 1).

**Holdout validity limit (found 21:50) and strict rerun.** `apply_compositional_holdout` matches whole segments, so
ɡ͡b (yo 276), ɡʲ (16), ɡʰ (10), ɡː (2), ɲʲ (pl 25), d͡ʒ (753) stayed in the 23-language triple-holdout training set;
in `mls7d`: ɲʲ pl 317, ɡʲ pl 22, ɡː it 11, d͡ʒ 356. All "never seen" results of today mean "plain segment never
seen". Strict set `data/mls23strict/train.jsonl` on A (rows with characters ɡ / g / ɲ removed, 2935 rows before the
trainer's own ʒ filter). Queue A now: zh → `N1-…-nj-procprompt` → `G1-…-contrast-eval-nj` →
`N2-cpe23-strict-factorized` (6000 steps) → `N2-cpe23-strict-eval-g` (segment-level vs strict vs shuffled, processed
prompts; replaces the dropped `N1-…-g-procprompt`) → `N2-cpe23-strict-eval-nj` → the G2 chain. Expected end ≈ 05:45.
Worker B's seed-2 replication has the same limit (kept as requested: it replicates the segment-level result).
Feature-table facts for the ɲ question (kept rows): palatal place occurs 4078× as approximant (j), 728 stop,
361 fricative, 250 lateral, 25 nasal (ɲʲ); velar is dense in stops (9179), fricatives, nasals. Hypothesis B1: palatal
place is learned almost only in approximant context.
Feature bug: `_parse_segment` applies NFD, which splits ç into c + cedilla → "c + unknown" (this is the ç coverage
gap). Fix planned as opt-in `feature_version 2` (ç, ᵻ, ᵑ/ᶢ as prefix modifiers), old checkpoints unaffected.

**ʒ readout, 23-language triple holdout, seed 1 (worker A `runs/C3-cpe23-multi-eval-zh-2*/cpe/`, 11 usable
languages, 166 generations):** teacher .886, factorised .880, shuffled .410. The shuffled value comes from languages
whose target position is inside d͡ʒ (never held out): en 1.00, it .94, yo .81, ha .75, tr .56. Where ʒ is a plain
fricative — cs, fr, pl, pt, ru, rw — factorised .81–1.00 vs shuffled .00–.06. Seen role .91 / .88 / .90.

**Queue B after the seed-2 chain (queued 21:50):** `C1-ta-upb23-probe-eval` (`jobs/ta_probe.sh`: frozen bundles
UPB-23 seed 1/2 and UPB-7 on Tamil, pairs ɭ/l, ɳ/n, ʈ/t, acoustic probe per pair; ɭ is absent from the backbone, ɳ ʈ ɖ
exist through Hindi → composition into a missing phone vs cross-language access) → `F1-cpe23-featv2-factorized`
(`FEATV=2`, same data and seed as UPB-23 seed 1; feature version 2 is opt-in in `neon_cpe/phonetics.py`, backups
`.pre_featv2.bak`, regression: 685,497 segments identical under version 1, 1,507 unknown → 0 under version 2) →
`F1-cpe23-featv2-eval-c` (ç readout) → `F1-cpe23-featv2-eval-retention`. Expected end ≈ 05:00. `cpe_eval2.sh` now
accepts `NAME=/absolute/encoder/dir`. Next for B (design after C1): Tamil adaptation through the encoder (flow-only
on real Tamil, frozen backbone vs thawed lower layers), novel-word and cross-language reuse readouts.

Baseline for C1 (CPU, existing `C2-ta-probe-ll` audio, probe AUC .75 on held-out real speech): p(ɭ) real ɭ .60
[.54,.65], real l .42; teacher .50 [.46,.54]; 7-language encoders (no Hindi, so no retroflex evidence) full7 .51
[.47,.55], multi .54 [.50,.57]; twin l .40–.44 → no retroflex lateral from the 7-language encoders. The probe
pipeline works on encoder results.

**ɲ with processed prompts (A `runs/N1-cpe23-multi-eval-nj-procprompt-*/cpe/`, same 98 generations, 22:18):** teacher
.765 (original prompts .724), factorised .704 (.592), shuffled .051; n heard instead .09 / .15 / .01; seen role
.92 / .89 / .89. Half of the ɲ gap was prompt quality: .13 → .06. Per language factorised/teacher: es .88/.94,
sw .83/1.00, sn .83/.75, cs .69/.75, lg .69/1.00, pl .69/.56, rw .44/.50. This is the baseline for G1 / G2
(segment-level holdout, ɲʲ present in Polish training rows).

**Incident 22:20–22:50, worker A near-OOM (owner killed the process).** `G1-cpe23-contrast-eval-nj` filled unified
memory and swap: `p6_guidance/eval_cpe_contrastive.py` sampled without `no_grad`, so the 3-branch loop kept a graph
per frame (the one-item CPU smoke did not show it). Fix: `torch.set_grad_enabled(False)` and
`torch.cuda.set_per_process_memory_fraction(0.3)`; CPU retest peak RSS 3.5 GB for 12 generations. No result lost; the
queue went on to `N2-cpe23-strict-factorized` (started 22:50). Rerun queued as `G1b-cpe23-contrast-eval-nj` right
after the strict training; `G2-nj-rollouts` uses the same fixed script. Rule for new GPU scripts: gradients off
and a memory-fraction cap before any queue launch.

**Seed 2, 23-language triple holdout, ɡ readout (00:10, worker B `runs/C3-cpe23-multi-seed2-eval-g-20261201T233445Z/cpe/`,
original prompts, segment-level holdout):** 14 usable languages, 212 generations. Teacher .778, factorised .802,
shuffled .038 (seed 1: .778 / .792 / .071). Seen control .84 / .83 / .83. Per language factorised vs teacher: cs .60/.80
and sw .69/.75 below; et .56/.38 and sn .88/.69 above; ru shuffled .38 (ɡʲ left in training). ɡ replicates across two
seeds. Both seed-2 encoders are preserved read-only under `checkpoints/20261201/holdout/` on both workers (hashes
match; `MANIFEST.json` not yet regenerated).

**G1b contrastive guidance on held-out ɲ (00:33, worker A `runs/G1b-cpe23-contrast-eval-nj-20261202T002016Z/cpe/`,
seed-1 23-language factorised encoder, processed prompts, negative branch = same text with n; 7 languages, 98
generations per condition = 7 items × 2 generation seeds per language; exploratory).** Target heard / neighbour n heard instead / PER:
teacher .765 / .092 / .309; encoder .694 / .173 / .301; γ1 .745 / .082 / .305; γ3 .745 / .051 / .319; γ6 .561 / .102 /
.318; random direction γ3 .582 / .235 / .305; random γ6 .408 / .296 / .322. Reading: the phoneme-specific direction
gives a small gain in target rate (+.05, about one standard error) and a clearer drop in n substitutions (17 → 5 of
98); a norm-matched random direction hurts, so the effect is direction-specific; γ6 over-drives. Per language γ3
helps es, lg, pl, sw, not cs, rw, sn. No memory problem (run took 13 min). Still missing: wrong-phoneme control,
second generation seed, velocity-space variant. G2 rollouts use γ3 as planned.

**Seed 2, ɲ readout (00:51, worker B `runs/C3-cpe23-multi-seed2-eval-nj-20261202T001636Z/cpe/`, original prompts):**
7 usable languages, 98 generations. Teacher .724, factorised .592, shuffled .071 (seed 1: .724 / .592 / .051); n
heard instead .10 / .27 / .01; seen control .86 / .84 / .86. Polish shuffled .44 (ɲʲ left in training). The partial ɲ
result replicates exactly: composition reaches ɲ but stays about .13 below the teacher with original prompts.

**Seed 2, ʒ readout (01:26, worker B `runs/C3-cpe23-multi-seed2-eval-zh-20261202T005126Z/cpe/`):** 11 usable
languages, 166 generations. Teacher .886, factorised .855, shuffled .410 (seed 1: .886 / .880 / .410). Shuffled is
high only where the target sits inside d͡ʒ (en 1.00, ha .94, it .94, yo .94, tr .44); plain-ʒ languages shuffled .00.
tr factorised .56 vs teacher .88 is the one weak cell. All three held-out phones now replicate over two training
seeds (segment-level holdout).

**Strict holdout, ɡ readout (01:25, worker A `runs/N2-cpe23-strict-eval-g-20261202T003323Z/cpe/`, processed
prompts, one strict training seed, no strict shuffled control yet):** teacher .816, segment-level factorised .844,
strict factorised .844, shuffled (segment-level) .071; seen control .88 / .87 / .89 / .89. Removing every row with any
ɡ variant (ɡ͡b, ɡʲ, ɡʰ, ɡː) does not lower the held-out ɡ rate, so for ɡ the validity limit did not carry the
result. Strict data did not remove d͡ʒ, so ʒ still needs its own strict run. Strict ɲ readout running.

**Queued on worker B at 01:35 (before F1):** `G1c-cpe23s2-contrast-eval-nj` (G1b on the independent seed-2 encoder,
γ 1 and 3, random γ 3) and `G1d-cpe23-contrast-wrongphone-nj` (seed-1 encoder, γ 3, negative branch m instead of n).

**Strict holdout, ɲ readout (01:58, worker A `runs/N2-cpe23-strict-eval-nj-20261202T012516Z/cpe/`, processed
prompts):** teacher .765, segment-level factorised .704, strict .663 (98 generations, 7 languages; difference of 4
generations, inside noise); n instead .09 / .15 / .13; seen control .92 / .89 / .91. cs drops .69 → .44, es and sw rise
to 1.00. ɲ stays partial under the strict holdout and far above the shuffled level (.05). Both validity checks done
for ɡ and ɲ: the modified variants left in training did not carry the result. Strict shuffled arm and strict ʒ still
missing.

**C1 Tamil probe with UPB-23, first pair ɭ / l (02:00, worker B `runs/C1-ta-upb23-probe-eval-20261202T012649Z/ll/`;
nn and tt pairs still running).** Acoustic probe, AUC on held-out real speakers .75 (weak instrument). Mean p(ɭ)
[95 % CI]: real ɭ .60 [.54, .65]; real l .42; teacher on ɭ .50 [.46, .54], on l .40; UPB-7 on ɭ .51, on l .44;
UPB-23 seed 1 on ɭ .56 [.52, .59], on l .44; seed 2 on ɭ .56 [.52, .59], on l .43. Share above .5 on ɭ: real .75,
teacher .42, UPB-7 .47, UPB-23 .67 / .64. Reading (HYPOTHESIS, probe only): the 23-language encoders move Tamil ɭ
toward the real retroflex lateral, both seeds alike, where the teacher and the 7-language encoder do not. Candidate
explanation: retroflex place (learned from Hindi ʈ ɖ ɳ) composed with lateral manner, a combination absent from
Mixed23. Part of the shift is global (l also rises .40 → .44); the ɭ − l separation is teacher .10, UPB-23 .11–.12,
real .18. Needs: listening, a shuffled-feature encoder through the same probe, a stronger probe.

**C1 Tamil probe, remaining pairs (02:41).** ɳ / n (probe AUC .70): real ɳ .54, real n .42; on ɳ teacher .53,
UPB-7 .51, UPB-23 .56 / .53; on n all .45–.46. No system differs from another; all sit at the real-ɳ level on this
weak probe. ʈ / t (AUC .77): real ʈ .59, real t .45; on ʈ teacher .51, UPB-7 .53, UPB-23 .52 / .52; on t .49–.51.
No system separates ʈ from t in Tamil, although Mixed23 has ʈ from Hindi. This weakens the composition reading of
the ɭ shift: if retroflex place were being composed, the stop should be the easiest case. The ɭ shift stays a
two-seed observation without an explanation; treat Tamil retroflexes as NOT acquired and not shown composed.

**G2 rollouts (02:32, worker A `runs/G2-nj-rollouts-20261202T015842Z/`):** pool 928 unguided rollouts (464 source
rows × 2 seeds), recogniser hears ɲ in .59; 549 selected (cs 148, es 133, sw 55, sn 39, it 34, xh 28, pl 28, lg 25,
rw 16, am 13, zu 13, pt 7, fr 5, et 4, nl 1); random arm success rate .59; replay 600 rows. Distillation arms
running (selected → guided → random → replay), then the ɲ and ɡ readouts.

**Queued on worker B at 02:50 (after F1): strict three-phone holdout `N3-cpe23-strict3-*`.** Data
`data/mls23strict3` (worker B): every training row with any ɡ, g, ɲ or ʒ character removed, so d͡ʒ is gone too;
2185 of 8718 rows remain and the set is unbalanced (pl 7, pt 20, xh 28, zu 29, am 39 rows; nl 391). Chain: factorised
→ shuffled → readouts ʒ, ɡ, ɲ (processed prompts; arms segment-level factorised, strict3, strict3 shuffled). It
closes the two missing controls (strict shuffled; strict ʒ). Caveat: a drop here could be data volume, not the
holdout; a held result is the informative outcome. Expected end about 10:15.

**G1c guidance on the independent seed-2 encoder (02:50, worker B
`runs/G1c-cpe23s2-contrast-eval-nj-20261202T024129Z/cpe/`, same items and prompts as G1b):** ɲ heard / n instead:
teacher .765 / .092; encoder .531 / .255; γ1 .653 / .194; γ3 .735 / .071; random γ3 .500 / .286; PER .302 → .303.
The effect replicates and is larger where the encoder is weaker (+.20; cs .31 → .75, rw .25 → .62, es .75 → 1.00;
pl unchanged). Over both encoders: unguided .61 → γ3 .74, random .54, teacher .765. Guidance at γ3 brings a
held-out phone to about the teacher level with no PER cost; the random direction does not. Status: replicated on two
encoders, one phone. Cost: three branches per frame at serving time, which is why internalisation (G2) matters.

**Queued on worker A at 02:58 (after G2):** `G3-cpe23-contrast-eval-zh` (ʒ, negative ʃ) and
`G3-cpe23-contrast-eval-g` (ɡ, negative k): generality across phones and a no-harm check where the encoder is
already at teacher level. Distillation arms take 13 min each, so G2 ends about 04:45, not 06:15.

**G1d wrong-phoneme control (02:56, worker B `runs/G1d-cpe23-contrast-wrongphone-nj-20261202T025052Z/cpe/`, seed-1
encoder, γ3, negative branch m):** ɲ heard .694 → .694 (with negative n on the same encoder: .745); PER .301 → .314.
A contrast with an unrelated phone gives no gain. Guidance controls so far: random direction hurts, wrong phoneme
does nothing, the confusable neighbour helps. Still to do: the same control on the seed-2 encoder, where the effect
is larger.

**G2 selected-rollout distillation, first recipe: NOT internalised (04:26, worker A
`runs/G2-nj-distill-eval-nj-20261202T032546Z/cpe/`; flow + EOS loss only, LR 3e-4, 800 steps, from the seed-1
encoder; processed prompts, 98 held-out generations, 312 seen).** ɲ heard / n instead / PER, then seen-phone rate /
PER: teacher .765 / .092 / .309, .920 / .328; base encoder .704 / .153 / .299, .885 / .338; selected .663 / .112 /
.330, .865 / .358; guided-selected .724 / .071 / .325, .862 / .347; random .673 / .112 / .321, .849 / .354;
replay only .622 / .184 / .391, .776 / .403. Reading: no arm raises the ɲ rate beyond noise; every arm loses on seen
phones and PER, and replay-only (no ɲ rows at all) loses most. So the fine-tuning recipe itself drifts: flow-only
training without the hidden-state anchor degrades the encoder, and that masks any selection effect. The only
positive hint is fewer n substitutions in the guided arm (.153 → .071). Also: guidance raised the rollout success
rate on the 464 source rows only from .59 to .62, so "guided-selected" and "selected" data differ little.
Decision: do not repeat this recipe. New hypothesis below (G4).

G2 preservation readout (05:12, `runs/G2-nj-distill-eval-g-20261202T042632Z/cpe/`): held-out ɡ stays .83 in every arm
(base .828, selected .836, guided .828, replay .828; teacher .789), but seen phones drop (base .881, selected .862,
guided .824, replay .767) and PER rises (.330 → .362 / .352 / .393). Same picture: recipe drift, worst without
rollouts.

**G3 guidance on held-out ʒ, negative ʃ (05:29, worker A `runs/G3-cpe23-contrast-eval-zh-20261202T051244Z/cpe/`,
seed-1 encoder, 11 languages, 166 generations):** ʒ heard: teacher .892, encoder .928, γ1 .898, γ3 .837, random γ3
.910; PER flat (.334 / .333 / .329 / .334). Where the encoder is already at or above the teacher, guidance lowers the
target rate (cs .81 → .50, ru 1.00 → .75, pl .88 → .69) and does so more than a random direction. Boundary found:
contrastive guidance repairs a deficit (ɲ), it is not a general improvement and must be targeted by phone. This
also bounds what G4 can gain and argues against any global use.

**G4 guidance distillation (implemented 05:10, queued on worker A after G3).** `train_cpe_distill.py` gained
opt-in `--guide-gamma G --guide-pair POS,NEG --w-guide W` (backup `.pre_guidedistill.bak`, both workers): the frozen
initial encoder gives, teacher-forced on each row, z0(text) and z0(text with POS → NEG); the student's z is
regressed on z0 + G (z0 − z0neg). Rows without the phone get target z0, which is exactly the anchor G2 lacked. No
recogniser in the loop, no selection, no extra branch at serving time. Job `jobs/gd_distill.sh`; data = G2's
unselected rollouts + replay (1149 rows); flow and EOS weights 0, guide weight 1000 (guide MSE is ~1e-4 at start
against flow .37), LR 3e-4, 800 steps. Arms: `G4-nj-gd-g0` (γ 0: procedure drift only), `g1`, `g2`, `wrong2`
(γ 2 with pair ɲ,m), then `G4-nj-gd-eval-nj` and `-eval-g` (free-running, no guidance at inference). Note: at
sampling the contrast is added after CFG, so a distilled γ acts multiplied by the CFG scale. CPU smoke passed (4
steps, peak RSS 10 GB). Harness bug caught by that smoke and fixed before any queued run: a local `import copy`
shadowed the module import.

G4 first launch FAILED at start (05:51–05:55, all four arms, about one minute each): with flow and EOS weights 0 the
trainer's gradient-contract check (which runs without the guide term) saw a zero encoder gradient. My error: the CPU
smoke had used the default flow weight, not the queued configuration. Fix: flow weight .01 (negligible against the
guide term, enough for the check); exact queued configuration smoked on CPU; requeued as `G4b-nj-gd-{g0,g1,g2,wrong2}`
and `G4b-nj-gd-eval-{nj,g}`. Rule: smoke the exact queued configuration. `G4-nj-gd-eval-nj` (already running with
no arms) is left to end; `G4-nj-gd-eval-g` dropped.

**G3 guidance on held-out ɡ, negative k (05:50, `runs/G3-cpe23-contrast-eval-g-*/cpe/`, 14 languages, 212
generations):** ɡ heard: teacher .816, encoder .849, γ1 .830, γ3 .778, random γ3 .797; PER flat. Same boundary as
ʒ: no deficit, so guidance only costs, and here no more than a random direction does.

**G4b guidance distillation, ɲ readout: first positive internalisation (08:47, worker A
`runs/G4b-nj-gd-eval-nj-*/cpe/`; seed-1 encoder, 800 steps, no guidance at inference; 98 held-out generations, 312
seen; exploratory, one encoder, one run per arm).** ɲ heard / n instead / PER, then seen-phone rate / PER: teacher
.765 / .092 / .309, .920 / .328; base .704 / .153 / .299, .885 / .338; γ0 .704 / .163 / .296, .865 / .335; γ1 .724 /
.122 / .305, .907 / .333; γ2 .796 / .061 / .307, .856 / .337; wrong pair (ɲ,m) γ2 .776 / .061 / .298, .891 / .328.
Reading: (1) γ0 reproduces the base, so the procedure itself does not drift (unlike G2); (2) the ɲ rate rises
monotonically with γ and at γ2 reaches the teacher level with n substitutions cut from .15 to .06 and PER flat;
(3) the (ɲ,m) pair works about as well as (ɲ,n). In distillation "wrong pair" is not a null control: m is also a
nasal, so z(ɲ) − z(m) still contains the palatal-place direction. The honest claim is "extrapolating ɲ away from
another nasal sharpens it", not "the n contrast specifically". Gain is +.09 on 98 generations (about two standard
errors): promising, not confirmed. Seen-phone rate moves within ±.03 without a pattern.

G4b preservation readout (09:44, `runs/G4b-nj-gd-eval-g-20261202T084758Z/cpe/`, 128 held-out ɡ generations, 210
seen): held-out ɡ base .828, γ0 .828, γ1 .797, γ2 .828, wrong pair .859 (teacher .789); seen-phone rate .881 / .876 /
.890 / .852 / .890; PER on seen .330 / .330 / .335 / .341 / .326. The other held-out phone is untouched. γ2 shows
the same −.03 on seen phones as in the ɲ readout (.856 vs .885): two readouts agree, so treat a small cost on seen
phones at γ2 as possible, not as noise, until G5 says otherwise.

**G5 (queued on worker A at 08:55, before B1):** `G5-nj-gd-s2-g0`, `-s2-g2` (independent seed-2 encoder, base .53),
`-s1-g3` (dose), `-s1-rand2` (new `--guide-random`: random direction of the same per-frame norm; backup
`.pre_guiderandom.bak`, CPU smoke passed), then `G5-nj-gd-s2-eval-nj` and `G5-nj-gd-s1-eval-nj`. Successor worker
`upb-queue-dgx1-day` (8 h) takes over when the night worker exits (about 13:25). Arms take 21 min each.

**N3 strict three-phone holdout, ʒ readout (09:30, worker B `runs/N3-cpe23-strict3-eval-zh-20261202T084716Z/cpe/`;
trained on 2185 rows with no ɡ / g / ɲ / ʒ character at all; 11 languages, 166 generations; one training seed).**
ʒ heard: teacher .892, segment-level factorised .922, strict factorised .880, strict shuffled .006; seen control
.910 / .923 / .914 / .905; PER .327 / .329 / .331 / .376. With d͡ʒ removed from training the shuffled control falls
to zero in every language, including those where it was .94–1.00 before (en .06, it, ha, yo, tr .00), while the
factorised encoder keeps ʒ at the teacher level in the same languages (en .94, it .88, ha .75, yo 1.00). This is
the cleanest composition result so far: no token of the phone or of any variant in training, a quarter of the
data, matched control at zero.

**N3 strict three-phone holdout, ɡ readout (10:22, `runs/N3-cpe23-strict3-eval-g-20261202T093029Z/cpe/`, 14
languages, 212 generations):** teacher .816, segment-level factorised .844, strict factorised .797, strict shuffled
.066 (k heard instead .236); seen control .879 / .867 / .856 / .879. Strict factorised is 10 generations below the
segment-level encoder (cs, lg, pt lower), at the teacher level, on a quarter of the data. The strict shuffled
control is now in place for ɡ as well.

**N3 strict three-phone holdout, ɲ readout (11:06, `runs/N3-cpe23-strict3-eval-nj-*/cpe/`, 7 languages, 98
generations):** teacher .765, segment-level factorised .704, strict factorised .633, strict shuffled .000 (pl now
.00); n instead .09 / .15 / .18 / .10; seen control .920 / .885 / .897 / .913. cs is the weak cell (.38 vs .69).
Strict summary, one training seed, 2185 rows: ɡ .797, ɲ .633, ʒ .880 against strict shuffled .066, .000, .006 and
teacher .816, .765, .892. The composition claim now rests on a holdout with no token of the phones or of any
variant, with a matched control at zero.

**Queued on worker B at 11:15 (its queue was empty):** `G1e-cpe23s2-contrast-wrongphone-nj` (inference-guidance
wrong-phoneme control on the seed-2 encoder), then `H1-*`: guidance distillation on a third independent encoder,
the strict three-phone one (base ɲ .633): rollouts → manifests (`jobs/gd_manifest.sh`, replay from `mls23strict3`)
→ γ0 and γ2 → ɲ readout and ʒ / seen preservation readout. Caveat: rollout texts are filtered by exact segment, so
texts with ɡ variants can appear as teacher-forcing context (model audio only, no real audio of them). Expected end
about 14:30.

**G1e wrong-phoneme inference guidance on the seed-2 encoder (11:13, worker B `runs/G1e-*/cpe/`, γ3, negative m):**
ɲ heard .531 → .653 (with negative n on the same encoder: .735); PER .302 → .309. Here the (ɲ,m) contrast gives
about 60 % of the (ɲ,n) gain, where on the seed-1 encoder it gave none (.694 → .694). Correction to the earlier
reading "wrong phoneme does nothing": a contrast with another nasal carries part of the useful direction (as in
the G4b distillation); the confusable neighbour is the stronger contrast, the random direction is the null control.

**G5 guidance distillation on the seed-2 encoder, ɲ readout (11:53, worker A
`runs/G5-nj-gd-s2-eval-nj-20261202T111019Z/cpe/`, 98 held-out generations, 312 seen):** ɲ heard / n instead / PER:
teacher .765 / .092 / .309; base .541 / .255 / .301; γ0 .633 / .194 / .293; γ2 .704 / .071 / .306. Seen-phone rate
.920 / .888 / .891 / .875, PER on seen .328 / .329 / .334 / .330. The internalised gain replicates on an independent
encoder: +.16 over the base (about three standard errors), n substitutions .26 → .07, no PER or seen-phone cost.
New here: γ0 alone gives +.09 (on seed 1 it gave 0), so on this encoder part of the gain may come from the
procedure (self-distillation on rollouts with language dropout) and not from the contrast; γ2 over γ0 is +.07.
Two encoders: base → γ2 = .704 → .796 and .541 → .704. Per language the gain is where the base was weak (cs .31 →
.62, rw .31 → .62, sn .58 → .75); sw is unstable across arms (.67 / 1.00 / .67, 6 generations).

**G5 guidance distillation, seed-1 encoder: dose and random-direction control (12:46, worker A
`runs/G5-nj-gd-s1-eval-nj-20261202T115333Z/cpe/`, 98 held-out generations, 312 seen):** ɲ heard / n instead: base
.704 / .153; γ2 .796 / .061 (same encoder as G4b, same result); γ3 .735 / .071; random direction γ2 .673 / .194;
teacher .765 / .092. Seen-phone rate .885 / .856 / .885 / .885. The random direction of equal norm gives no gain and
no drop in n substitutions, so the internalised gain is specific to the phonetic contrast. γ3 is below γ2 (6
generations): no benefit from pushing harder. The −.03 on seen phones appears at γ2 only, not at γ3 or random, which
argues for noise rather than a cost; still not settled.

**H1 guidance distillation on the third independent encoder, the strict three-phone one (13:14, worker B
`runs/H1-nj-gd-strict3-eval-nj-*/cpe/`, 98 held-out generations, 312 seen):** ɲ heard / n instead / PER: teacher
.765 / .092 / .309; base .633 / .184 / .289; γ0 .653 / .163 / .306; γ2 .786 / .071 / .298. Seen-phone rate .920 /
.897 / .901 / .904. Third replication: +.15 over the base, +.13 over the procedure-only arm, at the teacher level, no
cost on seen phones. Three encoders, base → γ2: .704 → .796, .541 → .704, .633 → .786; γ0: .704, .633, .653; random
direction (one encoder) .673. Status: the internalised ɲ repair is replicated on three independently trained
encoders with a procedure-only control on each and a random-direction control on one. Still one phone, 98
generations per cell, recogniser-scored only. Preservation readout for this encoder (13:59,
`runs/H1-nj-gd-strict3-eval-zh-*/cpe/`, 166 held-out ʒ generations, 222 seen): the other strictly held-out phone
ʒ base .880, γ0 .910, γ2 .886 (teacher .892); seen-phone rate .914 / .910 / .928; PER on seen .305 / .303 / .289.
No cost anywhere on this encoder; the −.03 on seen phones seen with the seed-1 encoder does not recur.
`K1-neon-exp3a-velocity-cfg-eval` started on worker B at 13:59.

**K1 velocity-space guidance pilot (Neon exp3a, 14:09, worker B `runs/K1-neon-exp3a-velocity-cfg-eval-*/`; Mixed23
with its own tokenizer, 8 cases of 4 contrasts, 2 English voices, 2 seeds, 21 arms, 672 generations; measured by
the package's own acoustic cue heuristics, 16 pairs per arm, not by the calibrated recogniser):** no arm shows a
credible gain in the contrast cue over stock (every 95 % interval includes 0). Guidance on the flow velocity
instead of the hidden state changes the audio more (mel cosine to stock .83–.88 against .94), lengthens outputs by
about 0.3 s and does not strengthen the contrast; contrastive γ ±0.75 / 1.25 is indistinguishable from the
random direction in both placements; more flow steps (2, 4) do not help; EOS from the raw positive branch raises
the length-limit rate (up to .16). Status: first measurement of this idea; no evidence of benefit; weak
instrument and small sample, so "not supported", not "refuted". Not pursued further for now.

**Queued on worker B at 14:11:** `N4-cpe23-strict3s2-*` (second training seed, 20261202, of the strict
three-phone holdout: factorised, shuffled, readouts ʒ / ɡ / ɲ; turns the strict result from one seed to two).
Successor worker `upb-queue-dgx2-day` started. Expected end about 19:00.

**B1 palatal-coverage curriculum: NEGATIVE (16:27, worker A `runs/B1-cpe23-pal-eval-nj-*/cpe/`, 98 held-out
generations, 312 seen, one training seed per arm).** ɲ heard / n instead: teacher .765 / .092; base .704 / .153;
palatal curriculum .571 / .276; size-matched random control .684 / .163. Seen-phone rate .885 / .901 / .901. Repeating
the rows with palatal stops, fricatives and laterals makes held-out ɲ worse (−.13, mostly more n substitutions; cs
.69 → .38), while the same amount of random extra rows changes nothing. The hypothesis "ɲ is partial because
palatal place is seen almost only with approximants" is not supported in this form; more palatal non-nasals seem
to bind palatal place to non-nasal manners. Not repeated. ɲ is better addressed by guidance distillation.

**D1 first readout, ʎ (16:57, `runs/D1-upb23-deficit-eval-lj-20261202T163131Z/cpe/`):** NOT INFORMATIVE. Only
Italian is usable (14 items) and the teacher itself is heard as ʎ in .21 of them (seeds .00 / .07); the recogniser
does not hear ʎ reliably, so no deficit can be claimed. Seen-phone rate .82 / .82 / .86.

**D1 x readout (18:01):** no deficit (teacher .803, UPB-23 .833 / .803; 5 usable languages, 66 items). With ʎ not
measurable and ŋ without deficit, the scan has found no guidance-distillation target yet (r, θ, ɣ pending).

**N4 strict holdout, second training seed, ʒ (18:01, worker B `runs/N4-cpe23-strict3s2-eval-zh-20261202T171738Z/cpe/`, 166
held-out generations, 11 usable languages):** teacher .892; strict factorised seed 2 .861 (seed 1 .880); strict shuffled
seed 2 .078 (seed 1 .006); segment-level factorised .922. Replicates for ʒ. ɡ and ɲ readouts pending.

**D1 r (18:27) and θ (18:52):** r no deficit (teacher .811, UPB-23 .792 / .849, 7 usable languages, 106 items). θ: only
English usable, 12 items: teacher 1.00, UPB-23 .917 / .833; too few items to call a deficit (weak candidate). ɣ pending.

**N4 strict holdout, second seed, ɡ (18:53, 212 held-out generations, 14 usable languages):** teacher .816; strict
factorised seed 2 .807 (seed 1 .797); strict shuffled seed 2 .066 (seed 1 .066). Replicates. ɲ pending.

**D1 ɣ (19:16) and scan summary:** ɣ only Spanish usable, 16 items: teacher 1.00, UPB-23 .938 / .875. Scan of six phones
on the full UPB-23 encoders: no clear deficit (ŋ, x, r at the teacher's level; ʎ not measurable; θ and ɣ slightly
below on 12–16 items in one language each). No new guidance-distillation target from this scan; ɲ on held-out
encoders remains the only repaired phone. Listening-derived candidates (initial m / r, Swahili ɟ) are the better leads.

**N4 strict holdout, second seed, ɲ (19:37, 98 held-out generations, 7 usable languages) and N4 summary:** teacher .765;
strict factorised seed 2 .449 (seed 1 .633), n instead .265; strict shuffled .000 (seed 1 .000); segment-level
factorised .704. By language (seed 2): cs .06, rw .19, lg .44, sn .50, pl .62, es .75, sw .83. STRICT HOLDOUT OVER TWO
SEEDS: ɡ .797 / .807 (teacher .816), ʒ .880 / .861 (teacher .892), ɲ .633 / .449 (teacher .765); shuffled control ɡ
.066 / .066, ʒ .006 / .078, ɲ .000 / .000. Reading: composition of ɡ and ʒ replicates at the teacher's level; ɲ is
reached only partly and its level depends on the training seed (still far above the control). The public UPB card
reports the one-seed strict numbers (ɲ .63): a future card update should give both seeds; no public change without GO.
L1 training started on worker B at 19:37.

**L1 RESULT, unseen-language transfer (21:55, worker B `runs/L1-cpe18-lolo5-eval-*/cpe/`, 60 generations per language and
system, processed prompts, one training seed):** PER on the five languages the encoder never saw (null language id):
es .132, pl .420, sn .317, ko .623, yo .386, all five .376; UPB-23 seed 1, which saw them: .117 / .412 / .330 / .668 / .445,
all .394; teacher .112 / .415 / .332 / .672 / .465, all .399. Length-limit rate .003 / .010 / .053. Reading: an encoder trained
on 18 languages drives five unseen languages at the level of the encoder that was trained on them (slightly worse on
Spanish, not worse elsewhere). PRELIMINARY: one seed; the shuffled control and a second seed are running on worker A
(L2); ko and yo are below the recogniser's validity floor, so es / pl / sn carry the claim. This is ACCESS to languages
the backbone knows through a language-agnostic interface, not acquisition.

**L2 RESULT, second seed and shuffled-feature control (2026-12-02 22:47, worker A `runs/L2-cpe18-lolo5-eval-20261202T221819Z/`, same
items and prompts):** PER seed 2 / shuffled control / UPB-23 / teacher: es .180 / .115 / .117 / .112, pl .428 / .422 /
.412 / .415, sn .309 / .323 / .331 / .332, ko .612 / .623 / .669 / .669, yo .396 / .593 / .445 / .465; all five .362 / .395 /
.367 / .371. Paired deltas against the teacher with 95 % intervals: seed 2 es +.066 [+.027, +.113], pl +.010 [−.009, +.033],
sn −.003 [−.041, +.047]; shuffled es +.003, pl +.009, sn −.011 (all intervals include 0). Reading, which CORRECTS the L1
interpretation: (1) REPLICATED on two seeds: an encoder that never saw pl / sn reaches the teacher level; Spanish is
worse and seed-dependent (.132, .180 vs .112). (2) The shuffled-feature control does the same on the three valid
languages (and is better on Spanish), so this transfer does NOT need the articulatory feature structure: the phones
of these five languages all occur in the 18 training languages, and a per-phone identity plus a null language id is
enough. The only large factorized-vs-shuffled difference is Yoruba (.396 vs .593), below the recogniser validity floor:
NOT a confirmed effect. (3) What L1 / L2 establish: the phonetic interface is language-agnostic (no per-language
conditioning needed for covered inventories). What they do not establish: compositional generalisation; that claim
rests on the strict phone holdouts (N3 / N4 / N5), where the shuffled control collapses. Q2 (0 / 25 / 100 rows) now mainly
asks whether the Spanish gap closes with a few rows.

**NIGHT CAMPAIGN 2026-12-02 → 03 (owner GO 21:15, both workers, full autonomy; successor workers `upb-queue-dgx{1,2}-night2`):**
Worker B after L1: `G6-nj-*-strict3s2` (rollouts, manifests, guidance distillation γ 0 / 2 on the weakest encoder, ɲ and ʒ
readouts), then `N5-cpe23-strict3s{3,4}-factorized` and `N5-cpe23-strict3-seeds-eval-{nj,zh}` (seed variance of ɲ). Worker A
after L2: `F2-cpe17-nobantu-factorized` + `F2-cpe17-nobantu-eval` (family holdout: no Bantu language in encoder training;
data `mls23nobantu`, readout `mls23prompt/proc_bantu`, 180 rows), then `Q2-cpe18-lolo5p{25,100}-factorized` +
`Q2-cpe18-lolo5-rows-eval` (0 / 25 / 100 / 400 rows of each new language). Expected end about 05:30–06:00 on both.
CPU (worker B): short-utterance robustness investigation, see `regression/short_utterance_diag/` below. Still to prepare:
phonetic controllability benchmark (phone substitutions in real sentences, Mixed23 vs UPB-23).

**G6 RESULT, guidance distillation on the weakest strict encoder (night of 2026-12-02 → 03, worker B `runs/G6-nj-gd-strict3s2-eval-nj-*`,
98 held-out items, 7 usable languages):** ɲ realised: base (strict seed 2) .449, distilled without guidance (γ 0) .439,
distilled with guidance (γ 2) .602, teacher .765; neighbour produced instead .265 / .316 / .122 / .092. Seen phones:
.917 / .885 / .881 (teacher .920), PER .337 / .342 / .341. Reading: the gain comes from the guidance term, not from the
extra training (γ 0 control flat); it closes about half of the gap on the weak seed and reproduces the direction of
G4b / G5; cost about 3–4 points on the seen-phone readout. ʒ readout (`-eval-zh`, 166 held-out items, 11 usable
languages): base .861, γ 0 .849, γ 2 .886, teacher .892; seen phones .919 / .937 / .923 (teacher .910): ʒ was already
near the teacher, the distillation keeps it there and shows no cost on this readout.

**K2 RESULT 1 of 4, s → ʃ (worker A `runs/K2-ctrl-s-to-sh-eval-*`, 51 edited sentences × 2 seeds in valid languages; reader
`/tmp/rdk.py`, copy in scratchpad):** requested ʃ realised / s produced instead: teacher .63 / .33, UPB-23 s1 .60 / .32,
s2 .64 / .28; originals keep s at .92–.94. Per language (teacher, UPB s1, UPB s2 realised): fr .85 / .90 / .85, it .88 / .75 /
.88, de .71 / .71 / .71, en .30 / .35 / .45, es .30 / .30 / .30, sw (n = 8) .88 / .50 / .62. Reading: (1) control over a single
phone inside a real sentence is PARTIAL and strongly language-dependent; (2) UPB-23 and the Mixed23 table behave the
same, so this is a property of the frozen backbone, not of the phonetic encoder; (3) the failures are reversions to the
original phone (the real word): Spanish has no ʃ, but English has, so a lexical / language prior overrides the requested
phone, not only inventory. Relevant to "maji": the backbone does not always pronounce what is written.

**K2 RESULT 2 of 4, p → b (worker A `runs/K2-ctrl-p-to-b-eval-*`, 44 edited sentences × 2 seeds):** requested b realised /
p instead: teacher .60 / .21, UPB-23 s1 .63 / .19, s2 .59 / .25; originals keep p at .89–.92. Per language (teacher / s1 / s2):
it 1.00 / .88 / .88, fr .88 / 1.00 / .88, nl .88 / .75 / .62, de .62 / .62 / .50, en .25 / .25 / .38, es .11 / .17 / .17 (but p
instead only .17–.39: the rest is a third phone, plausibly the Spanish lenited β, which is a legitimate realisation
of /b/ and not a failure; not verified by listening). Same picture as s → ʃ: teacher = UPB-23, high in fr / it, low in en.

**K2 RESULT 3 of 4, l → r (worker B `runs/K2-ctrl-l-to-r-eval-*`, 53 edited sentences × 2 seeds):** requested trill r
transcribed as r / l instead: teacher .27 / .13, UPB-23 s1 .28 / .12, s2 .26 / .14. Per language r realised (teacher): sw
.62, es .55, de .20, pt .15, en .10, fr .05, but l instead is also low (0–.20 outside es): in fr / en / de / pt the
requested r comes out as a THIRD phone, i.e. the language's own rhotic (ʁ, ɹ, ɾ; not verified by listening). So the
symbol r is realised language-specifically, by teacher and UPB-23 alike. This is the "rafiki" observation at scale:
rhotic quality follows the language conditioning / context, not the written symbol. A per-language rhotic map (or
narrow IPA) is the controllability lever, not retraining.

**K2 RESULT 4 of 4, b → p (worker B `runs/K2-ctrl-b-to-p-eval-*`, 31 edited sentences × 2 seeds):** requested p realised /
b instead: teacher .58 / .32, UPB-23 .52 / .39 and .55 / .36; de .33–.39, en .17, nl .67–.75, sw .85 / .60 / .65. Same picture.
K2 SUMMARY: across four substitutions the requested phone is realised in about 60 % of the edited sentences (27 % for
the trill, where the language's own rhotic appears instead), identically for the Mixed23 table and UPB-23, with large
language differences (it / fr high, en low). Controllability of single phones against the lexical / language prior is a
backbone property and is the open problem; UPB neither helps nor hurts. All recogniser-only; listening pending.

**MORNING STATE 2026-12-03 05:25 (host clock).** Night chains finished on both workers with no failed job. Queued as
continuation (workers `upb-queue-dgx{1,2}-night2` alive): worker A `F4-cpe17-nobantu-shuffled` + `-eval` (shuffled control
of the family holdout); worker B `G7-nj-{rollouts,manifests,gd-…-g2,gd-…-eval-nj}-strict3s4` (guidance distillation on the
weakest strict seed, replication of G6). CPU free. Open for the owner: listening of onset pairs and of the click /
ɬ outputs; GO for the public card (ɲ "about .4–.6 over four seeds", ʒ confirmed on four); `SHORT_SAFE` v2 candidate
(guidance 2 for the first 4 frames) needs the 66-per-cell echo set first.

**G7 RESULT, guidance distillation on strict seed 4 (worker B `runs/G7-nj-gd-strict3s4-eval-nj-*`, 98 held-out items, 7
usable languages; recogniser only):** ɲ realised base .398 → γ2 .592 (teacher .765); neighbour produced instead .378 →
.143 (teacher .092); seen phones .901 → .913 (teacher .920); PER .297 → .294. Per language base / γ2 / teacher: es
.31 / .88 / .94, rw .12 / .38 / .50, lg .38 / .50 / 1.00, cs .50 / .62 / .75, pl .44 / .50 / .56, sn .50 / .58 / .75, sw
.83 / .83 / 1.00. Reading: the G6 gain (.449 → .602) replicates on a second weak encoder with the same size; guidance
distillation moves the weak seeds to about .6, the level of the best seed, not to the teacher. The γ0 matched control
for this seed and the ʒ retention readout are queued as `G7b-nj-gd-strict3s4-{g0,eval-nj,eval-zh}`.
G7b RESULT (ɲ, same 98 items): base .398, γ0 control .429 (neighbour instead .398), γ2 .592 (neighbour .143), teacher
.765; seen .901 / .913 / .913. The matched control without the guidance target does not move ɲ: the gain is from the
guidance target, as in G6 (CONFIRMED on two encoders, each with its γ0 control). ʒ retention (166 held-out items):
base .886, γ0 .898, γ2 .867, teacher .892; seen .928 / .923 / .919: no cost on the other held-out phone.

**F4 RESULT, shuffled-feature control of the family holdout (worker A `runs/F4-cpe17-nobantu-shuffled-eval-*`, one seed
per arm, recogniser only).** PER on the six Bantu languages, no-Bantu factorized / no-Bantu shuffled / UPB-23 seed 1 /
teacher: sw .283 / .287 / .282 / .291; zu .269 / .268 / .349 / .352; xh .265 / .252 / .308 / .336; sn .297 / .312 / .331 /
.332; rw .363 / .342 / .387 / .429; lg .326 / .293 / .367 / .366. Reading: the shuffled-feature encoder transfers to the
excluded family exactly as the factorized one, as in L2 for the five unseen languages. Transfer to an unseen family
is a property of the language-agnostic phone interface plus inventory coverage, NOT evidence of feature composition.
The only feature-dependent results so far remain the strict phone holdouts (ɲ, ʒ: shuffled ≈ 0). Lower PER than the
teacher is not claimed (one seed, teacher length cap). Continuation queued on worker A: `Q3-cpe18-lolo5p25-{factorized-s2,
shuffled}` + `Q3-cpe18-lolo5-rows-eval` (25 rows per unseen language: second seed and shuffled control; PENDING RESULT).

**Q3 RESULT, 25 rows per unseen language: second seed and shuffled control (worker A `runs/Q3-cpe18-lolo5-rows-eval-*`,
recogniser only).** PER rows0 / rows25 seed 1 / rows25 seed 2 / rows25 shuffled / teacher: es .180 / .118 / .117 / .161 /
.112; pl .428 / .415 / .414 / .417 / .415; sn .309 / .320 / .320 / .300 / .332; ko .651–.657 (rows25) vs .612 / .669; yo
.396 / .435 / .419 / .439 / .465. Reading: with 25 rows the factorized encoder is at the teacher level on Spanish on two
seeds (REPLICATED). It is NOT established that this needs the rows or the features: across all runs Spanish spans
.115–.180 with zero rows (two factorized seeds .132 / .180, zero-row shuffled .115) and the 25-row shuffled arm is at
.161, so the Spanish number has run-to-run variance of the same size as the effect. Honest statement: "with 25 rows
Spanish was at the teacher level in both runs; without rows it was at or above it depending on the run". The other
four languages do not move with rows. A variance estimate (more seeds per point) would be needed to say more.
Variance seeds queued 10:52 host clock (zero rows, PENDING RESULT): worker A `L3-cpe18-lolo5-factorized-{s3,s4}` +
`L3-cpe18-lolo5-eval-a`; worker B (runner restarted as tmux `upb-queue-dgx2-day3`) `L3-cpe18-lolo5-factorized-s5`,
`L3-cpe18-lolo5-shuffled-s2` + `L3-cpe18-lolo5-eval-b`. Gives five factorized and two shuffled zero-row runs in total.
Worker A's runner reaches its 8 h limit close to the end of its chain: check that the eval started.

**WORKER NOTE 2026-12-03 10:50 (host clock).** Worker B queue runner reached its 8 h limit with an empty queue; restart
it (same arguments as the 06:55 note, `dgx2`) before queueing. An onset run on worker B CPU (`onset6.py`) crashed on a
language without a store voice and its waiter matched its own command line (`pgrep -f` self-match): fixed with an
early language filter and a bracketed pattern; rerun in progress.

**WORKER NOTE 2026-12-03 06:55 (host clock).** The queue workers run with `--max-runtime-s 28800`: worker A exited after
`F4-cpe17-nobantu-shuffled` (no failure) and left its eval PENDING with the GPU idle for about 5 minutes. Restarted as
tmux `upb-queue-dgx1-morning3` with the same arguments; `F4-cpe17-nobantu-shuffled-eval` RUNNING. Worker B
(`upb-queue-dgx2-night2`) reaches the same limit about 3 h after this note: check it before queueing longer chains.

**N5 RESULT, strict holdout seeds 3 and 4, ɲ (worker B `runs/N5-cpe23-strict3-seeds-eval-nj-*`, 98 held-out items, 7 usable
languages):** ɲ realised, seeds 1 / 2 / 3 / 4: .633 / .449 / .449 / .398 (mean .48), teacher .765, shuffled control .000
(N3 / N4); neighbour produced instead .265 / .347 / .378 for seeds 2–4 (teacher .092). Seen phones .917 / .904 / .901
(teacher .920). Reading: on four seeds the unseen ɲ is produced about half the time, well above the shuffled control
and well below the teacher; seed 1 (.633, the number on the public card) was the best of four. The public card should
eventually say "about .4–.6 over four seeds" (needs the owner's GO; not changed). Guidance distillation lifts the weak
seed 2 to .602 (G6). ʒ on the same seeds (166 held-out items, 11 usable languages): seeds 1 / 2 / 3 / 4 .880 / .861 / .922 /
.886, teacher .892, shuffled .006 / .078: unseen ʒ is at the teacher level on all four seeds (CONFIRMED on four seeds);
seen phones .92–.94 (teacher .910). So the strict holdout is robust for ʒ (and ɡ, two seeds) and partial for ɲ.

**Q2 RESULT, rows of each new language (worker A `runs/Q2-cpe18-lolo5-rows-eval-*`, one seed per point; the 0-row point
is L2 seed 2):** PER 0 / 25 / 100 rows / UPB-23 (400) / teacher: es .180 / .118 / .125 / .117 / .112, pl .428 / .415 / .417 /
.412 / .415, sn .309 / .320 / .325 / .331 / .332. Paired vs teacher on Spanish: 0 rows +.066 [+.027, +.113], 25 rows +.007
[−.006, +.020], 100 rows +.014 [−.006, +.040]. Reading: 25 utterances of a new language are enough to close the only
measurable gap (Spanish); more rows add nothing measurable. PRELIMINARY: one seed per point, and the 0-row Spanish
value itself varies by seed (.132, .180).

**F2 RESULT, family holdout (night of 2026-12-02 → 03, worker A `runs/F2-cpe17-nobantu-eval-20261203T001358Z`, one seed, no shuffled
control):** encoder trained with NO Bantu language, PER on the six Bantu languages (all valid for the recogniser),
no-Bantu / UPB-23 / teacher: sw .283 / .282 / .291, zu .269 / .349 / .352, xh .265 / .308 / .336, sn .297 / .331 / .332,
rw .363 / .387 / .429, lg .326 / .367 / .366; paired vs teacher −.007 (sw, n.s.) to −.082 (zu), intervals below 0 for five
of six. Reading: a whole unseen family is driven at or below the teacher's PER. CAUTIONS: after L2 this is expected to
be inventory coverage, not feature composition; "better than the teacher" is unexplained (the teacher hits the length
limit on 5 % of items, the encoder on 0 %) and must not be claimed; whole-sentence PER says nothing about the phones
that exist ONLY in Bantu languages. Those are the real test: ǃ ǀ ǁ ɬ ɮ have 0 training rows for this encoder (ɓ 11).
F3 click readout (ǃ vs k, 26 items each in xh / zu): NOT MEASURABLE. The recogniser never outputs ǃ, not even on the real
recordings (real-speech realised rate 0.0), so the realised rate is 0 for every system by construction. Only indirect
figure: "k instead of the click" teacher .31 / .46, UPB-23 .54 / .31, no-Bantu encoder .04 / .19 (xh / zu), i.e. the
no-Bantu encoder produces something that is less often a plain k; whether it is a click needs LISTENING (wavs in
`runs/F3-nobantu-unseen-click-alv-eval-*/cpe/wav`). ɬ vs l (14 xh + 16 zu items): also NOT MEASURABLE (real-speech rate 0.0); "l instead" 0–.14 for every system.
Clicks and ɬ need a human or a recogniser that has these phones: STIT must mark such
phones INCONCLUSIVE, not FAIL.
Queued behind K2 on worker A: `F3-nobantu-unseen-{click-alv,lat-fric,click-dent}-eval` (ǃ vs k, ɬ vs l, ǀ vs t; no-Bantu vs
UPB-23 vs teacher). The recogniser may not resolve clicks: check the real-speech contrast before reading them.

**K2 PHONETIC CONTROLLABILITY BENCHMARK (queued behind the night chains: worker A `K2-ctrl-{s-to-sh,p-to-b}-eval`,
worker B `K2-ctrl-{l-to-r,b-to-p}-eval`).** Builder `regression/controllability/mkctrl.py` → `data/ctrl/<a>_to_<b>/`
(identical hashes on both workers; `edits.json` lists every edit): real test sentences that contain a and not b, with
ONE a replaced by b (not inside an affricate, not at the edges), plus the untouched originals; 67 / 59 / 49 / 42 sentence
pairs over up to ten languages. Evaluator `eval_cpe_heldout.py --probe --holdout b --neighbour a`: role heldout = edited
(want b, avoid a at the edited position), role seen = originals. Teacher (Mixed23 table) vs UPB-23 seeds 1 and 2, two
generation seeds. CPU smoke of the exact command passed (`run/ctrl_smoke_cpu`, 4 items). READING NOTE: `rd3.py` hides the
heldout role here because the real recording necessarily contains a at the edited position (`contrast_usable` false);
read `cells[*@heldout|lang]` `target_realised_rate` / `target_avoid_rate` directly. Smoke hint, n = 2: both systems realise
s for a requested ʃ in Spanish (a phone Spanish lacks) and ʃ in de / fr / tr: per-language results matter.

**SHORT-UTTERANCE ROBUSTNESS INVESTIGATION (owner brief 21:15; CPU first).** Reusable diagnostics on worker B:
`regression/short_utterance_20261202/short_diag.py` (`timing()`, `classify()`: EMPTY, PREMATURE_END, OVERLONG,
EXTRA_MATERIAL, INTERNAL_PAUSE, LONG_LEAD, LONG_TRAIL, VERY_QUIET from the waveform and phone counts; REC_INITIAL_CONSONANT
from the recogniser, marked as such), outputs `regression/short_utterance_diag/{pack_diag.json,paired_matrix.json}`.
Step 1, existing artifacts only (270 files: 3 systems + human references): (a) recogniser-level initial-consonant
mismatch on single words with clean voices: Mixed23 25 of 49, UPB-23 12 of 49, Africa TTS 15 of 35, HUMAN recordings 3 of
36: the instrument reads real onsets, so this is a generation effect shared by the three Pocket-TTS-derived systems,
strongest in Mixed23; (b) very quiet output (< −32 dBFS active) Mixed23 11 of 49, UPB-23 1 of 49; (c) long trailing audio
Africa TTS 32 of 35 words; (d) hard timing failures (empty, premature, overlong, extra material, internal pause) on the
main take per item: none in 43 of 59 items; UPB-23 only 5–6 (ɗauko and t͡ʃʼəwu empty, want͡ʃan and mwitiko premature,
extra material on maɲuɲu / kʼəzɨkʼaza), Africa TTS only 4, Mixed23 only 2, shared 3. Failures are mostly NOT on the same
words across systems. Step 2 RUNNING (CPU, 3 shards, about 3100 generations, `regression/short_utterance_diag/onset/`):
49 words + 10 sentences × Mixed23 / UPB-23 seed 1 / seed 2 × seeds 11–13 × conditions: baseline, `SHORT_SAFE`, `SHORT_SAFE` with
a length-aware end-of-speech window (floor 0.6 × and cap 3 × the expected duration from the phone count), the same at
guidance 1 and 2, and the word inside two carrier sentences (final and medial; sw, es, de, fr, tr). Measures per file:
timing flags, distance of the best-matching window of the transcript to the target word, first-phone match.
Step 2 INTERIM (all 49 words done = 441 generations per isolated condition, 279 per carrier condition; the 10
sentences still running; analysis `regression/short_utterance_20261202/onset_an.py` → `onset/summary.json`; recogniser
only, no listening yet). Per system Mixed23 / UPB-23 s1 / s2:
(a) hard timing failures (empty, premature, overlong, extra material, length limit): as served .26 / .64 / .48 (UPB-23
empty outputs 69 and 37 of 147); `SHORT_SAFE` .08 / .13 / .08; paired −.36 [−.41, −.32]. `SHORT_SAFE` fixes timing.
(b) first-phone mismatch: as served .39 / .67 / .52; `SHORT_SAFE` .42 / .42 / .40; inside a carrier sentence .14 / .11 / .14
(final) and .17 / .14 / .14 (medial); word wrong (distance > .35) isolated .45 / .44 / .40 vs carrier .17 / .09 / .17. Chance
control (transcript scored against another word of the same language): word-wrong ≈ 1.00 in every condition, first-phone
.69–.78 in carriers vs .82–.90 isolated, so the carrier advantage is real and not a scoring artefact. Per word and
system, 13 of 17 / 13 of 15 / 13 of 16 words whose onset fails in isolation are correct in the carrier: the phonetic
capability EXISTS and is unstable only on the isolated word.
(c) under `SHORT_SAFE` the onset failures are word-specific and largely SHARED: 11 words fail in all three systems, 12
more in two (bɔ̃ʒuʁ, ɡʁənuj, ɟynajdɯn, ɲumba, mɟadala, twaŋɡa, nt͡ʃi …); plosive onsets .63, nasals .47, vowels .23,
liquids .21. The step-1 "different words per system" pattern holds for timing failures, not for onsets.
(d) guidance: with the same floor and prompt ending, first-phone mismatch on the five carrier languages is .25 at
guidance 2 and .49 at guidance 3 (all nine languages: .33 vs .41), while hard timing failures are .26 vs .10. Guidance 3
buys timing stability and costs onsets: it is NOT the final answer. Guidance 1: timing .33, onsets .35.
(e) INVALID ARM: the "length-aware" floor equals the fixed floor of 6 frames for every single word (0.6 × expected
duration < 6 frames), so `iso_safe_len` only tested the length cap (438 of 441 outputs identical). Not evidence for or
against a length-aware window.
(f) preservation on the 10 normal sentences (30 generations per cell, step 2 complete): distance to the text as
served .32 / .29 / .29, `SHORT_SAFE` .31 / .30 / .29, guidance 2 + floor + prompt ending .29 / .25 / .29; first-phone flags 8 / 12 / 4–8
of 30. No setting damages sentences; guidance 2 with the floor and prompt ending is at least as good as guidance 3 here
(small n; the echo rate at guidance 2, which motivated guidance 3, is not measured by this experiment).
Step 3 RESULT (31 words in sw / es / de / fr / tr, 93 generations per system and condition, recogniser only).
First-phone mismatch, Mixed23 / UPB-23 s1 / s2: isolated `SHORT_SAFE` .50 / .47 / .50; word at the START of a carrier,
`SHORT_SAFE` .50 / .45 / .46; word in the MIDDLE .17 / .14 / .14; at the END .14 / .11 / .14. So the defect is an
UTTERANCE-START effect (the first phone after the voice prompt), not a short-utterance effect: a long sentence does not
protect its first phone. As-served settings (guidance 2): start of carrier .29 / .27 / .29, end of carrier .13 / .29 / .14
(UPB-23 s1 still 20 % empty outputs at as-served settings even in a carrier); isolated at guidance 2 with floor and
prompt ending .24 / .27 / .25. Guidance 3 roughly doubles the utterance-initial mismatch (.25–.29 → .45–.50) in both
contexts; the prompt ending is not the cause (same at guidance 2 with it). Chance level of the first-phone score .73–.90.
Working hypothesis (NOT a cause yet): the unconditional branch of the guidance has no text, so at the prompt/text
junction strong guidance over-amplifies the conditional direction before any phone context exists.
Step 4 RUNNING on CPU (`onset4.py`, index `onset/index_c*.jsonl`, same 31 words, 3 systems, 3 seeds): guidance schedule
2 for the first 8 frames then 3, the reverse (3 then 2), and constant 2, isolated and at the start of a carrier, floor and
prompt ending as in `SHORT_SAFE`. Question: does early-low guidance keep the onsets of guidance 2 and the timing
stability of guidance 3? (Echo is only covered through the extra-material / overlong flags.)
Step 4 RESULT (93 generations per system and condition). First-phone mismatch Mixed23 / UPB-23 s1 / s2:
isolated, guidance constant 2 .24 / .27 / .25; 2 for 8 frames then 3 .23 / .29 / .25; 3 for 8 frames then 2 .50 / .48 / .51;
constant 3 .50 / .47 / .50. Start of carrier: constant 2 .17 / .22 / .22; 2 then 3 .22 / .25 / .22; 3 then 2 .52 / .44 / .42;
constant 3 .50 / .45 / .46. The guidance strength of the FIRST 8 FRAMES (0.64 s) alone decides the utterance-initial
phone; what comes later does not matter. Hard timing failures: isolated .05–.07 whenever the first 8 frames are at 3
and .05 / .13 / .12–.14 whenever they are at 2 (an isolated word is about 8 frames long, so the schedule cannot separate
the two effects there); start of carrier .00–.04 under every schedule. So on sentences "2 early, 3 later" gives the
onsets of guidance 2 with no timing cost; on isolated words the window is too long to tell.
Step 5 RESULT (`onset5.py`, index `onset/index_d*.jsonl`; guidance 2 for only the first 2 / 4 frames, then 3): first-phone
mismatch isolated .27 / .32 / .40 (2 frames) and .26 / .38 / .31 (4 frames); start of carrier .25 / .29 / .25 and
.22 / .25 / .25; hard timing failures isolated .08 / .11 / .11 and .09 / .16 / .16, start of carrier .00–.04. Most of the onset
damage of guidance 3 is done in the first 2 frames (0.16 s). On isolated words the timing benefit of guidance 3 is also
decided there, so for a single word there is a real trade-off; for sentences there is none.
Step 6 RUNNING on CPU (`echo.py` → `regression/short_utterance_diag/echo/`): prompt echo on the 30 listening-pack items with
their ORIGINAL echo-prone voice prompts, 3 seeds, floor and prompt ending on, guidance 3 / 2 / 2×4-then-3 / 2×8-then-3;
metric `leak.py` (echo = leak ≥ .3), empty, timing flags, PER. First smoke item: Italian "buongiorno" is transcribed
with v at guidance 3 and with b at guidance 2 and with the schedule (3 seeds each; recogniser only).
Step 6 RESULT (360 generations: 27 Mixed23 + 63 UPB per setting): echo (leak ≥ .3) guidance 3: 0 of 90; guidance 2: 1 of
90; 2×4-then-3: 0 of 90; 2×8-then-3: 1 of 90; empty 0 everywhere; hard timing flags 0 / 2 / 1 / 2 of 90; content failure
(PER > .5) .11 / .11 / .10 / .13; mean PER .27 / .26 / .27 / .27. Recogniser first-phone flag: Mixed23 .41 at guidance 3 vs
.19 / .11 / .19; UPB .48 vs .48 / .49 / .44, i.e. NO improvement for UPB on this set, unlike steps 3–5 (different
voice prompts: the original noisy corpus prompts here, clean bank voices there; different first-phone measure).
Reading: with the floor and the prompt ending on, this set shows almost no echo at any guidance, so it cannot rank the
settings on echo (the earlier 66-per-cell study that attributed echo removal to guidance 3 varied the rules one at a
time on more prompts; it is the set to rerun). Candidate for a future `SHORT_SAFE` v2, NOT adopted: guidance 2 for the
first 4 frames, then 3. Before any proposal: (1) the 66-per-cell short-sentence set with the schedule, (2) the UPB
discrepancy above (clean vs noisy prompt), (3) owner listening of onset pairs (e.g. "buongiorno" b / v, bonjour,
nyumba), (4) isolated words keep a timing cost, so a word-level answer may need something other than guidance.
Step 7 RESULT, prerequisite (1) (worker B CPU, `cand_sched.py` + `cs_an.py` → `regression/short_utterance_diag/cand_sched/
{index_*.jsonl,summary.json}`; same 22 sentence-voice pairs, seeds 11–13 and systems as the earlier `cand` study, 66
per policy × system; recogniser only). Echo (leak > .2), Mixed23 + UPB of 132: guidance 2 with floor and prompt ending
(E) 7; `SHORT_SAFE` (D) 0; 2×4-then-3 (G) 0; 2×8-then-3 (H) 6. Content failure (PER > .5) D 13, G 16, H 18, E 17; empty
D 1, G 0, H 0; mean PER Mixed23 / UPB: D .282 / .310, G .298 / .298, H .301 / .318; paired PER difference G − D +.016
[−.030, +.064] / −.012 [−.065, +.038] (no measurable difference); mean duration D 1.47 / 1.43 s, G 1.53 / 1.55 s; voice
cosine .979 / .972 vs .980 / .978. Reading: 4 frames at guidance 2 keep the echo protection of guidance 3 on this set
(0 of 132 in both), 8 frames lose most of it (6 vs 7 for constant guidance 2): the window between "initial phone
decided" and "echo starts" is narrow, a few frames. The schedule failures are concentrated on the same items that fail
under D (French and Turkish store voices, "I say it again" → "hello"), i.e. prompt-specific, not schedule-specific.
Prerequisite (1) is MET for the 4-frame schedule (one prompt bank, 3 seeds); (2)–(4) remain. Still NOT adopted.
Step 8 RESULT, prerequisite (2) (worker B CPU, `onset6.py` → `onset/index_e*.jsonl`; the 31 words with a carrier, word at
the START of the carrier, 3 seeds, 93 per cell; same first-phone measure as steps 3–5; noisy = the store voice prompts
of step 6, sw with the English one). First-phone mismatch Mixed23 / UPB s1 / UPB s2: clean prompt guidance 3 .495 / .452 /
.462, clean 2×4-then-3 .215 / .247 / .247; noisy guidance 3 .355 / .462 / .419, noisy 2×4-then-3 .247 / .237 / .237.
Paired schedule − guidance 3 with noisy prompts: −.108 [−.215, .000] / −.226 [−.333, −.118] / −.183 [−.290, −.075].
Reading: with the same items and the same measure the schedule helps UPB with noisy prompts as much as with clean
ones, so the "no improvement for UPB" of step 6 was NOT a prompt-type effect; it came from that set and its measure
(pack items, mostly not word-initial targets, first symbol of the whole utterance). Prerequisite (2) RESOLVED. Residual
after the schedule is language-specific: fr .56–.67 and tr .33–.42 stay high under every setting, de / es ≈ 0, sw ≈ .24;
French and Turkish onsets are the cases for listening (the recogniser may also be the one failing there).
Remaining before any proposal: (3) owner listening, (4) the isolated-word timing cost.
STIT candidates from this investigation: utterance-initial phone check (first-phone match by position: start / middle
/ end carriers), timing flags of `short_diag.py`, chance-level control for windowed scores, guidance-schedule probe.
(Clock times earlier in this section were removed: they had been estimated, not read from the hosts.) Open after that: echo / prompt-leak rate of the schedule on the 66-per-cell short-sentence set that motivated
guidance 3 (`leak.py`), before proposing any change to `SHORT_SAFE`.
Step 3 detail: ran on CPU (`onset3.py`, index `onset/index_b*.jsonl`, 31 words in sw / es / de / fr / tr × 3
systems × 3 seeds): word at the START of a carrier (separates "utterance start" from "short utterance"), and the
final / initial carriers at the as-served settings (does the carrier alone remove the failures, without `SHORT_SAFE`?).

**L2 on worker A (started 19:29, exact configuration dry-run on CPU first):** `L2-cpe18-lolo5-shuffled` (matched
shuffled-feature control), `L2-cpe18-lolo5-factorized-s2` (second training seed, 20261202), `L2-cpe18-lolo5-eval`
(teacher, UPB-23 seed 1, factorised seed 2, shuffled; 150 test rows of es / pl / sn / ko / yo). Same data as L1 on
worker B (`data/mls23lolo5`, built with the same script). About 95 + 95 + 45 min, end about 23:30. Together with L1
this gives two factorised seeds and the control for the unseen-language question.

**L1 unseen-language transfer (queued on worker B at 17:10, after N4):** data `data/mls23lolo5` = `mls23` train
and dev without es, pl, sn, ko, yo (6720 train rows, 18 languages); readout manifest
`data/mls23prompt/proc_lolo5` (150 test rows of the five held-out languages, processed prompts). One factorised
encoder, 6000 steps, seed 20261201, no phone holdout (`L1-cpe18-lolo5-factorized`), then a retention readout on
the five languages against the teacher and UPB-23 seed 1, which saw them (`L1-cpe18-lolo5-eval`). The held-out
languages get the null language id. Question: does an encoder that never saw a language address the backbone's
existing capability for it (es / pl / sn have relatives in training, ko and yo do not)? This is ACCESS to a
language the backbone knows, not acquisition. Fast screen, one seed, no shuffled control yet.

**D1 per-phone deficit scan of the full UPB-23 encoders (queued on worker A at 16:31):** six readouts, both
seeds against the teacher, processed prompts: ʎ / l, ŋ / n, x / k, r / ɾ, θ / s, ɣ / ɡ
(`D1-upb23-deficit-eval-{lj,ng,x,rr,th,gh}`), about 40 min each. Purpose: a list of weak phones of the released
encoder as targets for guidance distillation.

**B1 palatal-coverage curriculum (queued on worker A at 06:30, after G4b).** Data on worker A: `data/mls23pal` =
`mls23` train + 3 extra copies of the 569 rows that contain a palatal stop, fricative or lateral (c 191, ɟ 372, ç 83,
ʝ 57, ʎ 212 tokens; es 120, hi 120, tr 87, sw 61, cs 43, it 36, de 35, et 26, rw 21, pt 11, sn 9 rows) and no ɡ / ɲ /
ʒ character; `data/mls23palctl` = same size (10,425 rows), extra copies drawn at random from clean rows without
those phones. Jobs `B1-cpe23-pal-factorized`, `B1-cpe23-palctl-factorized` (triple holdout, 6000 steps, same seed
as the base), `B1-cpe23-pal-eval-nj` (base / pal / palctl). Hypothesis: ɲ is partial because palatal place is
learned almost only with approximant manner. Caveat: ç is parsed as c + modifier under feature version 1.

**F1 feature version 2 (worker B):** training complete 04:28 (`runs/F1-cpe23-featv2-factorized-*`, 6000 steps,
dev z MSE .0016, same level as version 1). `F1-cpe23-featv2-eval-c` FAILED at start: the readout selects rows with
its own phone parser, which does not see ç as one phone ("heldout: 0 rows"). Harness limit, not a model result;
ç is NOT VERIFIED. Retention readout (05:49, `runs/F1-cpe23-featv2-eval-retention-20261202T042851Z/cpe/`, 1310
generations per model, processed prompts): PER teacher .349, UPB-23 seed 1 (version 1) .345, version 2 .346; cap
rate .014 / .002 / .004; no language differs by more than noise (fr .108 / .125 / .136 is the largest, 50 items).
Version 2 is retention-neutral; its benefit (ç, ᵻ, ᵑ, ᶢ as proper segments, 1,507 unknown symbols → 0) is not yet
measured on audio. To measure it the readout needs version-aware row selection.

Planned next, in priority order (adapt to results):
1. **G2 selected-rollout distillation (A).** Roll out the holdout encoder (plain and guided) on training-split texts
   with ɲ, keep rollouts where the recogniser hears ɲ, fine-tune the encoder on them with flow + EOS loss only (no
   real ɲ audio, no teacher token for ɲ), matched control with random rollouts; readout without guidance. Needs a
   trainer patch (init from checkpoint, flow-only rows).
2. **B1 why ɲ is partial (A or B).** Coverage-driven resampling of the triple-holdout training set towards palatal
   place and nasal manner (still without ɡ ɲ ʒ) vs same-size random sample.
3. **B2 feature coverage (B).** Proper features for ç, ᵻ, prenasalised / click modifiers; research encoder
   `UPB-23-featfix`, retention on de / en / xh / zu.
4. **C Tamil acquisition v2 (B).** Novel-word transfer of ɭ with longer / local supervision; reuse of the acquired
   phone through the encoder in another language; acoustic probe as the measure.
5. **D re-keying (fallback).** DeepSeek `pkgA_interface` / `pkgB_rekey` on GPU.
6. Velocity-space vs hidden-state guidance (Neon exp3a) if G1 is positive.

### Engineering workstream (owner, 2026-12-01): one reusable TTS evaluation framework, extending `mynah-stit`

Goal: every TTS experiment runs the same checks automatically; per-sample machine-readable reports with
PASS / WARN / FAIL / INCONCLUSIVE per dimension, raw measurements kept, invalid evaluation told apart from model
failure; stable CLI + Python API; agents find it through repository instructions. Consolidate, do not rewrite.
Inspected `~/source/personal/mynah-stit` (branch `mvp`, numpy + soundfile, CPU): it has dataset / manifest integrity,
EOS targets and margins, supervision accounting, baseline-vs-candidate gates (`stit validate | gate | eos-margin |
universe | partitions | telemetry`). Missing: everything about generated audio and evaluator validity.
Existing UPB pieces to move in, in this order (all CPU, already written, `fable-experiments/`):
1. reference-prompt and output audibility → `bin/audio_audit.py` (level, LUFS, energy VAD, silences, SNR, flags,
   effective-prompt reconstruction, normalised listening copies) — written today, already numpy/soundfile based;
2. EOS / stopping on generated audio → `sil.py` logic (lead / trail / span / inner pause) + cap rate;
3. evaluator validity → real-speech floor and `contrast_usable` gate of `bin/score_recognition.py`,
   `reaggregate_recognition.py`; an invalid recogniser must yield INCONCLUSIVE, never FAIL;
4. phonetic fidelity → paired recognition (`score_recognition.py`), `phone_competence.py`, acoustic probes
   (`acoustic_contrast.py`, Beja quantity readout), second recogniser (`second_opinion.py`);
5. voice preservation and paired statistics → `r1_acquisition/preservation.py`;
6. listening packs → `bin/listening_pack.py` (hash-selected, recogniser-timed excerpts).
Not covered by anything yet: prosody, linguistic completeness beyond PER, a neural VAD, a MOS estimator.
Nothing was added to `mynah-stit` today (no dependency or publication decision taken); first step when resumed:
`stit audio-audit` from item 1 with the status vocabulary above.

Further requirements (owner, 2026-12-01 evening), still a separate workstream, not started:
- prefer existing tools over custom energy heuristics: neural VAD (Silero, validated per language), quality
  estimators (NISQA, DNSMOS, TTS-oriented UTMOS), optional enhancement (DeepFilterNet, RNNoise), active-speech
  loudness, noise floor, speech-active prompt selection; reuse the UPB phonetic / recognition-calibration tools;
- keep three layers apart: diagnostics, optional preprocessing, evaluation; originals preserved; never enhance or
  drop an evaluation sample silently;
- CPU-first CLI and Python API, machine-readable results, configurable quality profiles, regression fixtures
  (silence, low volume, noise, clipping, long pauses, truncation, other known failures);
- later: scan the Mixed23 training data and the effective training prompts, quality distribution by language and
  source, and estimate how much past TTS evaluation was affected by poor recordings.
Evidence that motivates it (today): prompt level → output level correlation .98 (Mixed23 and UPB-23), 11 of 32
corpus prompts near-silent or quiet, audible background noise in gain-normalised references. None of the neural
tools is installed on the workers today (no onnxruntime, no Silero); installing them is part of that workstream.

### Morning summary, 2026-12-01 (overnight queues finished; both queue workers exited after their 12 h window)

All results exploratory: one training seed unless stated, 12 items x 2 generation seeds per language cell.

Worked (free-running, serving regime, readers unseen):
- Feature composition through a contextual encoder on a frozen backbone (R3): held-out ɡ (two training seeds, 4 and 7
  languages), ɲ, ŋ at teacher level in every usable language; shuffled-feature control ≤ .17 (one cell .25).
  x: Spanish at teacher level, Dutch .50 vs .92. Seen phones and PER at teacher level.
- Feature composition by training the factorised table + layers 0-3 (P5b): held-out ɡ at base level with or without
  the analogy objective; shuffled table assignment .17/.06/.03 with other phones intact; PER +0.007…0.009.
- Causal voicing direction (P5c): t→d by adding a direction from other pairs at layers 1-8, in es, it, pt, at the
  level of rewriting the text; random, wrong position, layer 16 ≈ 0.
- Trimming target silence removes the preservation damage of backbone training (PER delta ≈ 0, cap 0).

Failed under valid conditions:
- The analogy objective adds nothing over the factorised table (`none` = `comp_L6`).
- Features give no advantage for Beja vowel length (seen symbols); LoRA on one Beja speaker fixes stopping and
  duration but not the length contrast. Table-only training does not change Beja.

Uncertain / not valid yet:
- ʎ (recogniser unusable), Spanish ɡ (real-speech rate .58-.67), Dutch x partial, Portuguese PER rise under ŋ holdout.
- Feature specificity of steering (second feature never generated); `shuf_L6` is a broken model, not a control.
- R1 acquisition of a new language: no valid segmental target; Beja has two speakers.
- mls7 had duplicated rows (same for both arms).

Prototype that the evidence supports: frozen backbone + contextual feature encoder (885k parameters) trained by
distillation on silence-trimmed audio; feature directions at layers 4-6 as a zero-training edit for single contrasts.
Next: (1) held-out phone that exists in no training language (true new-phone test) with audio measures where the
recogniser fails; (2) more training seeds and several phones held out at once; (3) steering contrasts from the real
single-token inventory; (4) outside-mix corpus with speaker ids for R1; (5) on-policy distillation and guidance stay
open, untested.

Overnight queues (2026-11-30 → 12-01), in order; every training has its generation + scoring job:

- Worker A: `P5C-…-full` → `P5C-score-recognition` → `R3b-cpe-{factorized,shuffled}-holdout-nj` + eval →
  `…-holdout-ng` + eval → `R3b-cpe-factorized-holdout-g-seed2` + eval.
- Worker B: `R1-beja-{lora,table_only,replay_only}` → `R1-beja-eval` → `R3-beja-cpe-zero-shot-quantity` →
  `R3c-cpe7-{factorized,shuffled}-holdout-g` (7 languages, 4000 steps) + eval + Beja readout →
  `P5b-{comp_L6,shuf_L6,none}-holdout-g` (train + free-running + scoring each).

First result (exploratory, one seed): **R3 held-out ɡ, free-running, readers unseen** — realised rate es/it/pt:
teacher .75/1.00/.96, factorized .75/.83/.96, shuffled .17/.25/.00, atomic .04/.08/.00; seen-row k and PER at
teacher level for all arms; CPE utterances 8–25 % longer than teacher (open).
Artifact: worker B `runs/R3-cpe-heldout-free-running-20261130T201301Z/cpe/{recognition,preservation}.json`.

**P5c (exploratory, Spanish, 23 items x 2 seeds):** adding a voicing direction estimated from other phone pairs at
layers 1-8 changes the spoken phone at the level of rewriting the text (t→d .57 vs natural .57; random, wrong
position, layer 16: ≤ .07). Other-feature control missing (gate not met) → `P5C2-steering-two-features-score`.

**R1 Beja (one train speaker, one held-out):** base already lengthens a/aː by 52 ms (real 64); its 1.9x duration
ratio is trailing silence (0.66 s), speech span 1.17 s vs real 1.07. LoRA removes the silence (ratio 1.16);
table-only does not; replay-only makes Beja worse (2.9x). Not a segmental acquisition result.

**Training-data contract defect (verified on audio):** MLS targets carry 0.50 s leading / 0.59 s trailing silence,
the base generates 0.1 / 0.15. Every arm trained on untrimmed MLS (LoRA, replay-only, CPE) adds 0.3-0.5 s lead and
0.3-3.6 s trail on the training languages while speech span moves only +2-10 %. This is the likely source of the
"preservation damage" seen in earlier backbone-training arms. Fix: `UPB_TRIM_SILENCE=0.10,0.15` (both trainers);
direct test queued as `R1t-beja-*`; R3c and P5b now train with trimming.

**Silence fix confirmed (R1t, same arms retrained on trimmed audio; worker B `runs/R1t-beja-eval-*/beja/`):** on the
training languages LoRA / replay-only now add ≤ 0.08 s lead and ≤ 0.10 s trail (was 0.3-0.5 / 0.3-3.6), cap rate 0
(was 6-12 % for lora500), paired PER delta −0.003…+0.002 over 64 utterances (was up to +0.05). Not fixed by trimming:
replay-only still worsens stopping on short Beja utterances (trail 1.26 s vs base 0.66, cap 7 %) — an EOS effect of
moving the backbone without short target utterances, separate from the data silence. LoRA on Beja: ratio 1.14,
span 1.08 s (real 1.07); lengthening a 35 [29,42], i 52 [42,63] (base 52 / 18, real 64 / 22): i over-lengthened.

**R3b held-out ɲ (worker A `runs/R3b-cpe-eval-holdout-nj-*/cpe/`):** es/it/pt teacher 1.00/.58/.67, factorized
.96/.58/.62, shuffled .00/.00/.00; seen rows at teacher level. Queue status FAILED is a copy bug after scoring (fixed).

**R3b held-out ŋ (worker A `runs/R3b-cpe-eval-holdout-ng-*/cpe/`):** usable languages es/nl: teacher .71/.83,
factorized .58/.92, shuffled .04/.08 (it, pt not usable; same ordering there). Seen-row n at teacher level.
Caveat: on Portuguese held-out rows PER rises (teacher .27, factorized .37, shuffled .45) — check how much
Portuguese training data the ŋ holdout removed before reading it as a composition cost.

**R3b held-out ɡ, second training seed (worker A `runs/R3b-cpe-eval-holdout-g-seed2-2*/cpe/`):** factorized
es/it/pt .79/.83/1.00 (seed 1: .75/.83/.96; teacher .75/1.00/.96). Shuffled seed 2 still queued.

**R3b held-out ʎ (worker A `runs/R3b-cpe-eval-holdout-lj-*/cpe/`): INCONCLUSIVE** — the recogniser hears ʎ in real
speech only .25/.58/.58 (es/it/pt), no language usable. Raw rates: teacher .21/.21/.58, factorized .25/.04/.29,
shuffled .00/.00/.00. Audio kept under `cpe/wav/` for an acoustic or listening readout.

**mls7 manifest defect (mine, `build_mls7.py`):** duplicated rows — unique train rows de 600, fr 600, es 564, nl 491,
it 412, pt 274, pl 132 (3073 of 3803); splits stay reader-disjoint. Both R3c arms trained on the duplicated file
(same exposure in both, so the matched comparison holds; language balance is not what was intended). The evaluator
refused the file; retry `R3c-cpe7-eval-holdout-g-r1` uses de-duplicated `data/mls7d`, inserted before P5b.

**Beja with the 7-language encoders, no Beja training (worker B `runs/R3c-beja-cpe7-*/beja/`):** a lengthening
factorized 35 [18,52], shuffled 43 [26,60], base 52 [24,80]; i 26 / 31 / 18; no paired difference from base excludes 0.
Length of seen vowels is not where features help; the Beja readout does not separate the arms.

**R3b held-out x (worker A `runs/R3b-cpe-eval-holdout-x-*/cpe/`), both languages usable:** es teacher .88,
factorized .88, shuffled .00; nl teacher .92, factorized .50 (k heard instead in .38), shuffled .00. Seen-row k at
teacher level. Composition is partial in Dutch: the fricative is replaced by its stop neighbour in over a third of cases.

**R3c seven languages, held-out ɡ, trimmed audio, 4000 steps (worker B `runs/R3c-cpe7-eval-holdout-g-r1-*/cpe/`):**
usable de/fr/it/pl/pt (12 items x 2 seeds each): teacher 1.00/.96/.88/1.00/.88, factorized 1.00/.96/.88/.92/.92,
shuffled .04/.17/.04/.00/.04. es not usable (real .58; .71/.62/.04), nl one item. Seen-row k and PER at teacher
level in all 7 languages; length excess over teacher drops to about +3-5 % on held-out rows (was 8-25 % untrimmed).
Strongest R3 result so far; one training seed.

**R3b held-out ɡ, seed 2, shuffled (worker A `runs/R3b-cpe-eval-holdout-g-seed2-shuffled-*/cpe/`):** es/it/pt
.17/.17/.00 (factorized seed 2 .79/.83/1.00). Both seeds agree.

P5b placement: `comp_L6`, `shuf_L6`, then `comp_L1` (layer control) on worker B; `none` moved to worker A after P5C2
so that the three primary arms all start before the 07:09 worker deadline.

**P5C2 (worker A `runs/P5C2-*/p5c/`): voicing steering replicates in Italian and Portuguese; the second-feature
gate is still NOT met.** t→d, it (12 items x 2 seeds) / pt (8): natural .83/1.00, donor L4 α2 .83/1.00, L6 α2
.83/.88, oracle L6 .75/1.00, donor L16 α2 .08/.00, random .00/.00, elsewhere .08/.00; PER unchanged. Defect: six of
seven contrasts (s/z, f/v, length) were skipped — source or target is not among the 33 single-token types with enough
tokens, so no fricative or length contrast and no other-feature control was generated. Feature specificity remains
untested; needs contrasts built from the actual single-token inventory (check `counts` in `feature_steering.py`).

**P5b `comp_L6`, first arm (worker B `runs/P5b-comp_L6-holdout-g-*/fr/per.json`; queue status FAILED is a script
bug after scoring, data complete):** held-out ɡ recall es/it/pt — base .80/.94/.91, trained compact interface
.85/.90/.93 (untrained compact .25/.33/.38, cap > 80 %). Paired PER vs base: compact +0.009 [.003,.016], original
interface after training +0.009 [.004,.015]; cap 0. Not interpretable alone: needs `shuf_L6` and `none`
(read with `jobs/rp5b.py <run>`). Each arm takes ~105 min, not 75.

**P5b `none` (worker A `runs/P5b-none-holdout-g-*/fr/per.json`):** held-out ɡ recall es/it/pt .78/.94/.97 — same
as `comp_L6` (.85/.90/.93) and base (.80/.94/.91); PER +0.007 [.001,.013]. The analogy objective adds nothing
measurable: the factorised table plus layers 0-3 already yields the held-out phone (EMBEDDING SUFFICES, pending
`shuf_L6`). Decisive control now running on worker A: `P5b-embshuf-holdout-g` (factorized_shuffled table, no analogy).
`P5b-comp_L1-holdout-g-wA` was stopped by me two minutes in to make room for it (not a result).

**P5b `shuf_L6` (worker B `runs/P5b-shuf_L6-holdout-g-*/fr/per.json`):** the analogy loss on deranged pairs breaks
the compact interface as a whole — PER +0.61 [.59,.63], recall of other phones .16-.28, cap 7-34 %, held-out ɡ
.00/.02/.05; the original interface of the same checkpoint stays near base (+0.015). Not a clean specificity control
for ɡ: the deranged objective prevents learning the interface at all (weight 1.0, 2000 steps).
Worker B's 12 h window closed at 08:02; its queued `P5b-comp_L1-holdout-g` will not run.

**P5b `embshuf` (worker A `runs/P5b-embshuf-holdout-g-*/fr/per.json`; factorized_shuffled table, no analogy):**
held-out ɡ recall es/it/pt .17/.06/.03 with other phones intact (recall .86/.82/.68, PER +0.024 [.017,.032], cap 0).
Against `none` (.78/.94/.97) this isolates the true feature assignment of the table as the source of composition.

Beja R1 design: `fable-experiments/r1_beja/` (duration readout, no recogniser); data `~/fable-upb-staging/run/beja`.

Open alternatives (not rejected, not run tonight; packages corrected and staged): Neon on-policy / selected-rollout
distillation and contrastive or velocity-space guidance, DeepSeek interface re-keying (B1 positive) and feature
directions, voice-prefix disentanglement (R4 diagnostic inconclusive). Guidance needs a measurable base deficit to act on;
revisit once the Beja readout shows whether the length contrast is weak.

Untested-on-GPU jobs (Beja evaluation, Beja encoder readout, P5b) start with a bounded CUDA preflight; on failure they
write `results.json: PREFLIGHT_FAILED` and the queue continues. All generated audio is kept under each run's `wav/`.

Decision rules already fixed:
- R3 teacher-forced numbers (factorized: z_mse 5 % of the wrong-text distance, seen 0.052 vs held-out rows 0.056)
  are row-level and say nothing about the held-out segment itself; only the free-running focus rate does.
  Composition is claimed only if factorized > atomic and > shuffled on `heldout`, all arms near teacher on `seen`.
  Caveat: only plain `ɡ` is held out; Italian `ɡː` stays in training (read es/pt separately from it).
- Corrected P5b (`fable-experiments/p5_composition/READY_P5BC.md`) runs after the CPE and P5c readouts;
  layer from P5c if causal, else 6.
- R1 has no valid target on disk: the only flagged base deficit (Dutch r) has a real-speech recogniser error
  of 0.60, and no corpus outside the training mix with speaker identities is present on the workers.
  R1 is blocked on data (an outside-mix language with speaker ids), not on code.

Job scripts: `~/fable-upb-staging/jobs/{common.sh,p5c_score.sh,cpe_eval.sh}`.

## Verified operating state — 2026-11-30 (previous coordinator)

The independent Fable retrospective is now the canonical scientific reset.
The persistent DGX workers and queues remain authoritative and are not
restarted. The actual known-good serving configuration was verified from the
completed P1 `compact/results.json` and frozen in
`artifacts/campaign_20261130/serving_reference.json`.

## Active recovery sequence R0–R4

1. **R0:** complete the deficit inventory. Reuse the recovered P1
   per-phone competence result, then generate a fresh 6–8-language base set
   including at least one language/phone outside base coverage. Calibrate
   acoustic duration and trill/tap measures on real speech before interpreting
   generated speech. R1 has no target until R0 produces one.
2. **R1/R2 acquisition and transfer:** when R0 identifies a target, use the
   existing Fable/Neon training path for matched replay, rank-16 full LoRA plus
   table, and table-only control at 5k steps; evaluate held-out readers,
   novel words and a cross-language transfer language with the corrected
   scorer, acoustics and blinded listening.
3. **R3 representation (independent of R0):** use the integrated Neon Exp2
   implementation for matched contextual-factorized, contextual-atomic and
   shuffled-feature controls. Use wrong-text-scaled latent metrics and
   free-running per-language/per-contrast readouts. Layers 3–8 are a justified
   injection hypothesis from corrected P5a, not a finding.
4. **R4 voice prompt (independent of R0):** use fixed Neon Exp3b with at least
   three consented voices per target language, native and cross-lingual, and
   compare prompt scrambling against phone error plus speaker similarity.

R3 and R4 do not wait for R0. Existing Neon blueprint and DeepSeek/Fable
architectural alternatives remain conditional follow-ups. Do not repeat
answered interface migration, invalid endpoint, C24, or redundant diagnostic
arms.

## Immediate concrete blockers

- Finish the already-running Omni post-processing retry on preserved P1 audio;
  retain R0/R1 implementation failures and score language-by-language.
- Recover independent WER/CER for P1/P4 without regenerating audio, then add
  calibrated P4 acoustic evidence and complete the prepared Italian blind set.
- Queue the corrected P5a 1000-row/5-shuffle replication with its built-in
  nulls, and prepare R3/R4 from existing package commands after CPU-first
  validation. No new framework or global diagnostic gate.

## Preserved historical handoff notes

The checklist below preserves the prior session's evidence and dependencies;
it is not a second execution order. The reconciled sequence above and
`PLAN.md` control new work.

1. C01–C30 evaluator gate completed on migrated Beja data plus recovered DoReCo
   phone spans: fixed-window
   speaker-disjoint AUC remained weak, local/global counterfactual responses
   were not separated even with 104 non-target pairs; C05 supplies only a
   synthetic duration-neutral positive control; C06's mini-lab decoded
   differences retain timeline-placement confounds; C07 supplies only mixed
   natural-speech representation evidence with mixed speaker-disjoint transfer;
   C08 rejects the current resampling edit as training supervision; within-
   utterance ratios were exploratory only; C09 does not rescue synthetic
   controlled supervision, and C10 finds no stable target-local waveform
   change in the decoded Phase 9 battery. C11 regenerates an immutable Mixed23
   endpoint battery, but every independent CTC target span is one frame and
   whole-output duration does not separate quantity. C12's isolated control
   separates a CTC token margin but not forced occupancy or decoded duration;
   it removes the preservation test and remains a ceiling diagnostic. C13
   validates the CTC margin on real/Mimi speech, but not generated local
   duration. C14's frame localizer is positive on real/codec calibration but
   produces multiple non-selective runs on generated speech. Do not promote
   the evaluator or model from these results. C15 supplies a generated-domain
   Mimi waveform positive control, not phonetic realization. C16 applies the
   temporal localizer to that control but does not cleanly distinguish target
   from matched control (43/64 vs 37/64 known-window hits); because the edit is
   arbitrary rather than a known vowel edit, this is an inconclusive evaluator
   control, not a phonetic result. C17 supplies a separate natural/codec
   calibrated /t/-/d/ voicing signal, but all generated target spans are one
   CTC frame and /d/ outputs are 40 ms shorter; keep it exploratory.
   C18 specificity controls show non-stop energy confounding and no reliable
   `/ɡ/-/k/` transfer; no reusable voicing claim follows.
   C19 keeps factorized place+voicing coding viable in pooled held-out natural
   features, but speaker-disjoint transfer is mixed and decoded composition is
   untested.
   C20 finds broad/nonlocal generated `/t/-/d/` counterfactual differences, so
   the C17 center-window score shift is not a promotion signal.
   C21's timestamp-free natural/codec localizer also fails generated-domain
   transfer and selects onset-like runs; do not tune on generated outputs.
   C22 separates vowel spectral quality but also fails pair-locality and
   neighboring-preservation checks; no generated phonetic capability is
   promoted.
   C23 finds broad matched hidden-state divergence, C24 finds low,
   early-peaking all-layer text-token attention without a compact target-local
   signal, C25 finds only marginally greater target-ablation concentration than
   context ablations with EOS changes, and C26's timestamp-free vowel localizer
   has weak presence calibration with zero median generated occupancy. The next
   architecture step must now build on C27/C28's bounded decoded place+voicing
   composition while replacing the supplied phone sequence, strengthening full
   neighboring preservation and testing Pocket-compatible inference. C29 shows
   that preservation is still incomplete; do not treat C28 as end-to-end
   language-to-audio evidence. C30 reduces leakage with a framewise `/d/`
   ablation but leaves `/ɡ/` and full preservation unresolved.
2. Use the recovered full-phone command and DoReCo provenance for future
   calibration; do not treat the 6,483 non-target spans as generated-speech
   evidence or as validated training supervision.
3. Preserve A03/A04 as negative controls: flow-only and EOS/context variants
   both alter free-running timing without stable local quantity control.
4. A06 also fails the same local-duration test after the 512-D `cond_embed`
   injection; the next DGX1 mechanism must model generated progress/EOS or use
   a stronger sequence-level objective, not another static plan residual.
5. A07 adds causal current-state plus memory and still fails duration
   stability; stop adding small controllers without a sequence-level
   alignment/EOS objective or independently measured local acoustic target.
6. Keep Spanish-r/quantity promotion closed: CTC exact-frame AUC 0.75 and
   Allosaurus duration AUC 0.523 are exploratory/negative diagnostics only;
   do not treat tool execution as calibration success; local-window AUC 0.639
   and 83.3% one-frame spans show insufficient localization/independence.
7. Replace the failed transcript-forced, natural/codec-only and simple
   text-attention and token-ablation localizers with blind/native comparison or validated
   generated-state alignment, then repeat C17 with explicit onset/closure,
   neighboring-content and EOS controls.
8. Select the next Worker B capability only with an independent real-speech
   evaluator or a compact blind/native comparison; do not optimize another
   latent proxy by default.
9. Run a separate unseen-speaker control if it can be matched without using
   known-speaker gains as evidence of phonetic acquisition.
10. Consolidate exact worker commands, manifests, GPU ledger and listening cases;
   preserve all attempted outputs and keep the campaign active.

11. Promote C27 only to a miniature-lab checkpoint: use its factorized
    place+voicing mechanism as the next controlled architecture candidate, but
   require a learned phone-sequence/progress/EOS mechanism, free-running
   language-to-audio inference, full neighboring-content preservation and an
   independent held-out language test before any UPB capability claim.

12. Handoff-only pending work: review C30, then optionally run the matched
    `/ɡ/` framewise ablation and preservation audit only after R0 and a new
    dependency-recorded queue entry. This was intentionally not launched.

13. Persistent execution remains active but idle: tmux `upb-queue-dgx1` and
    `upb-queue-dgx2` own the completed dependency-aware queues;
    `upb-runtime-collector` aggregates runtime ledgers. Do not manually
    advance entries or infer that idle GPUs authorize duplicate execution.

Handoff checkpoint: read `AGENTS.md`, `STATE.md`, `FINDINGS.md`,
`EXPERIMENTS.md` and `PLAN.md` before continuing. This handoff did not launch
new experiments. Legacy Vast source is now committed under
`scripts/vast_phase1_9/`; large Vast/DGX artifacts remain on the documented
evacuation trees.

## Active continuation after integrity correction

The previous serial diagnostic gate is superseded. A23 is the behavioral-parity
generic serving control; A24 closes the guided CFG/EOS cell. In parallel, B19
tests the input unit and B20 trains the first matched atomic/factorized compact
interface. Attention-head discovery, negative CFG and a universal evaluator are
not prerequisites for this learning arm. After B20, load each residual through
the historical guided and generic paths and evaluate free-running realization,
neighbor preservation, held-out voices/contexts and serving overhead.

Current execution supersedes those queue labels: B30 is the corrected true
canonical-segment training run, and B31 completed its free-running evaluation.
A25's serialization-only failure is preserved and A26 recovered the manifest.
B31's large global duration expansion is a stability/preservation failure, not
phonetic evidence. The next implementation gate is the independent B32/A27
recognition checks plus preservation analysis;
teacher-forced loss or duration changes cannot promote the interface. If B31
is usable, the next training run must use the new contract tests and
independent prompt-row selection, then compare mixed segmentation, selective
lower-layer adaptation and held-out feature combinations.

Fable's B24/B25 review is integrated: the residual adapter family is retired
for the migration question. B37 was stopped before optimization for verified
same-text prompt leakage; B39 completed as the replacement diagnostic with an
explicit external prompt. The teacher keeps
original Unigram ids, the student receives stochastic mixed Unigram/canonical
segments, the expanded text LUT is trainable, and flow/EOS anchors accompany
backbone-z distillation. Fable P1's corrected DoReCo dry-run B41 passed; B42
and B43 completed as teacher-forced implementation diagnostics, B44 was
skipped at the priority boundary, and B45 exposed compact duration blow-up in
retention generation. DeepSeek, Neon and Fable packages are now READY and are
being integrated incrementally; their CPU tests and package contracts do not
constitute phonetic evidence. C01's first Neon run exposed a late
serialization defect and C02's first B1 run exposed a CUDA/CPU check defect;
both are preserved and require package-local fixes before retry.

## Resume audit after handoff commit `50fe4c9`

The persistent queues advanced independently: DGX1 completed the P4 replay
control and local-contrast training, then started the paired free-running
evaluation; DGX2 completed P1 compact training and is running the queued matched
free-running retention matrix. Preserve both processes. When each evaluation
becomes terminal, inspect `provenance.json`, `process.log`, result/checkpoint
hashes and all failure denominators, then append one concise ledger record and
classify implementation, infrastructure, measurement and scientific outcomes
separately. Do not add a new GPU arm until those terminal artifacts are
classified. The P4 evaluation is now terminal but must remain classified as an
invalid-evaluator measurement failure: generation completed, while the
recognition scorer rejected the Dutch calibration floor. Preserve its WAV,
teacher-forced and per-condition artifacts; do not interpret its PER as a
scientific negative or promotion. P1 retention is also terminal: its artifact
audit is complete for duration/EOS and serving completeness, but Portuguese
recognition calibration failed. The queued DeepSeek B1 smoke may proceed after
this measurement-only failure is recorded.

`DS1R3-deepseek-b1-smoke-indexguard` is historical and preserved; the corrected
single-contract `DS1R4`/`DS2R4` retry is terminal.

## Current continuation after Fable integration — 2026-11-30

DS2R4 is bounded positive teacher-forced evidence (`seg_seq .2068`,
`seg_comp .2434`, `scramble .9745`, `voice_pad .3024`, 57 `eng`/`bej` rows).
Do not turn it into a universal or free-running claim.

`DSA5` completed with corrected EOS weighting and valid static/data/model
contracts, but table-only training closed only 1.34% of the teacher-forced
segment gap. `DSA6` completed matched CFG=2 generation: student/teacher median
durations are 2.32/2.24 s and cap rates 0/3.125%; CFG=1 remains unstable at
50% cap hits. It stays unmeasured scientifically until ASR is attached.

The first Omni post-processing attempt failed before audio access because the
chosen pack lacked loader metadata; the failure is preserved and retry R1 uses
the metadata-bearing v2 checkpoint. Continue to report paired WER/CER by
language/condition, with no global gate.

For completed P1/P4, use the preserved WAVs for independent Omni WER/CER
recovery, splitting validity by language and contrast. Omni runtime code exists
but the checkpoint/tokenizer is not currently present in the evacuation trees.
The 18-clip blinded Italian P1 set is prepared for human ratings; its public
manifest and private mapping are under
`artifacts/campaign_20261130/italian_listening_v1/`.

Neon replay language coverage and Exp2 wrong-text-scaled metrics are integrated
in the local package mirror. Do not launch Neon learning until a specific
result or recovered evaluator makes it the next information-bearing arm. Keep
the persistent workers independent and inspect queue/GPU state on the requested
five-minute cadence rather than polling continuously.

## Night of 2026-12-03 → 04: unattended chain (owner brief 20:40; Fable quota ~10 %, so everything below runs without the session)

**State at 21:00 (host time).** Worker A GPU at 0 % was CPU-bound scoring (A8 trajectory dump: recogniser on CPU, plus the three
`dual_onset2` CPU shards), not a stall. Worker B training (B8 at step 14,300 of 16,000).
**Runner persistence:** tmux `upb-queue-dgx{1,2}-keep` (`/tmp/keep.sh PID`) restarts each queue worker with identical arguments
after its 8 h limit (up to 5 times); log `/tmp/keep_dgx{1,2}.log`.
**Preservation gate (new, automatic, rule fixed before the corrected-replay result):** worker B `regression/preserve_gate.py`,
job `jobs/preserve_gate.sh RUN EVAL_ID KIND MODELS…`. PASS = pooled paired phone-error delta vs immutable Mixed23 upper 95 % bound
≤ +.03, no recogniser-valid language > +.10, voice-cos drop ≤ .02, cap increase ≤ .02; FAIL = lower bound > 0 and mean > +.03 (or
voice / cap broken); else INCONCLUSIVE. Checked on the known cases: defective adapter 4000 FAIL (+.068), 500 FAIL, replay-only FAIL
(+.225), table-only PASS (−.017). Not covered by this gate yet: contrast preservation of earlier acquisitions, prompt leakage,
onset (audit agent reads them from existing audio). Gate outputs + detached probe scores: worker B `regression/night/`.
**Worker B chain:** B8 → B8 long eval → G8 gate/probes → B9-ta3-lora → B9-ta3-replay_only → B9-ta3-eval → **G9-ta3-preserve-gate**
(decides on lora1500; reports lora500, replay1500) → K1-kab1b-table_only → K1-kab1b-eval-table → GK0 (frozen backbone: not gated)
→ if G9 PASS: K1-kab1b-lora → eval-1 → GK1 → replay_only → eval-2 → GK2; if G9 FAIL / INCONCLUSIVE: B10 alternative fixes on ta3
(`--w-preserve 5`; rank 4 lr 5e-5; upper layers 3,4,5 without table; job `jobs/r1_nl_train_x.sh`, env EXTRA) → B10-ta3-eval → G10.
The Kabyle adapter stays PENDING for ever unless G9 is PASS. Cumulative acquisition (Milestone C) stays BLOCKED until an
adaptation passes preservation. B10 variants were NOT smoke-tested on CPU beforehand: each job has its own dry-run preflight.
**Worker A chain:** A8 → B7a → B7b → B7-access-eval → B7-access-preserve23 → scoring jobs and `A9-guidance-joint-table`
(prepared and appended by the Track-A agent; see `overnight/track_a_night.md`).
**Agents (Opus), reports in `overnight/`:** `stit_contract_validator.md` (STIT Training Contract Validator + adaptation gate +
cases; local commits only, push after my review), `contract_audit.md` (historical manifests: continuation / independent
same-speaker / overlapping; frozen-backbone encoder trainings with overlapping conditioning kept as an open question; effect of the
defective replay on leakage / onset / EOS from existing audio; recovery list), `track_a_night.md`.
**Kabyle preparation (agent report 20:50):** `run/kab1b` rebuilt with corrected replay (1,407 rows, 23 languages, none < 30),
plan PASS, STIT preflight WARNING (5 replay eval rows share a transcript with training), CPU dry run OK; probes re-validated with
label-independent timing (no cell changed; tˤ|t INCONCLUSIVE); scorer `regression/kab_acq/kab_probe_score.py` reproduces
calibration rates on real held-out audio (plumbing check only); recogniser PER INVALID for Kabyle (real-speech floor .52 on 3
utterances) → the probe scorer is the readout; no target-rate field for emphatics (`edits.base_phone` reduces ðˤ to ð). Thin
targets sˤ / tˤ / zˤ; a richer selection (10,815 rows) is described, not built.
**Morning:** `bash scripts/morning.sh` prints queues, gates, tables. Then: read G9 (root cause confirmed only if lora1500 and
replay1500 both pass), review + push STIT commits, update playbooks / docs, sync ledger (`scripts/sync_ledger.py`).

**21:20 verification of the unattended chain (owner request).**
- CORRECTION to the queue wiring: the worker maps a result to PASS / FAIL only through the entry's `pass_statuses` / `fail_statuses`
  (`queue_worker.py: result_status`); without them every result is INCONCLUSIVE, so the Kabyle adapter could never have unlocked
  and the alternative fixes would always have run. Fixed on the six gate entries (G8, G9, GK0, GK1, GK2, G10) before any of them
  ran. A job with non-zero return code is FAILED; a gate without its input, or whose deciding model was skipped
  (NOT_MEASURED), is INCONCLUSIVE. `K1-kab1b-lora` accepts only G9 = PASS; nothing that is FAILED / INCONCLUSIVE can unlock a
  backbone-adapting Kabyle arm. Frozen-backbone table-only jobs and controls are deliberately not gated.
- **Scope of the gate:** PASS of `preserve_gate.py` = content per language, voice similarity and cap only. It is NOT full
  validation and promotes nothing: contrast preservation, prompt leakage and onset are still missing (STIT
  `regress --adaptation backbone` keeps such a readout INCONCLUSIVE until all five dimensions are measured). It only decides
  whether the next EXPERIMENT may start.
- STIT (agent, local commits 698b741, 6c2f42a on `integration/2026-12`, 466 tests, NOT pushed, not yet run on real manifests):
  `stit training-contract MANIFEST --policy backbone|evaluation`, `stit regress --adaptation backbone`, cases
  `replay-self-prompt`, `mixed-relation-in-role`, `adapter-readout-without-preservation`, playbook
  `docs/case-study-replay-prompt-contract.md` (root cause PROBABLE). To do in the morning: review, run on `run/ta2` vs `run/ta3`
  (field names may need `--fields`), decide `no_prompt` severity, add a calibrated contrast-preservation gate, push.
- Keepers alive on both workers; watchers stopped; remaining wake-ups: the audit agent and the Track-A agent reports only.
- **Track-A agent report (≈21:40):** appended to worker A queue after `B7-access-preserve23`: `A8-analysis` (wrapper `a8_an.py`;
  `eos_confirm_an.py` crashes on A8 condition names after printing its tables), `B7-access-score` (detached Tamil probes →
  `regression/night/B7_L12.*`), `B7-preserve-analysis` (→ `B7_preserve.*`; only cs and en are calibrated languages in that
  sentence selection), `A9-guidance-joint-table` (~88 GPU-min, rules a–g, Mixed23 + UPB-23, refit-2 head, 2,422 generations →
  `regression/night/a9_guidance_joint.*`; GPU path NOT VERIFIED beyond its in-job preflight). Found: the EOS heads were fitted
  on many onset-study texts → rows flagged `eos_fit_seen` are excluded from completeness / EOS / voice columns.
  `onset_dual2` done (`regression/night/onset_dual2.txt`): only joint 3 is clearly worse than joint 2 on the first phone
  (+.23 to +.32); tv and vt variants within ±.09 of joint 2 (intervals include 0); three-branch vt gains nothing over two-branch
  tv on onsets (recogniser only, no listening). Full report `overnight/track_a_night.md`.
- **Contract audit (agent, ≈21:50; full report `overnight/contract_audit.md`, files on both workers
  `regression/contract_audit/`).** Loaders read, not field names. 65 manifests / 278 ledger jobs / 108,335 rows: 60.2 %
  OVERLAPPING (prompt = first 5 s of the file that is also the whole target), 39.4 % independent same speaker, 0 continuation.
  (a) Backbone adaptation: only the six B3 jobs on `run/ta2/train.jsonl` (+ B8 continuation, table-only); 77.5 % of replay rows;
  16 languages fully, and also most of nl (60/70) and pl (68/70). (b) Frozen-backbone encoder training: 53 distillation runs
  since 2026-12-01 with 47–93 % overlapping rows, INCLUDING the released UPB-23 and UPB-23-seed2 (6,708 / 8,718 rows, 76.9 %);
  UPB-7 and mls4 / mls7 encoders clean. Effect on the encoders NOT MEASURED — open question, not assumed harmless; cheapest test
  (not run): forward-only pass, frozen backbone + UPB-23, on the ~1,000 rows that now have a start / rest split, trainer's own
  distillation loss and wrong-transcript sensitivity under overlapping vs proper conditioning. (c) Evaluation: 77 jobs with
  overlapping prompts (61 on every item); in all six B3 ta2 evaluations every `eval_replay` row had a 5 s window of the target
  as prompt, so +.068 / +.225 / −.017 were measured with leaked prompts (for models not trained on overlap the leak is small:
  base PER −.009 [−.039, +.011], 32 items). Consequence: G8 (ta2 eval) carries this caveat; B9 / B10 / K1 use corrected
  `run/ta3` / `run/kab1b` evaluation rows and are the first clean preservation readouts.
  Behaviour of the defective models (existing audio, lower-bound detectors, mostly exploratory): replay-only begins with the
  prompt's content in 22.4 % of Tamil items (base 3.8 %), errors start-weighted (+.62 / +.34 / +.28), STIT leak +.092; adapter and
  table-only show no copying; in cs + en the adapter's extra errors (+.124) are spread evenly (not start copying); de / es / fr / it
  adapter +.006, replay-only +.036; outputs 12–14 frames shorter, ~1.3 s less trailing silence, cap / last phone unchanged.
  Tamil acquisition results stand (independent prompts). Recovered on independent-prompt reader rows: `recovered/` on each host.
  NOT VERIFIED: copying in a calibrated language with an independent prompt; "prompt inside target" by audio matching; listening.
- **Morning priorities (in order):** 1) `bash scripts/morning.sh`; G9 verdict (clean data) → root cause confirmed or not;
  2) encoder question (b): run the forward-only test, then decide whether UPB-23 needs a corrected-conditioning retrain (the public
  card may need a limitation note: owner GO required); 3) re-read the 77 affected evaluations (regenerate with independent
  prompts where conclusions depend on them); 4) A9 guidance table → schedule choice; 5) review + push STIT commits, run
  `stit training-contract` on ta2 / ta3 / kab1b; 6) add contrast-preservation, leakage and onset to the adaptation gate;
  7) playbooks + `docs/upb` sync; `scripts/sync_ledger.py`.

**Execution check and second wave (owner request, host time ≈21:30; earlier clock times in this section are ~40 min too late).**
- Verified by processes, not queue state. Worker A: A8 in its free-running confirmation (`eos_confirm_tv.py`, files written in the
  last minutes, GPU ~20 %, 2 CPU cores): the recogniser inside the job is the bottleneck, GPU memory 2.7 GB of ~120. Worker B:
  B8 long evaluation generating (GPU ~70 %). Both keepers alive.
- Estimated idle times before this wave: worker A ≈ 01:30 (A8 rest ~45 min, B7a/b ~35, B7 eval + preserve ~60, analyses, A9 ~90);
  worker B ≈ 04:00–06:00 (B8 eval ~40 min, B9 ~2 h, Kabyle table + eval ~1.5 h, then Kabyle adapter chain 4–5 h or B10 ~2 h).
- **Second lane on worker A** (GPU was idle because the main lane is CPU-bound): queue `queues/persistent_dgx1b.json`, worker
  `dgx1b`, runtime `worker-runtime/dgx1b`, tmux `upb-queue-dgx1b` (`/tmp/lane2.sh`, 3 × 8 h). Polling confirmed (heartbeat).
- **Agents launched (Opus), queueing into lane 2:** (E) encoder conditioning — E1 forward-only diagnostic of released UPB-23
  seeds under overlapping vs clean conditioning (pre-registered rule), E2 clean training manifest (start / rest split for all
  overlapping rows), E3 matched clean-conditioning retrain (gated on E1), E4 matched clean evaluation →
  `regression/night/E4_clean_retrain.*`; report `overnight/encoder_conditioning.md`. (R) evaluation recovery — clean evaluation
  sets and matched overlapping-vs-clean A/B for the UPB-23 headline evaluation, the main transfer conclusions and, if
  affected, G7 / short-utterance studies; verdict STANDS / CHANGED / INCONCLUSIVE per conclusion →
  `regression/night/R*`; report `overnight/eval_recovery.md`.
- Not queued (needs the A9 table first): a further guidance / EOS confirmation. Decide in the morning from `a9_guidance_joint.txt`.
- **Lane 2 on worker A verified running (≈22:30):** GPU 87 %, two lanes concurrent, 106 GB memory available. Queue order:
  E1 (done) → R1a (RUNNING) → R1b → R2 ×3 → R3 → R4 → R1c → R9 summary → E3 → E4 → E3b → E4b. The lane worker restarts itself
  (3 × 8 h), so E3–E4b run after the R jobs even past the first 8 h.
- **E1 RESULT (forward-only, released UPB-23 seeds, 350 affected + 135 control rows; rule fixed before the run): NO_EVIDENCE**
  under the pre-registered margin, but a small consistent overlap-specific effect: encoder-vs-teacher loss gap +6.7 % / +7.0 %
  (CI [+4.7, +9.1]; control ≈ +0.5 %), text sensitivity in the first 5 s −6.7 % / −6.6 % (control 0.7 %). The frozen teacher
  itself loses 23 % of its text sensitivity under overlap. A forward pass cannot exclude a training effect, so the matched
  retrain runs anyway (agent's choice, chain ≈ 3–4 GPU-h): E3 clean retrain, E3b control (same rows / hours, overlap put back —
  needed because the clean manifest loses hours: 21.1 → 14.1 h, rw −74 %, tr / lg −60 %, six rare segments dropped), E4 / E4b
  → `regression/night/E4_clean_retrain.*`, `E4b_clean_vs_ovlctl.*`; data `data/mls23clean`, checkpoints `checkpoints/enc_cond/`.
  Report `overnight/encoder_conditioning.md`.
- Fragility noted, not changed tonight: `jobs/common.sh` sets `RUNS` to the most recently modified `worker-runtime/*/runs`; with
  two lanes a main-lane job could resolve `latest` in the wrong lane if lane 2 creates a run dir in the same second. Check the
  B7 / A9 jobs for "SKIPPED" in the morning; fix by pinning RUNS per lane.
- Evaluation-recovery agent: jobs R1a–R9 queued and running; its report (`overnight/eval_recovery.md`) still pending.
- **Evaluation-recovery agent report:** clean evaluation set `data/eval_clean/` (581 of 666 `mls23/test` rows; 85 dropped where
  the cut failed). Matched A/B (target and text fixed; overlapping vs clean prompt), verdict from calibrated languages only.
  R1a overlap arm reproduces the published retention numbers exactly (teacher / s1 / s2 .130 / .136 / .127). Jobs: R1a / R1b
  (card retention claim), R2 ×3 (strict holdout ɡ, ɲ, ʒ), R3 (lolo5 held-out languages; only es calibrated), R4 (G7 guidance
  distillation), R1c (17 other languages, exploratory), R9 summary → `regression/night/R*`, `R_summary.txt`. Expected done
  ≈ 02:00, then E3–E4b. Not re-tested (NOT VERIFIED): nobantu / F3, non-strict holdout, other lolo5 / G4–G6 / H1 variants,
  short-utterance / EOS studies (prompts not mapped by the audit). Caveats: small calibrated counts (R2 ɲ: 29 items) → likely
  INCONCLUSIVE; a rate stuck at 0 / 1 can read STANDS from few items — check `items`. Report `overnight/eval_recovery.md`.
- **LLM activity stopped here.** No agents, watchers or waiters remain; three queue lanes run on their own.

## Results read at 02:45 on 2026-12-04 (recogniser / probes only, no listening; gates = content, voice, cap only)

- **G9 PASS: corrected replay removes the damage.** Tamil adapter 1500 steps on clean evaluation rows: paired PER on other
  languages −.021 [−.037, −.006], no language > +.10, voice −.003; replay-only +.007 [−.009, +.024] (was +.225 with the
  defective rows). lora500 marked FAIL only for cap rate +.057 (PER −.012) — look at it. Root cause (prompt = target file in
  replay rows) is now supported by the matched correction. Acquisition kept: ɻ .11 → .81, ɖ .61 → .93, ʈ .66 → .86–.91,
  ɭ .63 → .76–.89 (real speech .94 / .96 / .96 / .73–.87); replay-only = base. G8: table-only preserved up to 16,000 steps
  (−.006 [−.020, +.009]; evaluation rows with overlapping prompts).
- **Kabyle (CV17, 6.6 h): adapter acquires the pharyngeals and emphatics and passes the gate.** lora4000 vs base (probe rate of
  the marked member, validated cells): ħ|h .37 → .98, ħ|χ .66 → .97 (χ judged ħ .86 → .02), ʕ|ħ: ħ judged ʕ .63 → .03,
  q|k .16 → .72, zˤ .16 → .95, sˤ .00 → .55 (n 20), ðˤ medial / final .06 / .09 → .95 / .94 (real speech .87 / .85).
  GK1 PASS: other languages +.009 [−.002, +.021] at 4000 steps, +.000 at 1500. Table-only (frozen backbone) barely moves:
  ħ|h .44, q .15, ðˤ .19–.24 → for Kabyle the capability is NOT in the backbone (acquisition needed), unlike Tamil stops.
  Arms comparison (replay-only, table) K1-eval-2 running → GK2.
- **A9 joint guidance table** (`regression/night/a9_guidance_joint.txt`): served setting (g) first-phone-bad .52 / .44
  (Mixed23 / UPB-23) and trailing silence .10 / .04; joint 2 .21 / .24; two-branch tv3 .21 / .16 with echo not worse and lowest
  phone error on the echo set among 2-branch rules (.237 / .257); schedule 2×4-then-3 .26 / .23 with the lowest incomplete
  (.015 / .038); three-branch vt similar to tv3 at +50 % cost (UPB empties 0 vs .045 for tv3). No rule dominates on every
  column: tv3 best on onset, 2×4-then-3 best on completeness; read the paired sections before choosing.
- **Access-first (B7):** on unmodified Mixed23 realigned encoders reach ɻ .46–.59 (table-teacher .59, flow-only .46, B5b .55),
  not the .9 obtained on the adapted backbone → access-first alone is partial; flow-only costs +.049 PER pooled, table-teacher
  realign is neutral (−.004).
- **Evaluation recovery (lane 2, all 8 done):** card retention claim: seed 2 STANDS (DiD +.002 [−.006, +.009]); seed 1
  INCONCLUSIVE pooled (+.010 [−.004, +.025]; readers +.018, cs / en −.025); strict holdouts ɡ / ɲ / ʒ and G7: gaps unchanged in
  size (factorized − shuffled +.84 / +.67 / +.88 under clean prompts) but formally INCONCLUSIVE (small n). No conclusion reversed.
- Running: E3 clean encoder retrain (lane 2) → E4 → E3b → E4b; worker B: K1-eval-2 → GK2 → **B11** (corrected Tamil adapter
  to 4000 steps + eval + gate, queued 02:45; B10 alternatives will not run since G9 passed). Worker A main lane idle since 00:47.
- Cumulative acquisition stays blocked: gate lacks contrast-preservation, leakage, onset.
- **03:00 owner brief (continue until morning):** two Opus agents launched. (1) worker B: full adaptation gate
  (`regression/adapt_gate.py`: content, completeness / EOS, leakage [lower-bound detectors], onset, contrast preservation incl.
  twin confusion and degradation vs the ORIGINAL acquisition checkpoint), run on B9 / K1 / defective B3 references, gate jobs
  after G11 and GK2; cumulative Tamil → Kabyle (sequential with / without rehearsal, joint, independent references) queued
  behind BOTH full gates = PASS only; cost table with actual GPU seconds (`regression/night/acquisition_costs.*`); report
  `overnight/adapt_gate_and_cumulative.md`. (2) worker A main lane: Kabyle encoder realignment on the Kabyle-adapted backbone
  (KR1–KR5 + summary; checks first whether the 69-D features distinguish emphatics at all), preservation on clean-conditioning
  rows; report `overnight/kabyle_realign.md`. Lane 2 continues E3 → E4 → E3b → E4b.
- **Kabyle realignment agent report (≈03:30):** KR1 running on worker A main lane (GPU 86 %), then KR2 realign 800, KR3
  replay-only control, KR4 eval, KR5 preserve23 (clean conditioning), KR9 summary (ACCESS_RESTORED / PARTIAL / NOT_RESTORED;
  PRESERVED / DEGRADED) → `regression/night/KR*`; ≈ 2.3–2.7 GPU-h. Merged backbone `checkpoints/kab1b_merged/hf_v3_kab_lora4000`
  (forward check vs base + delta: max diff 0.0). FINDING (CPU): the encoder's 69-D features DO keep ˤ (the loss is only in the
  scoring segmenter), but the columns `pharyngealized` and `place_pharyngeal` were never active in UPB-23 training and are
  still at random init → emphatics / ħ / ʕ sit in an untrained direction (emphatic-vs-plain distance .18–.23 vs ≥ .37 for
  trained contrasts); realignment with Kabyle rows trains exactly these columns. Side defect: `ç` is `unknown_symbol` in
  feature v1 (2,665 Kabyle tokens). Report `overnight/kabyle_realign.md`.
- **Full adaptation gate (agent, ≈04:00; rule frozen before any run, sha dd3d752c; `regression/adapt_gate.py`, tables
  `regression/night/adapt_gate_*`):** five dimensions; a PASS always carries the flags `leakage_evaluator_uncalibrated` and
  `contrast_original_languages_not_measured`. Known-bad references FAIL as they should (defective adapter: content; defective
  replay-only: content, empties, leakage echo +.151, all Tamil twins rise); table-only PASS with flags.
  **Tamil lora1500 (B9): INCONCLUSIVE** — content PASS, onset PASS, twins PASS (all fall), leakage not detected, but 1–2-frame
  empty outputs on 3 Tamil items (empty +.008 [0, .019], limit .01).
  **Kabyle lora4000 (K1): FAIL on twin confusion** — plain h judged ħ .40 → .63 (+.23 [+.03, +.43], 44 items; +.08 / +.17 /
  +.23 at 500 / 1500 / 4000 steps), reproduced on the second evaluation; content PASS, other twins fall. So the earlier
  content-only PASS was not sufficient, as warned. **Cumulative chain (CUM-prep → seqR / joint / seqN, ≈ 4.6 GPU-h, prepared
  and dry-run) stays PENDING: AGK2 will FAIL.** Costs (`regression/night/acquisition_costs.*`): Kabyle adapter 4000 steps =
  1,746 GPU-s (46.8 h audio fed, 6.6 h unique); Tamil adapter 1500 steps = 712 GPU-s (ɻ .81; .69–.78 at 500); Tamil table-only
  16,000 steps = 4,624 GPU-s for ɻ ≤ .68; evaluation ≈ 0.7–1.1 s per utterance. Report `overnight/adapt_gate_and_cumulative.md`.
- **Follow-up launched (agent, worker B):** diagnose the h → ħ confusion on CPU (is the base rate .40 / the rule-derived h label
  credible? exposure h 476 vs ħ 1,707 tokens; leak into replay languages' h?) and queue one matched fix (≤ 2 GPU-h) with content
  + full gate; no rewiring of CUM-prep without owner approval. Report `overnight/kabyle_twin_fix.md`.
- **Kabyle h → ħ diagnosis (agent, ≈05:00; probes only):** the FAIL is real, evaluator not repaired. 22 sentences × 2 seeds,
  24 h tokens, 21 speakers, 22 words; leave-one-word-out rise +.16 to +.28; labels genuine (real recordings: h judged ħ .083).
  Mixed23 makes no h / ħ distinction (h .40, ħ .37); the adapter pulls h towards ħ (.625; replay-only control stays .40).
  Exposure in fed rows h 476 vs ħ 1,707. No sign of leak into other languages' h (.326 → .347; exploratory, probe does not
  transfer: real German h judged ħ .71). **Fix queued: K2** = `run/kab1c`, identical to K1 but h-bearing Kabyle rows drawn 3×
  (h : ħ exposure 0.28 → 0.90): K2-kab1c-lora → K2-kab1c-eval → GK3 → AGK3-kab1c-c4000-fullgate → K2-kab1c-costs, ≈ 1.2 GPU-h,
  after AGK2. With 22 sentences a PASS needs h ≤ ~.30; partial improvement will read INCONCLUSIVE. To bind the cumulative chain
  to the fix (NOT done, owner decision): CUM-prep depends → AGK3; `regression/cumulative/cum_jobs.sh` line 16 reads AGK2; arms
  must be rebuilt from `run/kab1c`. Report `overnight/kabyle_twin_fix.md`.
- **LLM activity stopped (≈05:00).** Running without supervision: worker A main lane KR1–KR9 (Kabyle realignment), lane 2
  E3 → E4 → E3b → E4b (clean UPB-23 retrain), worker B B11 / G11 / AG11 → AGTA → AGK2 → K2 chain. Morning: `scripts/morning.sh`
  plus `regression/night/{adapt_gate_*,KR_summary.txt,E4*.txt,acquisition_costs.txt}` on the workers.
- **Owner GO (≈05:15) for conditional autonomous continuation:** if the balanced Kabyle fix (AGK3) AND the corrected Tamil
  checkpoint (AGTA) both PASS the full gate, cumulative acquisition may launch without waiting; gates must not be weakened and
  INCONCLUSIVE must not be promoted; if the balancing fails → targeted contrastive objective preserving h and ħ, matched
  controls, bounded GPU; Tamil empties → check EOS calibration vs acoustic failure. Two agents launched on worker B:
  (1) `CUM2-*` chain rebuilt from `run/kab1c`, bound to AGTA + AGK3 = PASS only (old `CUM-*` entries left untouched and never
  unlocked), and a contrastive branch that runs only on AGK3 FAIL / INCONCLUSIVE (≤ 2.5 GPU-h); report
  `overnight/conditional_continuation.md`. (2) Tamil empty outputs: characterisation + pre-registered decisive test
  (EOS suppressed in the first frames; EOS_CALIBRATION / ACOUSTIC / INCONCLUSIVE) and, if calibration, a prepared head repair
  with a new evaluation under the same frozen gate; report `overnight/tamil_empty_eos.md`.
  Note: as wired, a Tamil gate that stays INCONCLUSIVE keeps the cumulative chain blocked (intended).
- **Conditional branches wired (agent, 04:06 UTC; gate rule unchanged, sha dd3d752c):** `CUM2-*` (11 entries, arms rebuilt
  from `run/kab1c` in `run/cum_tk2`, scripts `regression/cumulative2/`, ≈ 4.2–4.6 GPU-h) needs AGTA-select AND AGK3 = PASS.
  **AGTA-select already ended INCONCLUSIVE** (Tamil lora1500 selected; only open dimension = 1–2-frame empties +.0081
  [0, .019] vs limit .01) → the cumulative chain is blocked on the Tamil side and was not worked around. Contrastive branch
  `KC-kab1c-twin-*` (5 entries, ≈ 1.6 GPU-h, cap ≈ 2.3) runs only if AGK3 is FAIL / INCONCLUSIVE with twin confusion still
  open: new trainer `regression/kab_contrast/train_r1_twin.py` adds a margin term on Kabyle rows with h / ħ (text with h ↔ ħ
  swapped must fit the real audio worse than the true text, both directions; weight 5e-4, margin 6.0 fixed from CPU
  calibration; unit check PASS; weight 0 = bit-identical to the original trainer). Limits: cannot constrain free-running
  generation; one weight only. Finding: the h → ħ drift is NOT in the text-table rows. Report
  `overnight/conditional_continuation.md` (decision table).
- **State at 05:25 UTC (worker B queue healthy; keeper restarted the worker at 03:49 CET as designed).**
  **K2 (Kabyle, h rows drawn 3×): the h drift is gone but the gate is INCONCLUSIVE, not PASS** — h judged ħ .396 → .375
  (−.02 [−.21, +.17], 44 items; K1 was .63), ðˤ|ð medial twin +.055 [−.02, +.13] inconclusive, frames −8.6 % on replay rows
  inconclusive; content +.003 [−.007, +.014] PASS, empties 0, cap −.03, long trail −.20, onset PASS, leakage not detected
  (lower bound), other twins fall (χ judged ħ .86 → .05, ħ judged ʕ .63 → .03). Not promoted. Because AGK3 is INCONCLUSIVE
  the contrastive arm KC is RUNNING (→ eval → gate → full gate → costs).
  **Tamil full gates:** AG11 (lora4000) INCONCLUSIVE (empty +.010 [.002, .021], onset inconclusive); AGTA INCONCLUSIVE →
  CUM2 blocked. **Tamil empties (agent, CPU, pre-registered rule): INCONCLUSIVE** — 5 of 8 failing outputs recover when the
  early stop is suppressed (< 70 % needed). `out_eos` is frozen in the trainer and absent from deltas (the adapted model reads
  Mixed23's head). Base never produces empties; adapters show a single EOS-logit spike at frame 1–2 (up to +13). Failures on
  4 short items of 2 speakers (lora4000: 6 / 46 on items ≤ 16 phones, 0 / 366 on longer; speaker and length confounded). Two
  2-word items recover 5 / 5 (early-stop false positive); the single word *pˈinnʌr* does not (base itself seems to repeat the
  prompt text there; recogniser only). Head-refit chain prepared by the agent and queued by me after KC as a bounded
  experiment (≈ 40 GPU-min): TAE-dump → TAE-fit → TAE-eval → TAE-gate → TAE-fullgate (same frozen gate). No cumulative
  binding to TAE or KC: owner decision. Report `overnight/tamil_empty_eos.md`.
- **LLM activity stopped (05:30 UTC).** Unattended: worker B KC chain → TAE chain; worker A KR chain and lane-2 E chain.

## Read at 06:30 UTC, 2026-12-04

- **Clean-conditioning UPB-23 retrain (E3 / E3b / E4 / E4b; clean conditioning only; `regression/night/E4*.txt`):** calibrated
  pooled PER teacher .160 / released seed1 .161 / clean retrain .148 / overlap-control retrain .152. Clean − released
  −.014 [−.028, −.001] (n 60); clean − overlap-control (same rows / hours; isolates conditioning) −.005 [−.013, +.004]: no
  measurable conditioning effect in calibrated languages; first-phone errors .23 → .15 (clean) / .20 (control). Exploratory
  languages: clean +.012 [+.004, +.020] worse than released, and +.011 vs control, rw +.096 (rw lost 74 % of its hours in the
  clean manifest). Reading: overlapping conditioning did not measurably harm the released encoder on calibrated languages;
  the clean manifest as built costs data in low-resource languages. No case for replacing UPB-23; fix the manifest builder
  (keep hours) before any future training. Retrain cost: E3 70 min, E3b 104 min wall on a shared GPU.
- **Kabyle realignment (KR):** preservation PRESERVED — adapted backbone + realigned encoder vs Mixed23 + UPB-23, calibrated
  pooled −.007 [−.025, +.011] (n 164); realigned encoder on Mixed23 −.015 [−.031, −.002]; adapted backbone + table +.007.
  ACCESS not read: KR4 was killed by its 3,600 s timeout (GPU shared with lane 2); requeued as `KR4r` (timeout 12,000 s) +
  `KR9r` summary on the now idle main lane. GPU wall so far 2.9 h.
- **Kabyle contrastive arm (KC):** trained (41 min wall), evaluation running, then GKC → AGKC → costs → TAE chain (Tamil head
  refit). Worker A lane 2 finished.
- **Owner brief 2026-12-04 morning (≈06:45 UTC):** finish KC evaluation, Tamil EOS repair, Kabyle realignment; separate real
  failures from low power — more independent evaluation items before more training, thresholds unchanged; GO to reconnect and
  launch cumulative acquisition if the Kabyle candidate and the EOS-repaired Tamil candidate pass the required gates; STIT:
  mandatory post-adaptation EOS check, coverage-loss audit for manifest cleaning, integrate contract validator and
  preservation gates after review, record balanced / contrastive recipes; released UPB-23 unchanged; remaining clean-conditioning
  evaluations; playbooks updated; no public model releases.
  Three Opus agents launched: (1) worker B — LOW_POWER / REAL_EFFECT table, pre-registered extended independent evaluation
  sets (Kabyle h-bearing and thin twins; Tamil short items from many speakers), extended gates with the frozen rule, selector
  jobs and `CUM3-*` chain bound to PASS only → `overnight/power_and_reconnect.md`; (2) Mac — STIT (EOS-calibration dimension
  with short-utterance stratum, `coverage-loss` command, twin-confusion + low-power reporting, recipes doc; local commits,
  no push) and private playbooks / PLAN / STATE → `overnight/stit_and_playbooks.md`; (3) worker A lane 2 — extended
  clean-conditioning A/B with more calibrated items and remaining affected conclusions → `overnight/eval_recovery2.md`.
  Still owed by me: review + push of the STIT commits (after agent 2), reading KR4r / KR9r, AGKC, TAE.
- **STIT pushed (reviewed by me: 477 tests pass, no private patterns, clean commit messages): GitHub `main` 440efd3 → 06ba2d8**
  (4 commits: `stit training-contract`, `regress --adaptation backbone` with six required dimensions incl. `eos_calibration`
  with a short-utterance stratum and twin confusion via `--acquired LANG:MARKED|UNMARKED`, low-power vs possible-effect labels,
  `stit coverage-loss BEFORE AFTER`, cases `replay-self-prompt`, `mixed-relation-in-role`,
  `adapter-readout-without-preservation`, `post-adaptation-eos-short-utterances`, `twin-confusion-after-acquisition`,
  `cleaning-coverage-loss`, `docs/recipes-acquisition.md`, replay case study now SUPPORTED). Not yet run on real manifests;
  lab copy `~/stit-integration/` not updated. Open choices (defaults kept): EOS margin .02 / N 16 in STIT vs .01 in the
  private frozen gate; twin confusion only when `--acquired` is given; dimension row = worst gate; `coverage-loss` FAILs on
  loss of a single-token phone. Playbooks updated by the agent: `ACQUISITION_PLAYBOOK.md` §6.1–6.8, `EOS_PLAYBOOK.md` §7–8,
  dated blocks in `PLAN.md` / `STATE.md`. Notes `overnight/stit_and_playbooks.md`.
- **Extended clean-conditioning A/B (agent; lane 2 on worker A, R1x-headline-readers RUNNING since 06:51 UTC):** 720 new
  independent items (readers 113 from 18 unseen speakers; cs / en continuation 607), pre-registration
  `regression/eval_recovery2/PREREG_20261204.md`, rule ±.02 unchanged. Built vs needed: headline seed 1 vs teacher 395 (needed
  325 at the current estimate); strict ʒ 244 (176 for CHANGED, 432–910 for STANDS); strict ɲ 209 (200 / 1,379–2,376); G7 179
  (207–307 / 912–1,380); ɡ and lolo5 not extended (no more clean items) → LOW_POWER. Queue: R1x ×2, R2x ×2, R4x, Rx9
  summary, ≈ 3.5 GPU-h → `regression/night/Rx_summary.*` (refreshed after every job). Stand without re-test: short-utterance
  word / carrier studies (voicebank prompts with unrelated text). Affected and NOT re-tested: the EOS dump / fit / confirm
  `mls_` sentence items (window-of-target prompts). Non-strict holdout (independent-prompt calibrated items, no A/B):
  factorized − shuffled ɡ +.72, ɲ +.73, ʒ +.44 (n 13–30). NOT RECOVERABLE with the current evaluator: nobantu F2 / F4,
  F3 clicks / lateral (needs per-language recogniser calibration: ≥ 30 gold-IPA native recordings, real-speech floor,
  minimal-pair validation). Report `overnight/eval_recovery2.md`.
- **Power analysis and reconnection (agent; worker B queue 258 → 291 entries; pre-registration
  `regression/power_x/PREREG_20261204.md` hashed before generation; frozen rule unchanged; projections only, nothing generated
  yet):** K2 h judged ħ = LOW_POWER (44 item-seeds; ~104 needed; extended set ~596); K2 ðˤ|ð medial borderline (+.055, point
  estimate over the .05 fail limit; needs ~230–340); K2 replay output length −8.6 % real shortening, would need ~1,300 replay
  items → will probably stay INCONCLUSIVE; **B11 empty outputs = REAL_EFFECT** (+.010 [.002, .021], short items of 2 speakers;
  more items cannot make it pass); B11 onset / length LOW_POWER. No training queued for LOW_POWER dimensions.
  BUG found: `TAE-fit` waited for status COMPLETE but the worker records PASS → would never run; agent appended `TAE2-fit`
  (same script) instead of editing. Extended sets `run/{kab1c_x,kab1b_x,ta3_x}`: Kabyle 240 new h-bearing sentences (166
  speakers; real recordings: h judged ħ .104 [.068, .143] → cell usable); Tamil 150 new items, but all 50 short non-training
  recordings belong to the same 2 speakers (confound bounded, not removed). Chain: extended evaluations (≈ 2.2 GPU-h) → full
  gates → selectors (Kabyle: KC if PASS else K2, only if known-bad K1 still FAILs; Tamil: EOS-refit candidate if PASS else
  B11) → `CUM3-prep` (both selectors PASS) → seqR / joint / seqN with per-arm head refit if the refit candidate is selected
  → full gates vs ORIGINAL checkpoints → costs (≈ 4.4–5.3 GPU-h). Any PASS keeps the two limitation flags. Report
  `overnight/power_and_reconnect.md` (decision table).
- **LLM activity stopped (≈08:30 UTC).** Unattended: worker B KC gates → TAE / TAE2 → extended evaluations → selectors →
  CUM3 (conditional); worker A main lane KR4r → KR9r; lane 2 R1x … Rx9. Next reading: `regression/night/` on both workers
  (`adapt_gate_*`, `KR_summary.txt`, `Rx_summary.txt`), `scripts/morning.sh`.
- **KR4r RESULT (07:00 UTC; `regression/night/KR4_kab_realign.txt`; probes only): ACCESS_RESTORED.** On the Kabyle-adapted
  backbone the released UPB-23 cannot access the new phones (ðˤ .00, zˤ .00, q .23, ħ|h .62) while the backbone's table can
  (.96 / .96 / .71 / .99); 800 realignment steps (982 s trainer time) restore it: ðˤ .96, zˤ .96, q .78, ħ|h .99, ʕ|ʁ .92;
  the replay-only control does not (.01 / .08 / .25 / .61). Same on novel words. Preservation PRESERVED (−.007 [−.025, +.011]).
  The h false alarm stays high on the adapted backbone (table .57, realigned .52; base .33): the h → ħ drift of K1 is in the
  backbone, as the gate found. On unmodified Mixed23 the realigned encoder gains only partly (ʕ|ʁ +.40, ðˤ +.22). Replicates
  the Tamil access-vs-acquisition result on a second language. (KR9r summary did not refresh — output-exists guard; the KR4
  table carries the verdict.)
- 07:15 UTC queue state: worker B AGKC full gate RUNNING (waits for probes) → KC costs → TAE-dump → TAE2-fit → PX extended
  evaluations / gates / selectors → CUM3 (conditional). Worker A lane 2: R1x-headline-readers RUNNING, 4 more + summary.
  Worker A main lane idle.
- **Handoff written (≈07:45 UTC): `HANDOFF.md`** — rules, infrastructure, what is established, queue reading guide, open
  questions Q1–Q5 with hypotheses / decisive experiments / controls / readings / alternatives (cross-lingual reuse,
  post-adaptation guidance + EOS procedure, selective control, cumulative, compositional access), STIT-on-real-data tasks,
  owner decisions pending, housekeeping. Agent launched for **H1** (generation-only cross-lingual / novel-context reuse of
  Kabyle phones on worker A main lane, ≤ 90 GPU-min, pre-registered) → `overnight/reuse_h1.md`,
  `regression/night/H1_reuse.*`. Start the next session from `HANDOFF.md`.
- **H1 queued and generating (agent; worker A main lane, started 08:40 UTC):** `H1-reuse-gen` (≈ 3,100 generations, ≈ 1.3 s
  each) → probe scoring on CPU → `H1-reuse-summary` → `regression/night/H1_reuse.{txt,json}` expected ≈ 10:00–10:30 UTC.
  Pre-registration `regression/reuse_h1/PREREG_H1_20261204.md`. Items: 322 pairs (calibrated hosts: q|k 60, zˤ|z 52, ðˤ|ð 41,
  ʕ|ʁ 32, ħ|h 15), nonce words in vowel contexts unseen in Kabyle rows (q 22, zˤ 22, ʕ 16), 40-pair tag × voice 2 × 2.
  Probe usability on REAL host speech (checked first): q|k usable in all 10 hosts (false alarm ≤ .04); zˤ|z only de, fr, it,
  nl; ʕ|ʁ only fr; ðˤ|ð (Spanish ð judged ðˤ .26) and ħ|h NOT usable → INCONCLUSIVE everywhere. Tokenizer finding: marked
  phones have their own table rows (emphatic = plain letter + shared `ˤ` row), but the edit re-segments neighbours in the
  table path (`ko` → `q`, `o`), so table comparisons mix the phone change with re-segmentation; the encoder path does not.
  Correction to HANDOFF section 4 / 5: the Tamil version CAN run on worker A with the older ta2 adapter + B5b realigned
  encoder + Tamil probes + Hindi rows (only B11 is on worker B); steps in `overnight/reuse_h1.md`; first step = check the
  ʈ / ɖ probes on real Hindi speech. Not queued.

## Read at 09:50 UTC, 2026-12-04 (probes / recogniser, no listening)

- **H1 RESULT (cross-lingual reuse of Kabyle phones; `regression/night/H1_reuse.txt`; cross-language probe use is
  EXPLORATORY):** **q|k BOUND** — in calibrated host languages the candidate (adapted + realigned encoder) gives
  d = hit − false alarm = .10 [.03, .18] vs .715 in Kabyle (table .07, floor .02; de .3, es .2, others ~0). **zˤ|z PARTIAL**
  — d .21 [.08, .33] vs .87 in Kabyle (table .24; de .43, fr .14, it .06; released encoder −.03, floor .05).
  ʕ|ʁ: the floor model also responds (d .66 in fr) → uninformative. ðˤ|ð, ħ|h: no usable host cell. Reading: the acquired
  capability is largely bound to the Kabyle condition, not freely reusable (alternative A1 of HANDOFF Q1). Next decisive
  step = the pre-registered 2 × 2 (Kabyle tag vs host tag × Kabyle voice vs host voice) — read that section of the H1 table
  first (not read by me) — then the Tamil version with Hindi-calibrated ʈ / ɖ probes; if binding is confirmed, the cheapest
  causal test is acquisition with mixed-language rows carrying the phone.
- **KC (contrastive margin term) RESULT:** h judged ħ .396 → **.062** at 4000 steps (−.33 [−.48, −.19], twin cell PASS;
  K2 balanced only: .396; K1: .63; real speech .08–.10) — the model now SEPARATES h from ħ, better than base. At 1500 steps
  .208 and all twin cells PASS. Content PASS (+.010 [−.002, +.022] at 4000; +.001 at 1500), empties 0, onset PASS. Still
  INCONCLUSIVE overall: replay output length −8.8 % at 4000 (same as K2; +6.7 % n.s. at 1500) and ðˤ|ð medial twin +.062
  [−.01, +.14] at 4000 (PASS at 1500). The contrastive recipe works for the h / ħ pair; the length shortening and the ð
  drift are properties of the 4000-step Kabyle adaptation, not of the recipe. KC-1500 is the cleanest Kabyle candidate so far
  (only the length dimension open, LOW_POWER). Extended-set gates (PX) running: PX-kab-eval done, PX-k1-eval running.
- **Extended clean-conditioning A/B (`regression/night/Rx_summary.txt`):** card retention claim **STANDS** for both seeds on
  the extended pool (seed 1 DiD +.001 [−.008, +.011], seed 2 −.005 [−.011, +.001], n 395). By stratum: readers seed 1
  +.013 [+.003, +.025] (LOW_POWER), cs / en continuation seed 1 CHANGED −.033 [−.049, −.019] (the encoder is BETTER relative
  to the teacher under clean prompts). Strict holdout ɲ CHANGED in the favourable direction (factorized − shuffled gap
  +.426 → +.524); ʒ gap +.81 → +.85 (LOW_POWER for STANDS). G7 extended run in progress. No conclusion weakened.
- TAE-dump and TAE2-fit done (Tamil head refit exists); Tamil extended evaluation / gate not yet run.


## 2026-12-04 ≈10:00–10:50 UTC — independent reviews, H1KV, two-track plan

- Independent reviews: Codex gpt-6.2-sol (xhigh, network-off, read-only outside its dir) and a parallel Opus agent on the
  same snapshot (`~/upb-codex-review/evidence/`, text only, ≈10:00 UTC). Saved in `reviews/20261204/`; cross-review
  `reviews/20261204/CROSS_REVIEW.md`. Coordinator re-checks: Kabyle replay-only 4000 content +.068 [.042, .100] FAIL and
  empties +.132 FAIL; Tamil replay1500 empties +.106 FAIL (CONFIRMED in the gate files); H1 2×2 hits rise with the
  Kabyle voice while false alarms stay flat (CONFIRMED).
- H1KV (worker A main lane, pre-registered `regression/reuse_h1kv/PREREG_H1KV_20261204.md`, rule amended before
  generation after a synthetic smoke): Kabyle-voice cells for all control systems, 38 complete pairs.
  VE candidate +.158 [.000, .324], table +.237 [.077, .405], released encoder +.079, replay realign +.026, floor −.026
  (floor hit .16 / fa .18 with the Kabyle voice vs .00 / .00 with host voices). DID vs floor +.184 [−.026, .385] →
  INCONCLUSIVE between V1 (acquired, voice-gated) and V2/V3 (accent / probe). Scientific reading: V1-leaning; the probes
  are voice-biased on a non-acquired model. Per the owner's rule → more items first (U1 = H1KV-x).
- R4x-g7-guidance-nj and Rx9 summary done (lane 2, 10:20 UTC).
- New documents: CURRENT_STATUS.md, IDEA_INVENTORY.md, INTEGRATION_PLAN.md, UNIVERSAL_BACKBONE_ROADMAP.md; HANDOFF / STATE /
  PLAN dated blocks added.
- ≈10:55 UTC: U1 = H1KVX-kabvoice-power queued on worker A main lane (pre-registered `regression/reuse_h1kv/PREREG_H1KVX_20261204.md`;
  58 new pairs, 111 texts × 5 systems, generation only; readout = unchanged `h1kv_summary.py`, smoke on existing scores
  reproduces H1KV exactly). Outputs `regression/night/H1KVX{,_newonly}.txt`. Next on worker A: U2 prompt decomposition,
  U3 held-out emphatic (scripts to prepare).

## 2026-12-04 ≈11:05 UTC — U1 H1KV-x result (pre-registered, `regression/reuse_h1kv/PREREG_H1KVX_20261204.md`)

96 complete pairs (q|k 59, zˤ|z 37), 83 units, generation 555 texts in 326 s. Voice effect (Kabyle voice − host voice, d):
candidate kab+realign +.271 [.160, .382]; kab+table +.365 [.255, .479]; floor base+upb −.042 [−.110, .021]; replay
realign +.010; released encoder on adapted backbone +.031. DID(candidate − floor) **+.313 [.182, .442]** → **V1 supported**
(the voice effect is specific to the acquired backbone: the acquired capability is gated by the voice); DID vs replay
realign +.260 [.13, .39] → encoder realignment needed under the Kabyle voice. New-pairs-only sensitivity (58 pairs)
replicates: DID +.397 [.226, .567]. Floor: hit .15 / fa .16 with the Kabyle voice (probe/accent bias, d unchanged).
- Scientific: the Kabyle-acquired q / zˤ are produced in host-language sentences mainly when the voice prompt is a Kabyle
  speaker (candidate d .146 host voice → .417 Kabyle voice; in-language Kabyle .715). The binding is to speaker/voice
  conditioning, inside the adapted backbone (table path equally gated), not the language tag. Not yet separated: speaker
  identity vs the prompt's phonetic content/accent (U2, queued by the DGX1 agent). Limits: Kabyle probes validated on
  Kabyle speech only (U6 pending on native Arabic speech); one seed; no listening.
- Engineering: single-donor acquisition gives a voice-gated capability; any reuse use case must supply a donor-like
  voice — not a universal capability.
- Release-readiness: none (research only; no gate involved).
- Implication: U7 (Kabyle-only vs Kabyle+Arabic vs Kabyle-more-speakers) is now the decisive next causal test; U8
  (speaker-invariant objective) moves up if U7's arms stay voice-gated.

## 2026-12-04 ≈11:05 UTC — donor atlas + pilot design delivered (agent; `DONOR_ATLAS.md`, `PILOT_COVERAGE_VS_CONVENTIONAL.md`,
worker B `regression/donor_atlas/`)
- The old `mixed23_exposure.json` extractor collapses 132 labelled phones into 49 (1.14 M tokens mis-assigned: strips ʼ ʰ ʱ
  ʲ ʷ, ç → c) → use only the STIT atlas (`stit.ipa-seg/1`). New label defects: Korean labels without aspirated/tense stops
  but with q ɹ ð f (English G2P fallback suspected); Hindi breathy written with ʰ; Amharic / Hausa lack labialised series.
- Speaker ids exist only for MLS rows (de es fr it). Unique hours: hi 4.97 h, sn 7.15 h (×37 repeats).
- Set-cover (K = 6, validated contrasts × ≥ 2 independent languages): ar → kab → sd → ig → ta → ka gives 10/12 contrasts
  redundant vs 4/12 for a popularity selection (cmn ar bn ur pa te); ar + kab + ta (on hand) already 10/12.
- Pilot Stage A (= U7): Kabyle 40 speakers vs Kabyle + Arabic 40 vs Kabyle 120 speakers, 3 h each, marked tokens matched
  (~6 GPU-h seed 1). Stage B coverage (ar sd ig) vs conventional (cmn ar bn), Tamil + Kabyle held out (~16 GPU-h; needs
  an instrument tranche + owner GO for downloads). Power: ≥ 150 units per comparison for .90 power at Δd .15.
- Timestamp note: earlier "UTC" labels written today by the coordinator were Mac local time (UTC+1); corrected to UTC
  (worker clock). Agent reports use worker UTC.
- ≈11:10 UTC: DGX1 agent queued U2-voice-prompt-decomposition (main lane, RUNNING; PREREG `regression/reuse_u2/PREREG_U2_20261204.md`
  sha 765df16b, rule amended before queueing), K2C-s-to-sh-clean / K2C-l-to-r-clean (after U2; PREREG `regression/shared_symbol_u5/PREREG_K2C_20261204.md`
  sha db2ffb51), U3 held-out ðˤ chain on lane 2 (U3-ho → U3-sh → U3-ne (no-emphatic control) → U3-holdout-eval; PREREG
  `regression/holdout_u3/PREREG_U3_20261204.md` sha 1480230e). U5 shared-symbol probe: design only (needs a VOT measure,
  absent from STIT). Report `overnight/dgx1_u2_u3_u5.md`.

## 2026-12-04 ≈11:15 UTC — worker B: Tamil EOS head refit FAILS extended preservation (PX-ta-probes = preserve gate)
Run `PX-ta-probes-20261204T114742Z` (gate on PX-ta-eval, n 460 paired, extended set): **lora4000eh (B11 + TAE2 refitted
head) FAIL pooled +.038 [.019, .056], de es fr it nl pt each > +.10**; lora4000 (B11, original head) PASS −.016
[−.029, −.003]. Worker B GPU at 0 % is expected (CPU-only full gate + probe scoring). Chain unaffected by design:
PX-ta-fullgate runs with SELECT_FALLBACK=lora4000; nothing unlocks on FAIL.
- Scientific: a head refit fitted on Tamil-only trajectories transfers badly to other languages (likely premature /
  wrong stops; completeness dimension of the full gate to confirm). Q2 ("head refit = standard post-adaptation step")
  must be amended: fit on multilingual free-running trajectories (acquired + replay languages), and always gate it.
- Engineering: TAE2 head not usable; B11 with original head remains the Tamil candidate (Tamil short empties INCONCLUSIVE).
- Release-readiness: no Tamil candidate passes the full gate yet.

## 2026-12-04 ≈11:25 UTC — owner directive: constructive research persistence; two mechanism-change programs launched
- Owner principle (binding): failed implementation ≠ failed hypothesis; INCONCLUSIVE ≠ negative; change the mechanism,
  not parameters; execute bounded follow-ups now; keep scientific / engineering / release conclusions separate.
- Worker B second lane created (coordinator): queue `persistent_dgx2b.json`, worker `dgx2b`, tmux `upb-queue-dgx2b`,
  launcher `/tmp/lane2b.sh` (3 × 8 h from 12:21 CET), runtime `worker-runtime/dgx2b`. Reason: main lane was running a
  CPU-only full gate while the GPU idled. Main lane (PX → selectors → CUM3) untouched.
- EOS repair program (agent, worker B lane 2; report `overnight/eos_repair.md`): multilingual refit, preservation-constrained
  residual refit, EOS floor, joint `out_eos` training; also tested on replay-only checkpoints (general post-adaptation
  mechanism: frozen head + drifting states). ≤ 4 GPU-h.
- Voice-invariance program (agent, worker A; report `overnight/voice_invariance.md`): activation patching / latent
  direction to localise the voice gate, then training arms (prompt dropout on marked rows, LoRA excluding voice-gating
  layers, cross-speaker prompting) read with the H1KV-x protocol; listening pack of H1KV-x pairs. ≤ 5 GPU-h.

## 2026-12-04 ≈11:40 UTC — U6 Arabic donor corpus + probe generalisation (agent; `overnight/arabic_donor.md`)
- Corpus: Common Voice 17 Arabic (CC0; mostly already on worker A; +0.5 GB test/validation shards), 970 test speakers.
  FLEURS ar_eg (CC-BY-4.0) and MASC (CC-BY-4.0) for realisation checks only. Rejected: non-commercial / no-derivatives /
  gated corpora; one corpus with conflicting licences. No permissive two-dialect corpus with speaker ids found.
- Own G2P `ar_g2p.py`: consonant targets certain from script; short vowels reliable only on vowelled text (77 % rows guessed).
- STIT audit: 203 bad rows removed, 0 duplicates, 24 same-speaker repeats removed; coverage-loss and training-contract pass
  (transcript-rate WARNING on 875 rows). `phone_string` merges emphatics with plain consonants (known defect → use stit.ipa-seg/1).
- **U6 (pre-registered, 195 held-out native speakers; usable = hit ≥ .8 and FA ≤ .15): Kabyle probes generalise to
  non-Kabyle voices** for q|k .91/.01, ħ|h .985/.12, ħ|χ .98/.04, ʕ|ħ .98/.01, ʕ|ʁ .86/.01, ðˤ|ð .84/.03 (88 tokens);
  sˤ|s INCONCLUSIVE (.74); tˤ, dˤ no working probe. Egyptian readers: ظ realised z-like (label mismatch); ق misses k-like.
  → Scientific: the H1 / H1KV-x readings on q are not a Kabyle-voice probe artefact (strengthens V1: voice-gated capability).
- Manifests `~/disk/ft-audio/ar_donor_20261204/manifests/`: `ar_train_k1match.jsonl` 8,421 rows, 10 h, 657 speakers
  (2–7× K1's fed tokens for q ħ ʕ sˤ tˤ; ðˤ thin, 458), `ar_eval.jsonl` 200 held-out speakers.
- Coordinator decision (vowel policy): U7 uses VOWELLED-ONLY Arabic rows (13.2 h, 159 speakers) so labels are certain in the
  arm being compared; diacritiser / vowel-masked loss kept as later options if token matching fails.

## 2026-12-04 ≈11:45 UTC — PX extended full gates and selectors (worker B main lane)
- Tamil (PX-ta, n 460 content / 570 completeness): B11 lora4000 FAIL on empty +.012 [.004, .022] only (content −.016 PASS,
  long trail −.374, twins all PASS); lora4000eh (TAE2 head) FAIL content +.038, empty +.025, last phone +.263, replay frames −.275.
- Kabyle (PX-kab, n 404): KC t4000 INCONCLUSIVE — content +.006 [−.002, +.015] PASS, twins/onset PASS; only frames_rel_replay
  −.069 [−.102, −.034] (≈7 % shorter replay outputs; lower bound just past −.10). K2 k2c4000 similar (−.078). K1 FAIL (twin; as before).
- Selectors: PX-sel-ta FAIL, PX-sel-kab FAIL (NO_CANDIDATE_PASSED) → CUM3-prep stays blocked (correct; nothing promoted).
- Correction (EOS agent, CPU read of the fit set): TAE2 was NOT a Tamil-only fit — 108 / 171 fit items are non-Tamil; the
  mismatch is the PROMPT PATH (fit trajectories used the playbook's prepared voice prefix up to 10 s; gate generation uses the
  first 5 s of the assigned prompt). TAE2 shortens non-Tamil outputs (21–50 % below 0.8× length) and worsens Tamil empties;
  the frame-1–2 spike never occurs on Tamil training rows (0/34), so no row-disjoint refit can learn it. CUM3's EOS dump copies
  the same path mismatch (latent bug, CUM3 not running).
- Scientific: Tamil acquisition (twins, content) and Kabyle KC selective control both hold on the extended sets; the remaining
  blockers are completeness (Tamil short empties; Kabyle ~7 % shortening). Engineering: two near-candidates with one open
  dimension each. Release-readiness: none passes.
- EOS program (worker B lane 2, `overnight/eos_repair.md`, PREREG `regression/eos_repair/PREREG_20261204.md`): F = no EOS in
  first 6 steps (on B11 and on replay-only checkpoints), R = refit on gate-path multilingual trajectories, RF = both. Extended
  (≈11:45) to KC-4000: decompose shortening (speech rate vs truncation) on CPU first, then F / R on KC t4000 or a rate fix.

## 2026-12-04 ≈12:45 UTC — first protocol co-review by Sol (voice gating + post-adaptation EOS)
`reviews/20261204_voicegate_eos/` (PROMPT, incremental evidence snapshot, out/COREVIEW.md, out/EXPERIMENTS.tsv, CROSS_REVIEW.md).
Ranked: V1 same-speaker bilingual prompt crossover (needs bilingual data + listening; not executable now), V2 reciprocal
activation interchange (= voice-invariance diagnostic; refinements forwarded), E1 stop suppression × prompt swap, V0
feature-column toggle after U3, E2 multilingual/constrained/guidance-aware EOS calibration, V3 content-poor speaker prefix,
V4 counterfactual prompt-consistency loss, V5 phone-local grounding, V6 multi-donor sentinel, V7 backbone feature
composition, E3 joint trajectory-aware training. U7 design corrections forwarded before any GPU spend (shared Kabyle
core, q|k deciding, realised batch exposure matched, sentinel first). Corrections accepted: table ≈ encoder not
established; TAE2 "Tamil-only" wrong; Tamil two-word recovery count 4/4 + 1/4 isolated.
Snapshot hygiene incident: a first tar of the evidence copied 571 wav + weight files to the Mac (exclude flags misplaced);
deleted immediately (copies only); future snapshots use include-only filters.

## 2026-12-04 ≈12:55 UTC — KC-4000 "shortening" = lost trailing silence (EOS agent, CPU, pre-registered; `overnight/eos_repair.md` §9)
202 paired replay items (PX-kab-eval): t4000 outputs 1.03 s shorter, of which 0.72 s trailing silence; trail + lead = 74 %
of the loss (k2c4000 81 %) → pre-registered verdict TRAIL for both. No truncation: recognised/reference phones +.011,
last phone +.027 (n.s.), PER +.006. Descriptive: trailing-silence-removed duration −.006 [−.027, +.016]. Base trails > 0.6 s
on 37.6 % of replay outputs vs 14.9 % for t4000 (lg cs ko yo dominate).
- Scientific: KC-4000 does not shorten speech; it stops cleaner than Mixed23. Its only gate blocker is a metric artefact.
- Engineering: KC-4000 is a complete Kabyle candidate on every measured dimension (content, twins incl. h/ħ, onset,
  empties, caps, last phone), with tˤ not measurable and 5c not measured.
- Release-readiness: frozen gate verdict stays INCONCLUSIVE (frames_rel_replay lower bound −.102). No ER2 GPU arm run.
- OWNER DECISION requested: gate v2 measuring replay length to end of speech (total frames kept as a reported column),
  applied prospectively with all v1 verdicts preserved; KC-4000 would get a separately labelled v2 verdict.
- ≈13:00 UTC owner GO for adaptation gate v2 (correction of a defective measurement, not a relaxation): separately
  versioned; reports effective speech duration, leading / trailing silence and total frames (efficiency + serving benefit);
  completeness length on effective speech duration; detector validated on real + synthetic audio (quiet speech, final
  consonants, known premature stops) before use; replayed on historical good and defective checkpoints (truncated /
  incomplete / empty must still FAIL); all other dimensions unchanged; v1 verdicts preserved; measurement integrated into
  STIT. If KC-4000 passes v2 after these checks → accepted as the Kabyle candidate with unmeasured dimensions listed.
  Delegated to the EOS agent (worker B `regression/gate_v2/`, report `overnight/eos_repair.md` §10). Tamil EOS repairs and
  integrated-candidate work continue independently. Never restore silence to satisfy v1.

## 2026-12-04 ≈12:10 UTC — U2 and U3 results (pre-registered; worker A `regression/night/U2.txt`, `U3_holdout.txt`)
**U2 voice-prompt decomposition** (96 pairs; prompts intact vs 40–80 ms scrambled; manipulation checks PASS):
candidate d host .146 / Kabyle .417 / host-scrambled .219 / Kabyle-scrambled .458; floor .031 / −.010 / .052 / .094.
SPK (speaker effect surviving scramble, floor-controlled) +.198 [.044, .350]; CNT (prompt phonetic content) −.042
[−.152, .071]; HPR (host-prior suppression) +.073 [−.022, .175]. Pre-registered label: SPEAKER. **Correct reading (owner, coordinator agrees): access to the acquired capability
does not require the prompt's original phonetic SEQUENCE.** 40–80 ms segments still carry timbre / speaker traits,
spectral distribution, local articulatory information, phone fragments and donor-language acoustic statistics; voice
identity, phonology and acoustic distribution are NOT yet separated. Promising: the voice conditioning may be
intervened on without reconstructing Kabyle speech. Table path same direction (VE_scr +.204).
- Scientific: the acquired capability is conditioned on properties of the donor prompt that survive sequence
  destruction (identity, spectral distribution, local articulation, fragments — not separated). This points the mechanism
  search at the voice-conditioning pathway (VI-A localisation; content-poor/pooled speaker prefix V3; multi-donor
  and multi-speaker data U7; prompt-consistency loss CC).
- Limits: 40–80 ms segments keep segment-level accent cues; timbre check is a log-mel proxy; one seed; no listening.

**U3 (= Q5) held-out emphatic composition** (ðˤ|ð medial, Kabyle held-out speakers): full realignment (ceiling) d .861;
released encoder −.034; replay realign −.038; **held-out ðˤ realignment (HO) +.249 [.131, .367]** (hit .30, fa .05; novel
words +.238); shuffled-feature +.091; no-emphatic +−.009. HO − floor +.283 [.157, .409] but below half ceiling (.43) →
**PARTIAL**. No-emphatic stays at floor → the access to the never-seen ðˤ comes from the `pharyngealized` column trained
by OTHER emphatics (zˤ seen d .898 in HO).
- Scientific: first direct evidence of compositional feature access to a phone never seen by the encoder (partial, ~30 %
  of ceiling); not memorisation. Engineering: composition works but is weak → next mechanism changes: V0 (column toggle,
  running), stronger feature binding (contrastive feature loss across emphatic/plain pairs, more diverse emphatic contexts),
  contextual features. Release: n.a.
- Gate v2 (worker B, CPU): built and frozen, but its energy detector FAILED 3/6 pre-registered acceptance tests → v2
  refuses to decide; v1 = v2 verdicts on 8 historical evaluations (all FAILs still FAIL). Exploratory KC t4000 effective
  speech ratio +.001 [−.019, +.021]; lora4000eh −.164 (truncation still caught). STIT `stit.speech_bounds` committed
  locally `02e3605` (not pushed). Next (coordinator decision): v2.1 hybrid detector (recogniser last-phone end + adaptive
  energy), new PREREG on fresh items; single-final-phone loss left to the unchanged last_phone_missing dimension.

- U2 follow-up to separate what the 40–80 ms segments still carry (proposed, cheap, generation only, reuse u2_gen):
  (a) frame-level 10–20 ms scramble with a timbre check that passes (destroys phone fragments, keeps spectral
  distribution); (b) LTAS-matched / spectrally-shaped noise or vocoded prompt (keeps long-term spectrum, removes
  articulation); (c) Kabyle prompt with segments containing the target-class phones (q, emphatics, pharyngeals) excised
  (removes local target articulation, keeps identity); (d) Arabic-speaker prompts (same phones, different population);
  (e) pooled multi-utterance speaker prefix (V3: identity without local content). Readings: which manipulation removes the
  boost identifies the carrier (articulatory fragments vs spectral statistics vs identity).

## 2026-12-04 ≈12:30 UTC — U7 donor redundancy queued on worker B main lane (`overnight/u7_redundancy.md`)
PREREG `regression/u7_redundancy/PREREG_U7_20261204.md` sha256 e43b760c… (both workers). Sol corrections applied before
queueing: shared Kabyle core (20 speakers, 1.344 h) + matched 1.35 h half per arm — a: +20 Kabyle speakers; b: +20 Arabic
(vowelled) speakers; c: +100 Kabyle speakers; d: Arabic rows without q (q dose from Kabyle). Hours, rows, q by position,
ħ, ʕ, ðˤ matched (zˤ 0 in halves; plain h/k not matched, reported). Realised fed q matched within ±1.5 % by replaying the
sampler on CPU (first job fed exactly the predicted rows). Primary endpoint: host-voice q|k d, b must beat a AND c with no
plain-FA rise and comparable Kabyle learning. Sentinel (1500 steps) GO bar: every core arm improves Kabyle q|k ≥ .15 over
base; competence bar ≥ .30 at 4000. ETAs (UTC): sentinel trainings ≈13:15, U7-S-eval ≈14:15, full trainings ≈16:05,
in-language eval ≈17:20, host panel ≈21:00. ≈6.4 GPU-h. Seed 2 with rotated core pre-registered, not queued.

## 2026-12-04 ≈12:55 UTC — gate v2.1 detector FAILED fresh-item validation; detector work parked (coordinator decision)
v2.1 = CTC last non-blank phone frame + contiguous above-noise-floor energy; reference Silero VAD; PREREG
`regression/gate_v2/v21/PREREG_v21.md` (hashed). PASS: synthetic silence / truncation 100 %, quiet generated 91/91, ≤ 3-frame
outputs 68/68. FAIL: real recordings early-cut 7.5 % (limit 3 %, 6/80), quiet + noise end within 0.10 s 66 %, generated
outputs early-cut 36 % vs VAD (median −0.076 s; base 33 % vs candidates 37–41 % → possibly VAD ending late; not separable).
- v2 cannot decide; v1 verdicts stand; KC t4000 stays INCONCLUSIVE (not proposed). 0 GPU-h.
- Decision: no further detector iterations now — two mechanisms failed against a reference that may itself be biased; a
  third attempt needs a sharper reference (forced alignment or a small hand-annotated boundary set, ideally with listening).
  Accepting KC-4000 would not unlock anything today (CUM3 also needs a Tamil candidate, which fails on empties). Priority
  goes to model improvements (Tamil EOS F/R/RF, voice invariance, U7, composition).
- STIT `stit.speech_bounds` commits `02e3605`, `986d853` (integration/2026-12, 487 tests) stay LOCAL, not pushed, until a
  validated reference exists.

## 2026-12-04 ≈14:15 UTC — V0, K2C clean, U7 sentinel NO_GO; independent Sol review launched; U7 amended sentinel queued

- **V0 (DGX1, `night/VI_V0.txt`).** The pharyngealized column is causal for the evaluator response on the held-out
  encoder (ðˤ medial).
  - Set on plain ð: judged ðˤ rises from .05 to .24 (shuffled control .05).
  - Cleared on ðˤ: judged ðˤ falls from .30 to .05.
  - Limits: Kabyle probes only, per-cell CIs (not paired), one seed, no acoustic verification, no listening.
- **K2C clean.**
  - s→ʃ: K2_HOLDS (the reversion is not a prompt artefact).
  - l→r: teacher INCONCLUSIVE (intervals); upb23_s1 K2_HOLDS.
- **U7 sentinel (`u7_redundancy/out/U7S.*`): NO_GO, recorded as is.**
  - Kabyle q|k delta d vs base: a +.475 [.275, .736]; b +.364 [−.012, .717]; c +.278 [.078, .556]; d +.288 [−.062, .606].
  - Only 9 plain-k tokens (false-alarm CI ±.33).
  - Arabic q|k: b +.513 vs a +.234. This may be ordinary in-domain acquisition.
  - Host-voice panel ≈ 0 for every arm.
  - The full-training entries stay blocked.
- **U7 amendment A150.** `PREREG_U7_AMEND_SENTINEL150.md` (written after the first look) and job U7-SA150-eval on the
  DGX2 main lane (started 15:12 local).
  - Same checkpoints, scorer and GO rule, with 150 items per role, plus a separate fresh-90 replication.
  - GO only if the 150-item rule AND the fresh-90 points both pass.
  - Does NOT auto-unlock full training: that will be a separate recorded decision, made with the independent review's
    input.
- **Independent Sol co-review (owner request).**
  - Directory: `reviews/20261204_independent/`, with `PROMPT.md` and an include-only text/code snapshot (≈165 MB,
    0 binaries).
  - Run via `scripts/sol_coreview.sh`, network off.
  - Deliverables: INDEPENDENT_REVIEW.md, MISSED_OPPORTUNITIES.tsv, EXPERIMENTS_NEXT.tsv, INTEGRATION_RECOMMENDATIONS.md.
  - The coordinator cross-review follows. VI-A / VI-B / A150 results go to Sol as an incremental follow-up.

## 2026-12-04 ≈15:45 UTC — independent Sol review done; cross-review; A150 reclassified exploratory

- **Review:** `reviews/20261204_independent/out/`. **Cross-review:** `reviews/20261204_independent/CROSS_REVIEW.md`.
- **Corrections accepted:**
  - V0 is a probe-response effect: unpaired, specificity open, acoustics unverified.
  - U2 pooled content −.042 hides opposite signs (q: scramble raises; zˤ: scramble lowers). The prompt cue may be
    contrast-specific.
  - A150 is EXPLORATORY (second look). The decision instrument is a standalone U7S2 with ≥ 30–50 plain units.
  - Arm b's Arabic gain is mostly in-language acquisition. The direct cross-language signal is a / c on Arabic.
  - "Realignment restores encoder access" (the table is a second path).
  - The F arm has preserve PASS and strong Tamil probes, but no full gate yet. E-REC will recover the run artifacts.
  - KC-4000 savings are 74–90 % edge silence, with an unresolved tail (52 / 404 pairs lose > .4 s span). KC stays
    INCONCLUSIVE.
- **Plan:**
  - DGX2 main: A150 → C-MERGE (research-only lineage, additive B11 + KC deltas) → U7S2.
  - DGX1 after VI-B: P-DOSE (bit sweep, single position, token-level export) → V-NAT (natural q+ / q− same-speaker
    prompt crossover, base vs acquired, Kabyle and Arabic).
  - E-ANN human boundary benchmark: owner-dependent annotators. The pack is prepared on CPU.
  - Research-only cumulative protocol `RESEARCH_ONLY_EOS_LIMITED` accepted in principle; the production CUM3 selector
    is untouched.

## 2026-12-04 ≈16:30 UTC — owner follow-up directions recorded (PLAN.md, same timestamp)

- C-MERGE fallback ladder (coefficients / layer-wise / consolidation / realign) and the extra readouts were forwarded to
  the DGX2 implementation agent.
- P-DOSE shape / selectivity / acoustic measures and the feature replication plan, plus the VI decision tree, were
  forwarded to the DGX1 agent.
- Integration C1: next on DGX2 after U7S2 / C-MERGE. Frozen panel and listening-pack sampling are prepared on CPU
  first.

## 2026-12-04 ≈17:00 CET — V0 paired recovery; P-DOSE and V-NAT queued on DGX1 lane 2

- **V0 paired re-analysis.** Token export from the same scorer; cells identical 990/990 to `VI_V0_probes.json`. File:
  `voice_inv/pdose/v0_recovery/V0_paired.json`.

  | edit | tokens | transitions | paired Δ [95 % CI] |
  |---|---|---|---|
  | TOG-ON | plain ð, medial | 11 up / 0 down | +.183 [.088, .298] |
  | TOG-ON | plain ð, final | 23 up / 0 down | +.174 [.108, .247] |
  | TOG-OFF | ðˤ, medial | 20 down / 0 up | −.253 [−.353, −.160] |
  | TOG-OFF | ðˤ, final | 41 down / 0 up | −.328 [−.416, −.242] |

  The effect is unidirectional and paired. Caveat: SHUF also removes ðˤ (−.26 / −.29) because it moves the bit off the
  segment, so SHUF is **not** a neutral control for the necessity direction. P-DOSE adds sham, other-ð, vowel and far
  controls. Acoustics are still unverified.
- **P-DOSE** (≤ 1 GPU-h plus ≈1 h CPU scoring; ETA ≈20:45 CET).
  - 271 carriers from 183 speakers; doses 0 / .25 / .5 / .75 / 1 / 1.25.
  - Controls: other ð, vowel, far, sham, irrelevant feature (devoiced, norm-matched).
  - Literal-vs-toggle parity is exact.
  - Acoustic centroid / F2 vs the same-seed twin.
- **V-NAT** (≤ 1.2 GPU-h; ETA ≈22:15 CET).
  - 40 Kabyle speakers passed the registered matching caps (within-speaker with / without target phones); 85 Arabic
    speakers.
  - The relaxed-cap selection (55 speakers) is kept as a diagnostic only.
  - Bilingual prompts are unavailable.
- **`PLAN_PDOSE_REPLICATION.md`** is not queued.
  - Calibrated cells exist only for Kabyle zˤ|z, sˤ|s, q|k, ħ / ʕ and Tamil ɖ|d, ʈ|t, ɻ|r, ɭ|l.
  - Voicing, aspiration, labialization and length have **no calibrated instrument**: this is instrument debt.
- **STIT candidates:** a cluster bootstrap and a voicing estimator (both currently inline).
- `kab_probe_score.py` gained `--tokens-out` (default output unchanged).

## 2026-12-04 ≈17:15 CET — U7 A150 (EXPLORATORY) reads GO; U7S2 and C-MERGE queued on DGX2 main

- **A150 (EXPLORATORY, a second look; not a decision).**
  - Kabyle q|k Δd vs base, 150 items:
    - a +.425 [.303, .553]
    - b +.373 [.222, .506]
    - c +.240 [.125, .367]
    - d +.373 [.233, .514]
  - The fresh-90 subset alone also meets the bar: a +.402, b +.370, c +.225, all lower bounds > 0.
  - Arabic q|k: b +.487 vs a +.281 / c +.237 / d +.289.
  - Host-voice panel ≈ 0 for every arm, the same as before.
  - The original NO_GO stays permanent.
- **U7S2-eval running** (decision instrument; ETA ≈17:00–17:15 CET).
  - Panel: 138 disjoint speakers; 69 marked-q units and 46 plain-only k units (31 same-context, 15 other-context);
    sha 95394bd0.
  - The Δd CI is about ±.13–.16, against ±.33 in the original sentinel.
  - A GO is reported only. Unlocking the full U7 trainings will be a separate recorded decision.
- **CMERGE-gen (≈1.1 GPU-h) → CMERGE-readout (≈2 h CPU)**, RESEARCH_ONLY_EOS_LIMITED, outputs in
  `cumulative3/out_cmerge/`.
  - Merge audit passes:
    - parents: Tamil B11 a65b2fed, Kabyle KC 1a900715;
    - the merge is order-invariant;
    - 1,313 overlapping table rows.
  - Delta cosine .12–.46 per layer (table .55), sign conflict .38–.46. The naive sum over-applies the shared part: this
    is the a-priori risk.
  - Fallback ladder (a) coefficients → (b) TIES / conflict layers → (c) a 400-step consolidation → (d) a realignment is
    pre-registered in `PREREG_CMERGE.md` A1. It is not queued: it runs only on a NAIVE_ADDITION_FAILS / _PARTIAL
    outcome.
  - Risk: if `u7_gen` does not reproduce the PX comparator wavs exactly, the readout is INCONCLUSIVE and the comparators
    must be regenerated (≈2 GPU-h).
- The DGX2 main worker hits its 8 h limit ≈20:17 CET; the keeper (tmux `upb-queue-dgx2-keep`) restarts it.

## 2026-12-04 evening — STIT-first inventory; correction of the "no instrument" claim

- **Deliverables:** `STIT_CAPABILITY_MATRIX.md`, `STIT_INTEGRATION_ASSESSMENT.md`.
- **CORRECTION** of the 17:00 entry and `PLAN_PDOSE_REPLICATION.md`. Only **aspiration** has no usable instrument.
  - **Voicing:** EXISTS, partly calibrated. Beja t|d stop-voicing evaluator C17, speaker-disjoint AUC .875 / .948; C21
    localizer .858 / .927. Only 2 speakers.
  - **Vowel length:** EXISTS, partly calibrated. Czech recogniser cell hit .73 / FA .01 (920 tokens); Beja quantity
    margin AUC .72, below the bar.
  - **Labialization:** development cue only. Shona zʷ|z centroid AUC .815; no held-out-speaker control.
- **STIT version drift:**
  - worker A runs an unlabelled copy matching ff68d3d (no CLI or job helpers);
  - worker B runs 440efd3 while SOURCE_COMMIT says b48ea48;
  - neither worker has speech_bounds;
  - 0 / 695 provenance files record a STIT version.
- **Scorer forks today:**
  - `kab_probe_score.py --tokens-out` was added independently on A and B, with incompatible formats;
  - the Tamil per-token export and `u7_readout s2` exist only on B;
  - there are 4 bootstrap implementations.
- **Order of actions:**
  1. Pin STIT per worker (SOURCE_COMMIT plus a `stit_commit` field in provenance). Applied at a worker restart, never
     under a running job.
  2. Freeze the scorer forks by sha now; merge them into STIT `hidden_state_probe_runner` with one token format.
  3. Voicing calibration (hit and FA on real speech) as the first P-DOSE replication feature.
  4. Registry-format cells: Czech length / ř, Arabic U6, H1 FA.
  5. Cluster bootstrap into `stit.paired`, bit-exact against the P-DOSE / U7S2 intervals.

## 2026-12-04 evening — VI-A INCONCLUSIVE on budget; VI-A2 queued

- **VI-A** (`night/VI_A.txt`): INCONCLUSIVE.
  - The 4200 s generation budget ran out, leaving 13 complete pairs for the layer windows and nothing for
    T_rand / D_mark / D_all.
  - Descriptive result: patching text states at the marked window has no effect (T_mark −.010 [−.069, .055]), while the
    whole Kabyle prompt gives +.255 [.163, .355]. This is consistent with the effect travelling through voice-position
    K/V at decode time rather than through target-window text states, but it is not decided.
  - VI-B FZ therefore used its fallback (layers 0–5 frozen), not a patch-derived band. Read FZ accordingly.
- **VI-A2** (`via2_job.sh`, amendment A2): same design, budget 14400 s. Queued at the end of the DGX1 main lane, after
  VI-B-summary; ≈4 GPU-h plus scoring.

## 2026-12-04 evening — VI-A re-read on complete conditions: the voice-prefix pathway is localised; VI-A2 slimmed; FZ2 queued

- **Cause of the first INCONCLUSIVE.** The readout's all-present intersection included the partial T_rand (26 / 183),
  which collapsed the pairs to 13. This is the exact artefact the independent review flagged.
- **Re-read with T_rand excluded** (`night/VI_A_complete.txt`; same readout code, scores filtered): 98 pairs, 85 units.
  - Reference: R_kab E +.255 [.163, .355].
  - V_all (voice-prefix states ← Kabyle run, every layer): E +.184 [.091, .287], recovery .72.
  - T_all (text states): −.010.
  - Reciprocal RV_all (host voice-prefix states into the Kabyle-voice run): closes the gate, +.265 [.157, .370].
  - Single windows: V_w2 (layers 6–11) +.173 [.074, .286], recovery .68. The other V and T windows ≈ 0.
  - Floor text states do not open the gate.
- **Reading (scoped, per the owner):**
  - the voice-prefix K/V at layers 6–11 is a **sufficient intervention site** carrying most of the effect;
  - that does **not** establish it as the exclusive locus;
  - the remaining .28, distributed text / voice interactions and the D_* latent interventions are still open;
  - one seed; Kabyle probes; no listening.
- **VI-A2 slimmed.** It generates only T_rand / D_mark1 / D_mark2 / D_all, plus R_host checked for bit parity against
  the original run, and merges with the original complete generations. CPU smoke OK. ≈40 min GPU instead of 4 h.
- **VI-B FZ used the fallback band 0–5.** It is kept as the fallback-band control. **FZ2** (layers 6–11 frozen,
  `vib_train_fz2.sh`) and its eval are queued on the DGX1 main lane after VI-A2.
- **Owner directive:** findings serve the two deliverables (the integrated alpha/beta candidate; the strategic-donor
  universal backbone pilot including Arabic). They do not redirect the roadmap.
  - Tonight, once U7S2, C-MERGE, VI-B, P-DOSE and V-NAT land: a Sol strategic reconciliation of the pre-Opus roadmap
    (Fable / Neon / Astra / DeepSeek directions) against today's findings, then a concrete overnight / weekend
    training plan.
- **STIT:** incremental only.
  - Version pinning and provenance at the next worker restart.
  - Scorer unification.
  - Voicing recalibration.
  - No infrastructure project, and no delay to training.

## 2026-12-04 ≈16:20 UTC — U7S2 GO; U7 full trainings unlocked (coordinator decision); DGX status

- **U7S2** (`u7_redundancy/out/U7S2.txt`): GO. Panel: 69 marked-q units and 46 plain-k units (all disjoint speakers).
  - Δd vs base:
    - a +.382 [.223, .532]
    - b +.364 [.211, .509]
    - c +.242 [.102, .384]
    - d +.319 [.152, .474]
  - FA one-sided upper 95 %: ≤ .065 for a / b / c. Arm d is +.098 [0, .20] (upper .19): Arabic-without-q **raises k
    false alarms**.
  - Pairwise: b − a −.018 (≈ equal); c − a −.140 [−.241, −.034] (more speakers, thinner dose per speaker, slower);
    b − c +.122.
  - All-item and complete-case readouts agree.
- **Decision.** Unlock the full U7 trainings as new entries `U7G-F-train-{a,b,c,d}` → `U7G-F-eval-inlang` →
  `U7G-F-eval-panel`, depending on U7S2-eval.
  - The original U7-F-* stay blocked under the permanent U7S NO_GO.
  - Rationale: a separately preregistered, adequately powered instrument met the unchanged bar, and this experiment
    is the strategic-donor deliverable.
  - Runs on the DGX2 main lane after CMERGE-gen / readout, ≈4.5 GPU-h for training plus evals: an overnight run.
- **DGX1 "0 % GPU".** Not idle. Lane 2 runs VI-B-CC-eval generation, which is bursty (5 s samples alternate 0 / 73 %).
  The main lane runs VI-B-summary on CPU. Then: VI-A2 → FZ2 (main); P-DOSE → V-NAT (lane 2).
- **DGX2.** Main: CMERGE-gen (GPU). Lane 2: ER-F-rkab-eval (GPU); 86 % utilisation.
- **Dataset provenance / licensing PDF.** A CPU-only audit agent is running; output stays local.

## 2026-12-04 ≈18:00 CET — MIT-table relabel of zu / yo / ha / lg / rw; provenance addendum

- **Relabel** (worker B, CPU): `~/fable-upb-staging/regression/g2p_mit_relabel/mixed23_data_N_mit/`, holding
  `train_ipa.jsonl`, `train_ipa_latents.jsonl`, `valid_ipa.jsonl` and `RELABEL_REPORT.json`. The previous label is kept
  in each row as `transcript_prev`.
- **Word agreement with the old labels:**
  - zu .9993
  - yo .9989
  - lg .99994
  - rw .99993
  - ha .964 (deliberate: sh = ʃ)
- **Table fixes**, committed locally only (not pushed) on branch `g2p-tables-relabel` (worktree `.work/wt-g2p`, commit
  ec71eb0):
  - ha: y, g, sh, ƴ;
  - lg / rw: the apostrophe means elision, so it is dropped (not ʔ); lg ng' = ŋ.
  - Open point: a Hausa leading `'y` loses its apostrophe (81 words).
- **Use.** Running experiments (U7, VI, P-DOSE, C-MERGE) keep their frozen labels, to avoid a mid-experiment
  confound. New trainings (the integration candidate and the strategic-donor backbone pilot) use the relabelled
  manifest. The latents are unchanged: only the text labels differ.
- **Addendum.** "Research Addendum — Data Provenance, Model Lineage & Reproducibility" (local only; copy on the owner's
  Desktop). Owner corrections applied:
  - cloud use was a few hours on 29 Nov for exploratory probes;
  - tables are the author's own work (MIT);
  - no citation of the earlier phoneme project beyond the MIT notices kept in the repository NOTICE.

## 2026-12-04 ≈18:40 CET — all nine African languages relabelled from the owner's MIT tables (final)

- **Manifest:** worker B `~/fable-upb-staging/regression/g2p_mit_relabel/mixed23_data_N_mit/`. Same 469,352 / 2,866 rows;
  the previous label is kept as `transcript_prev`.
- **Earlier attempts** are under `superseded/` (v1 to v5).
- **Labels** are generated via `ipa_words.RuleG2P` (rules + regex rewrites + clean), then filtered to symbols that the
  UPB segmenter reads.
- **UPB check:** 0 unknown symbols under feature v2 in all 9 languages. Zulu / Xhosa ᵑ / ᶢ need v2, as before.
  Inventories are a subset of the old ones; the only addition is Hausa ʃ.
- **Agreement with the old labels (stress ignored):**

  | lang | agreement | note |
  |---|---|---|
  | zu | 1.000 | |
  | sn | 1.000 | |
  | yo | 1.000 | |
  | lg | 1.000 | |
  | rw | 1.000 | |
  | xh | .999 | |
  | am | .980 | ህ = h |
  | sw | .969 | syllabic nasals |
  | ha | .964 | sh = ʃ |

- **Branch `g2p-tables-relabel`:** commits ec71eb0 and c3c7bd7, local only.
- **Labels of future trainings** (integration candidate, donor-backbone pilot) come from this manifest. Running
  experiments keep their frozen labels.
- **Addendum PDF** updated: "all the author's own" tables, plus the per-language table.

## 2026-12-04 night — owner: unify the G2P pack roadmap with the donor roadmap

- See UNIVERSAL_BACKBONE_ROADMAP.md (same date) for the three sets S1 / S2 / S3, the 8 atlas layers and the selection
  rule.
- Input to tonight's Sol strategic reconciliation, together with Sol's BATCH1 (19 languages) and the coverage plan.
- **Reconciliation inputs checklist (send when the results land):**
  - VI-A2, VI-B summary (incl. FZ2);
  - P-DOSE, V-NAT;
  - C-MERGE;
  - U7S2 and A150 (U7 full trainings run overnight);
  - ER F / R / RF;
  - the clean-room G2P packs and the micro-train prereg;
  - the pre-Opus roadmap documents (Fable, Neon, Astra, DeepSeek).

## 2026-12-04 night — owner: UPB Feature Schema v3 (design only, for the reconciliation)

Ask Sol in tonight's strategic reconciliation to design, not implement, a UPB Feature Schema v3 covering:
- multiple simultaneous and sequential articulations (k͡p, ɡ͡b; closure vs release place);
- affricates whose closure and release differ in place (p͡f is currently collapsed to labiodental, UP4);
- clicks with secondary articulations and accompaniments (ᵑ currently shares "nasalized" with nasal vowels, UP5);
- tone, quantity and phonation as separate axes (contours, unmarked tone, slack / breathy / creaky);
- **an explicit "absent" vs "unknown" distinction.** An unspecified tone is not a neutral tone. This needs a
  representation of uncertainty usable in training: unknown masks, distributions, or excluding the feature from the
  loss;
- backward compatibility with the trained encoders (v1 / v2 feature indices, an adapter or projection, versioned
  checkpoints).

The clean-room packs already emit "unmarked = no claim" for tone and length (AMBIGUITY.md, `flags.py`). v3 would let
that reach the encoder instead of collapsing into "no tone".

## 2026-12-04 ≈21:40 CET — results block; Sol audit running; queue state

**Readouts (coordinator reading, NOT accepted until the Sol audit)**
- **P-DOSE:** monotonic, local dose response.
  - d1 vs d0 +.191 [.141, .247]; selectivity .225.
  - d1 − sham +.176; d1 − irrelevant +.187; d1 − far +.191. The "other ð" edit is negative for the target.
  - Medial > final. Duration is unchanged.
  - Uncalibrated acoustic estimates: target F2 −180 Hz [−264, −100]; adjacent vowel F2 −134.
  - Spillover onto q hits +.099.
- **V-NAT:** target-phone presence in the prompt does NOT matter.
  - q|k W_cand −.074 [−.286, .143]. Any Kabyle voice opens access (k0 − host DID +.35 [.11, .58]).
  - Arabic voices open it too (d .36–.40). The gate tracks the voice population or acoustics, not prompt phones.
- **VI-A2:** the voice-prefix pathway in layers 6–11 is confirmed. T_all is not specific vs T_rand (−.031).
- **VI-B** (table path, one seed): CC SUCCESS; VD PARTIAL; FZ not supported; RS FAIL on cost. FZ2 is in `voice_inv/out/FZ2`.
- **C-MERGE:** NAIVE_ADDITION_INCONCLUSIVE, because generation parity failed. Comparator regeneration is being queued.
- **EOS repair full gates** (frozen v1):
  - **ER-F Tamil lora4000 + F (early-EOS floor, 6 calls): GATE PASS**, with flags: leakage uncalibrated, 5c not measured.
    This is the first acquisition candidate to pass the full gate. It is an inference policy evaluated on both arms;
    a serving-path parity check and the Sol audit come before any promotion.
  - ER-R (lora4000r / rf): FAIL on content (de es fr it pt) and completeness.
  - ER-F rta (replay-only): INCONCLUSIVE on frames −.072.
  - ER-F rkab: FAIL (content, twin).
- **U7 full trainings** done; evaluations running on the DGX2 main lane.
- **G2P v2:** packs integrated (commit 3cab5b8), PREP_PASS.
  - Agreement with the old labels: zu .089, lg .44, yo .47, rw .68, ha .69, xh .69, sn .81, am .96, sw .97.
  - 118 tokenizer rows are new.
  - Micro-train entries G2PMT-* are queued on the DGX2 main lane after U7G-F-eval-panel. A wrapper waits for an
    exclusive GPU, because the jobs refuse foreign GPU processes.

**In progress**
- Sol independent audit: `reviews/20261204_audit/` (≈600 MB evidence, raw records + run directories).
- Follow-up queuing agent:
  - P-DOSE replication (zˤ, Tamil) on DGX1 lane 2;
  - CC seed-2 + encoder-path evaluation on the DGX1 main lane;
  - C-MERGE comparator regeneration on DGX2 lane 2.

## 2026-12-04 ≈22:00 CET — independent experiment audit landed; cross-review

- Audit: `reviews/20261204_audit/out/` (INDEPENDENT_EXPERIMENT_AUDIT.md, NEXT_TRAINING_PLAN.md).
- Cross-review: `reviews/20261204_audit/CROSS_REVIEW.md`.

**Corrections**
- CC "SUCCESS" is retracted. Voice invariance is INCONCLUSIVE: the host gain equals VD's, and the Kabyle-voice d and
  in-language zˤ fell.
- FZ2 shows no host win.
- V-NAT is not an equivalence result.
- P-DOSE: the shape is not "saturating" and the acoustic identity is INCONCLUSIVE (the sham also moves vowel F2).
- C-MERGE: 1 of 24 parity keys differs at 7.9e-4. Localise it before regenerating.
- G2P v2 routing debt: `a«b»`, numerals, empty outputs.
- The preserve gate pools 15 flagged languages: add a calibrated-only sensitivity.

**Agreed**
- B11 Tamil + F becomes the internal alpha listening / serving-parity candidate. It is not promoted.
- Donor staging for objective B: 4 + 7 + 4 languages, each evidence-gated.
- The English-init pilot is separate.

**Next**
- Tonight: U7G readout; alpha listening pack (CPU); E-ANN sampling pack.
- Weekend plan: follows the post-results Sol follow-up.

## 2026-12-04 ≈21:35 CET — owner: no bulk listening; automated triage first; Sol co-designs the overnight plan

- **The 170-clip blind pack was withdrawn.** Its server (PID 2011192) was stopped and the files are kept. Asking the
  owner to judge 170 clips in languages he does not speak was a protocol error.
- **Item 1 (Polish replay):** b11_stock and b11_F (Tamil adapter) both have audible vowel repetitions (PER .79,
  7.8 s); base_F does not (PER .46, 5.4 s).
  - The adapter damages this replay item, and the floor is not the cause.
  - The pooled frozen preservation gate (−.0195 over 460) missed it.
  - Consequence: the B11+F "alpha listening candidate" is on hold until the per-item replay damage is quantified.
- **Running:**
  - automated STIT triage of all 170 clips (CPU): OmniASR, phone CTC, repetition / loop detection with calibration,
    EOS, speaker similarity, Tamil probes, real + codec references; plus ITEM1.md;
  - Sol co-design of the overnight / weekend programme (`reviews/20261204_plan/`), with two tracks: DGX1 backbone,
    DGX2 integrated alpha.
- **Next:** a compact listening pack of 8–12 comparisons, only after triage, in languages the owner understands. For
  other languages, only defects, voice and naturalness.

## 2026-12-04 ≈22:10 CET — owner conditional GO for the overnight plan

- **DGX1:** A10 / A20 / A30-or-A31 / A40 approved.
  - A10 must add evidence beyond U7. A20 is genuine composition: the holdout is verified on every path.
  - A30 (English 24L vs Mixed23) gets a real, bounded enablement effort.
  - Executor agent running; ledger at `regression/weekend_dgx1/` on worker A; cap 9.75 GPU-h until Sat 11:00 UTC.
- **DGX2:** language routing is a temporary fallback / control only, NOT the architecture.
  - Priority is shared-backbone consolidation and preservation: C-MERGE findings, targeted replay, selective layers,
    gradient conflict, phonetic-conditioned interventions, specialist → shared distillation.
  - B10 and the encoder-integration work are kept.
  - **G2PMT runs tonight** (integrity checks passed: PREP_PASS); routing validation is cut to fit.
  - Sol is revising the DGX2 plan: `reviews/20261204_plan_b2/`.
- **Postponed legacy jobs** (A05–A12 evaluators, B20-atomic, DS1 / DS2 / DS2R DeepSeek, G10) stay in the queue
  files with their original rationale. They are not deleted; Sol's revision says which deserve a slot.
- **Automated triage (CPU):** extended with per-item regression and catastrophic-failure analysis over the 460
  replay pairs.
- No default-behaviour change, no public release. Owner listening is not needed overnight.

## 2026-12-04 late night — automated CPU triage of the alpha pack done (worker B `alpha_listen_20261204/auto_eval/`)

350 clips scored: 170 pack clips + 60 real + 60 codec + 60 synthetic loops. Nothing was listened to, so every defect is
NOT VERIFIED.

**Item 1 (Polish)**
- B11 (stock and F) has 8 held or repeated "o" vowels at 3.3–6.3 s; base stops at 5.4 s.
- The text ends on a lone "o" cut mid-phrase, which makes the item risky in itself.
- OmniASR CER (.026 for all three systems) misses the loop. Polish PER is invalid (.78 on the real recording).
- New uncalibrated detectors catch it with 0 / 120 false alarms on real + codec: loop score ≥ .75, stationarity ≥ .30,
  vowel-run excess.

**Replay regression, B11 vs base, 460 pairs**

| signature | pairs | where |
|---|---|---|
| item-1 loop | 1 / 460 | |
| continuation / re-reading | 7 / 460 (1.5 %) | 5 pl, 2 fr; identical stock vs F |

- Polish is the language at risk: 8 / 20 pairs flagged, mean ΔPER +.12.
- The pooled gate passed because Tamil replay improves (−.21 to −.24) and swamps the outliers.

**Tamil:** B11 is better than base on every valid instrument.
- ɖ .94 vs .67; false retroflex 1.4 % vs 10.7 %.
- Base runs away on 2 items (30 s cap, 26 s).
- F turns the 14 short empties into speech; the last phone is present on 9.

**UPB-23 vs Mixed23** (10 items): CER .04 vs .08, with less trailing silence.

**Tools**
- Repetition-check candidate: `~/stit-integration/examples/experimental/repetition_check.py`. Kept outside `src/stit`
  and uncalibrated.
- Tamil CER is unusable: OmniASR 1B and 3B disagree, and real Tamil CER is .55.

**Next**
- The 7 continuation keys and item 1 were forwarded to the DGX2 executor as fixed stress cases for the per-clip gate.
- A 10-comparison listening spec exists in AGGREGATE.md; it is built only after the overnight candidates.

## 2026-12-05 ≈01:00 UTC — enforceable safeguards (not more prose), owner directive

**Executable now**
- `scripts/watchdog/queue_probe.py` + `watch.sh`: a Mac-side background watchdog. It probes both workers every
  10 min and exits, which notifies the coordinator, on any of:
  - a blocked dependency (PENDING entry whose dependency ended FAIL / INCONCLUSIVE / HELD / …);
  - a dispatch stall (a runnable PENDING entry with nothing RUNNING);
  - GPU mean < 5 % on two consecutive probes, including an empty queue while budget remains.

  Probe tested on both workers at 00:52 UTC; running since 01:00 UTC.
- `g2p_microtrain/run_job.sh` fixed: the completion check is exit code 0 plus a `<job>_DONE( rc=0)?$` marker.
  `.bak_v1` kept.
- Stalled chain recovered: G2PMT-E-BASE6 HELD → BASE6-R; WKD2-B25-gen repointed.
- Both executors must dry-run every new wrapper with a fake job, and keep one GPU job queued ahead while CPU readouts
  run.

**Status taxonomy, required in every record**
- TECHNICAL_FAILURE: tool, wrapper or environment.
- BLOCKED: missing prerequisite.
- INCONCLUSIVE: evidence insufficient.
- FAIL: scientific, by the preregistered rule.

**Classifications**
- A30 / A31: BLOCKED (NOT TESTED). B10 / B20: BLOCKED. Recovery of their prerequisites has been requested, or they
  move to the other worker.
- A10 / U7G show only that the tested configurations gave no host-voice transfer. No general claim about donor
  diversity.

**Errors in the last hours** (to be audited by Sol tomorrow, with minimal executable safeguards to propose)
- DGX2 idle for 1 h because of a completion-marker mismatch in my wrapper.
- A30 / A31 / B10 / B20 scheduled without prerequisites verified on the destination machine.
- Tamil preservation declared PASS while severe single-item regressions existed (pooled gate only).
- Conclusions beyond the evidence (CC "SUCCESS", "data composition cannot").
- DGX1 idle from 00:42 UTC waiting on CPU scoring; the executor was told to queue ahead.

## 2026-12-05 ≈01:40 UTC — night results so far and owner directives

**Results (verbatim statuses from the executors' RUNLOGs)**
- **A31F: FAIL** for the tested configuration only. Prompt dropout .5 gives host d−b +.005 [−.034, .043], and donor d
  falls to .462 (ratio .88).
- **A31:** prerequisites recovered (CPU smokes PASS); queued. The twin-margin arm is still BLOCKED.
- **A30: BLOCKED (NOT TESTED).** The English 24L parent is registered (sha 778b53db…, same architecture as Mixed23
  except the table). Missing: an IPA bridge or a re-keyed parent at matched dose, a matched-trainables CPE adapter
  trainer, and ta3 / Hindi rows on worker A. The ancestor-s4 2×2 is proposed for review only.
- **G2PMT-READOUT-R: DECISION FAIL** by the preregistered duration bound: yo median NEW/OLD = .865 < .90.
  - No African CER cell is INFERIOR; lg / xh / zu are NON_INFERIOR.
  - am +.034 and sw +.062 are INCONCLUSIVE (NEW worse on the point estimate).
  - Speaker similarity: CPU rescoring in progress (offline WavLM cache split fixed locally).
- **B25 dev: DECISION FAIL**, no arm selected. Every merge fails at least one specialist non-inferiority cell
  (ta ɻ|r, ɭ|l; kab ðˤ). Gains over Mixed23 are large everywhere, and kab q|k beats the specialist (+.174). Cells are
  small. B30 init = Mixed23.
- **B10 / B20:** prerequisites copied worker A → worker B (sha list). Still BLOCKED until ported, or they run on
  worker A.

**Owner directives (01:40 UTC), relayed to both executors**
1. **G2P v2, exploratory decomposition** of the yo duration regression (sw and am too): speech vs silence, omissions by
   position, EOS early / late, label length, local timing. Shorter ≠ worse. The matched 2k-step adaptation measures
   compatibility with the OLD-label backbone, not the absolute quality of the tables. The preregistered verdict stays.
2. **B25:** the four merged deltas are preserved as immutable artifacts. A "strongest merged" rule is declared before
   any further result. Gains over Mixed23 on both donors are partial cumulative-acquisition evidence.
   New **B30M** = targeted consolidation starting from the strongest merge (same plan and evaluation as B30), with a
   preregistration amendment first.
3. **Unallocated budget** (≈7.5 GPU-h across the two workers): approved conditional follow-ups only, and every idle
   slot gets a written reason.
   - DGX1: A31 second-seed replication; encoder realignment (KR5 replay-only preservation, B20 run on worker A, then
     realignment onto the merged backbone).
   - DGX2: B30M, B40 if eligible, a replication seed of the best B30 arm.
   - A30 stays BLOCKED until review.

**Morning Sol review focus:** raw evidence, the actual implementations, and the next architectural experiments.
Includes the A20 anomalies (shuffled > HO; table-path subpiece signal), the yo decomposition, B25/B30M, A30 design,
and the operational-failure audit.

## 2026-12-05 ≈06:30 UTC — overnight close-out (executor handovers; verbatim statuses)

**Worker A: 9.19 / 9.75 GPU-h; idle from 06:14 (remaining 0.56 h covers no approved job with margin)**
- **A10: FAIL** (tested mixtures only). Host at floor (.01–.04); donor .52–.55. Base d matches worker B (.133).
- **A20: FAIL** for the factorised interface (held-out .046 vs ceiling .797). Open anomalies:
  - shuffled .169 > HO;
  - table-path sub-piece "ð"+"ˤ" signal .131.
  - STAGED_A20P_piece_level.md only.
- **A30: BLOCKED (NOT TESTED).** Parent registered; re-keyed parent / adapter trainer / ta3–hi rows missing.
- **A31F: FAIL.**
- **A40F: INCONCLUSIVE** (single donor .265 < .30).
- **A31: FAIL** at both seeds. The twin-margin arm is BLOCKED.
- **A31 identity − neutral lead (exploratory):** +.091 / +.082 against the seed-1 neutral. Against a seed-matched neutral
  (A31N) it is +.053 [−.000, .106] → NOT replicated. Kept as an open lead (probe endpoint calibrated for false alarm
  only).
- **KR5R: PASS / PRESERVED.** The replay-only realigned encoder gives −.0093 [−.0248, .0042]. The Italian flag belongs to
  KR2 only.
- **B20A, encoder realignment on the B11 Tamil backbone (worker A): INCONCLUSIVE, but a strong positive signal.**
  - ɻ .071 (released encoder) → .899, vs table .900. No false-alarm, clip or voice cost.
  - The replay-only control gives .058, so the Tamil rows drive the gain.
  - Non-inferiority bound missed (lower −.121) on ≈45 ɻ tokens.
- **A10F: HELD** by its budget gate.
- **A00:** CC2 / N15 eval TECHNICAL_FAILURE (unbound variable), repaired post hoc; CC encoder branch stays HELD.

**Worker B: ≈384 / 585 GPU-min**
- **G2PMT: DECISION FAIL** (yo duration bound). Exploratory note: the cause is trailing silence (OLD seed 6 = 9.15 s); effective speech
  ratio 1.017.
- **B25: FAIL.** **B30: FAIL.** **B30M: FAIL.** **B30 replication: FAIL** (same cells).
- **B30U (upweighted lost cells, from c1_75): FAIL**, 2 seeds. ɻ direction +.10 / +.08 vs c1_75, CIs include 0.
- **B30D: BLOCKED.** The teacher integrity gate fails, also after Amendment 1. Teacher clips are 33 % shorter.
- **B40: INCONCLUSIVE** (B40F controls only). **B10: BLOCKED** (needs a new ~100-line driver, or run on worker A).
- **DEV_POWER:** the dev cells are underpowered (P(non-inferiority | Δ=0) .12–.55). Clear losses only where the whole CI
  is below −.10.
- **DEVX** (exploratory Kabyle panel, 613 utterances / 266 new speakers, CI widths .11–.16):
  - sum11 − KC: q|k −.032 [−.100, .035], ðˤ −.021 [−.077, .030], zˤ −.147.
  - c1_75 − KC: q|k −.245, ðˤ −.154.
  - B30U − c1_75: q|k +.094 [.013, .172], ðˤ +.123 [.069, .179].
  - Tamil: no disjoint speakers available (1 speaker).
- **B30U-S** (B30U recipe from sum11, exploratory, 2 seeds, 36 GPU-min): readout pending at the time of writing.

**Reading for the review (coordinator; not a verdict):**
- Encoder realignment with target-language rows (B20A) is the strongest positive of the night.
- The full additive merge sum11 keeps Kabyle q|k / ðˤ close to the specialist on a powered panel.
- Voice-transfer attempts (A10, A31F, A31, A40F) remain at the host floor for the tested configurations.
- **B30U-S (exploratory, from sum11, 2 seeds)**, DEVX Kabyle results:
  - vs sum11: q|k −.019 / −.049, ðˤ +.016 / +.001. No loss shown.
  - vs KC: q|k −.051 / −.081 [−.151, −.013], ðˤ −.006 / −.020.
  - vs B30U from c1_75: q|k +.100 / +.084, both with lower bound > 0.
  - Tamil dev (direction only) vs sum11: ɻ +.114 / +.026, ɭ +.130 / +.061.
  - Stress: unconfirmed continuation signatures persist (Polish item 1, seed 12).
  - Checkpoints b30us600 e38000e2, b30us2 5f4703a6.
  - Executor reading: the best candidate for a confirmatory step, which needs Tamil power and blind listening of the
    stress clips.

## 2026-12-05 ≈07:10 UTC — Sol overnight review + coordinator cross-review

**Location:** `reviews/20261205_overnight/`, containing `out/` (OVERNIGHT_REVIEW, A20_REPRESENTATION, FAILURE_AUDIT +
SAFEGUARDS.tsv, WEEKEND_PLAN + WEEKEND_QUEUE.tsv) and CROSS_REVIEW.md. Recorded verdicts are unchanged.

**Corrections accepted (spot-checked against raw records)**
- B20A: equal rows not realised (5,657 vs 5,346).
- B30 targeted ɻ PASS: contradicted (denominator-sensitive).
- B30-REP "same cells": contradicted (ʈ).
- B40 pregen: host sub-generations 0 / 208 clips under a COMPLETE parent (F18).
- G2PMT measures the combined train + serve migration. sw and am harm SUPPORTED. The speaker-similarity summary keeps
  the last seed only.
- A31 lead INCONCLUSIVE.

**Adopted prospectively: gate rule v2.** It separates non-inferiority / material loss / INCONCLUSIVE; old verdicts
stand. Losses that survive v2:
- B30 (Mixed23 start) Kabyle q / ðˤ;
- DEVX c1_75 q / zˤ;
- DEVX B30M q.

**Disagreements**
- Listening does not block development training. At most 12 comparisons, one listener (owner directive).
- The fresh Tamil panel is a data prerequisite: one disjoint speaker exists. A-B20-NI / B-SHARED-NI stay BLOCKED until
  open-licence Tamil eval data is staged.
- A30-BRIDGE is new code: CPU design + smoke first, bounded to one reservation.
- Minimal safeguard set first: F01/F18, F02/F09, F03, F06/F17, F10/F11, F12.

**Watchdog v2 applied** (F10 / F11, my code), `scripts/watchdog/`:
- dispatcher-consistent admission (default allow list, missing dependency → BLOCKED, WAITING state);
- per-lane STALL;
- lanes discovered by host prefix (side lanes included);
- GPU max over 30 s, with telemetry errors counted as TELEMETRY and never as idle;
- ssh keepalive timeouts;
- validated idle acknowledgement.

`watch_selftest.sh` (fault injection) PASS; the probe was run on both workers.

## 2026-12-05 ≈08:40 UTC — weekend block: first results and gates

- **Safeguards v1 deployed on both workers:**
  - queue_worker 0cc26748; workers restarted 07:44Z;
  - fault-injection: worker A 25 fired / 6 controls, worker B 39 fired / 10 controls, 0 failed;
  - the watchdog reuses the dispatcher's `requirement_check`;
  - details in `reviews/20261205_overnight/SAFEGUARDS_V1.md`.
- **Sol implementation review, worker B** (`reviews/20261205_impl_b2/`): NO-GO for B-LAYER-MERGE and B-CONFLICT-600
  (stale-artifact binding, incomplete decision pipelines).
- **Shared paired-scorer defect LM2:**
  - universally-missed tokens were dropped;
  - complete-case supports were unequal;
  - intervals were item-only.

  Fixed as cmerge-readout/2, with a fixed IPA token contract, validated positions and a speaker→item paired bootstrap;
  21/21 fault cases. Recorded verdicts stand.
  - Example of the version change (not a re-verdict): B30U-S ta ɭ|l moves from v1 +.13 [.014, .259] to v2 −.059
    [−.462, .200], because v1 admitted 83 tokens from the rejected medial context. The Tamil "direction" of B30U-S is
    therefore not supported under v2.
  - The other readouts will be rescored as exploratory v2 re-readings, in `*_v2/` directories.
- **G2P-CROSS** (checkpoint × inference labels, diagnostic factorial; the G2PMT FAIL stands):
  - zu / ha / rw / yo: the NEW labels are costly only without adaptation, and 2k steps learn them (E2 GAIN).
  - sw / am: the harm comes with the NEW-trained checkpoint under either label set. Serving new labels is harmless
    (E4 ≈ 0). sw segmental items show E3 HARM +.064.
  - This matches the label-level errors found in the table reviews:
    - sw: stress stripped, initial nasals;
    - am: missing ejectivity on ጸ/ፀ, sixth-order ɨ over-insertion.
  - Trailing silence follows the labels, not the checkpoint: OLD labels 5.9–7.1 s with 7–13 cap hits, NEW labels
    2.3–3.1 s.
  - am identical-label enrichment approved (≈6 GPU-min) to settle the training-side effect.
- **Kabyle fresh panel BLOCKED** on worker B: every local clip is already used. CC0 Common Voice Kabyle staging has been
  added to the evaluation-data agent (eval-only, same rules).

## 2026-12-05 ≈09:10 UTC — Codex takeover verification and recovery

- **Operational adoption:** direct SSH inspection found both queue workers alive. DGX1 was no longer idle: the recovered
  `W2A-B10P-gen-r` entry is RUNNING on GPU1 with the corrected absolute prompt-path resolver. DGX2 has no admitted
  runnable work; its idle acknowledgement is bounded and the watchdog is active. No local shared-file or queue-writing
  Claude process was found, and the handoff's stopped-subagent state remains consistent.
- **A20P recovered, not restarted:** the ceiling GPU stage is `COMPLETE` / artifact-verified (`W2A-A20P-ceil-20261205T093016Z`,
  160 clips, 3/3 ceiling identity parity). Salvage scoring finished and produced 3,488 merged records plus
  `A20P.json/.txt`; readout is `PASS`, learning contribution `SUPPORTED`. Held dh on−off is CC +.1475
  [.1112, .1859] over 274 complete items and MF +.1438 [.1095, .1824]; held z control is +.3071
  [.2250, .3870]. `A20P.json` sha256 is `6175b448bd1581d61b8634c19bead70dc29fa8c0a043a85eb2d460cbfcd7c189`.
- **B10 recovery:** all 65 relative `prompts_win` entries resolve to existing WAVs. The patched generator passed
  `py_compile`, destination preflight and an 8-clip CPU smoke with 8/8 records and 2/2 parity in both policy arms.
  The full GPU recovery is now `PASS` at the queue level: 2,040/2,040 clips, no stop, and 3/3 parity in both policy
  arms. The detached CPU recognition, Tamil probe, voice audit and analyzer are now complete. The preregistered
  scientific readout is `FAIL`, selected `b11+raw/j2/f6`: confirm early-failure delta 0.0 [0.0, 0.0] over 42 items,
  legacy PER delta 0.0 [0.0, 0.0] over 15, and Tamil contrast deltas 0.0 in both CC (27 marked) and MF (36 marked).
  This is a scientific negative result, not a technical failure. `B10P.txt` sha256 is
  `567186de06b8e9c84d2620ca6c0765d949de1c0822ba5f4e7f50d4d3b562add3`; the original relative-path failure remains
  preserved as `INCONCLUSIVE` and is not overwritten.
- **G2P-CROSS / AMX collected:** DGX2 factorial runs and the 160-clip Amharic enrichment are complete and adopted;
  new labels gain for zu/ha/rw/yo after adaptation, while sw/am harm follows the new-trained checkpoint under either
  label set and serving new labels is harmless (E4 ≈ 0). AMX E5 pooled is +.0765 [−.0110, .1750], so it remains
  `INCONCLUSIVE`, not positive evidence. Readout hashes are `G2PX/READOUT.json` =
  `8dacefaf1af82538c2ae01b9b578bd73b6fe49a01b2bdb5c0bddcdc3085cd052` and `G2PX_AMX/E5_AMX.json` =
  `01b6feeae8eaa06a16a40878468674d464783f7de2497557eb8e0e24bfd70fad`. B-layer and gradient-conflict entries remain
  HELD under the Sol NO-GO reviews.
- **Independent frontend progress:** v2 now has explicit postprocessors for opt-in Swahili penultimate stress
  (including syllabic nasal nuclei) and a conservative Amharic sixth-order policy; `አስተማሪ` is recorded as a reviewed
  lexical exception and other internal C/Cɨ cases remain unresolved. The v2 test subset is 824 passed, and STIT
  `phonemes` on the emitted Swahili/Amharic labels is `PASS` with no non-IPA findings. Changes are local in the G2P
  worktree only; no model, dataset, public card or release was changed.
- **Tamil calibration collected from the real-speech DEV panel (STIT `contrast-validate`, fixed L12, prespecified
  configuration):** ɖ|d is validated pooled and medial (AUC .997/.998); ɻ|r is validated pooled, medial and final
  (.995/.995/.998); ʈ|t is validated pooled and medial (.976/.972). ɭ|l is validated only final (.923 [.906, .938])
  and rejected pooled/medial (.868/.841); ɳ|n is rejected pooled, medial and final (.860/.843/.732). All five
  report/registry pairs are now complete; do not duplicate them. These are evaluator calibration statuses, not
  claims about synthetic output, and only the validated cells may support later interpretation.

## Next executable step — capability acquisition readiness

The saved UPB-native B/C readout is complete. Before another long run, finish
the existing Tamil STIT/power receipt, pin a clean Kabyle training source and
audio manifest, and resolve the Arabic IPA/dialect/licensing manifest. Then
run the bounded A/B/C pilot in
`reviews/20261206_upb_morning/CAPABILITY_ACQUISITION_PLAN.md`: encoder-only,
selective backbone, and joint balanced-replay. The first focal cells are
Tamil retroflexes and Kabyle pharyngeal/uvular/emphatic contrasts; Arabic is
added only after its manifest gate. Obtain the focused Sol review before
booking more than four GPU-hours.

### Updated after calibrated access probes — 2026-12-06

The first saved-wave calibrated readout is complete. Do not select B or C from
teacher-forced loss, duration, or the mixed Tamil access rates. Finish the
minimal donor receipt/disjointness records, then implement the native schema
extension and test exact resume/warm-start on a tiny checkpoint before booking
the three adaptation scopes. The first scientific gate remains Tamil `/ɖ|d/`
seen/novel retention plus an independent held-out-word probe; Kabyle remains a
secondary access/acquisition cell because its pooled `/ðˤ|ð/` calibration is
rejected. Existing saved WAVs are sufficient for the current readout; do not
regenerate them.

## 2026-12-09 — campaign R9: recovery of UPB-native inference and training contract (in progress)

Authorised window: about 24 h from 2026-12-09 09:50 CET, at most about 24 GPU-h per worker. Entry point for a
new session: `reviews/20261209_r9_recovery/` (`NEON_VERIFICATION.md` first), then this section.

**Remote layout (both workers, same paths)**
- Code: `~/fable-upb-staging/regression/upb_native_r9/` (evaluator used by the recovery readout) and its `v2/`
  (revision-2 trainer `upbn/`, evaluator, runners, `SOURCES.sha256`). Fixed run directories: `…/upb_native_r9/runs/<ARM>/`.
- Queues (new files; the historical `persistent_*` queues are untouched):
  `coordinator/upb_dual_dgx/queues/campaign_20261209_{dgx1r9,dgx1r9t,dgx2r9,dgx2r9t}.json`; workers in tmux
  `upb-<lane>` (4 x 8 h keeper loop, `start_worker.sh LANE COMMIT`). `r9` = evaluation lane, `r9t` = training lane.
  Status: `python3 …/upb_native_r9/qstat.py QUEUE`; append: `qadd.py QUEUE < entries.json` (worker lock convention).
- Data: `data/mls23clean` (2,528 training rows of the 7 languages) and `data/r9pool7` (larger pool, same split
  rule and label lineage, dev / test recordings and reader speakers excluded). `data/r9pool7_invalid_stalepath_20261209`
  is a failed first build (all rows pointed at one recording): never use it.

**Done so far**
- Neon findings verified against the executed sources: see `NEON_VERIFICATION.md` (inference overlay, prompt leak
  8 / 8 + 8 / 8 rows, missing conditional dropout, atomic-arm asymmetry, schema collisions: all CONFIRMED).
- `scripts/eval_upb_native.py`: fail-closed full-checkpoint evaluator (tensor identity vs checkpoint and parent,
  prompt contract, language mapping, bridge parity, EOS trace). Smoke on C 2K / B 2K: contract PASS.
- `upbn/`: schema v3, four encoder arms with one back end, expandable low-rank language FiLM, trainer revision 2.
- Queued and running without the Mac: `R9-RECOVER-{B,C}-*` (7 historical checkpoints per arm, cfg 1 vs 2, true vs
  null language, 202 test rows, 2 seeds), trainer smokes, wave 1 (`R9-W1-*`: recipe isolation on `flat_v2`).

**Known limits of this campaign's numbers**: PER decides only where the recogniser's real-speech floor passes
(smoke: cs, en, rw, sw, xh valid; hi, yo not); test targets are short mid-sentence fragments (2 - 6 s); FLEURS /
CV rows have no speaker identity, so speaker disjointness is by recording for those languages.

### R9 update 2026-12-09 ≈10:00 UTC (gates, pool, queues)

- **Resume defect (trainer gate FAIL kept, then fixed).** `R9-V2-SMOKE-*` and `-SMOKE2-*` FAIL: an identical rerun
  differs by ≤ 1e-6, a resumed run by 4 - 6e-4 with post-resume loss differences ≈ 0.01. Cause: the LSD flow loss
  owns a private generator (`_skip_rng`) that checkpoints did not carry and that in-training evaluations advanced.
  Fix in `upbn/train.py` (`rng_flow`; `eval_loss` restores it). `-SMOKE3-*` PASS (post-resume loss differences
  ≤ 2e-7). Evaluation frequency (every 2 / 3 / 6 steps) leaves the trajectory inside rerun noise (hybrid_v3:
  1.1e-6 vs 1.0e-6). Audit of the model code: `_skip_rng` is the only private generator; dropout, flow noise and
  flow time use the global torch RNGs (saved), the sampler the Python RNG (saved).
- **Pool.** `data/r9pool7` REJECTED for training: 167 rows share their SENTENCE with dev / test rows (other
  recordings, other speakers). Same overlap exists in the historical base corpus: test sentences also in base train
  = en 5 / 30, hi 11 / 30, xh 12 / 30, yo 12 / 30. `data/r9pool7s` (11,412 rows, 22.26 h, sentence-disjoint) is
  ADMITTED by `experiments/r9/v2/audit_pool.py` (unique paths, unique content hashes, unique sources, durations,
  split / text consistency, held-out recordings, readers and sentences). Summaries now carry an `unseen` column
  (test rows whose sentence is absent from base train).
- **GB10 memory.** Two jobs died at model load (CUDA out of memory, 60 GB page cache, 2 GB free). A cache guard
  (`upb-cache-guard` tmux, `cache_guard.sh`, drops clean page cache when free < 12 GB) runs on both workers;
  bounded retries with `qretry.py` (history kept in the entry).
- **Lanes per worker:** `r9` recovery readouts; `r9t` wave 1 → `R9b-W1-SELECT` → wave 2 (pool arms, ɡ-holdout
  arms `W2H-*`, base-corpus fallbacks `W2FB-*`, ɲ-holdout arms `W2N-*`); `r9x` formal integrity audit →
  acquisition smoke → `R9b-ACQ-<P>-WAIT` (worker-side wait for the wave-2 parent) → Kabyle admission chain;
  `r9y` the same audit + smoke run immediately to find defects early. Entries with the old ids `R9-W1-*` are
  blocked for ever by the failed smoke gate (by design).
- **First valid recovery numbers** (202 test rows x 2 seeds, mean PER over cs, en, it, sw, xh; real floor passes):
  B 2K cfg 2 = .254 (cfg 1 = .385, 17 % over-long outputs); C 2K cfg 2 = .268 (cfg 1 = .372). English .17 at
  cfg 2 = the parent reading orthographic English (.177). Null vs true language: no difference. The review's
  hypothesis "cfg 1 beats cfg 2" is CONTRADICTED at 2K; 4K / 8K pending.
- **STIT training-contract is now MEASURED** (pinned 986d853, flat view `experiments/r9/v2/stit_contract_view.py`,
  reports on worker A `regression/upb_native_r9/stit/`): pool `r9pool7s` train = 11,012 continuation, 400
  no_prompt (the Italian reader rows, whose same-speaker prompt is assigned by the trainer and checked there),
  0 overlapping → WARNING (statistical only: cut-inside-speech energy estimate, gap, rate-outlier heuristics).
  Evaluation panel = 174 continuation + 28 independent same-speaker, 0 overlapping → WARNING (same statistical
  lines + mixed relation classes in one role: Italian uses reader mates, the other languages a split). The
  2026-12-06 leak fixture (prompt = target recording) → FAIL. Earlier NOT_MEASURED came from unmapped fields.
- **Holdouts are strict manifest filters** (`filter_holdout.py`, applied by `run_wave2_train.sh`): every row with
  any variant of the phone is removed (the trainer option kept long / modified variants). ɡ: 6,589 rows kept
  (10.9 h; xh 104 rows); ɲ: 9,202 rows kept (18.1 h; cs 777; 226 rows keep the alias sequence n+j). ɡ is an
  inherited English sound → the ɡ arms test ACCESS through unseen feature composition under joint training, not
  acquisition; ɲ is absent from the parent's language. An encoder-only holdout (backbone has heard the phone,
  the encoder never) is a separate, not yet queued, design.

### R9 update 2026-12-09 ≈10:50 UTC (storage, checkpoints, profile, first curves)

- **Storage.** Trainer smokes / audits write full 5.0 GB states; worker B reached 99 % (43 GB). Smoke directories
  were moved to worker A and are being moved back (`regression/upb_native_r9/smokes_20261209_returned/` on B);
  nothing of the campaign was deleted. Deleted on the owner's explicit instruction only: `~/keyra-models` (A, 111 GB),
  `~/frankenstein-lab/trash-f2c0??`, `trash-tmp`, `trash-jobs` and the AfriqueQwen 9B HF snapshot (B). Kept by
  instruction: the three AfriqueQwen 4B models, `moved_aside`. No further clean-up is authorised.
  Free now: A ≈ 420 GB (+176 GB once the smokes are back on B), B ≈ 590 GB. Wrappers refuse to start a run unless
  its checkpoints fit with a 100 GB reserve (`need_gb`).
- **Checkpoints (owner 2026-12-09).** Wave 2: init, 250, 500, 1K, 2K, 4K, 6K, half and final step, each a complete
  state (backbone, encoder + its config / language list / profiles, EMA, optimiser, Python / torch / CUDA / flow-loss
  generators, sampler, configuration, source hashes). Donor admission: init, 250, 500, 1K. Measured sizes: 5.0 GB
  joint scope, 1.9 - 3.1 GB selective scope.
- **Integrity audit** (`R9-RNG-AUDIT-Y-HYBRID-V3`, worker A) INTEGRITY_OK: evaluation every 2 / 3 / 6 steps →
  ≤ 1.1e-6 (rerun noise 8e-7); donor-admission resume (selective scope, twin + invariance terms, EMA) 2.8e-6
  against rerun noise 2.8e-6, post-resume losses within 1e-6. The formal lane copies run after the parent wait.
- **Donor-admission chain smoke** PASS on worker A (operational only). Profile of its 27 min: training 50 s;
  three generations 31 s + 132 s + 168 s for 4 + 12 + 12 clips; CPU scorers 15 s each; preservation 18.5 min.
  The time was generation at the 240-frame cap (a 6-step parent never ends an utterance) on a GPU shared by three
  lanes, not scoring. Expected at full size with a trained parent: ≈ 650 clips ≈ 16 min of generation, four model
  loads, ≈ 8 min of CPU scoring. Change made: the CPU scorers now start as soon as their generation exists and run
  beside the next GPU stage (same programs, same inputs); `stage_seconds.txt` records each stage. Not done (would
  need equivalence proof): batched generation, one model load for the four panels.
- **Wave 1, teacher-forced dev loss** (descriptive): `W1-REPRO` (historical recipe, no dropout) 2K .2713, 2.5K
  .2677, 3K .2697 → reproduces the historical C curve (2K .2729) with the revision-2 trainer; its unconditional
  dev loss does NOT drift (0.373 → 0.342). `W1-R9` (lr 5e-5, batch 16, cosine, weight decay) is best at 500 - 1K
  (.278 raw, .269 EMA) and overfits by 2K (.345): the higher backbone rate is not supported on 2,528 rows.
- **Time.** With three lanes per GPU a 32K-exposure run takes about 1 h. Holdout families (`W2H-*`, `W2N-*`) run
  at half exposure (32K); parents stay at 64K.

### R9 update 2026-12-09 ≈15:00 UTC (recovered proposals folded into the queues; owner request)

Reassessed against the UPB-native parents, trainer revision 2, the admitted pool and the fail-closed evaluator.
Nothing here interrupts wave 2 or the Kabyle chain: everything is appended behind them or runs on CPU.

Queued (each with its control and a continuation rule):

| topic | what runs | control | continue if |
|---|---|---|---|
| Voice-prompt independence | `ACQ-*-A5`: A2K with voice dropout 0.5 (earlier VI-B "VD" +.071 was under contaminated prompts, LoRA, no trained unconditional-voice branch) | A2K (dropout 0.2); A3 is the competing mechanism | host-voice d improves over A2K with donor own-voice rate, twin false alarms, preservation and speaker similarity inside the harm margins. If A3 and A5 both fail: activation patching on the adapted parent to re-localise the voice gate (old result: layers 6 - 11, previous backbone) |
| Gradient conflict / selective optimisation | `ACQ-*-GC` (`upbn/grad_conflict.py`): donor vs replay gradients per layer on each machine's own parent, same-task cosine as noise reference | same-task cosines; a-priori scope 0-3, 8-15 | SCOPE_DIFFERS (>= 3 layers) → `ACQ-*-A6` runs automatically (A2K recipe, data scope). CONFLICT (>= 3 layers, beyond 2x noise) → projection arm justified (not built; the 2026-12-05 smoke found cosines <= .03, i.e. projection idle) |
| Phonetic analogies | `R9b-ANALOGY-ALL` (`upbn/analogy.py`, CPU, tail of the train lanes): offset parallelism and analogy retrieval in the encoder output, every wave-2 run, held-out arms flagged | untrained initial state, shuffled arm, random-quadruple null | hybrid PRESENT on quadruples with the held-out phone while shuffled is not, AND free-running recall of that phone fails → causal graft test (replace the encoder vector by the analogy prediction) to separate interface from backbone |
| Complementary donors | `experiments/r9/donor_cover_native.py` (pure Python on the 2026-12-04 atlas, baseline = the 7 pool languages) | conventional-popularity order of the atlas | after Kabyle: Arabic 9.5 (second language for every pharyngeal / emphatic contrast: the multi-donor same-feature test), Tamil 6.0 (second language for the Hindi retroflexes + ɻ), Russian 3.5, Amharic 2.5 |

First readings (operational, not conclusions):
- Analogy on the wave-1 winner (flat_v2, 4K): offset cosine .86, top-1 .87 against a null of .00 / .03. The
  UNTRAINED encoder already has .76 / .89: the geometry is inherited from the feature input, training only
  tightens it. Analogy scores alone are therefore no evidence of learned composition; only the shuffled arm, the
  held-out phones and the free-running readouts can carry that claim.

Reassessed and NOT queued now (reason, and what would reopen it):
- **Training-only SSL supervision / sub-frame grounding (REPA).** Never tested; the earlier SPARC negative
  rejects that teacher (25 Hz), not the idea. Strongest untested training hypothesis, but it needs frame-exact
  alignment between cached latents and 50 Hz teacher features. Staged: (1) feature extraction + lag-sweep
  alignment gate (linear map latent -> teacher feature must peak at lag 0); (2) only then the matched screen
  LSD vs LSD+REPA vs time-shuffled REPA at equal exposure on the wave-2 recipe. Step 1 is next in line.
- **Multi-donor same-feature acquisition (Kabyle + Arabic).** The decisive test of "variety with redundancy";
  the earlier negatives (U7G, A10) were LoRA mixtures on the previous backbone with host probes near floor.
  Blocked by: `acquire.py` admits one donor language; Arabic rows need the v2 relabel and an admitted manifest.
  Reopen after the single-donor Kabyle screen shows acquisition on the new parent.
- **Tamil donor.** Data and probes exist (`run/ta2`, `regression/ta_acq`); blocked by a donor-generic
  evaluation runner (the readout is Kabyle-specific). Second in the complementary order.
- **Offline / selected-rollout distillation, multi-teacher acquisition, acoustic grafting.** Earlier negative
  (G2) was under prompt leak and recipe drift. Now meaningful only as voice-diversified distillation: keep
  generated donor phones in HOST voices that the probes accept, train on them. Reopen if the acquisition
  readouts show a host-voice realisation rate between .10 and .60 (enough positives to select, not yet solved);
  below .10 there is nothing to select, above .60 it is not needed.
- **Episodic leave-one-combination-out meta-training.** Reopen only if `W2H` / `W2N` / `W3A` show hybrid not
  better than shuffled on the held-out phone: with a working compositional signal the cheaper lever is exposure
  balance, without one the meta-objective is the test of whether pressure creates it.
- **Latent splice / codec ceiling.** Reopen if a sub-frame contrast fails free-running while its probe passes
  on codec-reconstructed real speech.
- **Gradient anatomy, first run** (`R9-GC-W1-DROP-4K`, wave-1 winner as parent, 24 draws x 4 batches, 4 min;
  operational, the deciding runs are on each machine's wave-2 parent): NO_CONFLICT in every layer. Donor and
  replay mean gradients point the same way (cosine .17 - .55 per layer, .77 in the flow head) and the same-task
  references are positive too (donor-donor .06 - .30, replay-replay .03 - .19): admission at step 0 looks like
  more of the same task, not an opposing one, so a projection arm would be idle here as well. Donor gradient
  energy is not where the a-priori scope sits: top-12 layers = 0 and 13 - 23 (8 of 12 differ from 0-3, 8-15)
  → SCOPE_DIFFERS. Caveats: one parent (base corpus, 4K), gradients at step 0 only, and the share is taken on
  the whole donor gradient, not on its donor-specific part; A6 tests whether the data scope acquires better.
- **SSL alignment trainer** (`upbn/train_repa.py`, wraps the locked trainer without editing it): operational
  smoke `R9-REPA-SMOKE` queued (alignment gate, aligned vs time-shuffled loss, evaluator compatibility). The
  matched screen is queued only if it passes.
- **SSL alignment screen, state 2026-12-09 ≈16:45 UTC.** Smoke `R9-REPA-SMOKE` SMOKE_OK: alignment R² by lag
  -2 .21, -1 .30, 0 .33, +1 .21, +2 .13 (peak at lag 0); aligned loss .992 → .955, time-shuffled .995 → .993;
  evaluator checks PASS. Screen queued at the tail of the recovery lanes: `R9b-W3R-REPA-*` (worker A),
  `R9b-W3R-SHUF-*` (worker B). Primary rule unchanged (`queue_repa.py`): REPA minus SHUF, EMA, cfg 2, ≥ .02 at
  2K or 4K.
  Owner refinement (same day), recorded before any result:
  - Three arms, not two. REPA better than SHUF does not show a benefit over ordinary training, because shuffled
    supervision may itself hurt. No-SSL arm = `W1-DROP` (same recipe, data, seed, steps, panel rows and seeds,
    readouts at 2K / 4K raw / EMA already on disk) if the wrapped trainer at weight 0 reproduces it:
    `R9b-W3R-ZEROCHECK` (250 steps, tensor comparison with W1-DROP's 250-step checkpoint). EQUIVALENT → W1-DROP
    is the baseline and `R9b-W3R-ZERO-*` write SKIPPED; DIFFERENT → the wrapped weight-0 arm runs in full and
    is the baseline, W1-DROP stays a matched-recipe reference. Reported next to the primary number: REPA minus
    no-SSL and SHUF minus no-SSL on the same score. Known limit either way: one seed, so run-to-run noise at
    this size is not measured; the continuation already asks for a second seed.
  - Secondary outcomes (`experiments/r9/v2/secondary_outcomes.py`, jobs `R9b-W3R-{REPA,SHUF}-SECONDARY`, CPU;
    exploratory, they generate follow-up hypotheses and never replace the primary rule): substitution /
    deletion / insertion rates and deletion position (tail excess = early stopping), duration ratio, cap rate
    and early EOS-logit pressure, unseen sentences, phone tokens in diphone contexts absent from the training
    manifest, per-phone recall, and feature contrasts through `stit.phonetics.calibrate / compare` (pinned
    copy): a (language, feature) cell is scored only if the recogniser kept it on real speech
    (`summaries/real_rows_panel_dev.jsonl`, panel + dev recordings); every other cell is NOT_MEASURED. A
    localized gain without a .02 aggregate gain is recorded as a hypothesis with its matched-token test and
    the number of cells tested; it reopens the idea only through a pre-registered follow-up on that contrast.
  - The same script answers the open deletion-vs-guidance question of the recovery series (reading 13 of
    `RECOVERY_READOUT.md`) once pointed at those readouts.
  - Self-test of the secondary analysis (W1-DROP 2K vs 4K, EMA; 666 real recordings calibrated, file sha
    758c1821 on both workers): runs end to end. Limit found before any screen result: with STIT's thresholds
    (real-speech recall ≥ .70, J ≥ .50) NO feature cell is USABLE in the five panel languages. cs length recall
    .51, en length .61, en open-mid .53, it length .20, it open-mid .12, xh length .36, xh clicks .00 (the
    recogniser never emits a click), sw length 17 tokens. The thresholds are not lowered: the recogniser-based
    contrast outcome of the screen will read NOT_MEASURED, "exists but insufficiently calibrated". What remains
    measurable: error-type split, deletion position, duration / EOS, unseen sentences, unseen diphone contexts,
    per-phone recall. A calibrated contrast readout needs the acoustic cues of `STIT_CAPABILITY_MATRIX.md`
    (Czech ř, stop voicing, vowel quantity) validated on this panel's real recordings first
    (`stit contrast-validate`); open, CPU, to be done before the screen is read.
  - Correction to the line above (same hour): the zero usable cells were partly an adapter defect, not only a
    recogniser limit. The scorer re-segments the decoded string (affricates become two phones, the length mark
    its own token), so STIT's feature predicates could not fire on its lists; the capability matrix records cs
    length and cs / en / it affricates as passing on real speech. `raw_recognise.py` keeps the recogniser's own
    vocabulary tokens and the IPA string, `secondary_outcomes.py` takes them as `LABEL=DIR@RAW.jsonl`, and the
    calibration set becomes `summaries/raw_real_panel_dev.jsonl`. The first calibration file
    (`real_rows_panel_dev.jsonl`) and the first self-test stay on disk, superseded. Cells are re-read after the
    rerun; thresholds unchanged.
  - Re-read with raw tokens (calibration file sha 54572da1, on both workers; W1-DROP raw tokens relayed):
    USABLE cells in the panel languages = cs affricate (recall .87, J .86, 37 tokens) and it affricate (.90 /
    .90, 131). Not usable, thresholds kept: en affricate .66, cs length .52 (the matrix's .73 was on 920 tokens
    of another set), en length .60, en open-mid .53, it length .20, it open-mid .12, xh length .36, xh
    aspiration and clicks .00 (never emitted), cs ř 18 tokens, sw / xh affricate 10 - 11 tokens. So the
    calibrated-contrast outcome of the screen is two affricate cells (34 and 60 matched tokens per condition:
    only a large change is detectable); every other contrast is NOT_MEASURED with its reason. Self-test
    W1-DROP 4K vs 2K, EMA, cfg 2: utterance PER +.024 [.008, .039], substitutions .173 → .182, deletions
    .056 → .066, tail share of deletions .18 → .20 (no tail excess), affricates unchanged.
- **Circular measurement in the SSL alignment screen (found 2026-12-09 ≈18:30 UTC, before any screen result).**
  The alignment teacher of `W3R-REPA` / `W3R-SHUF` is layer 12 of `wav2vec2-xlsr-53-espeak-cv-ft`, the same
  snapshot (2c733782) whose CTC head produces the phone error rate of every readout. A REPA gain on that PER
  cannot separate "more intelligible" from "closer to the recogniser's features". The pre-registered primary
  number is still computed and reported as registered; its interpretation now requires an independent backend:
  (1) orthographic CER from the cached omnilingual ASR (unrelated weights), (2) phone error rate from ZIPA
  (Zipformer on filterbanks, CC BY 4.0 non-"ns" checkpoint; runner in STIT, being calibrated on the 666 real
  recordings on CPU). A continuation needs the direction to hold on at least one independent calibrated backend;
  a gain only on the circular recogniser is recorded as "not separable from instrument fitting". W1-DROP and the
  weight-0 arm are not affected (no model supervision). Rule implemented generically in STIT
  (`stit.independence`, local branch `research/phonetic-backends`).
- **STIT phonetic-backend track (parallel, CPU only).** Project list with code / weights / data licences,
  rules, coverage matrix v0 and order of work: `docs/research/phonetic-backends.md` in the STIT repository
  (local branch `research/phonetic-backends`, commits 4a0ecb4 +; nothing pushed). Isolated backend environments
  on worker A under `~/stit-backends/` (own venv, own HF cache; no GPU).
- **Independent recogniser calibrated (ZIPA small CTC, CPU; 2026-12-09 ≈19:30 UTC).** 666 real recordings, all
  measured. Real-speech PER within the .40 floor in en .28, it .25, sw .23, xh .30 (and es, rw, sn, zu, lg, nl,
  ha); Czech fails here (.52) while it passes with the registered recogniser. Usable feature cells: rhotics in
  14 languages, de / nl length, en / fr / nl open-mid, de / fr front rounded, fr nasal vowels, pl palatalised;
  no affricates (no tie bar), no clicks, aspiration, ejectives. Full list: STIT
  `docs/research/phonetic-backends.md` §7.1. Use in the SSL screen: `experiments/r9/v2/independent_per.py`
  re-recognises each readout's files on CPU (called from `run_secondary.sh`, outputs under
  `summaries/independent/`); valid languages for the independent PER = en, it, sw, xh; absolute values are not
  comparable with the registered PER (label conventions), only arm differences on matched items are read.
- **First independent readout (ZIPA, W1-DROP, EMA; worker B CPU, 376 generations each, all measured).** Mean
  PER over en, it, sw, xh: 2K cfg 1 .302 / cfg 2 .234; 4K cfg 1 .298 / cfg 2 .235 (rw, valid for ZIPA only:
  .327 / .270 and .305 / .282). (a) cfg 2 better than cfg 1 in every valid language at both steps: the guidance
  result of the recovery and wave-1 readouts is not an artefact of the registered recogniser. (b) 2K vs 4K at
  cfg 2 is flat here (.234 vs .235) while the registered recogniser read 4K worse by about .02: that small
  difference is not instrument-independent, treat it as unresolved. Generated speech is at or below ZIPA's
  real-speech level in it, sw and xh (.19 / .16 / .27 against .25 / .23 / .30): at cfg 2 the model is no harder
  for this recogniser than the recordings, so PER differences near the floor say little about quality.
  Backend installed on both workers (`~/stit-backends/`).

## 2026-12-09 20:35 UTC — power cut on the first worker, recovery made machine-local

- VERIFIED: the first worker lost power abruptly at 19:32:31 UTC (its own one-second heartbeat log: 62 GB of
  121 GB used, GPU 65 W, 83 C, load 10; no shutdown record in wtmp, no kernel OOM line). Not an out-of-memory
  freeze. Cause of the cut: NOT RECOVERABLE from software (known behaviour of this machine).
- Lost work: about 1,050 steps of `R9b-W2-ATOMIC-TRAIN` (resumed exactly from the verified 6,000-step full
  checkpoint; interrupted telemetry kept as `*.interrupted_<stamp>`), the partial `ACQ-HYBRID-A1` readout (moved
  aside, rerun), 55 minutes of wall clock on four lanes. Journalled evaluators resume from their journals.
- New tools: `experiments/r9/qrecover.py` (stale RUNNING -> PENDING with an `interruptions` record, never counted
  as a failed attempt; refuses a queue whose worker is alive) and `experiments/r9/power_recover.sh` (queues, lanes,
  peer sync, retry daemon), registered under cron `@reboot` on both workers with a machine-local `lanes.env`.
  A further cut now recovers without any third machine.
- `experiments/r9/acq/acq_table.py`: read-only table of the acquisition readouts.

## 2026-12-09 21:10 UTC — disk cleanup, an interpreter removed by mistake, recovery lanes unblocked

- Owner-authorised removal of unrelated trees (old TTS trial archives, music / other project trees, clean-clone
  test trees, duplicate HF caches of setup tests): free space 404 -> 606 GB (first worker), 240 -> 614 GB (second).
- MISTAKE (mine): on the second worker the campaign venvs (`.venv-v2`, the evaluator runtime venv, one more) had
  their base CPython 3.12.16 inside one of the removed trees. My pre-check looked for symlinks into the trees with
  a truncated listing and did not read the venvs' `pyvenv.cfg`. From 21:02 to 21:08 UTC every NEW process failed
  with rc 127 before running anything: four recovery readouts, the recovery listening pack, the CFG sweep, the
  rolling smoke. Running jobs kept their loaded interpreter.
- Repair: the removed base path now links to the system CPython 3.12.3 (the interpreter the first worker's venvs
  have always used; same site-packages; torch + CUDA import verified). The seven entries were retried.
  PROVENANCE: on the second worker, jobs started before 21:02 UTC ran on CPython 3.12.16, later ones on 3.12.3.
- Recovery readouts no longer give way to acquisition readouts (owner request: finish the historical
  full-checkpoint evaluations, reduced-LR forks included, for listening). Journals kept.
- Trainer: one rolling recovery state every 250 steps for wave-2 runs, enabled per machine only after
  `R9b-ROLLING-SMOKE` (resume from the rolling state equals a straight run within rerun noise).
- Allophant corrected calibration and first independent-content readout: see the STIT document section 7.2.

## 2026-12-09 ≈21:30 UTC — independent review verified; pin incident; stopping mechanism found in existing traces

- Independent review saved with its prompt under `reviews/20261209_neon_r9_review/`; every consequential finding
  checked against code and data (`VERIFICATION.md`). Fixed and deployed: acquisition table (valid languages,
  per-position cells), twin-margin generator, separate clipping of the alignment head (before any alignment arm
  ran), cache guard in reboot recovery. Declined: automatic resume of acquisition / alignment trainers (untested).
- My own error: the rolling-checkpoint trainer no longer matched `v2/SOURCES.sha256`; two alignment entries on
  the second worker stopped at preflight at 21:07 UTC and later trainings would have on both. Pin renewed at
  ≈21:25 UTC, previous file kept; the blocked entries wait for `R9b-REPA-SMOKE2`.
- Stopping: stop frames are set by the noise stream (`EOS_INVESTIGATION.md` section 4). Factorial
  `R9b-EOSFACT-FLAT` queued (text x prompt x 8 streams, per-frame EOS, latents, states, attention); the hybrid
  one follows `R9b-EOSSEED-HYBRID`. `R9b-E2TEST-HYBRID-INTER07` queued for the interaction-dropout finding.
- Corrected Kabyle table in `ACQ_READOUT.md`: the twin-margin arm acquires ðˤ|ð and ħ|h with falling false
  alarms at a preservation cost; q|k unacquired in every arm.
- Timestamp correction: the entries written tonight between "22:00" and "22:30 UTC" in this file, in
  `EOS_INVESTIGATION.md`, `ACQ_READOUT.md` and the review verification were written from an estimated clock; the
  machine clock read 21:41 UTC afterwards. They now say "≈21:20 - 21:40 UTC".
- 21:41 UTC: `R9b-W2-SHUF-EVAL-FINAL-RAW` hit its 7200 s limit with 1241 files written (five jobs shared the GPU
  of the second worker, partly my added diagnostics). Partial output moved aside
  (`eval_final_raw_timeout_20261209T2141Z`), limits of the pending wave-2 readouts raised to 18000 s on both
  workers with the reason kept in each entry (`qtimeout.py`), entry retried. No readout was lost; about two
  GPU-hours of shared time were.

## 2026-12-09 ≈22:00 UTC — causal stopping experiments, controls and repeats queued (owner directive)

- `R9b-EOSNOISE-FLAT` (first worker smoke lane, after the interaction-residual diagnostic): inference-only noise
  interventions on the flat parent (stream switches at fixed frames, replacement of the last draw / the five
  before / both before an observed stop, insertion of a stable block into the hostile stream, delay and advance of
  the sequence, a stop block copied to an early frame). Identity conditions gate the reading.
  `experiments/r9/eos/build_noise_plan.py`, `run_noise.sh`. The flat parent checkpoint was copied to the first
  worker (`runs/PEER-W2-FLAT`, sha checked in the preflight).
- `R9b-EOSPARENT-EN`: the unmodified English parent on the 30 English rows, same eight streams, next to ours.
- `W2T-FLAT` chain moved to the first worker (held on the second): there it would have waited for the factorial,
  which runs at about three generations a minute under GPU sharing.
- Trim safety check running on CPU (first worker): the trainer's trim point against ZIPA last-phone times and
  `stit.speech_bounds` on 480 real pool targets, by class of the last phone. W2T is read only with that table.
- `R9b-W2B-FLAT` (second worker): balanced-exposure control for Xhosa (derived manifest
  `data/r9pool7s_xhbal`, each Xhosa row five times; `DERIVATION.json`).
- Kabyle: `PE`, `A2K2`, `A4K` (aux lane), `A6E` (acquisition lane) queued; A2K preserved.
- REPA: smoke with separate head clipping passed on both workers (`R9b-REPA-SMOKE2`); the two blocked entries
  were put back by the on-box one-shot at 21:40 UTC.

## 2026-12-09 ≈21:55 UTC — execution first: progressive factorial, Mac independence, listening packs (owner directive)

- No new experimental arms from here. The full factorial was stopped by exact PID after 41 generations (about
  three a minute under GPU sharing: eight hours for 1 536) and replaced by three pre-registered stages on the same
  journal: S1 = streams 11 and 29 on the full text x prompt design, S2 adds 5 and 23, S3 completes the eight.
  Later stages reuse earlier generations (`run_factorial.sh` STABLE_ID). The balanced-exposure control is released
  by an on-box one-shot once S1 runs, so the lane order is S1, control, S2, S3.
- Independence from the Mac checked on both workers: five lane workers in tmux, retry daemon, peer sync, cache
  guard, cron `@reboot` recovery. Gap found and closed: the smoke lanes, which now carry the noise intervention,
  the trimmed parent and the factorial, were missing from `lanes.env` and would not have restarted after a reboot.
  Every conditional step tonight is an on-box one-shot; local waiters only notify.
- Listening: `listening/campaign_pack_loop.sh` runs on both workers (CPU, no generation): every 30 minutes it
  rebuilds a compact pack from existing generations (real reference, prompt, English parent, Mixed23 when the
  recovery pack has produced it, best historical checkpoints, every new model whose final EMA readout is
  complete) into `listening_packs/pack_<time>`, `latest` -> newest. First builds at 21:54 UTC: five systems each.
- Trim margin for W2T set to 0.4 s before the run (`EOS_INVESTIGATION.md` section 6).

## 2026-12-10 ≈00:40 UTC — stopping: three causal results and two authorised diagnostics queued

- `EOS_INVESTIGATION.md` sections 8 - 14. Noise intervention: one draw before the stop is necessary and
  sufficient, the window moves with the noise, the same draws do not stop an unfinished text. The original
  English parent has no seed-locked stop frames: the behaviour comes with our training. Factorial stage S1: caps
  follow the voice prompt (ordered by its level), not the text. The interaction-residual hypothesis is refuted.
- Queued, both owner-authorised and bounded: `R9b-EOSTEMP-FLAT` (tail noise scale after a verified content frame;
  first worker smoke lane, after the trimmed parent's chain) and `R9b-EOSPROMPT-FLAT` (prompt gain / leading
  silence, rescue and induction; first worker auxiliary lane).
- Kabyle: HYBRID-A2 reaches real-speech level on ðˤ|ð with low false alarms (flat: .60 / .41); 2K dose moves q
  to .29. `ACQ_READOUT.md`.
- Running without the Mac: trimmed parent (first worker), balanced-exposure control (second worker), factorial
  stages S2 / S3 after it, twin-margin repeats, REPA arms behind the recovery readouts, listening pack loops.

## 2026-12-10 08:53 UTC — consolidation before any new arm (owner)

- Read today: prompt intervention (level causal, EOS §21), W2T content check (EOS §22), first six decomposition
  cells of FLAT-A4K (q follows the voice, not the language id; ACQ_READOUT 08:45). Status by class and the new
  registered items (H-SEQ, mitigation interaction test, historical prompt-normalisation regression) are in
  `reviews/20261209_r9_recovery/RESULT_STATUS.md`.
- Running / queued, no additions: decomposition on A4K -> EMA parent -> A2K2 (second worker), REPA and shuffled
  REPA readouts, matched replay-only controls A0M, corrected-recipe screen with its controls, q-probe acoustic
  cross-check (CPU).
- Held: wave-2 holdout chains, three-way comparison, factorial stage 3, hybrid A5, A6E, historical readouts.

## 2026-12-10 09:40 UTC — independent training review received and verified
Review and point-by-point verification: `reviews/20261210_neon_training_review/` (NEON_UPB_TRAINING_REVIEW.md,
VERIFICATION.md). Confirmed code defects: drifting loss weight in logged flow losses, unsynchronised dropout and fixed
voice in the contrast pass, unused host draw, untrimmed pool targets, deletion column of the reuse table (fixed).
Roadmap unchanged pending the owner's decision on the four proposals in VERIFICATION.md section 4.

## 2026-12-10 10:05 UTC — corrective phase (owner GO)
Done: revision-3 objective and acquisition trainer with tests (`upbn/objective3.py`, `upbn/acquire3.py`,
`tests/test_objective3.py`, 18 tests pass on a worker), serial gate on worker 2, reuse tables regenerated,
interpolation checkpoints (alpha .25 / .5 / .75) written and queued on worker 1, encoder analogy diagnostics,
reclassification (`reviews/20261210_neon_training_review/RECLASSIFICATION.md`), campaign design
(`CORRECTED_CAMPAIGN.md`). Queued: `R9d-ACQ3-SMOKE-*` (preflight, exact resume), `R9d-RETRO-*` (fixed-weight dev
terms of 21 + 24 existing checkpoints), `R9d-INTERP-FLAT-A4K-*`.
Next: read G0 controls as they finish, then G1 / G2; STIT cases for the two data-contract defects; parent trainer
wrapper and per-row donor voice dropout before the stages that need them. No R10 arm before G0-G2.

## 2026-12-10 15:45 UTC — autonomous execution after the bridge (owner GO 15:40)
Order of work, each release through the ledger gate of its stage:
1. Read the second seed pair when done (acquisition, false alarms, preservation, caps, host text: separate; two
   runs per arm are not a proof). Then C1 readout: G4 for the anchor on the replay-only arm, acquisition under the
   anchor for the donor arm; fallback declared (one retry at half anchor weight if q drops by more than .15).
2. Reuse panels of R10-FLAT-A4K (raw, EMA) on worker 2: paired with the historical A4K and the parent floors.
3. Worker 2: after the independent review, HOLD the entries `qdryrun.py` lists, re-run it until nothing would
   start, back up, deploy, restart lane workers by exact PID in a window with nothing RUNNING, verify heartbeats.
4. Prepare C2 on the CPU while GPUs run: stage smoke cases exist (HEAD / BODY / NOSPK), entries + command check.
   C2 control is R10-FLAT-A4K-ANC if C1 passes, else R10-FLAT-A4K (decision recorded before C2 is queued).
5. Fallback GPU work when a stage is blocked: retrospective terms and standard readouts of the new checkpoints,
   EMA readouts of historical controls, matched listening packs (bridge arms, second seed, C1) on the Kabyle list.
6. Before C4 / C5: close their ledger findings (execution check of history noise; known-language path through
   main with the anchor) with tests and a stage smoke.

## 2026-12-11 — next stage (needs a new GPU authorisation; nothing queued)

See `reviews/20261211_morning/NEXT_STAGE_PLAN.md`. Order: (1) inference-only causal checks on the hybrid held-out checkpoint,
(2) analogical atomic control, (3) seed replications of hybrid / flat / shuffled held-out arms, (4) second held-out segment
(sˤ, then q), (5) D1-style EOS head refit, (6) CPU checks (acoustic exposure, consonant identity, plain-z false alarm).
About 13.5 GPU-hours; the current authorisation (36 h) is about 34 h consumed when the morning queue ends.
