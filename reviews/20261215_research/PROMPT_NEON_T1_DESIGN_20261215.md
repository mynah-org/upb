You are Neon High (gemini-4-neon-high, effort high), scientific co-investigator for UPB. This is a read-only review: do not edit files, run commands, access credentials, launch jobs, or grant authorisation. Begin by confirming the END OF INPUT marker and the number of inlined files. Classify measured facts vs hypotheses and end with concrete recommendations.

CONTEXT: UPB mission = one universal, compositional, controllable phonetic backbone learned from few representative languages; cheap acquisition of new languages/capabilities (ideally zero-training when capability already present), retention, composition on unseen hosts, cross-voice access. No per-language models/adapters as the solution. Current anchor G1/W2-HYBRID (7 languages). A new +200 GPU-h envelope is authorised (380 cumulative; 116.9 used). Training within it requires your validation + pre-registration; publications remain owner-GO.

NEW MEASURED RESULTS (inlined): French continuation reaches PER 0.104-0.105 at 500 steps (parent 0.351, real floor 0.178), no detectable gain at 2k, significant degradation at 4k in both seeds. Kabyle q recall: parent 0.121, K0L/K0Lb 0.576 at 2k, k false alarm 0.000-0.024. RAW parent French is worse (0.368 corpus, 6 caps) than EMA parent (0.351, 2 caps). Parent-language retention under the current contract, codec closure, and RAW continuations are NOT yet closed.

QUESTIONS:
1. Rank mechanisms for (a) French 4k degradation and (b) acquisition completing by 500 steps with PER below the real-speech floor. What is the cheapest discriminating experiment for each (consider speaking-rate/active-duration confound, EMA lag, exposure/LR, replay share, EOS)?
2. Design ONE next training block (plus at most one conditional branch) within the new envelope. Candidates to choose among or improve: matched 50/50 replay screen to 4k evaluated at 500/2k/4k with RAW+EMA; short titration 100/250/500; cumulative sequential acquisition FR->KAB with retention; host/tail-balanced T1-BAL vs plain T1-BASE. Specify: parent checkpoint, donor/replay manifests (existing French/Kabyle pools; note their upstream dataset receipts are incomplete - see STIT/dataset notes), steps/seeds/checkpoints, GPU-h budget, acceptance gates with target recall AND twin false alarm, parent retention panel, EOS gates, codec-cell handling, and failure interpretations for each branch.
3. Original ideas (not just review): how to move from 7 native languages toward tens of languages (UPB100 ambition) without heavy per-language training - lightweight language profiles for already-learned capabilities vs backbone acquisition for missing ones; dataset selection by phonetic capacity/contrast/host coverage; composition tests on the 20 valid held-out vowel cells; cross-model patching; prompt conditioning/EOS (CFG-DeltaEOS, prompt factorial) sequencing relative to training.
4. What should we STOP doing, and what is the single highest-information experiment in the next 48h?

END OF INPUT follows the inlined files.

===== FILE: R0_R5_READOUT_20261215.md =====
# R0R5 continuity readout — 2026-12-15

Status: `PROVISIONAL`; operational chain complete, scientific promotion deferred pending independent interpretation and the missing retention/codec closure. Neon specifically recommends reserving `REQUIRES RE-EVALUATION` for a discovered defect, not for a readout that is simply incomplete.

## Scope and integrity

This is the lean, generation-only R0 continuation block. It reused the frozen French and Kabyle panels and existing checkpoints; it did not train or regenerate the already valid smoke panels.

- dgx: `FX3` EMA at 2,000 and 4,000 steps; `K0Lb` EMA at 2,000 steps.
- dgx2: `FX3b` EMA at 2,000 and 4,000 steps; `K0L` EMA at 2,000 steps.
- Generation, scoring, provenance and expected record/audio counts passed for every live R0R5 entry.
- Generator SHA-256: `b3ecc70371bb8021241d1fde790eba76aca5d423866625d4c68ac9d607c6b58c`.
- Scoring wrapper SHA-256: `d23ad76b42d34103a0726f25768272e6e76aca769c6816283f253ef243bc7606`.
- Pairing source used for this readout: `experiments/nc1/paired_recognition.py`, SHA-256 `d34bebee55182c0fe5f0f30e5be98efc76485fed3269f71e1d921baeadc44b40`.
- Remote pairing output: `~/upb-runtime/readout-input-r0r5/paired_r0r5.json` on dgx, SHA-256 `6f548eed802e839f9c1ba9a7542285e9d8f2f5cb34ed508e8fcb6fa434e9ff0e`.

The first failed R0 chains and their recovery remain preserved in `R0_RECOVERY_20261215.md`; they are not scientific evidence.

## French: matched dose result

All four recognition readouts contain 100/100 items, use the same `fr` panel and `upb_true_cfg2`, and pass the scorer contract. The real-speech diagnostic floor is PER `0.177792` (recognizer/instrument reference, not a model target).

| comparison | paired mean PER change (candidate − baseline) | 95% paired interval | cap count | interpretation |
|---|---:|---:|---:|---|
| FX3 4k − FX3 2k | +0.048553 | [0.019479, 0.093373] | 1 vs 1 | worse at 4k on this matched panel |
| FX3b 4k − FX3b 2k | +0.064422 | [0.018841, 0.129200] | 4 vs 2 | worse at 4k on this matched panel |
| FX3b 2k − FX3 2k | −0.000375 | [−0.011409, 0.011126] | 2 vs 1 | no detectable seed/worker difference at 2k |
| FX3b 4k − FX3 4k | +0.015494 | [−0.013118, 0.057066] | 4 vs 1 | no decisive cross-seed difference at 4k |

Corpus PERs were:

- FX3: `0.108921` at 2k and `0.144416` at 4k;
- FX3b: `0.108709` at 2k and `0.143145` at 4k.

The lean matched result strengthens the already registered hypothesis that prolonged constant-rate exposure can degrade French rather than improve it. It does **not** identify whether the mechanism is forgetting, learning-rate exposure, EMA/stopping, or another cause. It also does not close parent-language retention because no new parent panel was generated in this lean block.

## Kabyle: calibrated q/k probe

Both 2k panels contain 292 items and 1,464 tokens; 12 items were flagged and 2 tokens abstained as specified by the probe. The calibrated `q|k` cells are usable for the all-position aggregate.

| arm | q judged marked | k judged marked (false alarm) |
|---|---:|---:|
| K0L EMA 2k | 0.576 [0.419, 0.742] | 0.000 [0.000, 0.000] |
| K0Lb EMA 2k | 0.576 [0.429, 0.742] | 0.024 [0.000, 0.081] |
| real reference | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |

This is compatible with acquisition of a partially expressed `q` contrast at 2k, but it is not a promoted finding: the observed q recall is below the real reference, the K0L/K0Lb difference is small and not independently adjudicated here, and existing R0 rules still require the full retention and codec closure. No claim is made for other Kabyle contrasts from this block.

### Rule-2 denominator and worker-probe correction

The q/k cells above were checked against the scored-token denominators rather than inferred from the aggregate token count. Each model and the real reference has exactly 33 scored `q` tokens and 41 scored `k` tokens in the 2k panel on both worker outputs. The 12 flagged items and 2 unmapped tokens belong to other contrasts and are not silently included in either q or k cell.

The original K0L worker probe used a different local probe implementation from the dgx K0Lb probe. To remove that operational confound, K0L was rescored on dgx2 with the exact dgx probe source, SHA-256 `c9eca6c9de04938e2b7b9fed3e968068150bf3de33eaa3d6a08759e495e0b8d9`, into separate `.unified.json` and `_unified.jsonl` artifacts. The unified K0L output is `~/upb-runtime/exp/nc1/R0R5-K0L-2000-EMA/gen_kab_zx_k0l/R0R5-K0L-2000-EMA_probe.unified.json`, SHA-256 `7b24868d97638105ecbd47f57030306ff79ab4ef26e1c71287e1949dd8092fbf`; its q/k cells and aggregate statistics are identical to the original K0L result. This closes the q/k cell comparison, but not broader probe-output parity or the remaining non-q/k contrasts.

## Zero-GPU French tail diagnostic

The worker CPU wrapper was used to compute edit-operation counts, paired item deltas and generated WAV durations from the same four recognition outputs. This is diagnostic, not a new evaluator contract.

- `FX3` 4k−2k: mean item delta `+0.048553`, median `+0.024490`, 10% trimmed mean `+0.028572`; 60/100 items worsened, 34 improved, 6 tied. Removing the one capped item from each arm leaves mean delta `+0.048727`, so the degradation is not explained by cap rows alone. Aggregate edit counts (insertions, deletions, substitutions) changed `262/176/590` → `386/234/743`.
- `FX3b` 4k−2k: mean `+0.064422`, median `+0.020105`, 10% trimmed mean `+0.026707`; 67/100 worsened, 22 improved, 11 tied. Removing both capped rows leaves mean delta `+0.025299`; aggregate counts changed `260/162/604` → `422/225/704`.
- The worst regression is the same text, `fr__13634_14327_000098`, in both seeds, but with different failure modes: FX3 grows from 2.32 s / 29 frames to 8.56 s / 107 frames, while FX3b changes from a 19.2 s cap / 240 frames to 6.88 s / 86 frames. This supports a text-triggered instability with stochastic EOS/flow outcomes, not a uniform phoneme shift.
- FX3b also has two cap rows at 2k and four at 4k; the cap-excluded degradation remains positive. The diagnostic therefore supports investigating EOS/tail dynamics first, while it cannot distinguish them from target overexposure or recognizer sensitivity.

## Decision

1. Keep French 2k as the economical continuation operating point for the next preregistered comparison; do not extend plain exposure to 4k as an automatic default.
2. Do not start a new training from this readout alone. The registered R0 budget was respected, and the next training decision still needs parent-retention evidence and Neon reconciliation.
3. Preserve the continuation-vs-balanced-replay and new-anchor alternatives. The data support investigating exposure/retention controls, not choosing continuation as the universal solution.
4. R49/E0–E2/M/U remains held independently by the preregistration defects recorded in `NEON_R49_REVIEW_20261215.md`; this R0 result does not repair those gates.

## Not verified here

Parent-language retention, RAW-vs-EMA separation, codec/recognizer closure for every planned contrast, a causal mechanism for the French 4k degradation, and any universal-language or zero-shot conclusion were not verified by this lean block.

===== FILE: R0_PARENT_RETENTION_20261215.md =====
# R0 parent baseline + retention closure — 2026-12-15

Status: `PROVISIONAL` (operational PASS; scientific promotion still requires
the codec/Gate-2 closure and Neon interpretation). Zero training. Parent
generations are inference-only on checkpoints already pinned in
`R0_PRELOCK_RECEIPT_20261215.md`; panels are the frozen R0 French (n=100)
and Kabyle (146 items / 33 q / 41 k tokens) panels.

## Encoder pin resolution (per checkpoint)

| checkpoint family | training-time encoder source | generation pin used |
|---|---|---|
| FX3/FX3b, K0L/K0Lb continuations | `e01aa348…` | `e58f996` (R0R5, PASS) |
| W2-HYBRID parent | `6e078808…` | `16ceef2` (R0P7) |

R0P6 (parent at `e58f996`) failed closed with CONTRACT_VIOLATION and is
preserved as a technical failure; R0P7 at `16ceef2` passed generation on
dgx (FR) and dgx2 (FR RAW, peer checkpoint file, SHA-256 prefix
`0eedf70c…` = W2 index). Queue SCORE entries for R0P7 did not execute
(dependency BLOCKED / worker exception); scoring was completed manually
with the same validated wrappers (`preserve_score.sh` SHA `d23ad76b…`,
Kabyle `run.sh score`), so no generation was repeated.

## French: parent vs continuations (EMA, matched panel, seed 11)

Corpus PER (real-speech floor 0.178, cap rows in parens): parent W2
0.351 (2/100); FX3 500/2k/4k = 0.104/0.109/0.144 (1/1/1);
FX3b 500/2k/4k = 0.105/0.109/0.143 (1/2/4).

Paired per-sentence change (STIT paired v3, candidate − parent, 100 units):

| comparison | mean ΔPER | 95% CI |
|---|---:|---|
| FX3-500 − W2 | −0.2472 | [−0.2623, −0.2319] |
| FX3-2k − W2 | −0.2397 | [−0.2553, −0.2235] |
| FX3-4k − W2 | −0.1911 | [−0.2207, −0.1492] |
| FX3-2k − FX3-500 | +0.0075 | [−0.0013, +0.0168] |
| FX3-4k − FX3-500 | +0.0561 | [+0.0272, +0.1015] |
| FX3b-2k − FX3b-500 | +0.0073 | [−0.0028, +0.0184] |
| FX3b-4k − FX3b-500 | +0.0717 | [+0.0223, +0.1433] |

Paired files (worker-local): dgx `paired_parent_fr_dgx.json`
SHA-256 `8a2ddce6…`, `paired_fr500_dgx.json` `2249cd0b…`; dgx2
`paired_fr500_dgx2.json` `d719ba10…`.

Reading: the parent cannot realise the French panel (0.35 vs floor 0.178);
500 steps of continuation already reach 0.104–0.105 — below the
real-speech floor, which forbids a naive "acquisition complete" claim
(speaking-rate/active-duration covariate required, see R0R5 readout).
2k adds nothing detectable over 500; 4k degrades significantly in both
seeds. Retention on parent languages is **not** measured by this panel
(it is the French target panel); historical continuation readouts reported
parent PER preserved on calibrated languages, still to be re-closed under
the current contract before any promotion.

## RAW vs EMA (parent, French)

Parent RAW (dgx2, peer checkpoint): corpus PER 0.368, cap 6/100;
per-sentence mean 0.3738 vs FX3b-2k EMA 0.1127 (Δ +0.2611). Parent EMA
per-sentence 0.3527. RAW continuations were not generated in this closure;
RAW checkpoint state exists (`model` + `ema` keys verified by mmap key
listing on FX3-500), so a RAW/EMA discriminator cell is feasible when the
next training block is designed. This readout does not separate RAW/EMA
for the continuation arms themselves.

## Kabyle: parent vs continuations (calibrated q|k cells, validated, AUC 1.0)

| arm | q judged marked (33 tok) | k judged marked — false alarm (41 tok) |
|---|---:|---:|
| W2 parent EMA 8k | 0.121 [0.029, 0.242] | 0.024 [0.000, 0.081] |
| K0L EMA 2k | 0.576 [0.419, 0.742] | 0.000 |
| K0Lb EMA 2k | 0.576 [0.429, 0.742] | 0.024 [0.000, 0.081] |
| real reference | 1.000 | 0.000 |

Acquisition over parent ≈ +0.455 q-recall at unchanged false alarm.
Parent probe rescored artifacts: dgx `R0P7-W2-KAB-EMA` probe/tokens
(2026-12-15, manual `run.sh score`, rc=0).

## Not verified here

Parent-language retention under the current contract, codec round-trip
closure per cell, RAW continuations, K0X/K0Xb@4000 (manifest solution:
frozen Kabyle panel SHA `2b27382d…`, queued only after budget/design
decision), and any causal mechanism for the 4k degradation. No checkpoint
is promoted by this receipt.

===== FILE: R0_CONTINUITY_PREREG_PROPOSAL_20261215.md =====
# R0 — continuity and mechanism readout proposal

Status: **OWNER-GO / PRELOCK PASS / CPU PHASE READY**. This document requests no new training, upload or deployment.
It is the concrete follow-up to the historical recovery and Neon High review. GPU stages require a
the instrument gate below; the owner GO for the cumulative R0 is recorded in the session request. The
technical receipt is `R0_PRELOCK_RECEIPT_20261215.md`.

## Question

Can the existing G1 continuation checkpoints add or expose phonetic capabilities without the observed
EOS/trailing-silence and host-confounding effects, and is the cheapest next step continuation, host/tail
selection or a new anchor?

## Inputs reused

- Parent G1/W2-HYBRID, with exact parent SHA and weight basis recorded per entry.
- French `FX3/FX3b` at 0.5k, 2k and 4k; Kabyle `K0L/K0Lb` at 2k and `K0X/K0Xb` at 4k.
- Existing `PXZS`/`PFZS`/`PYZS` audio where receipts match; B11 and TAE2 only as a separate Tamil EOS diagnostic.
- A0/A1/G1 audio only for the prosody/EOS appendix; it is not a gate for historical checkpoint promotion.

## Pre-lock requirements

1. Fill the exact SHA-256 and RAW/EMA mapping for every parent and checkpoint; reject any missing or
   divergent worker copy.
2. Freeze the codec round-trip validity threshold and the real-speech/codec calibration rule for each
   recognizer cell before scoring. A failed cell is `INCONCLUSIVE`, never a model failure.
3. Freeze the strata from the saved manifest: utterance-length tertiles, prompt-tail buckets and
   target-tail buckets, with row counts and deterministic IDs written before generation.

## Stages and budget

### R0-CPU — 0 GPU-h

Run through the worker CPU wrapper. Rebuild the row roster, verify receipts, calibrate the real-speech
and codec cells, and produce the paired evaluator tables for existing audio. Include `missing=attempted`,
alignment coverage and speaker-clustered intervals. Do not regenerate audio when a receipt is valid.

### R0-GEN — 5.5–7.0 GPU-h lean ceiling

Generate only missing or stale cells on the identical pinned runner:

- parent W2-HYBRID EMA (and RAW if the hash-verified checkpoint exists);
- French FX3/FX3b at 0.5k/2k/4k and Kabyle K0L/K0Lb/K0X/K0Xb at 2k/4k, both weight bases when available;
- saved PXZS arms plus an auditable strength-zero `M000` and plain-z injection panel;
- a small donor-voice/host-voice matched pair, only after the real-speech voice-shift calibration passes.

The lean plan is 20–24 panel generations for R0-GEN plus 12–15 for the causal `M000`/injection/voice
appendix. Existing valid audio is reused first; the queue must stop before the 7.0 GPU-h ceiling.

## Primary outcomes

Report separately, by language and stratum:

- cap rate, STIT stop class, no-phone/premature-end rate, active speech duration, internal pauses,
  trailing silence and EOS latency;
- paired parent retention PER with item/speaker bootstrap intervals and missing-sample bounds;
- French PER against both real-speech and codec-round-tripped floors, plus speaking-rate/active-duration ratio;
- Kabyle calibrated `zˤ` joint identity and `q` only if its identity/acoustic cell passes calibration;
- RAW versus EMA for every outcome.

## Decision tree

1. Instrument or codec gate fails: stop model interpretation, repair/calibrate the cell, and classify it
   `INCONCLUSIVE`.
2. EMA-only `SILENT TAIL` regression with preserved active speech and phonetic scores: prioritize EOS/
   completion supervision or stop-head diagnostics; do not train a new donor subset.
3. Both RAW and EMA degrade with exposure and parent PER worsens: continuation schedule/replay is the
   blocker; do not promote FX3/FX3b or K0X/K0Xb.
4. Existing checkpoints preserve parents but show calibrated host collapse: prepare one matched
   host/tail-balanced continuation proposal, not a generic context-coverage selector.
5. Both plain continuation and host/tail balancing hit a calibrated retention/composition ceiling:
   only then prepare a new English-foundation anchor with multi-host feature coverage.

## Scientific status

No result from R0 may promote a checkpoint automatically. A later training proposal must identify the
parent, donor/replay manifests, seeds, exact weight basis, cost, preservation/EOS gates and Neon review.

===== FILE: NEON_R49_RECONCILIATION_20261215.md =====
# R49 Neon reconciliation — 2026-12-15

- Reviewer: Neon High, `gemini-4-neon-high`, effort `high`, read-only plan mode.
- Prompt source: `reviews/20261215_research/PROMPT_R49_NEON_20261215.md`.
- Bundle marker: confirmed; 8 files inlined.
- Bundle SHA-256: `01d96c2bf3e443feea51eb034d49dff2404c86b8eb1390eb6ad11f149f36c5b3`.
- Exact answer: `NEON_R49_REVIEW_20261215.md`, SHA-256 `ab83eb51fca0fbeff13c14a14b74d364837b3fbf9b5ce66bba079e156b399ec6`.
- Verdict: **HOLD** for the GPU chain as preregistered.

## Reconciliation

1. **Confirmed and adopted:** E1 did not implement teacher forcing; its seed
   list omitted 47; guided-only EOS and head-averaged attention cannot separate
   the proposed mechanisms. The preregistration is amended before any GPU
   queueing.
2. **Confirmed and adopted:** the existing queue generator uses non-`SA-`
   IDs, lacks full source identity and artifact expectations, has permissive
   dependency defaults, and the runner can mask scorer failures. No generated
   entry is accepted for R49.
3. **Confirmed and adopted:** dgx2 has divergent EOS runner hashes and the
   hard-coded mutable staging path would make a copied script ineffective. The
   stale route remains blocked; a new immutable staging root and full hashes
   are required.
4. **Confirmed and adopted:** E0 needs distinct target-content and acoustic
   speech-end labels; E2 needs tail-trim as well as lead-trim, a locked
   within-speaker/cross-speaker panel and a resolvable paired rule; M needs
   multi-seed paired bounds and explicit invalid-instrument handling; U-0 must
   start with a small codec calibration gate.
5. **Not adopted as evidence:** Neon’s hypotheses about the likely failure
   mechanisms remain hypotheses until the corrected probes run. No threshold,
   checkpoint, MIT label or release is promoted from this review.

Immediate action is CPU-only recovery and targeted historical result retrieval.
GPU work resumes only after the corrected executable chain is independently
reviewed and passes the global and R49 sub-budget guards.

===== FILE: MIT_COUNT_RECONCILIATION_20261215.md =====
# MIT route-count reconciliation — 381 vs 612 unsafe (2026-12-15)

Coordinator takeover verification. Conclusion: **both counts are internally
correct for the derivations they audited; they differ only in the Yoruba
table.** The current-table count to cite is 381 unsafe (sidecar-v2). The
12:41 `G11_MIT_INFERENCE_COMPATIBILITY_20261215_R3.md` statement that the R3
audit supersedes the v2 counts is superseded by this receipt: the R3 audit
receipt (05:51) stratified the older `v45a` derivation, while sidecar-v2 was
derived later (09:31) with the clean-room Yoruba v2 table.

## Evidence

| derivation | sidecar SHA-256 | clean | transform | unsafe | alignment | no-table |
|---|---|---:|---:|---:|---:|---:|
| v45a (2026-12-14, audited by R3 receipt 05:51) | `b9d252b1…a50bd2a8f` (audit-bound) | 3,464 | 9 | 612 | 2 | 7,325 |
| sidecar-v2 (2026-12-15 09:31, clean-room tables) | `cd14ecae…f2af2` | 3,681 | 23 | 381 | 2 | 7,325 |

- Streaming recount of `route_status` in sidecar-v2 on dgx reproduces
  3681/23/381/2/7325 exactly; REPORT.json SHA-256
  `e8495a15e132330f6688257c54c8fed4a39d26d65cdbc558109f7f600e8ab702`.
- R3 audit rerun on sidecar-v2 (dgx2, cpu.sh, script SHA-256
  `962066dc18048c7b0bc74caf9a9332e4dee5ed560844716799e35410b0b931e1`):
  receipt SHA-256 `062219a09f49b1bdfd5f1b4017fd32ae0d9f33304ac55dc56a18ce9b7c4e06bd`,
  same route counts, sidecar-bound to `cd14ecae…`.
- By language, unsafe is identical for sw (32) and xh (119) in both
  derivations. The whole delta is Yoruba: 461 → 230 unsafe, 1276 → 1493
  clean, 0 → 14 transform-non-identity (217 + 14 = 231 = 461 − 230).
- Table identity in sidecar-v2 REPORT: `yo.csv`
  `54611ac83627d3552160f08bded8d9b7bbf1405dcff815a9c28883107d6791bf`;
  `table_lineage_verified: false` (all candidate tables).
- Derivation code unchanged between the two: `compare_g1_ipa_frontends.py`
  SHA-256 `95633515f0bff8f8ca81d4106fd3394ea65f8f8d275b2bbf437144374fa65f93`
  in both the v2 report and the current tree.

## Disposition

- Cite **381 unsafe / 3,681 candidate-clean** for the current tables;
  label rows `CANDIDATE_RULE_EXECUTION_CLEAN`, never MIT-verified, while
  lineage is unverified.
- Keep the 612-row R3 event taxonomy as the audit method; its v45a counts
  are historical for that derivation.
- Owner listening suggests acoustic equivalence of the candidate frontend
  (also on sw/xh/yo) — hypothesis consistent with, but not proven by, the
  serving PASS (G1/A0 32/32, A1 12/12, zero unknown symbols). If matched
  adjudication confirms equivalence, adopt the MIT tables as the default
  frontend for future derivations on independence/maintainability grounds;
  no retraining is implied where the resulting IPA is unchanged.
- Possible phonetic issues to verify on existing audio (owner listening,
  not diagnoses): Swahili initial segment, missing Xhosa clicks (note: the
  CTC recogniser inventory cannot emit clicks, so PER readouts are blind
  there — acoustic inspection required).

## Lineage addendum — coordinator verification for G1.1 (2026-12-15)

`table_lineage_verified: false` in the derivation REPORT is the compare
script's internal flag (it does not itself verify lineage). The coordinator
verification for the G1.1 release, from repository records only:

- **Origin:** G2P tables v2 provenance (`g2p/v2/PROVENANCE.md`, snapshot in
  `reviews/20261205_overnight/evidence/workerB/g2p_microtrain/code-g2p-3cab5b8/`):
  yo is an independent clean-room pack integrated 2026-12-04 from public
  spelling conventions (per-rule sources in `packs/yo/PROVENANCE.md`,
  licence stated there: MIT, original work, no third-party table used);
  sw/xh are "written for this repository + review fixes", structurally
  validated and phonologically reviewed. The v2 README states the tables
  are licensed MIT like the repository. Third-party label sets were used
  only to measure, never copied into the tables.
- **Commit:** the table files entered this repository in commit `6f0e8569`
  as the `code-g2p-3cab5b8` evidence snapshot; byte-identical copies are
  also in the derivation tool tree. No table file changed after that commit
  (hashes below match in all three locations).
- **Hash:** `sw.csv 1db853aa…7307`, `sw.rewrites.json 4fac5a66…228a`,
  `xh.csv ad106235…bd579`, `yo.csv 54611ac8…6791bf`, `yo.pre.json
  c434e708…c0c4` — identical in repo evidence, deployed tool tree, and
  REPORT_v2 `tool_files_sha256`.
- **Reproducibility:** two independent derivations of sidecar-v2 (dgx
  09:31 and dgx2 rerun 14:45 with HEAD compare script `95633515…`, HEAD
  `upbn` schema/phonetics `da6406bb…`/`de73c8d7…`, same pool/source/table
  hashes) are byte-identical: sidecar `cd14ecae…`, REPORT `e8495a15…`.
- **Licence compatibility for the G1.1 declaration:** tables MIT (above);
  weights CC BY 4.0; foundation Kyutai CC BY 4.0; training corpora
  FLEURS CC BY 4.0 / Common Voice CC0 / MLS CC BY 4.0 (attribution in
  release catalogues); code MIT. The cs/en/hi/it routes remain the declared
  historical eSpeak-ng routes: no eSpeak code or data is redistributed in
  the release (inference input is IPA; users supply their own frontend for
  those languages), and no silent fallback exists. Acoustic validation of
  the tables remains open (serving PASS only) and is stated as such.

===== FILE: STIT_INVENTORY_20261215.md =====
# STIT inventory at the UPB pin — 2026-12-15

Coordinator takeover (P2). Source of truth: STIT commit
`8b9631f3df872982909d914f60b2b949442844ff` (paired v3), deployed at
`~/upb-runtime/stit/current` on both workers (`docs/PINS.md`). The local
dev checkout (`mynah-stit`, HEAD `dbc3e51`) is ahead of the pin; nothing
below relies on unpinned features. Inventory method: module/function scan
of the pinned tree (`git ls-tree`/`git grep` at `8b9631f`), no code run.

## Verdict

Almost everything P2 asked for already exists in STIT at the pin. The only
real gaps are (a) no speaker-embedding evaluator and (b) no HTML/ZIP
listening-pack writer — the pack builders stay on the UPB side and consume
STIT measures. No new loudness/QC code is commissioned.

## By area

| area | STIT at pin | status / use |
|---|---|---|
| Loudness & level | `audio.level_stats` (peak/RMS dBFS, clip rate, `CLIP_LEVEL=0.999`); `acoustic.measure` (`peak_dbfs`, `rms_dbfs`, `clip_frac`, `active_level_dbfs`, `noise_floor_dbfs_est`, `snr_db_est`, `silent`); `prompt_quality.measure` (peak/RMS/clip, `active_rel_s_est`, `active_abs_s_est`, `silence_ratio_est`, dynamic range; LOW/HIGH screen sides) | **Exists.** Reuse as-is via direct measurement or `scan`. UPB `stage0_audio` remains an exploratory energy instrument; STIT `acoustic`/`speech_bounds` are the calibrated-claim path. |
| Silence / speech bounds | `audio.speech_mask`, `silence_profile`; `speech_bounds.measure` (lead/trail estimates, `peak_dbfs_p99`, `noise_floor_dbfs_p10`, `speech_found`); `segmentation`, `segcheck` | **Exists**, explicitly energy estimates, not VAD truth. Gate-2 calibration still required for claim-level use. |
| EOS / stopping | `eos_margin` (`item_facts`, `analyze`, `summarize`); `ctc_tail`; `gross` (stop-state accounting, `state`); profiles `pocket_eos_fix`, `pocket_eos_positives` | **Exists.** E1 teacher-forced traces feed `eos_margin` format; M2b stop classes remain UPB-side reporting over these facts. |
| ASR / transcript | `asrtext` (`wer_cer`, `extra_head`, `prompt_leak`, `observe`, `calibrate`); runners in `examples/runners/` (`omni_asr_runner.py`) | **Exists** as observation schema + runners; UPB CTC PER path (`preserve_score`) is the campaign instrument, cross-checked against `asrtext` where transcripts exist. |
| IPA / phone error | `recognition` (`compare`, `ref_segments`/`hyp_segments` with recogniser equivalences, `last_phone_missing`, prompt `leak`) | **Exists.** Note: recogniser inventory limits are explicit (clicks cannot be emitted — Xhosa click checks need acoustic inspection, not PER). |
| Identity / contrast calibration | `identity.calibrate` (speaker-disjoint halves, AUC/threshold fitting — the R0 Gate-2 rule), `contrast`, `calibration` | **Exists** and is the correct Gate-2 implementation for Kabyle/French cells. |
| Speaker similarity | **No embedding evaluator at the pin** (no wavlm/ecapa/xvector code). `regress`/`suite` only map an externally produced `speaker_sim` measure into verdicts. | **Gap.** Any speaker-preservation number must come from a named external runner recorded in the receipt, or stay unmeasured. Do not fabricate one inside STIT ad hoc. |
| Audio QC / integrity | `integrity` (missing/unreadable audio, duplicates, overlap), `preflight` (speaker overlap), `faults`, `lock`/`verify` (manifest byte-change BLOCK), `profile`/`validate` with pocket profiles | **Exists, stable class.** First line for training/eval/pack QC. |
| Paired statistics | `paired.compare` (v3; percentile bootstrap ≥30 units else t; sign test), `gross.compare` (MDE), `suite.evaluate` | **Exists.** `experiments/nc1/paired_recognition.py` is the UPB adapter; keep using it. |
| Reports / export | `report.render` (text/markdown, `stit.report/1`), `export.export_worst` (JSON + optional per-item WAV clips) | Text reports exist; **HTML/ZIP pack writers do not exist in STIT** — UPB builders (`experiments/prosody/build_milestone_pack.py`, `tools/release/build_g1_public_listening_pack.py`, `experiments/r9/listening/build_pack.py`, verified by `releases/v0.2.0-preview.1/verify_pack.py`) own pack assembly and must embed STIT measures per row. |
| Scan at scale | `scan.scan`/`summarize` over manifests with resumable records | **Exists** — the way to measure whole panels (training clips, eval generations, pack rows) instead of ad-hoc scripts. |

## Consequences for the active tracks

- **R0 closure:** Gate-2 = `stit.identity.calibrate` rules on real+codec
  cells; paired French/Kabyle tables via `paired_recognition` (done for
  R0R5-French). Parent baseline (R0P7) readouts reuse the same path.
- **Audio quality (owner P2):** three separate checks, three existing
  paths — training clips: `prompt_quality`/`acoustic` scan of the pool
  manifests; evaluation generations: STIT post-hoc measures + CTC PER;
  listening packs: per-row STIT measures embedded by the pack builder,
  with `verify_pack` integrity. References are never level-normalised in
  packs (normalisation hides exactly the defects P2 wants visible);
  near-silent references and broken players are pack-integrity failures,
  caught by builder + `verify_pack`, not by new tooling.
- **Single-model packs (future):** builder extension only — rows carry
  text, effective IPA + route, prompt source, human reference, TTS audio,
  ASR transcript where a runner exists, and the STIT measure set above
  with warnings; HTML/ZIP assembly stays UPB-side as today.
- **Pin discipline:** experiments record `8b9631f…`; adopting newer STIT
  (local HEAD has continuation/eos work) is a separate pin decision with
  its own smoke, per `docs/PINS.md` — not a silent checkout move.

END OF INPUT
