# Targeted historical continuity recovery — 2026-12-15

## Scope and evidence convention

This is a decision-oriented recovery of existing language-acquisition and composition work, not a
general history audit. It cross-checks the canonical UPB documents with the saved worker artefacts.
`Execution` describes whether a run produced a complete artefact. `Scientific disposition` describes
what may be claimed from its readout. A complete checkpoint is not automatically a validated model.

The current G1 anchor is the seven-language UPB-native model (`cs`, `en`, `hi`, `it`, `sw`, `xh`,
`yo`). The historical generation-0 `UPB-7` is a different seven-language set (`de`, `es`, `fr`,
`it`, `nl`, `pl`, `pt`). “French added to UPB7” is therefore ambiguous: French was already in the
legacy UPB-7 baseline; the current French additions are continuation experiments from G1.

## Recovered experiments

| Work | Existing artefacts | Execution | Scientific disposition | Reuse decision |
|---|---|---|---|---|
| Legacy `UPB-7` encoder | `docs/history/REPORT_20261201.md` §4 and §7; bundle label `2c2082d713a2` | Complete historical baseline, 4,000 steps, 3,071 rows | **MEASURED, historical scope**: feature encoder replaced the table without a material paired PER loss on the calibrated legacy panel; not evidence for current G1 acquisition | Keep as a comparative generation-0 checkpoint; do not retrain or treat as the current parent |
| French `FS0/FR1/FP1/FR3` | Worker `~/upb-runtime/exp/nc1/{FS0,FR1,FP1,FR3}`; 500/1,000 checkpoints and generation results | Complete; all worker `train/results.json` files report `COMPLETE` at 1,000 steps | **MEASURED but not a promotion**: one-hour French reaches the round rule at 500 steps, is worse at 1,000 in all four one-hour arms; coverage selection has CPU headroom but no replicated model-side advantage | Reuse saved weights and audio for curve/readout work; no repeat of the one-hour training |
| French `FX3/FX3b` curve | `~/upb-runtime/exp/nc1/FX3` on `dgx`, `FX3b` on `dgx2`; 500/1,000/2,000/4,000 checkpoints, EMA and raw readouts; the recorded parent SHA is `0eedf70c4b1b3787da149231d6212bb2565af620a93c38d9b402fb108da429e5` | Complete; training results report `COMPLETE`, 4,000 steps. SHA-256: FX3 `38743164cb9b4168344c6aaa9b9560754fb014900d542828d54fe13401a6a38a`; FX3b `2a9a56167acc3f1855453d874df45bb9ea1aca301c57466c4cf793e69759b854` | **PROVISIONAL / REQUIRES RE-EVALUATION**: French PER on the saved panel is 0.103/0.103/0.108/0.193 for FX3 at 0.5/1/2/4k and 0.108/0.110/0.125/0.162 for FX3b; real-speech floor is 0.178. The readout was designed as an exposure-stress upper bound, not a joint G2 simulation, and the historical chain had freshness/readout-contract defects and incomplete parent-retention closure. Do not call it a validated release candidate | Highest-value existing French artefact. Read existing 2k/4k outputs with a fresh paired parent/stop report before any new French training |
| Kabyle `K0/K0b` | `~/upb-runtime/exp/nc1/K0` and `K0b`; 1,000-step checkpoints | Complete; worker result status `COMPLETE` | **MEASURED, PARTIAL**: plain supervision acquires some emphatic marking while preserving plain twins better than the defective twin-term arm; stopping regresses in continuations | Reuse for the 1k baseline; no retraining |
| Kabyle `K0L/K0Lb` | `~/upb-runtime/exp/nc1/K0L` on `dgx2`, `K0Lb` on `dgx`; 2,000-step checkpoints. K0L SHA `e0c7a8b11bb1773bb7ecfa9a1914c63b5deb112bb7b258a5fbb0354e01639d56`; K0Lb SHA `5173bacab74d57057205a3b426b62a08a43be53442516e118961cb762a85b825` | Complete; worker result status `COMPLETE` | **MEASURED, PARTIAL**: `zˤ` joint counts 108/92 of 150, q remains only partial, and the second seed fails one registered plain-k twin minimum. The earlier wording that 2k beat every contrast arm was corrected; no recipe-level claim follows | Reuse as the matched 2k plain baseline |
| Kabyle `K0X/K0Xb` curve | `~/upb-runtime/exp/nc1/K0X*` on the workers; 2k/3k/4k saves and EMA readouts exist for the completed arms | Checkpoint execution complete; the historical formal curve/readout was not promoted as a release verdict | **INCONCLUSIVE for consolidation**: later exposure improves q/marked counts but continuation stopping and parent-retention trade-offs remain; the instrument limits and raw/EMA basis must stay explicit | Reuse saved 3k/4k checkpoints for generation-only matched readout; do not retrain until that readout changes a decision |
| Tamil `B9/B11` LoRA acquisition | `~/fable-upb-staging/run/cum_tk3/models/ta_lora4000_B11/model.safetensors` on both workers; SHA `5fcce1d950e3be878f483227c89bad6084404bd2f0a3f16961822e41042eb4ea`; detailed B11 evidence in `reviews/20261204_audit/` | Complete: 500/1,500/2,500/4,000 deltas and full generation exist | **INCONCLUSIVE full gate**: retroflex probes improve, but 6/620 no-phone outputs at 4k concentrate in short items from two speakers; the CPU stop-suppression trial recovered 5/8 under its frozen rule and could not separate EOS from prompt-echo/content failures | Reuse B11 as the Tamil acquisition baseline; no repeat of B9/B11 training |
| Tamil `TAE2` head refit | `~/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs/TAE2-fit-20261204T084153Z`; fit result `PASS`, delta SHA `30be2344bae965e69d42eb3ed1ddc980f0d3904e7544caba47f2ff6d7abcdcb7` | Fit complete; final scientific evaluation is not complete as a clean promotion chain | **NOT VALIDATED**: the stock B11 passes an extended preservation gate but the full completeness/onset result remains inconclusive; the refitted-head candidate fails the extended preservation gate, and the effective fit population was not fully auditable | Keep as a diagnostic delta only; do not use as a training parent or release candidate |
| Cumulative Tamil↔Kabyle acquisition (`CUM/CUM2/CUM3`) | Specifications, selectors and preserved pending entries in `docs/history/HANDOFF_20261204.md` and `PLAN_20261205.md`; no authoritative promoted checkpoint | Not run to a valid final result | **NOT VALIDATED / never promoted**; selectors and preservation gates were not both satisfied | Do not relaunch automatically; reuse B11/K0* only in a newly reviewed matched design |

## Other suspended or retired lines that matter to the next decision

- The generation-0 leave-language and Tamil recombination experiments are useful **negative or
  inconclusive controls**, not current parents. The historical report records no credible acoustic
  acquisition of Tamil retroflexes by recombination alone; the seven-language encoder’s apparent
  unknown-language advantage was a stopping/length effect, not new-phone evidence.
- The earlier prompt-contract contamination was real. Corrected replay removed most of one damage
  mechanism, but replay-only still failed Tamil completeness and Kabyle content/stopping controls.
  This is why the current Track S plain-supervision checkpoints are more relevant than the old
  Mixed23 adapter results.
- Kabyle+Arabic multi-donor redundancy, speaker/language disentanglement, cross-voice reuse, and
  several feature-composition arms were proposed or partially probed but never became validated
  release evidence. In particular, held-out `q` was realised as `k` in the core lane. Because the
  held-out uvular value had no trained host (only 13 pretraining rows carried `q`), this is a
  **negative result for the tested extrapolation form**, not a negative result for composition of
  already-trained feature values and not a rejection of UPB’s universal objective.
- The old `B37/B39/B45` mixed-segmentation migration, language-set/atlas selection, and several
  legacy control branches are either explicitly inconclusive or implementation/evaluator records.
  They should remain searchable history, not be revived as training queues.

## What this changes scientifically

1. **Continuation is cheapest when the target capability is already partly present**, as shown by
   French at one hour and Kabyle emphatic marking. It is not safe to equate a low recogniser error
   with complete language acquisition: French degrades with repeated exposure, Kabyle q is partial,
   and stopping regresses.
2. **Selective training has a real CPU rationale but no demonstrated model gain yet**: the French
   coverage-selected hour covered 25% more context types, but the second-seed model comparison did
   not establish an advantage. Selection should therefore be tested only in a small matched donor
   titration, not adopted as a default recipe.
3. **A new English-base anchor remains a strategic alternative, not the next automatic action.**
   Existing continuation artifacts let us test whether exposure, replay share, prompt-tail/EOS
   behaviour or representation access is the binding cost before spending anchor-scale compute.
4. **Prosody/EOS is a cross-cutting retention constraint.** A0/A1’s perceptual improvement is a
   separate incremental clue; the Tamil and Kabyle continuations show that stop behaviour can change
   without a moved stop head. Any new-language comparison must report active speech, internal pauses,
   trailing silence, EOS latency and completeness separately.

A0/A1 are not used as evidence for the recovered historical checkpoints or as a gate in this report;
their release provenance and exploratory listening are recorded separately in `STATE.md` and the
release receipts.

## No-training next readout block

Before proposing another training, the most informative and cheapest block is:

1. Fresh, hash-verified generation/scoring on existing `FX3/FX3b` 2k/4k, `K0L/K0Lb/K0X/K0Xb`,
   B11 and the TAE2 diagnostic, using the current validated evaluator and consistent EMA/raw basis.
2. A small paired panel for A0/A1/G1 and the existing continuation checkpoints, stratified by
   language, utterance length, prompt-tail bucket and target-tail bucket; report EOS and active-speech
   measures separately.
3. A CPU-only decision table comparing continuation, selected donor subset and fresh-anchor routes.
   No checkpoint is promoted by this recovery alone; a new training block needs its own preregistration,
   Neon review and owner GO.

## Sources and limitations

Primary sources are `FINDINGS.md`, `docs/SUPERVISED_TRACK.md`, `docs/NEXT_CYCLE.md`,
`docs/history/REPORT_20261201.md`, `docs/history/CURRENT_STATUS.md`,
`docs/history/HANDOFF_20261204.md`, the B11/TAE2 audit under
`reviews/20261204_audit/`, and the French/Kabyle run directories named above. Worker files are
preserved in place; this report does not copy weights/audio or change either worker. The French
parent-retention table and some historical TAE final-gate fields are not re-derived here; they remain
explicitly unverified rather than silently promoted.
