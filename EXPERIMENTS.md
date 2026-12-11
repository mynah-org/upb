# UPB reproducible experiment registry

This is the human-readable handoff index. The complete distributed-worker
registry is `EXPERIMENTS.jsonl`; historical Vast phase audits are in
`legacy_vast_audits/`, and their source is in `scripts/vast_phase1_9/`.
Remote artifact paths below are relative to `${UPB_RESEARCH_ROOT}` unless
stated. Large artifacts remain external and are not duplicated locally.

## Vast/Ada Phases 1–4

Replay from a configured research checkout with the original relative paths,
for example:

```bash
source /path/to/research/upb/config/local.env
cd "$UPB_RESEARCH_ROOT"
"$UPB_PYTHON" .work/upb-remote/run_u1_baseline.py
"$UPB_PYTHON" .work/upb-remote/run_u2_audit.py
"$UPB_PYTHON" .work/upb-remote/run_p1_steering.py
"$UPB_PYTHON" .work/upb-remote/train_residual_p3.py
"$UPB_PYTHON" .work/upb-remote/factorized_v0.py
"$UPB_PYTHON" .work/upb-remote/codec_oracle_phase4.py
"$UPB_PYTHON" .work/upb-remote/phase4_local_objective.py
"$UPB_PYTHON" .work/upb-remote/train_phase4_wordband.py
```

| ID | status and conclusion | source | primary artifacts |
|---|---|---|---|
| U0-load/train-smoke | PASS lifecycle; not adaptation | `training_smoke.py` | `artifacts/environment.json`, `artifacts/u1_baseline/` |
| U1-IPA/wave | 60/60 WAVs; IPA sensitivity exploratory, no robust Spanish trill | `run_u1_baseline.py`, `analyze_u1.py` | `artifacts/u1_baseline/` |
| U2-token | tokenizer distinguishes `r`/`ɾ`; lookup geometry not competence | `run_u2_audit.py`, `audit_panphon.py` | `artifacts/u2_audit.json`, `artifacts/p4_panphon.json` |
| REF | only `perro` native reference recovered; other downloads rate-limited | `generate_baseline_carriers.py` | `artifacts/real_refs/` |
| P1-steering | zero parity; nonzero local steering changes waveform, random directions comparable | `run_p1_steering.py` | `artifacts/p1_steering/` |
| P2-microcorpus | 293 FLEURS WAVs, 212/41/40 train/dev/test; no phone truth | `prepare_microcorpus.py` | `datasets/microcorpus/` |
| P3-residual/shared | residual learns/influences routes; no held-out phonetic gain | `train_residual_p3.py` | `artifacts/p3_residual/`, `artifacts/p3_eval_loss.json` |
| P3-integrity/dynamics | independent prompts fixed overlap; gradients persist, promotion absent | `eval_p3_loss.py`, `eval_phase3_sweep.py` | `artifacts/phase3_sweep/` |
| P4-factorized | zero-init 12-channel/12,288-param prototype has bitwise parity; no verified generalization | `factorized_v0.py`, `eval_factorized_v0.py` | `artifacts/factorized_v0/` |
| P5-donor | Spanish residual changes Italian `r`, not `ɾ`; not transfer | `eval_donor_only.py` | `artifacts/donor_only/` |
| P6-codec | corrected Mimi encode/decode integration; phone-level preservation not proven | `codec_oracle_phase4.py` | `artifacts/phase4_codec_oracle/` |
| P6-word-align | Whisper word bands partial; not phone alignment | `phase4_word_alignment.py` | `artifacts/phase4_word_alignment/` |
| P6-local-contract | disabled weighting delta `0.0`; EOS/masking preserved | `phase4_local_objective.py` | `artifacts/phase4_local_objective/` |
| P7-wordband | alpha 4 amplified gradients and global duration instability; no repair | `train_phase4_wordband.py`, `eval_phase4_wordband.py` | `artifacts/phase4_wordband*/` |

## Vast/Ada Phases 5–9

| ID | status and conclusion | source | primary artifacts |
|---|---|---|---|
| P8-DoReCo | independently annotated Southern English quantity data contract passed | `prepare_doreco_phase5.py` | `datasets/doreco_quantity/` |
| P9-codec-quantity | Mimi retained real quantity signal; latent probe confounded by vowel identity | `eval_doreco_quantity.py`, `latent_quantity_probe.py` | `artifacts/phase5_doreco_quantity/`, `phase5_latent_probe/` |
| P10-exact-span-residual | local alpha 8 amplified gradients; no free-running repair | `train_doreco_quantity.py` | `artifacts/phase5_quantity_train/`, `phase5_quantity_eval/` |
| P11-flow-cond-lora | rank-8 flow LoRA learned but caused global duration effects | `train_quantity_lora.py` | `artifacts/phase5_quantity_lora/` |
| P12-Allosaurus | evaluator path works; calibration too coarse for promotion | `calibrate_allosaurus_quantity.py` | `artifacts/phase5_allosaurus_calibration.json` |
| P13-late-text-lora | late text LoRA still global/unstable | `train_quantity_text_lora.py` | `artifacts/phase5_quantity_text_lora/` |
| P14-Beja-calibration | same-base Beja `a`/`a:` real/codec quantity positive control | `prepare_doreco_beja_quantity.py`, `eval_beja_quantity.py` | `datasets/doreco_beja_quantity/`, `artifacts/phase6_beja_quantity/` |
| P15-full-ceiling | 32/32 full-model teacher-forced learning, free-running fail/inconclusive | `train_beja_full_diag.py`, `eval_beja_full_diag.py` | `artifacts/phase6_full_diag/` |
| P16-oracle-dynamic | causal per-frame flow injection and zero parity; not phonetic promotion | `train_beja_dynamic_cap.py`, `eval_dynamic_cap_oracle.py` | `artifacts/phase6_dynamic_*` |
| P17-controller | real Mimi state probe partial; generated domain gap | `causal_progress_probe.py` | `artifacts/phase6_causal_probe/` |
| P18-controller-gap | passive generated-state predictions inconsistent | `eval_learned_controller_gap.py` | `artifacts/phase6_controller_gap/` |
| E01-hidden-scan | hidden states fit speakers but transfer weakly | `hidden_progress_probe.py` | `artifacts/phase7_hidden_probe/` |
| E02-codec-edit | duplicate-frame codec intervention added 80 ms locally; codec ceiling only | `codec_quantity_intervention.py` | `artifacts/phase7_codec_intervention/` |
| E03-full-ceiling-1000 | 316M model overfit teacher-forced; held-out/free-running degraded | `train_beja_full_diag_long.py` | `artifacts/phase7_full_diag_long/` |
| E05-generated-oracle | causal schedule divergence, duration/EOS changes, no phonetic promotion | `generated_oracle_battery.py` | `artifacts/phase7_generated_oracle/` |
| E06-mini-lab | factorized latent MSE slightly better than atomic; not Pocket control | `mini_phonetic_lab.py` | `artifacts/phase8_mini_phonetic_lab/` |
| E07-explicit-timeline | causal text timeline runs; gain 1.0 unstable, gain .1 exploratory | `train_timeline_conditioner.py` | `artifacts/phase8_timeline_conditioner/` |
| E08-CTC | XLSR pairwise margin directionally separates real/Mimi Beja classes; overlap remains | `ctc_pairwise_evaluator.py` | `artifacts/phase8_ctc_pairwise_xlsr_recon/` |
| E09-timeline-battery | atomic exploratory trend over baseline on 64 outputs; CI includes zero | `eval_timeline_battery.py` | `artifacts/phase8_timeline_battery/` |
| E10-preservation | residual penalty failed to reduce duration/EOS side effects | `eval_timeline_battery.py` plus phase 9 config | `artifacts/phase9_timeline_reg*` |

Phase audit files: `legacy_vast_audits/PHASE5_AUDIT.json`,
`PHASE6_AUDIT.json`, `PHASE7_RESULTS.json`, `PHASE8_RESULTS.json` and
`PHASE9_RESULTS.json`. The full historical source was copied verbatim into
`scripts/vast_phase1_9/`; do not assume every script is still a valid current
entry point without checking its recorded environment and artifact paths.

## Distributed-worker experiments

Replay from the coordinator checkout:

```bash
source /path/to/research/upb/config/local.env
cd "$UPB_COORDINATOR_ROOT"
"$UPB_PYTHON" scripts/<script>.py ...
```

| ID | status and conclusion | command/source | artifacts |
|---|---|---|---|
| A01/A02 | EOS-aware and EOS-preservation controls negative | `timeline_eos_conditioner.py`, `eval_timeline_eos.py` | DGX1 `worker-a/eos_*`, local `EXPERIMENTS.jsonl` |
| A03 | flow-only teacher loss lower, free-running duration unstable | `train_timeline_conditioner.py`, `eval_timeline_conditioner.py` | `worker-a/a03_flow_only*` |
| A04 | neighbor context did not preserve short/long ordering | `context_timeline.py` | `worker-a/context_a04/` |
| A05 | causal plan evaluation completed `INCONCLUSIVE` | `eval_timeline_conditioner.py` | runtime A05 run directory |
| A06 | later hidden injection causal, not local phonetic control | `flow_hidden_timeline.py` | `worker-a/a06_hidden/` |
| A07 | causal recurrent controller unstable; GRUCell replaced for GB10 compatibility | `causal_state_timeline.py` | `worker-a/a07_causal/` |
| B01 | 2x2 speaker/factor: latent gain, decoded duration identical | `speaker_2x2_lab.py` | `worker-b/2x2/` |
| B02 | decoded CTC path recovered; one-frame spans/weak contrast | `ctc_generated_evaluator.py` | `worker-b` historical output |
| B03 | held-out context global MSE improved, target MSE worsened | `context_holdout_lab.py` | `worker-b/context_holdout/` |
| B04 | 40/40 ES/IT baseline generations and blind material | `microcorpus_baseline.py` | `upb-remote/artifacts/microcorpus` |
| B05 | shared-vs-independent trainer unavailable; explicitly skipped | no canonical command | queue `SKIPPED` |
| B06 | unseen-speaker latent diagnostic negative | `speaker_conditioned_lab.py` | `worker-b/unseen_speaker/` |
| B07 | Spanish CTC exact AUC .75, local .639; not independent | `calibrate_rhotic_ctc.py` | queue/runtime and historical artifacts |
| B08 | Italian quantity spans all one CTC frame | `align_microcorpus_ctc.py` | queue/runtime and historical artifacts |
| B09 | Allosaurus duration AUC .523; no promotion evaluator | `calibrate_allosaurus_quantity.py` | `worker-b/allosaurus_quantity_calibration/` |
| B10 | counterfactual acoustic pair generation `INCONCLUSIVE` | `counterfactual_acoustic_pairs.py --rows-per-speaker 30` | runtime B10 run directory |
| B11 | waveform evaluator replication `INCONCLUSIVE` | `phonetic_evaluator.py --window-s 0.24` | runtime B11 run directory |

## Corrected integrity-reset execution — 2026-11-30

These entries are preserved separately from C01–C30. `FAILED` means the
runner stopped before a valid final artifact; it is not a scientific negative.
The queue worker reports `INCONCLUSIVE` for A16/B18 because their entries did
not declare pass-status values, although both result files are complete.

| ID | status and conclusion | command/source | artifacts |
|---|---|---|---|
| P0-tokenizer-length-20261130 | `COMPLETE_CPU_AUDIT`: 1,068 rows; Unigram p50/p90/p99/max `25/130/258/303`, compact gesture `23/158/301/374`; >50-token counts 356/341; 58 observed single characters, 56 native rows; zero-width joiner and rare modifier byte fallback observed | `scripts/p0_tokenizer_length_audit.py` | `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared/p0_tokenizer_length_audit.json` |
| A13/A14/A15 | `FAILED_INFRASTRUCTURE`: tokenizer row count, historical `prompt_level` incompatibility, then manifest serialization; A15 generated 80 WAVs but did not finalize a manifest | `scripts/guided_regime_relabel.py` | DGX1 runtime run directories; failures preserved in `persistent_dgx1.json` |
| A16-guided-regime-relabel-retry3 | `COMPLETE_EXPLORATORY_ARTIFACT` / worker `INCONCLUSIVE`: 80 paired guided/unguided WAVs, 2 voices × 10 cases × 2 seeds; model hash verified; two max-length-without-EOS warnings retained; no phonetic claim | `scripts/guided_regime_relabel.py`; guided `PhonemeBatchTTS` vs generic `TTSModel.generate_audio` | `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/A16-guided-regime-relabel-retry3-20261130T122205Z/` |
| B12–B17 | `FAILED_INFRASTRUCTURE`: wrong Pocket path, `prompt_level`, contextual token matching, variable-history aggregation, then manifest serialization; failures preserved | `scripts/guided_per_head_attention.py` | DGX2 runtime run directories; failures preserved in `persistent_dgx2.json` |
| B18-guided-per-head-attention-retry6 | `COMPLETE_EXPLORATORY_ARTIFACT` / worker `INCONCLUSIVE`: 20 records, 24 layers × 16 heads, 2 voices × 5 cases × 2 seeds; variable history projected onto fixed text spans; token-level only | `scripts/guided_per_head_attention.py` | `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs/B18-guided-per-head-attention-retry6-20261130T122507Z/results.json` |
| A17 | `FAILED_INFRASTRUCTURE`: the CTC processor required unavailable `phonemizer`; no audio audit occurred | `scripts/audit_guided_regime_audio.py` | DGX1 A17 process log |
| A18-guided-regime-free-recognition-retry | `DIAGNOSTIC_FREE_RECOGNITION` / worker `INCONCLUSIVE`: 80 records, 40 pairs; target presence 20% guided vs 27.5% unguided; guided minus unguided duration median `-1.2 s`; no forced transcript | `scripts/audit_guided_regime_audio.py` with direct CTC vocabulary decode | `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/A18-guided-regime-free-recognition-retry-20261130T123346Z/results.json` |
| A19-guided-regime-cfg1-factor | `DIAGNOSTIC_CFG_FACTOR` / worker `INCONCLUSIVE`: guided cfg=1, EOS=-1; median guided minus unguided duration `-0.8 s` | `scripts/guided_regime_relabel.py --guided-cfg 1` | DGX1 run `A19-guided-regime-cfg1-factor-20261130T123621Z` |
| A20-guided-regime-eos-factor | `DIAGNOSTIC_EOS_FACTOR` / worker `INCONCLUSIVE`: guided cfg=2, EOS=-4; median guided minus unguided duration `-1.36 s` | `scripts/guided_regime_relabel.py --guided-eos-threshold -4` | DGX1 run `A20-guided-regime-eos-factor-20261130T123716Z` |
| A21-guided-cfg1-free-recognition | `DIAGNOSTIC_FREE_RECOGNITION`: cfg=1 arm; free target presence `35%`, paired duration gap `-0.8 s` | `scripts/audit_guided_regime_audio.py` | DGX1 run `A21-guided-cfg1-free-recognition-20261130T123915Z/results.json` |
| A22-guided-eos4-free-recognition | `DIAGNOSTIC_FREE_RECOGNITION`: EOS=-4 arm; free target presence `22.5%`, paired duration gap `-1.36 s` | `scripts/audit_guided_regime_audio.py` | DGX1 run `A22-guided-eos4-free-recognition-20261130T123930Z/results.json` |
| A23-historical-serving-positive-control | `COMPLETE_HISTORICAL_PARITY_CONTROL`: original generic streaming call on immutable Mixed23 `hf_v3`, natural Italian carrier, seeds 11/29; effective EOS=-4, temperature=.3, CFG=1, default 50-token chunking, durations 6.88/8.32s | `scripts/historical_serving_positive_control.py` | DGX1 run `A23-historical-serving-positive-control-20261130T125440Z/results.json` |
| A24-guided-cfg1-eos4-same-sampler | `INCONCLUSIVE`: same-sampler guided CFG=1/EOS=-4 cell completed; remains decoder diagnostic | `scripts/guided_regime_relabel.py` | DGX1 run `A24-guided-cfg1-eos4-same-sampler-20261130T125449Z` |
| A25-cross-language-relabel-probe | `FAILED_INFRASTRUCTURE_PRESERVED`: all audio generated; final manifest rejected `PosixPath` | `scripts/cross_language_relabel_probe.py` | DGX1 run log `A25-cross-language-relabel-probe-20261130T132250Z` |
| A26-cross-language-relabel-probe-json-retry | `INCONCLUSIVE`: manifest recovered with 24 accessibility audio records; acoustic validation pending | `scripts/cross_language_relabel_probe.py --experiment-id A26-cross-language-relabel-probe-json-retry` | DGX1 run `A26-cross-language-relabel-probe-json-retry-20261130T132736Z` |
| A27-cross-language-relabel-ctc-diagnostic | `FAILED_INFRASTRUCTURE_PRESERVED`: script was copied to the wrong coordinator directory; no audit executed | `scripts/audit_relabel_ctc.py` | DGX1 run log `A27-cross-language-relabel-ctc-diagnostic-20261130T133157Z` |
| A28-cross-language-relabel-ctc-retry | `RUNNING`: corrected independent CTC transcript diagnostic only | `scripts/audit_relabel_ctc.py` | DGX1 persistent queue |
| B19-segmentation-inference-probe | `INCONCLUSIVE`: generated segmentation comparison artifact; no promotion | `scripts/segmentation_inference_probe.py` | DGX2 run `B21-segmentation-inference-probe-json-retry-20261130T130016Z` |
| B24-interface-atomic-factorized-preflight-retry | `INCONCLUSIVE`: tokenizer-span residual smoke test; not true segment migration | `scripts/train_interface_atomic_factorized.py` | DGX2 run `B24-interface-atomic-factorized-preflight-retry-20261130T130401Z` |
| B30-canonical-segment-interface-training-retry | `COMPLETE_TEACHER_FORCED_DIAGNOSTIC`: true simultaneous-segment atomic/factorized/lower2 training; factorized dev loss `0.4491→0.4365` | `scripts/train_segment_interface_atomic_factorized.py` | DGX2 run `B30-canonical-segment-interface-training-retry-20261130T132135Z/results.json` |
| B31-canonical-segment-interface-free-running | `INCONCLUSIVE`: 72 records; atomic/factorized duration medians 21.44/18.88 s versus 3.52 s baseline | `scripts/eval_segment_interface_free_running.py` | DGX2 run `B31-canonical-segment-interface-free-running-20261130T132318Z/results.json` |
| B32-canonical-segment-ctc-diagnostic | `FAILED_INFRASTRUCTURE_PRESERVED`: pre-argument script and unresolved `-LATEST`; no audit executed | `scripts/audit_interface_ctc_free_recognition.py` | DGX2 run log `B32-canonical-segment-ctc-diagnostic-20261130T133157Z` |
| B33-canonical-segment-ctc-retry | `RUNNING`: corrected independent CTC transcript diagnostic only; not a duration gate | `scripts/audit_interface_ctc_free_recognition.py` | DGX2 persistent queue |
| B34-canonical-segment-matched-baseline-control | `SKIPPED`: no further residual-adapter GPU extension; superseded by mixed distillation | `scripts/eval_segment_interface_free_running.py` | queue record |
| B35-mixed-segmentation-teacher-distillation | `FAILED_INFRASTRUCTURE`: script deployed to coordinator root instead of `scripts`; no GPU result | `scripts/train_mixed_segmentation_distill.py` | DGX2 run log `B35-mixed-segmentation-teacher-distillation-20261130T134232Z` |
| B36-mixed-segmentation-teacher-distillation-retry | `FAILED_INFRASTRUCTURE`: prompt-window preflight rejected all rows; no optimizer update | `scripts/train_mixed_segmentation_distill.py` | DGX2 run log `B36-mixed-segmentation-teacher-distillation-retry-20261130T134315Z` |
| B37-mixed-segmentation-teacher-distillation-datafix | `RUNNING`: corrected mixed-segmentation + frozen-Unigram-teacher distillation | `scripts/train_mixed_segmentation_distill.py` | DGX2 persistent queue |

## Autonomous campaign 2026-11-30

These CPU-only calibration runs used the migrated Beja quantity audio/metadata
and did not change any queue state or start model training. C04 additionally
used the public DoReCo 2.0 CLDF annotation release (Zenodo DOI
`10.5281/zenodo.19366409`, archive SHA-256
`5c6c7622ddc2983b3f21f949f9eb8af7f61015af866a491e59ac81773d44c7c8`). The
release was used from temporary storage and is not copied into this repository.
The portable replay root is `${UPB_RESEARCH_ROOT}`.

| ID | status and conclusion | command/source | artifacts |
|---|---|---|---|
| C01 | `INCONCLUSIVE`: fixed-window evaluator weak under speaker-disjoint transfer; window sweep did not resolve it | `phonetic_evaluator.py`, windows `.12/.18/.24` | `artifacts/campaign_20261130/quantity_evaluator_window*.json` |
| C02 | `INCONCLUSIVE`: local counterfactuals execute, but non-target-phone control is unavailable without full phone spans | `counterfactual_acoustic_pairs.py --rows-per-speaker 30` | `artifacts/campaign_20261130/quantity_counterfactual_pairs.json` |
| C03 | `EXPLORATORY_INCONCLUSIVE`: within-utterance ratios modestly improve speaker-disjoint calibration; grouped uncertainty remains wide; no generated-speech claim | `relative_acoustic_evaluator.py`, commit `d645c29` | `artifacts/campaign_20261130/relative_quantity_evaluator.json` |
| C04 | `INCONCLUSIVE`: recovered full spans make the non-target control executable, but local and global waveform responses remain inseparable | `augment_beja_fullphones.py`; `counterfactual_acoustic_pairs.py --rows-per-speaker 30` | `artifacts/campaign_20261130/quantity_counterfactual_pairs_fullphones.json` |
| C05 | `CALIBRATION_POSITIVE_CONTROL`: duration-neutral target edits separate from 99 matched non-target edits, with exact total-duration preservation; synthetic only | `balanced_counterfactual_acoustic_pairs.py --rows-per-speaker 30` | `artifacts/campaign_20261130/quantity_counterfactual_pairs_balanced.json` |
| C06 | `DECODED_DIAGNOSTIC_INCONCLUSIVE`: mini-lab short/long WAVs differ at expected target centers, but target-center and trailing-context placement confounds remain | `audit_mini_decoded_quantity.py` on historical `phase8_mini_phonetic_lab` outputs | `artifacts/campaign_20261130/mini_decoded_quantity_acoustic_audit.json` |
| C07 | `EXPLORATORY_INCONCLUSIVE`: factorized quantity coding improves pooled held-out active-duration MSE for 4/5 base-vowel holdouts, but speaker-disjoint wins are only 4/10, 5/10 and 5/10 across the three features; no decoded claim | `compositional_acoustic_probe.py` on recovered full-phone metadata | `artifacts/campaign_20261130/compositional_acoustic_probe.json` |
| C08 | `CONTROL_NEGATIVE`: duration-neutral resampling moves short duration toward natural long speech but drives periodicity/centroid out of natural distributions; not training supervision | `audit_synthetic_intervention_distribution.py` using C05 and full-phone metadata | `artifacts/campaign_20261130/synthetic_intervention_distribution_audit.json` |
| C09 | `CONTROL_INCONCLUSIVE`: pitch-preserving Rubber Band edits keep non-duration shifts modest but do not produce a reliable local duration response | `rubberband_balanced_counterfactual.py` plus the distribution audit | `artifacts/campaign_20261130/quantity_counterfactual_pairs_rubberband.json`, `artifacts/campaign_20261130/rubberband_intervention_distribution_audit.json` |
| C10 | `DECODED_NEGATIVE_DIAGNOSTIC`: independent oracle-timeline waveform audit finds no stable target-local acoustic change in the Phase 9 battery; neighboring changes are small/inconsistent | `audit_timeline_battery_waveform.py` on preserved `phase9_timeline_reg_battery` outputs | `artifacts/campaign_20261130/timeline_battery_waveform_audit.json` |
| C11 | `DIAGNOSTIC_NEGATIVE`: immutable Mixed23 endpoint generated 64 paired quantity files, but an independent CTC audit assigned every target to one frame; whole-output duration did not separate quantity, so the localizer gate failed | `run_generated_quantity_endpoint_audit.py`, `audit_generated_quantity_endpoint.py` | `artifacts/campaign_20261130/generated_quantity_endpoint_audit*.json` |
| C12 | `DIAGNOSTIC_CEILING_ONLY`: isolated `a`/`aː` CTC posterior margins separate 15/16 pairs, but forced target occupancy has zero median change and decoded duration has `-80 ms` median delta; no local or preservation claim | `run_generated_quantity_endpoint_audit.py --isolated`, `audit_isolated_quantity_endpoint.py` | `artifacts/campaign_20261130/isolated_quantity_ceiling*.json` |
| C13 | `CALIBRATION_POSITIVE_CONTROL`: the same CTC margin reaches real pooled AUC `.718` and codec pooled AUC `.681`, with speaker-disjoint real AUC `.720/.725` and codec AUC `.680/.710`; this validates classification only, not generated localization or duration | `calibrate_ctc_quantity_margin.py` on annotated Beja plus Mimi reconstructions | `artifacts/campaign_20261130/ctc_quantity_real_codec_calibration.json` |
| C14 | `DIAGNOSTIC_LOCALIZER`: temporal CTC-feature localizer reaches real/codec speaker-disjoint frame AUC `.780/.816` and `.765/.806`, but generated C11 files produce multiple runs with short/long median total occupancy 7/5 frames and equal 4-frame maximum runs | `calibrate_ctc_frame_localizer.py` | `artifacts/campaign_20261130/ctc_frame_localizer.json` |
| C15 | `CODEC_POSITIVE_CONTROL`: known early/later Mimi one-frame duplications on all C11 files add exactly 80 ms with zero prefix MAE; suffix-aligned MAE is `.00130` target vs `.00020` matched control. This validates generated acoustic sensitivity only | `audit_generated_mimi_intervention.py` | `artifacts/campaign_20261130/generated_mimi_intervention/results.json` and preserved WAVs |
| C16 | `INCONCLUSIVE_EVALUATOR_CONTROL`: C14 localizer applied to all C15 target/control files with zero calibration failures; known-window overlap is 43/64 target vs 37/64 control, with 31 paired hits in both and unchanged median maximum run (5 vs 5). The arbitrary codec edit is not a known vowel edit, so this does not validate generated phonetic localization | `calibrate_ctc_frame_localizer.py --generated-intervention-results` | `artifacts/campaign_20261130/ctc_frame_localizer_c15.json` |
| C17 | `EXPLORATORY_GENERATED_SIGNAL`: independent DoReCo /t/-/d/ center-window voicing evaluator reaches real/codec speaker-disjoint combined AUC `.875/.948` and `.883/.955`; generated /d/ score exceeds /t/ in 23/32 pairs, but all 64 CTC target spans are one frame and whole-output duration is -40 ms | `run_generated_stop_voicing_endpoint.py`; `audit_stop_voicing_endpoint.py` | `artifacts/campaign_20261130/generated_stop_voicing/`; `artifacts/campaign_20261130/stop_voicing_endpoint_audit.json` |
| C18 | `INCONCLUSIVE_SPECIFICITY_CONTROL`: generated `/a,n,k/` controls are all one-frame and reveal high non-stop energy; corrected canonical `/ɡ/` control has 32/32 valid alignments, but paired `/ɡ/-/k/` log-energy/periodicity shifts are only +.117/.021 with positive fractions 17/32 and 16/32. The original ASCII `/g/` audit failure (32 rows) is preserved as a vocabulary-contract failure | `run_generated_stop_voicing_endpoint.py`; `audit_generated_stop_voicing_controls.py` | `artifacts/campaign_20261130/generated_stop_voicing_negative_controls/`; `artifacts/campaign_20261130/generated_stop_voicing_specificity.json`; `artifacts/campaign_20261130/generated_stop_voicing_g_control/`; `artifacts/campaign_20261130/generated_stop_voicing_g_specificity.json` |
| C19 | `COMPOSITIONAL_REPRESENTATION_PROBE`: held-out `d`/`ɡ` natural stop spans favor factorized place+voicing over atomic phone coding in pooled MSE for all features, but speaker-disjoint transfer is mixed and there is no decoded/free-running claim | `compositional_stop_voicing_probe.py` | `artifacts/campaign_20261130/compositional_stop_voicing_probe.json` |
| C20 | `DIAGNOSTIC_NEGATIVE_LOCALITY`: 32 matched generated `/t/-/d/` pairs audited by 200-ms-banded DTW without oracle timestamps; best 120-ms window captures median 24.7% of pairwise distance, peak-to-CTC-center median is 365 ms, and only 25% of peaks are within 120 ms | `audit_stop_voicing_pair_locality.py` | `artifacts/campaign_20261130/stop_voicing_pair_locality.json` |
| C21 | `DIAGNOSTIC_NEGATIVE_GENERATED_LOCALIZER`: natural/codec timestamp-free stop localizer calibrates at stop AUC `.851/.878` and `.854/.884`, but generated outputs yield median four runs, onset-selected maxima near 70 ms, and only 2/32 files per target within 120 ms of post-hoc CTC centers | `calibrate_stop_frame_localizer.py` | `artifacts/campaign_20261130/stop_frame_localizer.json` |
| C22 | `EXPLORATORY_VOWEL_PROPERTY_SIGNAL`: independent real/codec spectral AUC `.939/.988` and `.938/.988`; generated `/i/` beats `/a/` in 29/32 pairs with zero median duration change, but pair-locality DTW captures only 22.1% in the best 120 ms window and 15.6% of peaks are target-near | `run_generated_vowel_quality_endpoint.py`; `audit_vowel_quality_endpoint.py`; `audit_stop_voicing_pair_locality.py --left-target a --right-target i` | `artifacts/campaign_20261130/generated_vowel_quality/`; `artifacts/campaign_20261130/vowel_quality_endpoint_audit.json`; `artifacts/campaign_20261130/vowel_quality_pair_locality.json` |
| C23 | `HIDDEN_TRAJECTORY_DIAGNOSTIC`: immutable flow hidden states for C22 `/a/-/i/` pairs show median best-10%-window distance fraction 13.4%, middle-half fraction 57.6% and peak at normalized frame 0.645; first-EOS medians are frames 13/12. Hidden divergence is broad and is not phonetic evidence | `audit_generated_hidden_trajectory.py` | `artifacts/campaign_20261130/generated_hidden_vowel_quality.json` |
| C24 | `DIAGNOSTIC_NEGATIVE_TEXT_ALIGNMENT`: all-layer causal attention to the requested text token is low (median mean mass `.00554` for `/a/`, `.00619` for `/i/`), peaks early at normalized frames `.243/.233`, and differs positively in only 24/32 pairs; simple text-token attention does not provide a target-local generated-state alignment | `audit_generated_text_attention.py` | `artifacts/campaign_20261130/generated_text_attention.json` |
| C25 | `DIAGNOSTIC_NEGATIVE_TOKEN_ALIGNMENT`: matched target-token ablation is only marginally more concentrated than left/right context ablations (hidden best-10% `.132` vs `.123/.129`; latent `.172` vs `.155/.152`), with broad peaks and EOS/frame-count changes; native causal influence does not validate target-local alignment | `audit_generated_token_ablation.py` | `artifacts/campaign_20261130/generated_token_ablation.json` |
| C26 | `DIAGNOSTIC_NEGATIVE_GENERATED_LOCALIZER`: natural/codec vowel-quality AUC is `.770–.817`/`.779–.834`, but vowel-presence AUC is only `.634–.662`/`.640–.661`; the timestamp-free scorer yields zero median generated target occupancy at threshold `.5` | `calibrate_vowel_frame_localizer.py` | `artifacts/campaign_20261130/vowel_frame_localizer.json` |
| C27 | `BOUNDED_DECODED_COMPOSITION_POSITIVE`: a compact explicit place+voicing Mimi-latent model masked held-out phones during training, then decoded matched target/control timelines. Across two seeds, factorized `/d/-/t/` deltas were `+.143/+.159` median with `93.7%/91.5%` positive pairs over 142 rows; `/ɡ/-/k/` deltas were `+.206/+.219` with `91.5%/84.5%` positive pairs over 71 rows. Atomic controls had zero median deltas and ~41–46% positive pairs. This is not free-running Pocket evidence. | `mini_decoded_stop_composition.py` | four `mini_decoded_stop_composition_*_seed*.json` artifacts plus four seed-20261130 checkpoints |
| C28 | `BOUNDED_NO_ORACLE_TIMING_POSITIVE`: a text-only duration predictor (MAE `34.9/34.2` ms) removed annotated acoustic timing. Factorized decoded `/d/-/t/` deltas remained `+.213` median with `89.4%` positive pairs over 142 rows; `/ɡ/-/k/` remained `+.291` with `87.3%` positive pairs over 71 rows. Atomic controls stayed at zero median. The phone sequence is still front-end supplied, so this is not Pocket free-running inference. | `mini_free_running_stop_composition.py` | `artifacts/campaign_20261130/mini_free_running_stop_composition_{d,g}.json` and duration checkpoints |
| C29 | `DIAGNOSTIC_PRESERVATION_INCOMPLETE`: factorized target/control waveform differences are larger inside than outside the expanded target window, but outside MAE remains substantial (`.0203/.0146` inside/outside for `/d/`, `.0392/.0174` for `/ɡ/`); full neighboring preservation is not established | existing C28 output audit | the two C28 artifacts |
| C30 | `FRAMEWISE_LOCALITY_ABLATION`: replacing the recurrent head with a framewise factorized MLP on the learned-timing `/d/` holdout gives median target-control delta `+.270` in `96.5%` of 142 pairs; outside-window waveform MAE is `.0092` versus `.0132` inside. Atomic control remains at zero delta. Leakage is reduced but not eliminated; `/ɡ/` was not run before handoff | `mini_framewise_stop_composition.py` | `artifacts/campaign_20261130/mini_framewise_stop_composition_d.json`, `framewise_{atomic,factorized}.safetensors` |
| B41 | `DRY_RUN_OK`: Fable P1 real Pocket dry-run on DoReCo speaker-disjoint manifests; original-id parity max error `0.0`, embedding gradient norm `.00746`, no teacher/frozen gradients, 96 train/32 dev rows. Implementation validation only. | external Fable P1 `bin/train_interface.py` | `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/B41-fable-p1-interface-dry-run-pocket-path-retry-20261130T140903Z/` |
| B42 | `IMPLEMENTATION_DIAGNOSTIC_COMPLETE`: Fable P1 unchanged-interface control, 1,000 steps on 96/32 DoReCo rows; original-id parity `0.0`, valid embedding gradient, no frozen/teacher gradients. Teacher-forced only. | external Fable P1 `bin/train_interface.py` | DGX1 run `B42-fable-p1-stage-a-control-20261130T141037Z` |
| B43 | `IMPLEMENTATION_DIAGNOSTIC_COMPLETE`: Fable P1 mixed original/compact arm, 1,000 steps on the same DoReCo contract; original-id parity `0.0`, embedding gradient `.00746`, no frozen/teacher gradients. Teacher-forced only; no phonetic promotion. | external Fable P1 `bin/train_interface.py` | DGX1 run `B43-fable-p1-stage-a-mixed-20261130T141610Z` |
| B44 | `SKIPPED`: all-compact arm terminated at the campaign priority boundary before scientific completion; no result interpreted. | external Fable P1 `bin/train_interface.py` | DGX1 queue; partial run preserved |
| B45 | `STABILITY_DIAGNOSTIC_INCONCLUSIVE`: corrected mixed-interface free-running retention generated 48 records, but compact duration medians exceeded Unigram (Alba `17.11 s` vs `11.17 s`; announcer `14.48 s` vs `12.94 s`). No phonetic promotion. | `eval_mixed_interface_free_running.py` | DGX2 run `B45-mixed-interface-free-running-retention-b39-20261130T141444Z` |
| C01 | `FAILED_IMPLEMENTATION_PRESERVED`: Neon Exp1A generated paired WAV/PT artifacts but failed at final JSON serialization on a `PosixPath`; no scientific verdict. Retry only after package-local serialization fix and CPU tests. | Neon `run_contrastive_cfg_oracle.py` | DGX1 run `C01-neon-exp1-contrastive-oracle-20261130T142629Z` |
| C02 | `FAILED_INFRASTRUCTURE_PRESERVED`: DeepSeek B1 stopped in `check_table_copy` on a CUDA/CPU tensor-device mismatch before measurement. | DeepSeek `pkgB_rekey/rekey_gap.py` | DGX2 run `C02-deepseek-b1-rekey-gap-doreco-limited-20261130T143003Z` |

## Integrity reset audit

| ID | status and conclusion | evidence | next dependency |
|---|---|---|---|
| R0-20261130 | `PARTIAL_COMPLETE_SOURCE_REVISION_PENDING`: verified the generic UPB inference path, historical guided decoder, all-valid adaptation masks, A07 inputs, Phase 8 quantity/timing duplication, remote model YAML, endpoint package versions and idle workers. The runtime source checkout has no Git metadata. | `.work/wt-phon/hybrid/tts/phonemes/batch.py`; `.work/research-src/pocket-tts/pocket_tts/models/tts_model.py`; `scripts/causal_state_timeline.py`; `scripts/train_timeline_conditioner.py`; remote `hf_v3/model.yaml` SHA `8de505b7…982c7bf`; endpoint manifests; SSH runtime audit | Record source-tree hash/file manifest and per-parameter gradient traces, then run the matched decoder matrix before new adaptation |

## Cross-review v2 integration

The three follow-up reviews were read in full. Their actionable convergence is
recorded in `PLAN.md` as P0 plus concurrent A1–A4/B1–B2. No GPU entry was
created during integration; the existing persistent workers and terminal
queues remain untouched.

| ID | status and conclusion | controls / dependency | artifacts |
|---|---|---|---|
| XREV-v2-20261130 | `INTEGRATED_NO_RUN`: compact guided diagnostic block adopted. Consensus corrections: C24 is a per-head hypothesis; SPARC is deferred; simultaneous modifiers stay bundled; prefix length is stratified; `E_lang` is optional; negative CFG and best-of-N are accessibility diagnostics; C28–C30 remain bounded design evidence. | P0 tokenizer/length/EOS/gradient contract → A1–A4 guided/regime/relabelling/negative-CFG/best-of-N and B1–B2 segmentation/per-head/probe arms; 12–18 aggregate GPU-hour envelope | review files under `~/upb-independent-reviews/`; updated `PLAN.md`, `STATE.md`, `NEXT.md`, `FINDINGS.md` |

Example commands:

```bash
source /path/to/research/upb/config/local.env
cd /path/to/research/upb
"$UPB_PYTHON" scripts/relative_acoustic_evaluator.py \
  --metadata "$UPB_RESEARCH_ROOT/datasets/doreco_beja_quantity/metadata.jsonl" \
  --out artifacts/campaign_20261130/relative_quantity_evaluator.json
```

## Persistent infrastructure commands

The current infrastructure source is `scripts/queue_worker.py` and
`scripts/runtime_collector.py`, implementation commit `91fa20f` (included in
current handoff commit `7fa282e`). The live worker commands and
paths are recorded in `STATE.md`; use the exact command shown by `ps` before
restarting. The queue worker writes `provenance.json`, `process.log`, result
hashes, GPU snapshots, timeout/return code and `runtime_registry.jsonl` per
run. The collector merges the two ledgers into `worker-runtime/shared/`.

## 2026-12-11 — morning entries (lane dgx1r9x `R10q-*`, lane dgx2r9z `R10q-EOSDIAG-*`; evaluation only)

| entry | what | state |
|---|---|---|
| R10n-C6ZA-* evaluations, R10p-XZ-* | atomic evaluations; first held-out panel | FAILED (kept): OWN-39, OWN-40 |
| R10q-ATOMEVAL-SMOKE-{A4K,XZ} | end-to-end loader smoke + contract check | PASS |
| R10q-FETCH-* | five peer checkpoints copied box to box, verified | PASS |
| R10q-XZ2-{HYBRID,FLAT,SHUF}-{PE,A4K,XZ}, ATOM-PE, FLAT-{A4K,XZ}-S3 | replacement panel | PASS (see STATE for the atomic arms) |
| R10q-C6ZA-R10-ATOM-{A4K,XZ}-EVAL{,-EMA}, R10q-XZ2-ATOM-{A4K,XZ}, R10q-ATOMEVAL-CROSS-* | atomic readouts and cross checks | queued behind the panel |
| R10q-XZ2-FINAL, R10q-MORNING-W1E | CPU: final contrasts, listening pack, report HTML, tables | queued |
| R10q-EOSDIAG-FLAT-A4K-S3-THR-M3 | free running at stop threshold −3 (exploratory) | PASS |

## 2026-12-11 — day queue (`R10n-REPH/REPS/XSH/XSF-*`, `R10r-*`): read in `reviews/20261211_evening/READOUT.md`

| entry | what | state |
|---|---|---|
| R10n-REPH-R10-HYBRID-{A4K,XZ}-S{2,3}-* ; R10r-XZ2-HYBRID-*-S{2,3} | hybrid seen / zˤ-held-out arms, acquisition seeds 2 and 3, standard and panel readouts | PASS (held-out recall 0.71, 0.81; false alarm 0.00, 0.08) |
| R10n-REPS-R10-{SHUF-A4K,SHUF-XZ}-S{2,3}-*, R10-FLAT-XZ-S2-* ; R10r-XZ2-{SHUF,FLAT}-* | shuffled and flat controls, seeds 2 and 3 | PASS (flat 0.09, 0.18; shuffled 0.45, 0.50 — NDR-01 applies) |
| R10n-XSH-* (worker 1), R10n-XSF-* (worker 2) ; R10r-SX2-* | second held-out segment sˤ: hybrid, flat, shuffled | PASS (hybrid 0.51, flat 0.46, shuffled 0.47: no hybrid advantage shown) |
| R10r-REUSE-HYBRID-{R10A4K,R10XZ} | cross-voice reuse panels of the hybrid arms | PASS; tabulated by hand (HW-07); INCONCLUSIVE |
| R10r-EOSDIAG-HYBRID-XZ-THR-M3 | free running at stop threshold −3 | PASS (caps 51 → 16 of 188 on the preservation set, no item cut) |
| R10r-DAY-FINAL, R10r-LAB-GEN-*, R10r-LAB-BUILD | CPU tables, listening pack, report | PASS |

## 2026-12-11 — evening (released after the validation of the day's code: `reviews/20261211_evening/VALIDATION.md`)

| entry | what | state at 20:50 UTC |
|---|---|---|
| R10v-GAP-{BASE,PARITY,CAUSAL,EOSDUMP} (worker 1) | GPU validation smokes of the intervention launcher and the EOS dump | PASS, content read |
| R10t-IV-ZX-ZX-REMOVE-FEATURE | necessity, cell 1 (canary): pharyngeal feature removed on zˤ, hybrid held-out arm, whole panel | PASS: marked rate 0.727 → 0.073 [0.033, 0.119], 150 / 150 scored |
| R10t-IV-ZX-* (5 cells), R10t-IV-ZT-* (4 cells) | rest of the necessity table; sufficiency on the plain-z panel | queued |
| R10t-EOSDUMP-R10-HYBRID-XZ (canary), R10t-EOSDUMP-R10-FLAT-A4K | head-silenced dumps for the head refit | running / queued |
| R10n-XJH-* (worker 2) ; R10t-FETCH-R10-HYBRID-XJ, R10r-XZ2-HYBRID-XJ (worker 1) | joint holdout {zˤ, ðˤ}, hybrid arm; panel readout | training / queued |
| R10u-RELP-CANARY (worker 2) | relational shuffled parent, 20-step canary of the launcher | queued |
| R10u-RELP-TRAIN | relational shuffled parent (2.2 GPU-h) | NOT queued: after the canary and the necessity table are read |
| R10n-XQH-* | uvular holdout | NOT released: q is in 13 pretraining rows of the parents (HW-08) |
