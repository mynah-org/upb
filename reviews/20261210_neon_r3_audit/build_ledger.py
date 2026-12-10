#!/usr/bin/env python3
"""Source of the audit ledger. Edit the entries here, then run:  python3 build_ledger.py [REPO_COMMIT]
It writes AUDIT_LEDGER.json (machine-readable, the file the release gate reads) and AUDIT_LEDGER.md.
Every status change of a finding is made here and nowhere else. See research/upb/AGENTS.md, "Audit ledger"."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE.parents[1] / "experiments" / "r9" / "v3" / "audit_ledger.py"
DIGEST = "3195989e11f3edda7460087407a36d975a436b72821ed16d22d114ae9e47057a"     # sha256 of the deployed v3/SOURCES.sha256
T3 = "tests/test_objective3.py::"
SC = "tests/test_smoke_check.py::"
MUT = "tests/test_smoke_check.py::test_every_silent_failure_is_caught[break_%s]"
SG = "tests/test_serial_gate.py::"
RT = "tests/test_reuse_table.py::"
OT = "tests/test_ops_tools.py::"
QW = "tests/test_queue_worker_dependencies.py::"

LO = "Luna operations review"
NQ, NA, LU, OWN, RV = ("Neon quick code review", "Neon implementation audit", "Luna second review", "own discovery", "Neon training review (verified R2 defect)")
R10, READ, C4, C5, LATER = "R10_RELEASE", "R10_READOUT", "C4", "C5", "LATER_ARMS"
C1, C2, C3 = "C1", "C2", "C3"
W2 = "W2_DEPLOY"
HYB, C6ZF, C6ZH, EXT, EXTW, C4D = "HYB", "C6ZF", "C6ZH", "EXT", "EXTW", "C4_DONOR"
NIGHT = [C1, HYB, C2, C3, C4, C5, C6ZF, C6ZH, EXT, EXTW]
SS = "tests/test_stage_smoke.py::"
AL = "tests/test_audit_ledger.py::"
PC = "tests/test_payload_compare.py::"

F = []


def add(fid, source, ref, sev, cls, desc, status, blocks=(), verification="", patch="", tests=(), mutations=(), evidence=(),
        overlaps=(), regression_of=(), rationale="", mitigation="", auto_verify=()):
    f = {"id": fid, "source": source, "source_ref": ref, "severity": sev, "class": cls, "description": desc, "status": status,
         "blocks": list(blocks), "verification": verification, "patch": patch, "regression_tests": list(tests),
         "mutation_tests": list(mutations), "execution_evidence": list(evidence), "overlaps": list(overlaps),
         "regression_of": list(regression_of), "rationale": rationale, "mitigation": mitigation, "auto_verify": list(auto_verify)}
    if status == "VERIFIED":
        f["validated_revision"] = DIGEST
    F.append(f)


# ---------------------------------------------------------------------------------------------------------------------
# A. Defects of revision 2 that revision 3 exists to correct (Neon training review, verified in
#    reviews/20261210_neon_training_review/VERIFICATION.md and RECLASSIFICATION.md)
add("RV-01", RV, "RECLASSIFICATION 1, row 1", "HIGH", "trainer", "Learned loss weight (flow.w_s_t) trained in the backbone group: drifting logged losses, clipped norm contaminated.",
    "VERIFIED", [R10], "R3 replaces it by a constant log-variance 0 with no parameters; the logged flow loss equals 0.75 flow_diag (+ flow_distill) on the real objective.",
    "8791bdf, c324911", [T3 + "test_fixed_weight_has_no_parameters_and_keeps_checkpoint_keys", T3 + "test_fixed_weight_is_constant_whatever_the_stored_values",
                         T3 + "test_flow_loss_gets_no_gradient_from_the_weight_and_logs_unweighted_terms", T3 + "test_scopes_isolate_modules_and_never_train_the_loss_weight"],
    ["mutation:fixed_weight_returns_stored_value", MUT % "weight", MUT % "ema_weight_key"], ["SMOKE-H2", "SMOKE-F3W1"])
add("RV-02", RV, "RECLASSIFICATION 1, row 2", "HIGH", "trainer", "True and twin text encoded with independent dropout draws in the contrast pass.",
    "VERIFIED", [R10], "Generator state restored before the twin's encoder (and, since the audit, backbone and flow head).", "8791bdf, c324911",
    [T3 + "test_contrast_shares_every_random_draw_between_true_and_twin", T3 + "test_unsynchronised_encoding_is_detected_by_the_same_probe"],
    ["mutation:twin_fresh_dropout_draws"], ["SMOKE-F3W1"])
add("RV-03", RV, "RECLASSIFICATION 1, row 3", "HIGH", "trainer", "Contrast pass always keeps the voice (voice dropout never reached the twin term).",
    "VERIFIED", [R10], "contrast_terms3 draws the voice-dropout decision once and shares it; the smoke requires dropped voices in the contrast pass.", "8791bdf",
    [T3 + "test_contrast_respects_voice_dropout_and_never_calls_the_full_objective"], ["mutation:contrast_keeps_voice_always"], ["SMOKE-H2", "SMOKE-F3W1"])
add("RV-04", RV, "RECLASSIFICATION 1, row 4", "MEDIUM", "trainer", "Margin computed on the full objective, self-distillation term included on a quarter of the steps.",
    "VERIFIED", [R10], "Margin on the instantaneous flow_diag error only; the objective's loss() is never called in the contrast pass.", "8791bdf",
    [T3 + "test_contrast_respects_voice_dropout_and_never_calls_the_full_objective"], [], ["SMOKE-F3W1"])
add("RV-05", RV, "RECLASSIFICATION 1, row 5", "MEDIUM", "trainer", "Host rows drawn for a disabled invariance term: replay order and passes of twin-margin arms shifted.",
    "VERIFIED", [R10], "acquire3 has no host draw: the sampler of a revision-3 checkpoint holds donor / replay / contrast streams only (checked in the CPU experiment checkpoints; both external reviews read the same).",
    "8791bdf", [], [], ["CPU-HYBRID2", "CPU-FLAT2", "SAMPLER-KEYS"])
add("RV-06", RV, "RECLASSIFICATION 1, row 6", "HIGH", "trainer", "Invariance term: un-detached encoder path, teacher-forced donor audio after a host prompt.",
    "DEFERRED", [], "Not part of revision 3: the invariance term does not exist in acquire3.", rationale="The cross-voice invariance term is a gated later direction (owner 2026-12-10), not an established solution.",
    mitigation="No revision-3 arm can enable it; any re-introduction is a new finding with its own tests.")
add("RV-07", RV, "RECLASSIFICATION 1, row 7", "HIGH", "data", "Pool targets keep the full trailing silence; prompts cut from the same recording (EOS / frame caps of the W2 parents).",
    "DEFERRED", [], "Data defect of the parents, untouched by the trainer revision.", rationale="The bridge keeps the historical parent and data on purpose (matched comparison).",
    mitigation="Frame caps are reported next to every arm; the trimmed parent (W2T) exists for later stages.")
add("RV-08", RV, "RECLASSIFICATION 1, row 8", "MEDIUM", "telemetry", "Gradient anatomy ranked transformer layers only (flow head and input projection never candidates).",
    "VERIFIED", [], "grad_report groups every trainable parameter (flow_net, out_eos, input_linear, speaker projection, layers, encoder); logged before clipping.", "8791bdf",
    [T3 + "test_gradient_report_groups_and_clip_statistics"], [MUT % "scope", MUT % "dead_group"], ["SMOKE-H2"])
add("RV-09", RV, "RECLASSIFICATION 1, row 9", "LOW", "readout", "Reuse table deletion column read a key the scorer never writes (printed del 0.000).",
    "VERIFIED", [], "Deletion rate from count and reference length; missing values reported.", "889aeff",
    [RT + "test_deletion_rate_comes_from_count_and_reference_length", RT + "test_missing_values_are_reported_not_averaged_as_zero"], [], ["TESTS-REPO"], overlaps=["OWN-11"])
add("RV-10", RV, "RECLASSIFICATION 1, row 10", "MEDIUM", "trainer (REPA wrapper)", "Zero-weight REPA wrapper initialises the encoder from a shifted random stream (ZEROCHECK = DIFFERENT).",
    "DEFERRED", [], "Outside the acquisition trainer; measured and recorded 09:49.", rationale="The wrapped zero-weight arm was trained as the REPA baseline instead; no revision-3 stage uses the wrapper.",
    mitigation="REPA and shuffled arms are compared with the wrapped zero arm only.")
add("RV-11", RV, "owner GO, corrective phase 1", "MEDIUM", "telemetry", "Unweighted flow_diag, flow_distill, EOS, auxiliary terms, per-group gradient norms and clipping statistics were not logged.",
    "VERIFIED", [R10], "Logged every step up to 10 and every 50; the smoke requires the fields on every logged step.", "8791bdf, c324911",
    [T3 + "test_gradient_report_groups_and_clip_statistics", T3 + "test_clip_statistics_survive_a_checkpoint"], [MUT % "missing_group_norms", MUT % "short_log"], ["SMOKE-H2", "SMOKE-F3W1"])

# ---------------------------------------------------------------------------------------------------------------------
# B. Neon implementation audit (NEON_R3_IMPLEMENTATION_AUDIT.md): defects D-01..D-13 and un-numbered item points
add("NA-D01", NA, "D-01", "HIGH", "check", "Smoke compared the flow generator state through str() (truncated) and accepted an empty CUDA state list.",
    "VERIFIED", [R10], "Reproduced (5,056-byte tensor prints with an ellipsis). smoke_check v2 uses torch.equal and requires non-empty CUDA states.", "c324911",
    [SC + "test_truncated_string_comparison_would_not_have_seen_the_generator", SC + "test_sound_runs_pass"], [MUT % "flow_generator", MUT % "cuda_state"],
    ["SMOKE-H2", "SMOKE-F3W1", "SMOKE-F3W2"], overlaps=["NQ-F03"])
add("NA-D02", NA, "D-02 / item 11", "HIGH", "check", "resume_close (< 1e-4, no loss or optimiser check) accepts a lost EMA, lost Adam moments, a wrong lr step, a lost skip generator.",
    "VERIFIED", [R10], "Confirmed by arithmetic. Branch removed; resume needs equal states and optimiser structure, differences within 3x the spread of three straight runs and below 5 % of an lr step, every logged term.",
    "c324911, 51e4734", [SC + "test_sound_runs_pass"], [MUT % "ema", MUT % "adam", MUT % "opt_step", MUT % "post_resume_loss", MUT % "distill_cadence", MUT % "two_runs_only"],
    ["SMOKE-H2", "SMOKE-F3W1", "SMOKE-F3W2"], overlaps=["NQ-F03", "OWN-04"])
add("NA-D03", NA, "D-03", "HIGH", "check", "Smoke passes with the weight merely frozen at a non-zero value, anchor / twin / history noise inactive, leaked gradients; the bridge paths (joint scope; donor share 0) never run.",
    "VERIFIED", [R10], "Confirmed by reading. v2 checks the fixed-weight identity on every logged step, anchor 0 then positive, margin on a strict subset of frames with voice dropout, exact gradient groups, and runs J and Z.",
    "c324911, 51e4734", [SC + "test_sound_runs_pass"], [MUT % "weight", MUT % "anchor", MUT % "frames", MUT % "units", MUT % "scope", MUT % "dead_group", MUT % "joint", MUT % "replay_only"],
    ["SMOKE-H2", "SMOKE-F3W1", "SMOKE-F3W2"], overlaps=["NQ-F03", "NQ-F22", "LU-01"])
add("NA-D03H", NA, "D-03 (history noise)", "MEDIUM", "check", "The smoke cannot see whether history noise is really applied (only that it is configured).",
    "PATCHED", [C4], "True: no telemetry field depends on the noise alone. Unit test with two mutations (noise ignored; noise on targets) pass on the final revision; the C4 stage smoke runs the same two steps with and without noise (same seed and data) and requires a different step-1 flow_diag with identical row draws: executed evidence that the noise reaches the model.",
    "stage_smoke_check.py `noisechanges` (cd312fa)", [T3 + "test_history_noise_touches_inputs_only_and_only_in_training", SS + "test_history_noise_must_change_the_loss_against_its_reference_case"],
    ["mutation:history_noise_ignored", "mutation:history_noise_corrupts_targets"], [], auto_verify=["STAGE-SMOKE-C4"])
add("NA-D04", NA, "D-04", "HIGH", "queue / ops", "wait_files.sh accepts any non-empty file: a failed result on the peer would release the bridge. Exits 0 without files.",
    "VERIFIED", [R10], "Reproduced (exit 0 on SCORING_FAILED). Now passes only on a passing status, exit 8 on a failed one, missing on unreadable JSON, exit 2 without files.",
    "3435b28, c324911", [OT + "test_wait_files_passes_only_on_a_passing_status"], [], ["TESTS-REPO"], overlaps=["NQ-F28"])
add("NA-D05", NA, "D-05", "HIGH", "queue / ops", "queue_worker.py leaves dependents of an entry that ended in a non-accepted status PENDING for ever; the serial gate released them and stalled the machine.",
    "DEFERRED", [], "Confirmed (happened on worker 2, 11:27-11:46). Worker correction (safeguards v2) tested and DEPLOYED ON WORKER 1 at 15:20 in a window with no running job: five lane workers restarted by exact PID, all heartbeats report safeguards/2; 26 historical wave entries blocked with their kinds. Worker 2 still runs safeguards/1 (jobs active behind the serial gate). See OWN-20 for the side effect of the deployment.", "013861d (worker 1 deployed; worker 2 pending)",
    [QW + "test_failure_propagates_transitively_with_the_right_kind", QW + "test_real_worker_blocks_the_chain_keeps_holds_and_reopens_after_a_retry"], [], ["TESTS-REPO"],
    overlaps=["NQ-F10", "LU-02"], rationale="Owner 2026-12-10: deploy the worker only in a maintenance window with no active job; keep the serial gate protection until then.",
    mitigation="Worker 2: serial_gate.py treats every final non-accepted dependency status as dead (NQ-F10, verified). Before deploying there: qdryrun.py on every lane, explicit HOLD of every entry it lists under would_start (17 historical wave entries today), then deploy and restart in a window with no running job.")
add("NA-D06", NA, "D-06", "HIGH", "trainer (train3.py)", "train3.py: revision-2 loss-weight tensors re-enter the EMA on --init-from; step labels restart on resume; --accum logs the last micro-batch; group norms after clipping; argv parsing; native_loss not restored.",
    "DEFERRED", [], "Confirmed by reading train.py (the whole EMA shadow is replaced on --init-from). The wrapper now refuses to run.", "c324911 (guard only)",
    overlaps=["NQ-F04", "NQ-F07", "NQ-F15", "NQ-F29"], rationale="No stage of the corrected campaign uses train3.py (all stages are acquisition runs).",
    mitigation="main() exits before doing anything; it must be corrected, tested through train.main and smoked on a GPU, as new ledger work, before any parent training with revision 3.")
add("NA-D07", NA, "D-07", "HIGH", "trainer + queue", "A restart after a power cut without --resume appends to the dead run's logs and keeps its checkpoints next to the new ones.",
    "VERIFIED", [R10], "Confirmed by reading. Trainer refuses a fresh start in a non-empty directory; launcher continues from the last complete checkpoint, moves a checkpoint-less partial run aside, never touches a finished run. Executed with real kills on the CPU: mid-run (continued from checkpoint 3, later log lines and a torn line set aside), before any checkpoint (partial output moved aside, started again), finished run (refused, untouched); each recovered run bit-identical to the straight reference.",
    "c324911, 51e4734", [T3 + "test_fresh_run_refuses_a_non_empty_directory_before_touching_anything", T3 + "test_log_lines_beyond_the_resumed_checkpoint_are_set_aside"], [], ["POWERCUT-HYBRID", "POWERCUT-LAST"])
add("NA-D08", NA, "D-08", "HIGH", "trainer", "Resume: crash when step == last step; provenance of the fork overwritten; no validation of --parent / options; stdout says COMPLETE for a stopped run.",
    "VERIFIED", [R10], "Confirmed (the smoke's own config of run B showed mode resume, step None). Provenance kept and options validated: exercised bit-exactly by the CPU experiments. Resume at the last step executed: killed after the last checkpoint and before results.json, the second launch ran no step, wrote the missing evaluation and a COMPLETE results.json identical to the reference.",
    "c324911, 8237090", [T3 + "test_resume_validation_compares_the_options_as_given"], [], ["CPU-HYBRID2", "CPU-FLAT2", "POWERCUT-LAST"], overlaps=["NQ-F16"])
add("NA-D09a", NA, "D-09 (first part)", "MEDIUM", "trainer", "A parent that already has the donor language is refused: blocks the consolidation stage C5.",
    "PATCHED", [C5], "Confirmed. --allow-existing-language added; teacher and student language lists compared. First executed by the C5 stage smoke (continuation of R10-FLAT-A4K with the anchor and donor voice dropout 0.8: the smoke requires the known-language mode, anchor 0 then positive, dropped voices in the contrast pass).",
    "c324911", overlaps=["NQ-F12"], auto_verify=["STAGE-SMOKE-C5"])
add("NA-D09b", NA, "D-09 (second part)", "LOW", "trainer", "Anchor silently inactive with donor share 1 (no replay rows).",
    "VERIFIED", [], "Confirmed. Now an error before any model is loaded.", "c324911", [T3 + "test_anchor_without_replay_rows_is_refused"])
add("NA-D10a", NA, "D-10 (scale)", "MEDIUM", "trainer", "Twin margin on the bare per-dimension flow_diag; revision 2 used 0.75 x exp(logvar) x flow_diag: undeclared 1.24-1.33x difference of margin / gradient for the bridge.",
    "VERIFIED", [R10], "Confirmed against acquire.py row_flow_loss. Margin now on p_equal x flow_diag (the main loss's units at the fixed weight); twin_gap_diag logs the bare gap; the smoke requires twin_scale == 0.75.",
    "c324911", [T3 + "test_contrast_margin_is_in_objective_units"], ["mutation:margin_in_bare_units", MUT % "units"], ["SMOKE-H2", "SMOKE-F3W1"])
add("NA-D10b", NA, "D-10 (backbone draws) / item 4", "MEDIUM", "trainer", "Latent: random draws in the backbone / flow head not shared between true and twin, nor with the anchor teacher (no effect while the backbone is deterministic).",
    "VERIFIED", [R10], "Confirmed as latent (anchor exactly 0 at step 1 with history noise on). Generator restored before the twin's and the teacher's backbone.",
    "c324911", [T3 + "test_backbone_dropout_is_shared_between_twins_and_with_the_anchor_teacher", T3 + "test_anchor_does_not_shift_the_training_random_stream"],
    ["mutation:backbone_draws_not_shared"], ["CPU-HYBRID2"], overlaps=["NQ-F20"])
add("NA-D10c", NA, "D-10 (lengths)", "LOW", "trainer", "contrast_terms3 used the true pack's lengths for the twin (safe in main through an assert, fragile for direct callers).",
    "VERIFIED", [], "Confirmed. Explicit error on different segment counts.", "c324911", [T3 + "test_contrast_refuses_a_twin_with_other_segment_counts"])
add("NA-D11a", NA, "D-11 (qretry)", "MEDIUM", "queue / ops", "qretry.py turns a HELD entry into PENDING (could release audit-held arms), keeps the gate marker and stale block fields.",
    "VERIFIED", [R10], "Confirmed by reading. HELD is refused; a gated entry goes back behind its gate (seen in production 12:40: the retried smoke returned to HELD SERIAL and was re-released in order).",
    "c324911, 013861d", [OT + "test_qretry_never_releases_a_hold_and_returns_gated_entries_behind_their_gate"], [], ["TESTS-REPO"])
add("NA-D11b", NA, "D-11 (rewire helper)", "MEDIUM", "queue / ops", "One-off rewire helper: third run directory not renamed, BLOCKED dependents not reset, non-durable write.",
    "VERIFIED", [], "Confirmed by reading; it ran once and exited on PASS without writing. It now refuses to run.", "51e4734", [OT + "test_rewire_helper_refuses_to_run"], [], ["TESTS-REPO"], overlaps=["NQ-F11"])
add("NA-D11c", NA, "D-11 (preflights)", "LOW", "queue / ops", "Smoke queue preflights did not list every run directory of the smoke.",
    "VERIFIED", [], "The smoke script itself refuses to start if any of its six run directories exists.", "c324911", [], [], ["SMOKE-H2", "SMOKE-F3W1"])
add("NA-D12", NA, "D-12", "MEDIUM", "check", "Two vacuous unit tests: history-noise test never checks the targets; loss-weight test never backpropagates and passes without the fix.",
    "VERIFIED", [R10], "Confirmed. Rewritten; three source mutations (weight returns stored value, noise on targets, noise ignored) are now detected.", "c324911",
    [T3 + "test_flow_loss_gets_no_gradient_from_the_weight_and_logs_unweighted_terms", T3 + "test_history_noise_touches_inputs_only_and_only_in_training"],
    ["mutation:fixed_weight_returns_stored_value", "mutation:history_noise_corrupts_targets", "mutation:history_noise_ignored"], [], overlaps=["NQ-F27"])
add("NA-D13a", NA, "D-13 (bos)", "LOW", "trainer", "MODULES omits bos_before_voice: --freeze-modules bos still trains it.",
    "VERIFIED", [], "Confirmed against the checkpoint schema. The bos module covers both tensors.", "c324911", [T3 + "test_bos_module_covers_both_bos_tensors_and_absent_ones_are_tolerated"])
add("NA-D13b", NA, "D-13 (eval eos weight)", "LOW", "trainer", "eval_terms hard-codes the EOS weight 0.1.",
    "PATCHED", [], "Confirmed. The run's --eos-weight is passed; no behaviour change at the default used by every arm; no dedicated test.", "c324911")
add("NA-D13c", NA, "D-13 (clip statistics)", "LOW", "trainer", "ClipStats not in the checkpoint; logging window after resume keyed on the resumed step.",
    "VERIFIED", [], "Confirmed. Checkpointed and restored; logging keyed on the global step. The CPU experiments compare clip statistics and every logged field bit for bit.", "c324911",
    [T3 + "test_clip_statistics_survive_a_checkpoint"], [], ["CPU-HYBRID2", "CPU-FLAT2"], overlaps=["NQ-F21"])
add("NA-D13d", NA, "D-13 (atomic JSON)", "LOW", "trainer", "config / results / checkpoint index written non-atomically.",
    "PATCHED", [], "Confirmed. write_json: temporary file, fsync, rename, directory fsync. Durability itself cannot be tested without cutting power.", "c324911, 51e4734", overlaps=["LU-08"])
add("NA-I03", NA, "item 3 (note)", "LOW", "trainer", "The contrast pass always uses the clean history, never the history noise of the main batch.",
    "OPEN", [C4D], "Read: true by construction. It concerns a donor arm with history noise; the scheduled C4 arm is replay-only (no contrast pass), so this blocks only a future donor arm with history noise (stage C4_DONOR, not scheduled).")
add("NA-I05", NA, "item 5 / second review E", "MEDIUM", "check", "Unit tests use a toy backbone and a toy flow objective (1-argument log-variance call, fake distillation without jvp); no test runs acquire3.main.",
    "DEFERRED", [], "True for the unit tests.", rationale="A CPU-sized toy of the real 24-layer model through main would be a second implementation to maintain.",
    mitigation="The real model and the real LSD objective are exercised end to end by the GPU smokes (fixed-weight identity on distillation and skip steps, anchor, margin, both joint paths) and by the CPU resume / power-cut experiments through main.")
add("NA-I09a", NA, "item 9 (history)", "LOW", "trainer", "Evaluations before a resume are missing from results.json history.",
    "VERIFIED", [], "History is reloaded from progress.jsonl on resume; the results.json history of a run killed after its last checkpoint and restarted equals the straight reference's.", "c324911", [], [], ["POWERCUT-LAST"])
add("NA-I09b", NA, "item 9 (elapsed)", "LOW", "telemetry", "elapsed_s restarts at 0 after a resume.",
    "DEFERRED", [], "True.", rationale="Wall-clock bookkeeping only.", mitigation="Queue entries carry start and finish times; elapsed_s is excluded from every equality check.")
add("NA-I09c", NA, "item 9 (save / evaluate order)", "MEDIUM", "trainer", "A crash between save(S) and evaluate(S) skips the evaluation of step S for ever; resuming from step 0 repeats evaluate(0).",
    "VERIFIED", [R10], "Confirmed by reading. evaluate() is idempotent on the steps already in progress.jsonl and runs at resume when the checkpoint's step is an evaluation step. Executed: killed after the last checkpoint with its evaluation missing (2 of 3 progress lines); the restart wrote it once; resume from step 0 did not repeat evaluate(0) (progress identical to the reference).",
    "c324911", [], [], ["POWERCUT-LAST", "POWERCUT-HYBRID"])
add("NA-I10", NA, "item 10", "HIGH", "check", "The numerical resume discrepancy on the GPU cannot be attributed from the available evidence (CUDA nondeterminism or a state that is not restored).",
    "VERIFIED", [R10], "The settling experiment the audit asked for was run: on the CPU, straight rerun bit-identical and stopped + resumed bit-identical over the whole checkpoint payload and every logged field, both parents. See OWN-14 for what this does not prove.",
    "c324911, 51e4734", [], [], ["CPU-HYBRID2", "CPU-FLAT2"], overlaps=["OWN-14"])
add("NA-I12a", NA, "item 12 (gate singleton / reboot race)", "MEDIUM", "queue / ops", "serial_gate.py has no singleton lock; after a reboot the workers start 60 s before the gate; non-gated PENDING entries on other lanes can start next to a gated job.",
    "OPEN", [], "Read: true. Concerns worker 2 (several lanes). Worker 1 runs one active lane.")
add("NA-I12b", NA, "item 12 (expect / requires)", "MEDIUM", "queue / ops", "No R9d / R10 queue entry defines expect / requires: artefact completeness is never verified by the worker (artifact_state UNVERIFIED).",
    "DEFERRED", [], "True.", rationale="Writing EXPECT specs for every job kind is new infrastructure, excluded by the owner for this phase.",
    mitigation="Each entry's result file status decides PASS; the bridge's gates go through wait_files.sh (status-checked) and through the ledger gate; evaluation preflights test the checkpoint file.")
add("NA-I12c", NA, "item 12 (run_acq_eval)", "LOW", "readout", "run_acq_eval.sh checks only the existence of the readout files before reporting COMPLETE.",
    "VERIFIED", [READ], "True: an empty or torn readout would be reported COMPLETE. The runner (in use by running jobs) is unchanged; v3/readout_check.py validates every evaluation directory before a number is read "
    "(status, scorer return codes, panel sizes, frame counts, scored tokens, probe cells, scored targets, recognised items) and is required evidence of the readout stage.",
    "2f85800", [OT + "test_readout_check_accepts_a_complete_evaluation_and_names_every_kind_of_hole", OT + "test_readout_check_identity_against_a_checked_reference"], [], ["TESTS-REPO", "READOUT-ALL"], overlaps=["LO-03"])
add("NA-I12d", NA, "item 12 (auto_retry)", "LOW", "queue / ops", "power_recover.sh starts auto_retry.sh without a guard against a second instance.",
    "OPEN", [], "Not examined (auto_retry.sh was not in the bundle).")
add("NA-I13a", NA, "item 13 (defaults)", "MEDIUM", "trainer", "R3 defaults differ from R2 (--flow-batch-multiplier 1 instead of 4, --selective-layers empty, --parent-weights ema): a later arm that omits them silently changes recipe.",
    "VERIFIED", [LATER], "True. The trainer's defaults are left as they are (pinned revision); every stage's queue entries are checked before release by v3/check_arm_commands.py: scope, steps, checkpoints, data caps, parent weights, multiplier and seed must be stated, none twice, with the source pin and the stage's ledger gate in the preflight. Its report is required evidence of each stage.",
    "check_arm_commands.py (76a98f7)", [OT + "test_arm_commands_must_state_the_recipe_and_carry_pin_and_gate"], [], ["TESTS-REPO"])
add("NA-I13b", NA, "item 13 (skip cadence)", "LOW", "trainer", "The objective's private skip generator advances once per step in R3, twice in R2 with the margin: the steps that compute flow_distill differ.",
    "REJECTED", [], "True and inherent to a flow_diag-only margin.", rationale="Declared design difference of the corrected margin, stated in the bridge entries' hypothesis; not a defect.")
add("NA-I13c", NA, "item 13 (control readout)", "MEDIUM", "experiment", "The replay-only control has no EMA readout (asymmetric with the twin-margin arm).",
    "VERIFIED", [R10], "Confirmed. The bridge entries read raw and EMA for both arms and add the EMA readout of the historical control.", "R10d queue entries (experiments/r9/v3/queued/r10d_bridge_entries_20261210.json)",
    [], [], ["BRIDGE-ENTRIES"], overlaps=["LU-06"])

# ---------------------------------------------------------------------------------------------------------------------
# C. Neon quick code review (NEON_QUICK_CODE_REVIEW.md), F01..F33
add("NQ-F01", NQ, "F01", "BLOCKER", "readout", "reuse_table.py reads the earlier token schema only: Kabyle contrasts would vanish with exit 0 on the current schema.",
    "VERIFIED", [], "Latent: the reuse pipeline still writes the earlier schema. Both schemas read; an unknown schema is an error. Tables regenerated: identical in the standard mode.",
    "3435b28", [RT + "test_tokens_are_read_from_both_scorer_schemas", RT + "test_unknown_token_schema_is_an_error_not_an_empty_table"], [], ["TESTS-REPO"])
add("NQ-F02", NQ, "F02", "BLOCKER", "readout", "reuse_table.py --no-capped: capped host recordings not excluded by id; the content column never excludes them.",
    "DEFERRED", [], "Host units now excluded by id (patched 3435b28). The content PER / deletion column under --no-capped still averages capped items (second review: PARTIAL).",
    "3435b28 (partial)", rationale="The standard-mode tables are unaffected and are the ones cited.", mitigation="Content columns of the --no-capped variant are not to be cited (recorded in VERIFICATION.md and ACQ_READOUT).",
    overlaps=["LU-P02"])
add("NQ-F03", NQ, "F03", "BLOCKER", "check", "False-green smoke: truncated generator string, zip over CUDA states, resume_close without loss check, resume_exact without states.",
    "VERIFIED", [R10], "All four parts confirmed; see NA-D01, NA-D02, NA-D03, LU-01.", "c324911, 51e4734", [SC + "test_sound_runs_pass"],
    [MUT % "flow_generator", MUT % "cuda_state", MUT % "post_resume_loss", MUT % "ema"], ["SMOKE-H2", "SMOKE-F3W1"], overlaps=["NA-D01", "NA-D02", "NA-D03"])
add("NQ-F04", NQ, "F04", "BLOCKER", "trainer (train3.py)", "train3.py --init-from re-introduces w_s_t into the EMA.", "DEFERRED", [], "See NA-D06.", "c324911 (guard only)",
    overlaps=["NA-D06"], rationale="train3.py is not used by any stage.", mitigation="It refuses to run.")
add("NQ-F05", NQ, "F05", "BLOCKER", "readout", "split_table.py legacy branch counts unscored / unlocated tokens (flags != present, judged_marked null).",
    "VERIFIED", [READ], "Confirmed by reading; the historical files in use hold only scored tokens. Filter added. The verified endpoints give identical metrics from a legacy and a current file.",
    "3435b28", [OT + "test_split_table_reads_both_token_schemas_and_skips_unscored_legacy_tokens"], [], ["TESTS-REPO", "ENDPOINTS"])
add("NQ-F06", NQ, "F06", "BLOCKER", "readout", "reuse_table.py takes the first available cell as reference instead of the named reference cells.",
    "PATCHED", [], "Confirmed by reading. Only the named cells are references; a missing reference is printed. No dedicated test.", "3435b28")
add("NQ-F07", NQ, "F07", "BLOCKER", "trainer (train3.py)", "train_terms.jsonl: step labels restart on resume, last micro-batch only, norms after clipping.", "DEFERRED", [], "See NA-D06.",
    "c324911 (guard only)", overlaps=["NA-D06"], rationale="train3.py is not used by any stage.", mitigation="It refuses to run.")
add("NQ-F08", NQ, "F08", "BLOCKER", "trainer", "eval_terms does not seed the private skip generator; None averaged as 0.",
    "REJECTED", [], "In eval mode the objective never draws from that generator and always computes the distillation term (samplers.py 140-146).",
    rationale="Not a defect; the second reviewer agrees. The `or 0.0` was removed so that a None would now raise.")
add("NQ-F09", NQ, "F09", "BLOCKER", "readout", "retro_terms.py / analogy_audit.py silently read raw weights for an unknown or absent EMA selection.",
    "PATCHED", [], "Confirmed by reading. Both refuse an unknown selection and an EMA-less checkpoint. No dedicated test; the recorded retrospective tables used valid selections.", "3435b28")
add("NQ-F10", NQ, "F10", "HIGH", "queue / ops", "serial_gate.py: an entry released behind a failed dependency keeps the gate busy for ever (deadlock).",
    "VERIFIED", [R10], "Confirmed (production, worker 2). Dead dependencies neither block the gate nor are released; every final non-accepted status counts.",
    "3435b28, 51e4734", [SG + "test_entry_behind_a_failed_dependency_neither_blocks_the_gate_nor_is_released", SG + "test_any_final_status_that_the_entry_does_not_accept_is_a_dead_dependency",
                         SG + "test_released_entry_waiting_for_a_live_dependency_keeps_the_gate_busy", SG + "test_releases_in_order_and_waits_for_running"], [], ["TESTS-REPO"], overlaps=["NA-D05"])
add("NQ-F10b", NQ, "F10 (race)", "HIGH", "queue / ops", "serial_gate.py: busy() reads without the lock and ignores non-gated PENDING entries; release does not re-check.",
    "DEFERRED", [], "True (second review: PARTIAL).", rationale="On the serial machine every entry is released by the gate only; a second releaser does not exist.",
    mitigation="Two quiet ticks before a release; entries are added HELD with the gate tag. To be closed together with the worker deployment (NA-D05).", overlaps=["LU-P10", "NA-I12a"])
add("NQ-F11", NQ, "F11", "HIGH", "queue / ops", "rewire_smoke_hybrid2_20261210.py: three defects.", "VERIFIED", [], "See NA-D11b: it refuses to run.", "51e4734",
    [OT + "test_rewire_helper_refuses_to_run"], [], ["TESTS-REPO"], overlaps=["NA-D11b"])
add("NQ-F12", NQ, "F12", "HIGH", "trainer", "Stage C5 would abort: the donor language is already in the parent.", "PATCHED", [C5], "See NA-D09a.", "c324911", overlaps=["NA-D09a"], auto_verify=["STAGE-SMOKE-C5"])
add("NQ-F13", NQ, "F13", "HIGH", "queue / ops", "cp -n exits 1 under set -e on newer coreutils when the destination exists.",
    "REJECTED", [], "On these machines it returns 0 with a warning (the smoke's resume run passed through it).", rationale="Not a defect here; replaced by an explicit test anyway (second reviewer agrees).")
add("NQ-F14", NQ, "F14", "HIGH", "readout", "interp_ckpt.py computes the distance before checking compatibility: crash instead of an INCOMPATIBLE report.",
    "PATCHED", [], "Confirmed by reading. Distance only when compatible. No dedicated test; the recorded interpolation used compatible checkpoints.", "3435b28")
add("NQ-F15", NQ, "F15", "HIGH", "trainer (train3.py)", "train3.py argv handling and missing restore of native_loss.", "DEFERRED", [], "See NA-D06.", "c324911 (guard only)",
    overlaps=["NA-D06"], rationale="train3.py is not used by any stage.", mitigation="It refuses to run.")
add("NQ-F16", NQ, "F16", "HIGH", "trainer", "Resume overwrites parent provenance; IndexError when resumed at the last step; COMPLETE printed for a stopped run.",
    "VERIFIED", [R10], "See NA-D08.", "c324911, 8237090", [T3 + "test_resume_validation_compares_the_options_as_given"], [], ["CPU-HYBRID2", "POWERCUT-LAST"], overlaps=["NA-D08"])
add("NQ-F17", NQ, "F17", "HIGH", "readout", "reuse_table.py crashes when a tokens file is absent next to an existing probe file.",
    "PATCHED", [], "Confirmed by reading. Printed as not available. No dedicated test.", "3435b28")
add("NQ-F18", NQ, "F18", "HIGH", "readout", "split_table.py --same: crash on a missing recall, panels only in the second directory ignored, missing frame counts counted as identical.",
    "VERIFIED", [READ], "Confirmed by reading. Fixed; the endpoint check ran on real directories (all frame counts present and identical).", "3435b28",
    [OT + "test_same_contract_check_does_not_count_missing_frame_counts_as_identical"], [], ["TESTS-REPO", "ENDPOINTS"])
add("NQ-F19", NQ, "F19", "HIGH", "trainer", "Output-directory check by string prefix: false refusal for a sibling whose name starts with the parent's.",
    "PATCHED", [], "Confirmed by reading. Path containment. Every smoke passes through it; the refusal branch has no test.", "c324911")
add("NQ-F20", NQ, "F20", "MEDIUM", "trainer", "Generator snapshot covers the encoder only, not the backbone or the flow head.", "VERIFIED", [R10], "See NA-D10b.", "c324911",
    [T3 + "test_backbone_dropout_is_shared_between_twins_and_with_the_anchor_teacher"], ["mutation:backbone_draws_not_shared"], [], overlaps=["NA-D10b"])
add("NQ-F21", NQ, "F21", "MEDIUM", "trainer", "ClipStats not saved in checkpoints.", "VERIFIED", [], "See NA-D13c.", "c324911", [T3 + "test_clip_statistics_survive_a_checkpoint"], [],
    ["CPU-HYBRID2"], overlaps=["NA-D13c"])
add("NQ-F22", NQ, "F22", "MEDIUM", "check", "Smoke blind spots: dtype of the EMA overlay, crash without w_s_t keys, zero gradient passes, optimiser never compared, only the flow term compared.",
    "VERIFIED", [R10], "Confirmed. All covered by smoke_check v2 (empty or short logs fail since the second review).", "c324911, 51e4734", [SC + "test_sound_runs_pass"],
    [MUT % "dead_group", MUT % "adam", MUT % "opt_step", MUT % "small_term_drift", MUT % "missing_group_norms", MUT % "empty_joint_log"], ["SMOKE-H2", "SMOKE-F3W1"], overlaps=["NA-D03"])
add("NQ-F23", NQ, "F23", "MEDIUM", "queue / ops", "serial_gate.py dies at boot when a listed queue file does not exist.", "VERIFIED", [], "Confirmed (it had crashed once on a malformed order file). A missing queue is an empty lane.",
    "3435b28", [SG + "test_missing_queue_file_is_an_empty_lane"], [], ["TESTS-REPO"], overlaps=["OWN-08"])
add("NQ-F24a", NQ, "F24 (pairing)", "MEDIUM", "readout", "reuse_table.py paired_recall resamples the union of sentences instead of the intersection.",
    "VERIFIED", [], "Confirmed. Intersection; --no-capped intervals moved by 0.01-0.05, no conclusion changed.", "3435b28", [RT + "test_paired_recall_uses_sentences_present_in_both_cells"], [], ["TESTS-REPO"])
add("NQ-F24b", NQ, "F24 (weighting)", "MEDIUM", "readout", "reuse_table.py host cells: d is unit-weighted while edited / control are pair-weighted.",
    "DEFERRED", [], "True (second review: PARTIAL).", rationale="The printed header states that d and its interval are over pair units; edited / control are descriptive.",
    mitigation="Conclusions use d and its unit bootstrap only.", overlaps=["LU-P24"])
add("NQ-F25", NQ, "F25", "MEDIUM", "readout", "split_table.py omits the held-out contrast and crashes on a partial evaluation directory.",
    "VERIFIED", [READ], "Confirmed. Contrast printed (marked not validated); missing panels give empty cells.", "3435b28",
    [OT + "test_split_table_reads_both_token_schemas_and_skips_unscored_legacy_tokens"], [], ["TESTS-REPO", "ENDPOINTS"])
add("NQ-F26", NQ, "F26", "MEDIUM", "trainer", "FixedLogVar converts the parameters of direct children only.", "VERIFIED", [R10], "Latent (the real network has that shape). Any depth and the module's own tensors.",
    "c324911", [T3 + "test_fixed_weight_converts_parameters_at_any_depth_and_on_the_module_itself", T3 + "test_fixed_weight_has_no_parameters_and_keeps_checkpoint_keys"], [], ["SMOKE-F3W1"])
add("NQ-F27", NQ, "F27", "MEDIUM", "check", "Two vacuous tests.", "VERIFIED", [R10], "See NA-D12.", "c324911", [T3 + "test_history_noise_touches_inputs_only_and_only_in_training"],
    ["mutation:history_noise_corrupts_targets", "mutation:history_noise_ignored", "mutation:fixed_weight_returns_stored_value"], [], overlaps=["NA-D12"])
add("NQ-F28", NQ, "F28", "MEDIUM", "queue / ops", "wait_files.sh exits 0 without files and overshoots short timeouts by up to 300 s.", "VERIFIED", [R10], "See NA-D04.", "3435b28, c324911",
    [OT + "test_wait_files_passes_only_on_a_passing_status"], [], ["TESTS-REPO"], overlaps=["NA-D04"])
add("NQ-F29", NQ, "F29", "LOW", "trainer (train3.py)", "train3.py metadata: weight recorded before the load, no revision in the checkpoint config, dev terms dropped.", "DEFERRED", [], "See NA-D06.",
    "c324911 (guard only)", overlaps=["NA-D06"], rationale="train3.py is not used by any stage.", mitigation="It refuses to run.")
add("NQ-F30", NQ, "F30", "LOW", "queue / ops", "run_acq3_train.sh rejects --resume=PATH and overwrites the source hashes on resume.",
    "PATCHED", [], "Confirmed. Both forms recognised; resume hashes go to a separate file. The `=` form is not executed by any job.", "c324911")
add("NQ-F31", NQ, "F31", "LOW", "readout", "twin_separation.py crashes without the language field.", "PATCHED", [], "Confirmed. Optional field. Executed with the three-field form only.", "3435b28")
add("NQ-F32", NQ, "F32", "LOW", "readout", "interp_ckpt.py validates alphas inside the write loop (partial outputs).",
    "DEFERRED", [], "Alphas and targets are validated before the first checkpoint is written (patched 3435b28); the compatibility report is still written before that validation (second review: PARTIAL).",
    "3435b28 (partial)", rationale="No checkpoint can be written partially any more; the report is harmless.", mitigation="None needed.", overlaps=["LU-P32"])
add("NQ-F33", NQ, "F33", "LOW", "trainer", "Per-row voice dropout draws a random vector when the scalar path would not.",
    "PATCHED", [], "Confirmed. Draws only when a probability is non-zero. The existing stream test does not cover the new condition; no arm of the bridge uses per-row voice dropout.", "c324911",
    [T3 + "test_per_row_voice_dropout_hits_donor_rows_only_and_keeps_the_random_stream"])

# ---------------------------------------------------------------------------------------------------------------------
# D. Luna second review (LUNA_SECOND_REVIEW.md)
add("LU-01", LU, "new defect 1 (BLOCKER)", "BLOCKER", "check", "Smoke v2 accepts inactive J / Z paths: an empty joint or replay-only log satisfies all(...).",
    "VERIFIED", [R10], "Confirmed. Every log must hold exactly its expected steps; an empty log fails the identity and the group checks.", "51e4734", [SC + "test_sound_runs_pass"],
    [MUT % "empty_joint_log", MUT % "empty_replay_only_log", MUT % "short_log", MUT % "missing_group_norms"], ["SMOKE-H2", "SMOKE-F3W1", "SMOKE-F3W2"], overlaps=["NA-D03"])
add("LU-02", LU, "new defect 2 (BLOCKER)", "BLOCKER", "queue / ops", "Dependency deadlock remains for INCONCLUSIVE, FAIL or any other non-accepted final status (queue_worker.py, serial_gate.py).",
    "DEFERRED", [], "Confirmed. Gate extended to every final status (NQ-F10, verified); worker correction prepared and tested, deployment deferred.", "51e4734 (gate), 013861d (worker, repository only)",
    overlaps=["NA-D05", "NQ-F10"], rationale="Owner 2026-12-10: deploy the worker only in a maintenance window.", mitigation="See NA-D05.")
add("LU-03", LU, "new defect 3 (HIGH)", "HIGH", "trainer", "Resume from checkpoint_000000.pt is not equivalent to a straight run: the checkpoint is saved before the post-evaluation seeding.",
    "VERIFIED", [R10], "Confirmed by reading. Step-0 checkpoint written after the seeding. Executed: a run killed after its step-0 checkpoint and continued from step 0 is bit-identical to the straight reference (payload, telemetry, progress).", "51e4734", [], [], ["POWERCUT-HYBRID"])
add("LU-04", LU, "new defect 4 (HIGH)", "HIGH", "trainer", "A torn last line of a JSONL log (power cut during an append) crashes the restart.",
    "VERIFIED", [R10], "Confirmed (my truncate_log parsed every line). A torn last line is set aside; a malformed line elsewhere stops the run. Executed: real kill mid-run plus a simulated half-written telemetry line; the restart set it aside and finished bit-identical to the reference.", "51e4734",
    [T3 + "test_torn_last_log_line_is_set_aside_and_a_torn_middle_line_stops"], [], ["POWERCUT-HYBRID"], regression_of=["NA-D07"])
add("LU-05", LU, "new defect 5 (HIGH)", "HIGH", "check", "The CPU experiment does not compare the whole checkpoint / configuration payload.",
    "VERIFIED", [R10], "Confirmed. It compares every payload key (fails on a key it does not compare), the stored configuration except run-naming fields, every logged field except the wall clock. Re-run on both parents.",
    "51e4734, 6dd4977 (strict comparison, LO-12)", [PC + "test_every_kind_of_difference_is_reported"], [], ["CPU-HYBRID2", "CPU-FLAT2", "STRICT-W1", "STRICT-W2", "TESTS-WORKER"])
add("LU-05b", LU, "new defect 5 (single thread)", "MEDIUM", "check", "The identity test should run single-threaded.",
    "REJECTED", [], "The 12-thread straight rerun is bit-identical at steps 3 and 6 on both parents.", rationale="Reproducibility of the reference is the control the experiment needs, and it is measured; a non-reproducible rerun would make the verdict INCONCLUSIVE, not a pass.")
add("LU-06", LU, "new defect 6 (HIGH)", "HIGH", "experiment", "The control arm has no EMA readout.", "VERIFIED", [R10], "See NA-I13c.", "R10d queue entries (experiments/r9/v3/queued/r10d_bridge_entries_20261210.json)", [], [], ["BRIDGE-ENTRIES"], overlaps=["NA-I13c"])
add("LU-07", LU, "new defect 7 (MEDIUM)", "MEDIUM", "check", "Smoke term threshold floor 1e-6 is looser than the stated 1e-7.", "VERIFIED", [R10], "Confirmed. 1e-7.", "51e4734", [], [MUT % "small_term_drift"], ["SMOKE-H2", "SMOKE-F3W1"])
add("LU-08", LU, "new defect 8 (MEDIUM)", "MEDIUM", "trainer", "Atomic writes are not durable (no fsync of file and directory).", "PATCHED", [], "Confirmed. fsync added for JSON and checkpoints. Not testable without cutting power.", "51e4734", overlaps=["NA-D13d"])
add("LU-09", LU, "new defect 9 (MEDIUM)", "MEDIUM", "check", "smoke.json itself is written non-atomically.", "PATCHED", [], "Confirmed. Temporary file, fsync, rename. Every final smoke wrote its report through it.", "51e4734", [], [], ["SMOKE-H2"])
add("LU-P02", LU, "table A: F02 PARTIAL", "LOW", "readout", "reuse_table.py content units not filtered under --no-capped.", "DEFERRED", [], "See NQ-F02.", overlaps=["NQ-F02"],
    rationale="Standard-mode tables are the ones cited.", mitigation="--no-capped content columns are not cited.")
add("LU-P10", LU, "table A: F10 PARTIAL", "MEDIUM", "queue / ops", "serial_gate.py TOCTOU / global lock remains.", "DEFERRED", [], "See NQ-F10b.", overlaps=["NQ-F10b"],
    rationale="Single releaser on the serial machine.", mitigation="See NQ-F10b.")
add("LU-P24", LU, "table A: F24 PARTIAL", "LOW", "readout", "reuse_table.py unit weighting / content filtering incomplete.", "DEFERRED", [], "See NQ-F24b, NQ-F02.", overlaps=["NQ-F24b", "NQ-F02"],
    rationale="See NQ-F24b.", mitigation="See NQ-F24b.")
add("LU-P32", LU, "table A: F32 PARTIAL", "LOW", "readout", "interp_ckpt.py writes its report before validating alphas.", "DEFERRED", [], "See NQ-F32.", overlaps=["NQ-F32"],
    rationale="Harmless.", mitigation="None needed.")
add("LU-D4", LU, "section 4 (historical control command)", "MEDIUM", "experiment", "The exact historical command of the replay-only control was not in the bundle: equivalence of the control pair not strictly checked.",
    "VERIFIED", [R10], "Checked on the worker: A0K = base options + --donor-share 0 --batch-size 4 with revision-2 defaults (multiplier 4), EMA parent; the bridge control passes the same explicitly.",
    "none: verification only", [], [], ["BRIDGE-ENTRIES"])

# ---------------------------------------------------------------------------------------------------------------------
# E. Own discoveries (smokes, readouts, process), including regressions introduced by corrective patches
add("OWN-01", OWN, "smoke 11:06", "HIGH", "trainer", "Anchor teacher could not be built: add_language on the student mutated the parent checkpoint's encoder configuration.",
    "VERIFIED", [], "Reproduced on the CPU (old path fails as in the smoke). Encoders are built on a private copy of the configuration.", "1d07427",
    [T3 + "test_adding_a_language_to_the_student_leaves_the_parent_configuration_loadable"], [], ["SMOKE-H2", "SMOKE-F3W1"])
add("OWN-02", OWN, "smoke 11:26", "MEDIUM", "check", "The first smoke check demanded bit-identical tensors after a resume on the GPU; two straight runs already differ by 1e-7.",
    "VERIFIED", [R10], "Measured (straight runs differ at step 3 with equal generator states). The criterion is the spread of three straight runs; bit-exactness is decided on the CPU.", "ef96475, c324911",
    [SC + "test_sound_runs_pass"], [MUT % "two_runs_only"], ["SMOKE-H2", "CPU-HYBRID2"])
add("OWN-03", OWN, "smoke 11:26", "LOW", "check", "The smoke compared the stored loss-weight tensors with the raw parent while the trainer loads the EMA weights (false difference 0.0076).",
    "VERIFIED", [R10], "Comparison against the weights actually loaded; 0.0 on every final smoke.", "ef96475, c324911", [SC + "test_sound_runs_pass"], [], ["SMOKE-H2", "SMOKE-F3W1"])
add("OWN-04", OWN, "smoke check 11:47 (regression of my own correction)", "HIGH", "check", "Transcribing the revision-2 acceptance I added an absolute 'within 1e-4' branch: a weakening that would pass broken resumes.",
    "VERIFIED", [R10], "Same as NA-D02 (found independently by both reviewers and the owner). Withdrawn.", "c324911", [SC + "test_sound_runs_pass"], [MUT % "ema", MUT % "adam"], ["SMOKE-H2"],
    overlaps=["NA-D02"], regression_of=["OWN-02"])
add("OWN-05", OWN, "smoke 12:28 (regression of the D-08 correction)", "HIGH", "trainer", "The new resume validation compared the stored (parsed) twin pairs with the command-line string and refused every resume.",
    "VERIFIED", [R10], "Seen in the smoke and in both CPU experiments. The checkpoint stores the locked options as given; valid resumes run bit-exactly on the CPU.", "8237090",
    [T3 + "test_resume_validation_compares_the_options_as_given"], [], ["CPU-HYBRID2", "CPU-FLAT2", "SMOKE-H2"], regression_of=["NA-D08"])
add("OWN-06", OWN, "process 13:01", "MEDIUM", "process", "A smoke (R9d-ACQ3-SMOKE-FLAT1) ran across a deployment: its runs used two code revisions; its PASS is not counted.",
    "VERIFIED", [R10], "The bridge preflight pins the digest of SOURCES.sha256; the ledger gate compares the sources recorded by every evidence run with the deployed files.", "R10d queue entries, ledger gate (7bc0221)",
    ["tests/test_audit_ledger.py::test_gate_refuses_evidence_from_another_revision"], [], ["TESTS-REPO"])
add("OWN-07", OWN, "process 13:21", "MEDIUM", "process", "The bridge was queued behind file gates before all findings were reconciled in one place (owner's concern); stopped at 13:24 before any training.",
    "VERIFIED", [R10], "R10c-FLAT-A4K-TRAIN ended FAILED rc 143 while waiting (deliberate stop, no run directory); the other entries are HELD. Release now goes through this ledger's gate.",
    "ledger gate", ["tests/test_audit_ledger.py::test_gate_refuses_an_unresolved_blocking_finding"], [], ["TESTS-REPO"])
add("OWN-08", OWN, "serial gate start 10:xx", "LOW", "queue / ops", "The serial gate crashed at start on an order file with an empty path prefix.", "VERIFIED", [], "Order file rewritten with absolute paths; a missing queue file no longer kills the gate.",
    "3435b28", [SG + "test_missing_queue_file_is_an_empty_lane"], [], ["TESTS-REPO"], overlaps=["NQ-F23"])
add("OWN-09", OWN, "split dry run 10:22", "MEDIUM", "readout", "SELECT / REPORT split degenerate: the panels were built by smallest unsalted sha256, so every digest started with 0.",
    "VERIFIED", [READ], "Salted hash; halves hold 42:30 q tokens on the real panel. Rule amended before any result was read.", "79ad7f6", [OT + "test_split_halves_are_both_populated_and_disjoint"], [], ["TESTS-REPO", "ENDPOINTS"])
add("OWN-10", OWN, "readout 11:10", "MEDIUM", "readout", "split_table.py printed empty Kabyle columns for evaluations written with the scorer's earlier token schema.",
    "VERIFIED", [READ], "Both schemas read; the endpoint check gives identical metrics from a legacy and a current file of the same model.", "1d07427, 3435b28",
    [OT + "test_split_table_reads_both_token_schemas_and_skips_unscored_legacy_tokens"], [], ["TESTS-REPO", "ENDPOINTS"])
add("OWN-11", OWN, "reuse table 09:40", "LOW", "readout", "Reuse table printed del 0.000 (missing key).", "VERIFIED", [], "See RV-09.", "889aeff",
    [RT + "test_deletion_rate_comes_from_count_and_reference_length"], [], ["TESTS-REPO"], overlaps=["RV-09"])
add("OWN-12", OWN, "smoke evidence 13:20", "MEDIUM", "check", "The absolute backbone cap of the smoke (5.0e-7 = 5 % of one lr step) lies inside the measured spread among identical straight runs (up to 9.8e-7): a correct resume can fail it by chance.",
    "DEFERRED", [], "Measured (table in VERIFICATION.md 13:20). Final smokes passed at 3.9e-7 (hybrid) and 6.0e-8 (flat).",
    rationale="Owner 2026-12-10: thresholds are not relaxed retrospectively.",
    mitigation="A failure on the cap alone is recorded as a failure; a replacement criterion (several resumes from one checkpoint against several straight runs) would be validated separately before use.")
add("OWN-13", OWN, "records 13:10", "MEDIUM", "documentation", "I wrote that the CPU result shows the GPU differences 'are run-to-run arithmetic, not a state that is not restored': more than the evidence supports.",
    "VERIFIED", [], "Corrected in VERIFICATION.md (13:20) at the owner's request; the ledger carries the residual as OWN-14.", "013861d", [], [], ["RECORDS"])
add("OWN-14", OWN, "residual of NA-I10", "MEDIUM", "check", "CPU bit-exact resume plus GPU differences within the measured spread are consistent with CUDA nondeterminism; they do not exclude a restoration defect that exists only on the GPU path.",
    "DEFERRED", [], "Stated as such (owner's wording).", rationale="A GPU-only defect cannot be excluded without deterministic CUDA execution, which is a separate experiment.",
    mitigation="The GPU smoke bounds its size: equal CUDA generator states, optimiser step counts and structure, tensors within 3x the straight-run spread and 5 % of an lr step, every logged term within the spread. Proposed, not run: 6 vs 3+3 steps with torch.use_deterministic_algorithms.",
    overlaps=["NA-I10"])
add("OWN-15", OWN, "dry run 13:15", "LOW", "queue / ops", "Lane dgx2r9y shows an entry RUNNING since 09:54 that does not use the GPU (stale or hung).",
    "OPEN", [], "Seen in the read-only dry run of the worker correction. Not touched; to be examined in the maintenance window of NA-D05. Worker 2, not the bridge machine.")
add("OWN-16", OWN, "readout 13:18", "LOW", "process", "A peer-synced evaluation was read while its files were still arriving (partial table for one EMA readout).",
    "VERIFIED", [READ], "Readouts are taken only from directories whose results.json reports a passing status; the affected row was re-read after completion (ACQ_READOUT 13:25).",
    "none: procedure", [OT + "test_wait_files_passes_only_on_a_passing_status"], [], ["TESTS-REPO"])
add("OWN-17", OWN, "ledger build 13:35", "LOW", "check", "Operations and readout tests assume the repository layout and cannot run on the workers: their evidence is produced on the development machine.",
    "DEFERRED", [], "True.", rationale="Deploying the repository test tree to the workers is new infrastructure.",
    mitigation="The repository evidence file records the commit and the tests; the gate requires that commit to be the ledger's.")
add("OWN-18", OWN, "readout check, first execution 14:50 (regression of the NA-I12c correction)", "LOW", "check", "readout_check.py rejected every real evaluation: it expected integer scorer return codes, the runner stores them as text.",
    "VERIFIED", [READ], "Seen on the first run against real directories (all six refused for that reason only). Text and integer codes accepted; a non-zero code in either form is refused.",
    "2f85800", [OT + "test_readout_check_accepts_a_complete_evaluation_and_names_every_kind_of_hole"], [], ["TESTS-REPO", "READOUT-ALL"], regression_of=["NA-I12c"])
add("OWN-19", OWN, "bridge readout 15:20", "LOW", "telemetry", "The fixed-weight dev terms of acquire3 (eval_terms) use common random numbers that depend on the batch size: runs with different --batch-size start from different step-0 values (.4194 against .4211 on the same parent).",
    "DEFERRED", [], "Seen in the two bridge arms (batch 4 against 8). The values of equal-batch runs agree with retro_terms.py to 4 digits.",
    rationale="Changing eval_terms changes the pinned trainer revision and would require the whole preflight again, for a logging convenience.",
    mitigation="Dev terms logged by the trainer are compared only between runs of equal batch size; comparisons across arms use retro_terms.py (one fixed batching for every checkpoint). Stated in ACQ_READOUT 15:25.")
add("OWN-20", OWN, "worker deployment 15:21 (side effect of the NA-D05 correction)", "HIGH", "queue / ops", "The dry run before deploying the worker correction listed only the entries the reconciliation would block. On worker 1 a historical entry that ACCEPTS blocked dependencies (R9-W1-SELECT) became admissible once they were blocked and ran; had it passed, the historical wave-2 trainings behind it would have started.",
    "PATCHED", [], "Seen at 15:21: the entry ran 2 s on the CPU, refused to overwrite its existing output (rc 1) and modified nothing; its dependents were then blocked; no GPU job started; queue files were backed up before the deployment. qdryrun.py now simulates reconciliation AND admission to a fixed point for both outcomes of every started entry and lists would_start; on worker 2 it lists 17 historical entries, to be put on HOLD before any deployment there.",
    "840cdc1 (qdryrun.py)", [QW + "test_dry_run_lists_entries_that_would_start_after_the_blocks"], [], ["TESTS-REPO"], regression_of=["NA-D05"])
add("OWN-21", OWN, "stage preparation 15:45", "MEDIUM", "check", "The preflight of the bridge executed the bridge's own option combinations only: a later stage's new combinations (anchor with the joint scope, module freezes, selective flow head) would first run in the experiment itself.",
    "VERIFIED", [C1, C2, C3, C4, C5, C6ZF, C6ZH], "Each stage now has a stage smoke (2 steps of every new option combination on the real parent, judged by stage_smoke_check.py: anchor 0 then positive, margin terms and units, exact trainable groups for the scope, fixed-weight identity, no donor pass in controls) whose passing report is required evidence of the stage's gate; the gate refuses a stage whose required evidence is missing.",
    "stage_smoke_check.py, run_acq3_stage_smoke.sh (76a98f7)", [SS + "test_expected_paths_pass", SS + "test_inactive_or_wrong_paths_fail", AL + "test_a_stage_inherits_the_blocking_findings_and_evidence_of_the_stages_it_includes"], [], ["TESTS-WORKER", "TESTS-REPO"])
add("OWN-22", OWN, "ledger edit 15:50", "MEDIUM", "process", "While editing the ledger source a finding (OWN-20) was dropped by a text replacement; the ledger still reported itself consistent.",
    "VERIFIED", [], "Caught before any commit by the finding count (116 instead of 117); restored from the committed source. A test now compares the ledger with every committed version of itself: an id that ever existed must still be there.",
    "c43da85", [AL + "test_no_finding_ever_disappears_from_the_ledger"], [], ["TESTS-REPO"])

# ---------------------------------------------------------------------------------------------------------------------
# F. Luna operations review (LUNA_OPS_REVIEW.md, 2026-12-10 ~16:00): queue worker v2, deployment plan, ledger gate,
#    recovery validation, readout check. Verdict: worker-2 deployment not safe as written.
add("LO-01", LO, "defect 1 (BLOCKER)", "BLOCKER", "queue / ops", "The serial gate does not enforce one GPU job per machine: workers are singletons per lane only, busy() ignores ordinary PENDING entries, release does not re-check, two gate instances can run.",
    "CONFIRMED", [W2], "Read: true (same root as NA-I12a, NQ-F10b). Today's protection is procedural: on worker 2 every runnable entry is added HELD with the gate tag and one gate process is started by hand; on worker 1 one lane only has runnable entries.",
    overlaps=["NA-I12a", "NQ-F10b", "LU-P10"])
add("LO-02", LO, "defect 2 (BLOCKER)", "BLOCKER", "queue / ops", "With worker v2 a gate-released serial entry that is blocked and later re-opened comes back as ordinary PENDING with a stale gate marker: it can start without the gate.",
    "CONFIRMED", [W2], "Read: true (apply_reconciliation restores PENDING and keeps `gate`). Not reachable on worker 1 (no serial gate there); reachable on worker 2 after a deployment.", regression_of=["NA-D05"])
add("LO-03", LO, "defect 3 (BLOCKER)", "BLOCKER", "readout", "readout_check.py accepts a fabricated evaluation: no check of scorer names, panel identity, unique file names, token identity, score payloads, reference / hypothesis types.",
    "VERIFIED", [READ], "Confirmed (the review's fabricated directory passed the first version). Version 2 requires a checked reference evaluation of the same panels and compares identities: every panel's items exactly once, the token inventory, the host targets with numeric scores, the recognised items with the reference's transcriptions, exactly the three scorers; without a reference the result is never COMPLETE. All nine real directories pass against a checked reference.",
    "6dd4977", [OT + "test_readout_check_identity_against_a_checked_reference", OT + "test_readout_check_accepts_a_complete_evaluation_and_names_every_kind_of_hole"], [], ["TESTS-REPO", "READOUT-ALL"],
    regression_of=["NA-I12c"])
add("LO-04", LO, "defect 4 (HIGH)", "HIGH", "queue / ops", "admission() accepts a dependency in a waiting status (PENDING / RUNNING / HELD) when that status is listed in allow_dependency_status.",
    "CONFIRMED", [W2], "Read: true, and it is the behaviour of worker v1 as well. No current entry lists a waiting status in its allow-list (to be checked on every live queue before any deployment).")
add("LO-05", LO, "defect 5 (HIGH)", "HIGH", "queue / ops", "qdryrun.py simulates only the outcomes FAILED and PASS of a started entry (not FAIL, INCONCLUSIVE, BLOCKED, timeout) and records blocks / re-opens from one branch only.",
    "CONFIRMED", [W2], "Read: true. OWN-20's claim of 'both outcomes' was accurate but the two outcomes are not all the outcomes.", regression_of=["OWN-20"])
add("LO-06", LO, "defect 6 (HIGH)", "HIGH", "queue / ops", "qdryrun.py does not simulate `requires` artefact transitions (artifact_state, run_id, result digest of a simulated producer).",
    "CONFIRMED", [W2], "Read: true.", regression_of=["OWN-20"])
add("LO-07", LO, "defect 7 (HIGH)", "HIGH", "queue / ops", "qrecover.py puts a RUNNING entry back to PENDING on the worker lock alone: a child process that outlived its worker would be duplicated. Lane y of worker 2 has such a stale RUNNING entry.",
    "CONFIRMED", [W2], "Read: true for qrecover.py. Lane y: to be resolved by hand (process list, result file) before anything is recovered or deployed there.", overlaps=["OWN-15"])
add("LO-08", LO, "defect 8 (HIGH)", "HIGH", "queue / ops", "qrelease.py checks only HELD, a reason prefix and a passing gate file: it can release a SERIAL-held entry with any passing stage gate, or an entry whose preflight does not carry that gate.",
    "VERIFIED", [C1, W2], "Confirmed. The hold reason must now be exactly the ledger hold of THAT stage, and a training entry must carry that stage's gate in its own preflight; a SERIAL hold, a hold of another stage and a training entry without the gate are refused.",
    "6dd4977", [OT + "test_qrelease_releases_only_against_a_passing_gate_for_this_ledger"], [], ["TESTS-REPO"], regression_of=["OWN-07"])
add("LO-09", LO, "defect 9 (HIGH)", "HIGH", "queue / ops", "A consumer blocked through `requires` is not re-opened when its producer recovers; cross-queue requirements are read without locking the producer queue.",
    "DEFERRED", [], "Read: true; pre-existing behaviour of worker v1, outside the v2 change.", rationale="No entry of the corrected campaign uses `requires`.", mitigation="Campaign entries use `depends` only; a `requires` block stays visible as BLOCKED and needs a manual retry.")
add("LO-10", LO, "defect 10 (HIGH)", "HIGH", "check", "The power-cut validation reruns the same launcher; under the queue, qrecover.py does not recognise run_acq3_train.sh as resumable and moves runs/X/train aside: the queue path restarts from scratch and was never executed.",
    "CONFIRMED", [], "Read: true. Both behaviours are safe (nothing mixed, nothing deleted): the queue path loses the progress of the interrupted run, the direct path resumes it. Which one the campaign wants is not decided; the queue path itself is untested.")
add("LO-11", LO, "defect 11 (HIGH)", "HIGH", "trainer launcher", "run_acq3_train.sh continues from the lexically last checkpoint_*.pt without validating it against its index / digest.",
    "DEFERRED", [], "Read: true.", rationale="The launcher is part of the pinned revision. A checkpoint file only appears through write-to-temporary, fsync, rename (verified by the power-cut runs), so a torn .pt under the final name needs a storage fault; a corrupt file fails torch.load and the job fails closed.",
    mitigation="Recorded for the next revision of the launcher (use the index digest as qrecover.py does).")
add("LO-12", LO, "defect 12 (HIGH)", "HIGH", "check", "payload_compare.py (and the comparison inside the CPU resume experiment) iterate the nested optimiser-state keys of the first checkpoint only; only checkpoint 6 and selected fields are compared.",
    "VERIFIED", [R10], "Confirmed. A recursive comparison of the whole payload (key sets of every nested level on both sides, tensors bit for bit, every checkpoint step both runs hold, results.json, telemetry, progress) was added and RE-RUN on the existing runs: resume and rerun of both parents, and the four power-cut recoveries, are identical (the one declared difference: the initial-save flag of the step-0 scenario).",
    "6dd4977", [PC + "test_identical_payloads_have_no_difference_and_run_naming_fields_can_be_ignored", PC + "test_every_kind_of_difference_is_reported"], [], ["TESTS-WORKER", "STRICT-W1", "STRICT-W2"],
    regression_of=["LU-05"])
add("LO-13", LO, "defect 13 (HIGH)", "HIGH", "check", "Ledger gate: `record` evidence has only a status check (no source digest, no freshness); repository evidence is tied to a commit by a self-reported string; a parametrised test is accepted if any instance appears.",
    "VERIFIED", [R10, READ, C1], "Confirmed for the first two parts. A record must now carry its generation time and, when it depends on the code, the source digest of the final revision; repository evidence must carry the digest of the tracked files it ran on, equal to the one the ledger was built from. Third part not adopted: the evidence file is COMPLETE only when pytest returned 0 with no failed instance, so every collected instance of a parametrised test passed; records that describe data directories (endpoints, readout checks) are dated but not code-bound, by nature.",
    "6dd4977", [AL + "test_gate_refuses_missing_failing_or_incomplete_evidence", AL + "test_gate_refuses_evidence_from_another_revision"], [], ["TESTS-REPO"], overlaps=["OWN-17"])
add("LO-14", LO, "defect 14 (MEDIUM)", "MEDIUM", "queue / ops", "The worker saves the queue before appending the registry event: a crash in between loses the event.",
    "DEFERRED", [], "Read: true; pre-existing order of worker v1, unchanged by v2.", rationale="The queue entry itself carries the outcome; the registry is a secondary log.", mitigation="None added.")
add("LO-15", LO, "defect 15 (MEDIUM)", "MEDIUM", "queue / ops", "qretry.py history omits result digest, artifact state, kill / verification fields of the previous attempt.",
    "CONFIRMED", [], "Read: true. The run directory and the registry keep them; the queue entry's history does not.")
add("LO-16", LO, "defect 16 (MEDIUM)", "MEDIUM", "queue / ops", "Queue tools lock the queue path as given while the worker locks the resolved path: a relative path uses another lock file.",
    "CONFIRMED", [W2], "Read: true. Every invocation so far used absolute paths (commands recorded in this session).")
add("LO-17", LO, "defect 17 (MEDIUM)", "MEDIUM", "queue / ops", "Malformed or legacy entries: missing id raises, missing status is PENDING for reconciliation but skipped by admission, a FAILED entry without taxonomy is classified definitive.",
    "CONFIRMED", [W2], "Read: true. The live queues were all loaded by the dry runs without error; legacy FAILED entries without taxonomy exist and are treated as definitive (conservative).")
add("LO-18", LO, "defect 18 (MEDIUM)", "MEDIUM", "queue / ops", "A dependency cycle terminates the reconciliation but stays PENDING for ever, undiagnosed.",
    "DEFERRED", [], "Read: true (covered by a test as non-oscillating).", rationale="No campaign entry forms a cycle; entries are generated in dependency order.", mitigation="check of new entries by qdryrun before release.")
add("LO-19", LO, "defect 19 (MEDIUM)", "MEDIUM", "queue / ops", "serial_gate.py assumes allow-list [PASS] when an entry has none; the worker's default accepts FAIL / INCONCLUSIVE / COMPLETE_*: the two can disagree on whether an entry is dead.",
    "CONFIRMED", [W2], "Read: true. Every campaign entry states its allow-list explicitly.")
add("LO-20", LO, "defect 20 (MEDIUM)", "MEDIUM", "queue / ops", "power_recover.sh restarts a lane's worker even when qrecover.py failed for that lane.",
    "CONFIRMED", [W2], "Read: true (no set -e, no status check).")
add("LO-21", LO, "defect 21 (MEDIUM)", "MEDIUM", "check", "Power-cut validation does not kill during the checkpoint write or rename, does not run two recoveries on one directory, does not compare intermediate checkpoints and results.json in the MID / ZERO / NONE scenarios.",
    "CONFIRMED", [], "Read: true. The LAST scenario compares results.json; the others compare checkpoint 6, telemetry and progress.")
add("LO-L1", LO, "ledger review: NA-I10", "MEDIUM", "documentation", "NA-I10 is VERIFIED on CPU evidence for an uncertainty that is GPU-specific; it should be DEFERRED or CONFIRMED and keep blocking the release.",
    "REJECTED", [], "NA-I10 is the audit's statement that the evidence was insufficient and its request for a settling experiment, which was run. The GPU-specific residual is its own finding (OWN-14, DEFERRED with mitigation).",
    rationale="The owner fixed the wording of this residual (2026-12-10: consistent with CUDA nondeterminism, GPU-only restoration defects not conclusively excluded) and authorised the bridge and the later stages with it stated. It is carried in every record as unresolved, not as verified.",
    overlaps=["NA-I10", "OWN-14"])
add("LO-L2", LO, "ledger review: classifications", "MEDIUM", "documentation", "NA-I12a / NQ-F10b (serial-gate race) and NA-D05 / LU-02 (worker deployment) block no stage; NA-I12c, OWN-20, LU-05, OWN-17 are VERIFIED / DEFERRED on evidence weaker than their descriptions.",
    "VERIFIED", [], "Accepted: the gate race and the worker findings now block the new stage W2_DEPLOY (LO-01, LO-02, LO-04..LO-08, LO-16, LO-17, LO-19, LO-20); NA-I12c, OWN-20 and LU-05 are re-opened through LO-03, LO-05 / LO-06 and LO-12, which block the stages they affect; OWN-17 through LO-13.",
    "ledger (this entry)", [AL + "test_no_finding_ever_disappears_from_the_ledger"], [], ["TESTS-REPO"])
add("OWN-23", OWN, "overnight preparation 16:15", "HIGH", "queue / ops", "The lane workers run in a shell loop of four 12-hour runs: a lane ends for good when the loop is exhausted (possibly in the middle of the night; the restart of worker 1 at 15:20 consumed one run).",
    "PATCHED", [], "Read in start_worker.sh. night_keeper.sh (cron, every 10 minutes, flock) starts the campaign lane's worker again when its session is gone, with the documented start_worker.sh, and changes nothing else.",
    "cd312fa")
add("OWN-24", OWN, "overnight preparation 16:10", "MEDIUM", "queue / ops", "The page-cache guard was not running on worker 2 (unified memory: large loads can freeze the machine).",
    "PATCHED", [], "Seen in the process list; restarted with the documented command; night_keeper.sh restarts it when absent.", "cd312fa")
add("OWN-25", OWN, "overnight preparation 16:19", "LOW", "queue / ops", "The keeper's cron line was installed with the development machine's home directory expanded into the path (it pointed at a file that does not exist on the workers).",
    "PATCHED", [], "Seen in the crontab listing right after installing it; replaced within two minutes on both workers with the workers' own path. The keeper's log on each worker shows its runs.", "none: crontab entry corrected on both workers")

# ---------------------------------------------------------------------------------------------------------------------
# G. Second part of the night (owner GO 2026-12-10 17:00 UTC: ceiling 36 GPU-hours, worker 2 must not run out of work)
C6ZS, C5B, EXT2, C6ZA = "C6ZS", "C5B", "EXT2", "C6ZA"
NIGHT2 = [C6ZS, C5B, EXT2]
add("OWN-26", OWN, "second part of the night 17:10", "HIGH", "queue / ops", "The peer-checkpoint reuse jobs of worker 2 wait for a worker-1 checkpoint inside the lane, without GPU, for up to 8 hours: placed before GPU work they can leave the machine idle (the S-NOSPK checkpoint was expected about when worker 2 would reach its job).",
    "PATCHED", [], "Read in fetch_and_reuse.sh and the queue order. The six pending jobs and the morning job were put on HOLD (reason recorded, entries kept) and re-queued with new ids behind the GPU stages of the second part, with a 4-hour wait.",
    "b95ff3b, 15efd87")
add("OWN-27", OWN, "second part of the night 17:20", "MEDIUM", "readout", "Shuffled encoder as a composition control: a segment absent from the parent's derangement map keeps its TRUE features (encoder.py, shuffle_map.get(base, base)), so every new donor segment, held out or seen, is true-featured while the parent's segments are deranged. The control is 'the features of the known segments carry no phonetics', not 'no feature structure at all': the held-out zˤ still shares its true features with the seen emphatics.",
    "CONFIRMED", [], "Read in encoder.py. Not a defect of the trainer: a limit of what the shuffled arm can show, written into the plan before any result (a shuffled held-out recall above its parent is compatible with composition among the donor segments themselves; only shuffled at its parent's level WITH flat / hybrid above theirs supports composition from the parent's feature space).",
    mitigation="Reading rule in OVERNIGHT_PLAN_20261210.md (addendum, C6ZS). A control without any feature sharing is the atomic arm (OWN-28).")
add("OWN-28", OWN, "second part of the night 17:20", "MEDIUM", "trainer", "Atomic encoder: every segment absent from the parent's vocabulary is the single <unk> row (encoder.py featurize_texts; only stress is stripped), and the acquisition trainer does not extend the vocabulary. All new donor segments, seen and held out, would share one row and the margin would compare <unk> with the plain twin: an atomic composition control cannot be run on this revision.",
    "OPEN", [C6ZA], "Read in encoder.py and acquire3.py (add_language only). Needs a vocabulary extension for the seen donor segments (new rows, optimiser state padded) in the next trainer revision, with its own tests and smoke; the held-out segment then stays <unk>.")
add("OWN-29", OWN, "second part of the night 17:15", "MEDIUM", "queue / ops", "The budget ceiling is written into every queued gate command (26): after the owner's extension to 36 the queued gates of worker 1 would refuse their stages once both machines' hours pass 26, and editing queued commands is queue surgery.",
    "PATCHED", [], "budget_guard.py reads an authorisation file next to the ledger (audit/budget_ceiling.json: ceiling, who, when); with it a 0.5-hour margin for the peer's unsynchronised time is added and an unreadable peer queue refuses the stage (shared budget). An invalid file never raises the ceiling. Queued entries are not edited.",
    "b95ff3b, 15efd87", [OT + "test_budget_guard_authorised_ceiling_file_raises_the_ceiling_with_a_margin_and_needs_every_queue"], [], ["TESTS-REPO"])
add("OWN-30", OWN, "second part of the night 16:50 (first execution of the new table on real data)", "MEDIUM", "readout", "xz_table.py read only the token-export schema of before 2026-12-10; on a current evaluation it raised (records without a pair field). Its unit tests used the old schema only: a green test that did not exercise the real path.",
    "VERIFIED", [], "Found by running the tool on a real evaluation before queueing anything. Both schemas are read as in split_table.py (scored tokens only); on R10-FLAT-A4K / R10-FLAT-A0 it reproduces the recorded readouts (q .62 / .00, zˤ .63 / .02). The real recordings' rates are printed beside each system.",
    "bc53054", ["tests/test_xz_table.py::test_current_scorer_schema_is_read_with_real_reference_rates_and_unscored_tokens_left_out"], [], ["TESTS-REPO"])

STAGES = [R10, READ, C1, C2, C3, C4, C5, LATER, W2, HYB, C6ZF, C6ZH, EXT, EXTW, C4D, C6ZS, C5B, EXT2, C6ZA]
STAGE_INCLUDES = {st: [R10, LATER] for st in NIGHT + NIGHT2 + [C6ZA]}       # amended 2026-12-10 16:30: stages independent of each other (OVERNIGHT_PLAN)
EVIDENCE = {
    "TESTS-WORKER": {"kind": "tests", "where": "worker", "path": "runs/AUDIT-EVIDENCE/tests_worker.json"},
    "TESTS-REPO": {"kind": "tests", "where": "repo", "path": "runs/AUDIT-EVIDENCE/tests_repo.json"},
    "SMOKE-H2": {"kind": "run", "path": "runs/ACQ3-SMOKE-H2A/smoke.json", "config": "runs/ACQ3-SMOKE-H2A/train/config.json"},
    "SMOKE-F3W1": {"kind": "run", "path": "runs/ACQ3-SMOKE-F3A/smoke.json", "config": "runs/ACQ3-SMOKE-F3A/train/config.json"},
    "SMOKE-F3W2": {"kind": "run", "path": "peer/runs/ACQ3-SMOKE-F3A/smoke.json", "config": "peer/runs/ACQ3-SMOKE-F3A/train/config.json"},
    "CPU-HYBRID2": {"kind": "run", "path": "runs/ACQ3-CPURESUME-HYBRID2A/cpu_resume.json", "config": "runs/ACQ3-CPURESUME-HYBRID2A/train/config.json"},
    "CPU-FLAT2": {"kind": "run", "path": "peer/runs/ACQ3-CPURESUME-FLAT2A/cpu_resume.json", "config": "peer/runs/ACQ3-CPURESUME-FLAT2A/train/config.json"},
    "POWERCUT-HYBRID": {"kind": "run", "path": "runs/ACQ3-POWERCUT-HYBRID-MID/powercut.json", "config": "runs/ACQ3-POWERCUT-HYBRID-MID/train/config.json"},
    "POWERCUT-LAST": {"kind": "run", "path": "runs/ACQ3-POWERCUT-HYBRIDL-LAST/powercut_last.json", "config": "runs/ACQ3-POWERCUT-HYBRIDL-LAST/train/config.json"},
    "SAMPLER-KEYS": {"kind": "record", "sources_bound": True, "path": "runs/AUDIT-EVIDENCE/sampler_keys.json"},
    "ENDPOINTS": {"kind": "record", "path": "runs/AUDIT-EVIDENCE/endpoints.json"},
    "BRIDGE-ENTRIES": {"kind": "record", "sources_bound": True, "path": "runs/AUDIT-EVIDENCE/bridge_entries.json"},
    "STRICT-W1": {"kind": "peer_run", "path": "runs/AUDIT-EVIDENCE/strict_w1.json"},
    "STRICT-W2": {"kind": "peer_run", "path": "peer/runs/AUDIT-EVIDENCE/strict_w2.json"},
    "RECORDS": {"kind": "record", "path": "runs/AUDIT-EVIDENCE/records.json"},
    "READOUT-A4K": {"kind": "record", "path": "runs/AUDIT-EVIDENCE/readout_check_r10_a4k.json"},
    "READOUT-A0": {"kind": "record", "path": "runs/AUDIT-EVIDENCE/readout_check_r10_a0.json"},
    "READOUT-ALL": {"kind": "record", "path": "runs/AUDIT-EVIDENCE/readout_check_all.json"},
    "STAGE-SMOKE-C1": {"kind": "peer_run", "path": "runs/AUDIT-EVIDENCE/stage_smoke_C1.json"},
    "ARM-COMMANDS-C1": {"kind": "record", "sources_bound": True, "path": "runs/AUDIT-EVIDENCE/arm_commands_C1.json"},
    "STAGE-SMOKE-C2": {"kind": "peer_run", "path": "runs/AUDIT-EVIDENCE/stage_smoke_C2.json"},
    "ARM-COMMANDS-C2": {"kind": "record", "sources_bound": True, "path": "runs/AUDIT-EVIDENCE/arm_commands_C2.json"},
}
# evidence every release of the stage needs, whatever the findings name
STAGE_EVIDENCE = {R10: ["TESTS-WORKER", "TESTS-REPO", "SMOKE-H2", "SMOKE-F3W1", "SMOKE-F3W2", "CPU-HYBRID2", "CPU-FLAT2", "POWERCUT-HYBRID", "POWERCUT-LAST", "BRIDGE-ENTRIES",
                        "STRICT-W1", "STRICT-W2"],
                  READ: ["TESTS-REPO", "READOUT-ALL"],
                  C1: ["STAGE-SMOKE-C1", "ARM-COMMANDS-C1"], C2: ["STAGE-SMOKE-C2", "ARM-COMMANDS-C2"], C3: ["STAGE-SMOKE-C3", "ARM-COMMANDS-C3"],
                  C4: ["STAGE-SMOKE-C4", "ARM-COMMANDS-C4"], C5: ["STAGE-SMOKE-C5", "ARM-COMMANDS-C5"], C6ZF: ["STAGE-SMOKE-C6ZF", "ARM-COMMANDS-C6ZF"],
                  C6ZH: ["STAGE-SMOKE-C6ZH", "ARM-COMMANDS-C6ZH"], HYB: ["ARM-COMMANDS-HYB"], EXT: ["ARM-COMMANDS-EXT"], EXTW: ["ARM-COMMANDS-EXTW"]}
for _st in (C3, C4, C5, C6ZF, C6ZH):
    EVIDENCE[f"STAGE-SMOKE-{_st}"] = {"kind": "peer_run", "path": f"runs/AUDIT-EVIDENCE/stage_smoke_{_st}.json"}
for _st in (C3, C4, C5, C6ZF, C6ZH, HYB, EXT, EXTW):
    EVIDENCE[f"ARM-COMMANDS-{_st}"] = {"kind": "record", "sources_bound": True, "path": f"runs/AUDIT-EVIDENCE/arm_commands_{_st}.json"}
STAGE_EVIDENCE.update({C6ZS: ["STAGE-SMOKE-C6S", "STAGE-SMOKE-C6ZW2", "ARM-COMMANDS-C6ZS"], C5B: ["STAGE-SMOKE-C5B", "ARM-COMMANDS-C5B"], EXT2: ["ARM-COMMANDS-EXT2"]})
for _name in ("C6S", "C6ZW2", "C5B"):
    EVIDENCE[f"STAGE-SMOKE-{_name}"] = {"kind": "peer_run", "path": f"runs/AUDIT-EVIDENCE/stage_smoke_{_name}.json"}
for _st in NIGHT2:
    EVIDENCE[f"ARM-COMMANDS-{_st}"] = {"kind": "record", "sources_bound": True, "path": f"runs/AUDIT-EVIDENCE/arm_commands_{_st}.json"}
# the same evidence seen from worker 2: its own runs are local there, worker 1's arrive under peer/ (peer_sync)
_P = "peer/runs/"
EVIDENCE_BY_WORKER = {"w2": {
    "TESTS-REPO": {"path": "runs/AUDIT-EVIDENCE/tests_repo.json"}, "TESTS-WORKER": {"path": "runs/AUDIT-EVIDENCE/tests_worker.json"},
    "SMOKE-H2": {"path": _P + "ACQ3-SMOKE-H2A/smoke.json", "config": _P + "ACQ3-SMOKE-H2A/train/config.json"},
    "SMOKE-F3W1": {"path": _P + "ACQ3-SMOKE-F3A/smoke.json", "config": _P + "ACQ3-SMOKE-F3A/train/config.json"},
    "SMOKE-F3W2": {"path": "runs/ACQ3-SMOKE-F3A/smoke.json", "config": "runs/ACQ3-SMOKE-F3A/train/config.json"},
    "CPU-HYBRID2": {"path": _P + "ACQ3-CPURESUME-HYBRID2A/cpu_resume.json", "config": _P + "ACQ3-CPURESUME-HYBRID2A/train/config.json"},
    "CPU-FLAT2": {"path": "runs/ACQ3-CPURESUME-FLAT2A/cpu_resume.json", "config": "runs/ACQ3-CPURESUME-FLAT2A/train/config.json"},
    "POWERCUT-HYBRID": {"path": _P + "ACQ3-POWERCUT-HYBRID-MID/powercut.json", "config": _P + "ACQ3-POWERCUT-HYBRID-MID/train/config.json"},
    "POWERCUT-LAST": {"path": _P + "ACQ3-POWERCUT-HYBRIDL-LAST/powercut_last.json", "config": _P + "ACQ3-POWERCUT-HYBRIDL-LAST/train/config.json"},
    "STRICT-W1": {"path": _P + "AUDIT-EVIDENCE/strict_w1.json"}, "STRICT-W2": {"path": "runs/AUDIT-EVIDENCE/strict_w2.json"},
    "SAMPLER-KEYS": {"path": _P + "AUDIT-EVIDENCE/sampler_keys.json"}, "ENDPOINTS": {"path": _P + "AUDIT-EVIDENCE/endpoints.json"},
    "BRIDGE-ENTRIES": {"path": _P + "AUDIT-EVIDENCE/bridge_entries.json"}, "RECORDS": {"path": _P + "AUDIT-EVIDENCE/records.json"},
    "READOUT-ALL": {"path": _P + "AUDIT-EVIDENCE/readout_check_all.json"},
    "ARM-COMMANDS-EXT": {"path": "runs/AUDIT-EVIDENCE/arm_commands_EXT.json"}}}


def _tool():
    import importlib.util
    spec = importlib.util.spec_from_file_location("audit_ledger", TOOL)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


AL_TOOL = _tool()


def main() -> int:
    commit = sys.argv[1] if len(sys.argv) > 1 else json.load(open(HERE / "AUDIT_LEDGER.json"))["final_revision"]["repo_commit"]
    ledger = {"schema": "upb-audit-ledger/1", "subject": "revision-3 acquisition trainer, its preflight, launcher, queue tools and readout tools",
              "sources": {"Neon quick code review": "NEON_QUICK_CODE_REVIEW.md", "Neon implementation audit": "NEON_R3_IMPLEMENTATION_AUDIT.md",
                          "Luna second review": "LUNA_SECOND_REVIEW.md", "Luna operations review": "LUNA_OPS_REVIEW.md", "Neon training review (verified R2 defect)": "../20261210_neon_training_review/RECLASSIFICATION.md",
                          "own discovery": "VERIFICATION.md, ../20261209_r9_recovery/ACQ_READOUT.md"},
              "final_revision": {"sources_digest": DIGEST, "sources_file": "v3/SOURCES.sha256", "repo_commit": commit,
                                 "repo_tree_digest": AL_TOOL.tree_digest(str(HERE.parents[1]), ["scripts/queue_worker.py", "experiments/r9", "tests"])},
              "stages": STAGES, "stage_includes": STAGE_INCLUDES, "stage_evidence": STAGE_EVIDENCE, "evidence_by_worker": EVIDENCE_BY_WORKER, "evidence": EVIDENCE, "findings": F}
    (HERE / "AUDIT_LEDGER.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    rc = subprocess.run([sys.executable, str(TOOL), "check", str(HERE / "AUDIT_LEDGER.json")]).returncode
    subprocess.run([sys.executable, str(TOOL), "render", str(HERE / "AUDIT_LEDGER.json"), str(HERE / "AUDIT_LEDGER.md")], check=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
