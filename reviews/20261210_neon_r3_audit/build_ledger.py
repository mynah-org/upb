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


# ---------------------------------------------------------------------------------------------------------------------
# H. Evening of 2026-12-10: corrections of the open infrastructure findings (queue safeguards v3, NOT deployed), the two
#    independent reviews of them and of trainer revision 4, and the status changes they justify. A status changes ONLY
#    here: `amend` keeps the finding's description and appends to its verification text.
DIGEST4 = "b007b63034cd3b09cbe666633f886e86acf8fd2a4aaa3b8f6ef081ba960e0415"    # sha256 of the deployed v4/SOURCES.sha256 (revision 4)
QS = "tests/test_queue_safeguards_v3.py::"
L3, NR4 = "Luna infrastructure review v3", "Neon revision-4 review"
INFRA = "de78b33, f560073"


def amend(fid, status, note, patch=None, tests=(), mutations=(), evidence=(), blocks=None, revision=None, rationale=None, mitigation=None, auto_verify=None):
    f = next(x for x in F if x["id"] == fid)
    f["status_history"] = f.get("status_history", []) + [f["status"]]
    f["status"] = status
    f["verification"] = (f["verification"] + " | 2026-12-10 evening: " + note).strip(" |")
    if patch:
        f["patch"] = (f["patch"] + ", " + patch).strip(", ")
    f["regression_tests"] += list(tests); f["mutation_tests"] += list(mutations); f["execution_evidence"] += list(evidence)
    if blocks is not None:
        f["blocks"] = list(blocks)
    if rationale:
        f["rationale"] = rationale
    if mitigation:
        f["mitigation"] = mitigation
    if auto_verify is not None:
        f["auto_verify"] = list(auto_verify)
    f.pop("validated_revision", None)
    if status == "VERIFIED":
        f["validated_revision"] = revision or DIGEST


def add4(*a, **k):
    """A finding verified on revision 4 (stages bound to it only)."""
    add(*a, **k)
    if F[-1]["status"] == "VERIFIED":
        F[-1]["validated_revision"] = DIGEST4


amend("LO-01", "VERIFIED", "The worker takes a machine-wide lock file (flock, inherited by the job's processes) before marking an entry RUNNING; the option is mandatory (or waived explicitly) and start_worker.sh passes one absolute path per machine. Two real workers on isolated queues never overlap GPU jobs; without the option they do (the test's own mutation). Residuals of the second review are their own findings (L3-02, L3-03).",
      INFRA, [QS + "test_two_lanes_never_run_two_gpu_jobs_at_once_but_cpu_jobs_run_beside_them", QS + "test_without_the_gpu_lock_option_two_lanes_overlap", QS + "test_launcher_passes_the_machine_gpu_lock_and_the_worker_refuses_to_start_without_a_choice"], evidence=["TESTS-REPO"])
amend("LO-02", "VERIFIED", "An entry re-opened by the reconciliation that carried a serial-gate release goes back to HELD behind that gate, marker removed.", INFRA,
      [QS + "test_an_entry_released_by_a_serial_gate_is_reopened_behind_the_gate"], evidence=["TESTS-REPO"])
amend("LO-04", "VERIFIED", "admission() requires every dependency to be final AND accepted; the PENDING, RUNNING and HELD cases are each tested with the dependent listed first.", INFRA,
      [QS + "test_a_waiting_status_in_the_allow_list_does_not_admit"], evidence=["TESTS-REPO"])
amend("LO-05", "VERIFIED", "qdryrun.py plays every outcome the worker can produce and computes `may_start`, an over-approximation of what any combination of outcomes can start; an exhaustive test plays every combination through the worker's own functions on small queues and requires inclusion.", INFRA,
      [QS + "test_dry_run_simulates_every_outcome_and_requires_transitions", QS + "test_may_start_contains_every_entry_any_combination_of_outcomes_can_start"], evidence=["TESTS-REPO"])
amend("LO-06", "VERIFIED", "`requires` transitions (artifact states by outcome and expect spec, pins, missing producers as hard blocks) are followed by the dry run.", INFRA,
      [QS + "test_dry_run_simulates_every_outcome_and_requires_transitions", QS + "test_may_start_contains_every_entry_any_combination_of_outcomes_can_start"], evidence=["TESTS-REPO"])
amend("LO-07", "VERIFIED", "qrecover.py refuses while a job of the lane lives (job lock, process group of the last job) and needs positive evidence that a RUNNING entry's job is dead (reboot after its start, dead group of that entry, attempt never created) or a recorded statement; a real job that outlived its killed worker kept the GPU lock, was not duplicated, and was recovered after it ended. Lane y of worker 2: resolved with qstale.py (OWN-15).", INFRA,
      [QS + "test_a_job_that_outlives_its_worker_keeps_the_gpu_and_cannot_be_duplicated", QS + "test_a_worker_never_steps_over_a_running_lease_and_names_the_attempt_before_the_process"], evidence=["TESTS-REPO"])
amend("LO-10", "VERIFIED", "Decided: the queue path RESUMES. qrecover.py leaves a revision-3 training in place when its last checkpoint matches its index and the pinned launcher continues from it. Executed end to end on the CPU with a real worker, launcher and trainer and simulated power cuts (cut after checkpoint 3; cut twice; cut before any checkpoint; checkpoint corrupted after the cut): every recovered run ended PASS through the queue with its dependent entry after it, bit-identical to the straight reference. Not covered: see LO-21.", INFRA,
      [QS + "test_recovery_of_the_revision3_trainer_keeps_a_verified_checkpoint_and_moves_a_bad_one_aside"], evidence=["QUEUE-POWERCUT", "TESTS-REPO"])
amend("LO-11", "DEFERRED", "The launcher itself is unchanged (pinned). Under the queue the checkpoint is verified against its index by qrecover.py before the entry is re-queued, and a mismatch moves the output aside (end-to-end scenario CORRUPT). The second review notes this is self-consistency of index and file (L3-07).",
      rationale="The launcher is part of the pinned revisions 3 and 4; the trainer refuses a checkpoint of another parent / other options / a later step, and a torn file fails to load.",
      mitigation="Queue-level digest check before every recovery (qrecover.py); direct launcher restarts remain a manual operation.")
amend("LO-15", "VERIFIED", "qretry.py keeps the whole previous outcome in the history (result digest, artifact state, kill, verification, preflight fields).", INFRA,
      [QS + "test_queue_editors_lock_the_resolved_path"], evidence=["TESTS-REPO"])
amend("LO-16", "VERIFIED", "Every queue editor, the recovery tools and the worker resolve the queue path before locking, reading and writing (directory and final symlinks).", INFRA,
      [QS + "test_queue_editors_lock_the_resolved_path", QS + "test_the_queue_is_read_and_written_through_a_final_symlink"], evidence=["TESTS-REPO"])
amend("LO-17", "VERIFIED", "Malformed items (not an object, no id, no status, duplicate id) are quarantined by the worker, never run, counted in the heartbeat; a legacy FAILED entry without taxonomy stays a definitive failure (tested as intended). The other tools: L3-13.", INFRA,
      [QS + "test_malformed_entries_never_run_and_never_crash"], evidence=["TESTS-REPO"])
amend("LO-19", "VERIFIED", "serial_gate.py uses the worker's default allow-list (equality tested on the two sources).", INFRA,
      [SG + "test_without_an_allow_list_the_gate_uses_the_workers_default"], evidence=["TESTS-REPO"])
amend("LO-20", "VERIFIED", "power_recover.sh starts a lane only when its recovery returned 0 (recovered) or 3 (worker alive) and logs an alert otherwise. Its test needs the flock command: skipped on the development machine, executed on the Linux worker on the same tree digest (evidence TESTS-LINUX).", INFRA,
      [QS + "test_power_recover_does_not_start_a_lane_whose_recovery_failed"], evidence=["TESTS-LINUX"])
amend("LO-21", "CONFIRMED", "Narrowed: two recoveries on one directory (TWICE) and a checkpoint that no longer matches its index (CORRUPT) are now executed end to end, and a write cut before its rename is covered at unit level. Still not executed: a kill during the checkpoint write or rename itself, a partial queue write, lock files across a real boot (L3-19).")
amend("NA-I12a", "VERIFIED", "serial_gate.py holds a singleton lock per ORDER file; a second instance exits 3. The ordering of workers and gate after a reboot is L3-08 (the gate is not part of a v3 deployment: the machine GPU lock gives the exclusion).", INFRA,
      [SG + "test_a_second_gate_on_the_same_order_file_refuses"], evidence=["TESTS-REPO"])
amend("NA-I12d", "REJECTED", "Read again: auto_retry.sh takes a non-blocking flock on its own lock file in its first lines and exits when another instance holds it, since its first commit (dd36f89).",
      rationale="The guard the finding asks for exists in the script itself; power_recover.sh can start it any number of times.")
amend("OWN-15", "VERIFIED", "Examined on worker 2: the lane's worker ended on 2026-12-09, no worker session, no living process, no result file. The entry (an RNG audit of the revision-2 trainer) was put on HOLD with qstale.py (reason recorded, queue file copied beside it first); the dry run of the lane shows nothing can start, and what releasing the hold would start.", INFRA,
      [QS + "test_recovery_of_the_revision3_trainer_keeps_a_verified_checkpoint_and_moves_a_bad_one_aside", QS + "test_dry_run_reports_what_releasing_an_obsolete_hold_could_start"], evidence=["TESTS-REPO"])
amend("OWN-29", "VERIFIED", "Tested; the second review's points on the authorisation file are L3-17 / L3-18.", tests=[QS + "test_budget_counts_interrupted_attempts_and_rejects_a_senseless_authorisation"], evidence=["TESTS-REPO"])
amend("NA-I03", "VERIFIED", "Corrected in trainer revision 4 (v4/ beside the pinned revision 3): the margin pass takes the same history noise as the main pass, ONE draw shared by the true and the twin text, inputs only, nothing drawn when the option is off. Independent review (Neon) of the change: its findings are NR4-01..07. Evidence on revision 4: tests and mutations on the worker; with the option off a revision-4 run is bit-identical to a revision-3 run (CPU); stop / resume and rerun bit-identical with the option on (CPU), with the measured noise level on the margin pass logged on every step. The GPU resume smoke and the stage smoke of revision 4 are required evidence of stage C4_DONOR.",
      "4abaddd, 204758a", [T3 + "test_contrast_history_noise_is_one_shared_draw_on_inputs_only_and_only_in_training", T3 + "test_contrast_without_history_noise_draws_exactly_what_revision3_drew"],
      ["mutation:contrast_history_noise_ignored", "mutation:contrast_history_noise_per_text", "mutation:contrast_history_noise_on_targets", "mutation:contrast_history_noise_on_padding",
       "mutation:contrast_history_noise_wrong_level_reported", "mutation:contrast_history_noise_in_eval", "mutation:contrast_history_noise_draws_when_off"],
      ["R4-EQUIVALENCE", "CPU-RESUME-R4"], revision=DIGEST4)

add("OWN-31", OWN, "second-seed readout 17:00 (regression of the LO-03 correction)", "HIGH", "readout", "readout_check.py (version 2) assumed one token inventory for every model; the Kabyle scorer writes no token record for a generated file it cannot align, so a VALID evaluation of a model with such files was refused (both evaluations of the second-seed control), and the morning tables would have listed its pairs as invalid.",
    "VERIFIED", [READ], "Found on the first real evaluation with alignment abstentions. Identity is now: the same file records as the reference; identical token counts on the files both scorings aligned; no token for a file not marked scored; no scored file the reference cannot check; never its own reference. All four second-seed evaluations and the earlier ones pass; the files not scored are reported per evaluation.",
    "de78b33, f560073", [OT + "test_token_identity_accounts_for_files_the_scorer_abstained_on", OT + "test_token_identity_counts_tokens_and_refuses_what_it_cannot_check"], [], ["TESTS-REPO"], regression_of=["LO-03"])
add("OWN-32", OWN, "second-seed readout 17:00", "MEDIUM", "readout", "Survivorship in every Kabyle recall / false-alarm rate: tokens of generated files the scorer cannot align are in no rate, so a model whose worst outputs cannot be aligned is read on its surviving sentences (second-seed control: 11 of 200 files raw, 6 EMA; the donor arms and seed 1: none).",
    "CONFIRMED", [], "Counted on the real exports. Not corrected in any number: the rates are what the scorer could measure. readout_check.py and xz_table.py now print the files not scored beside every system.",
    mitigation="Read every rate with its count of unscored files; paired differences use common sentences. An abstention policy (e.g. an evaluation with more than N unscored files is INCONCLUSIVE for recall) would be a new acceptance criterion: proposed to the owner, not applied.")
add("OWN-33", OWN, "second-seed readout 17:05", "MEDIUM", "documentation", "The bridge record read '30 -> 5 frame caps of 551 with the corrected trainer' as an improvement of the correction. It compared one seed of each trainer.",
    "CONFIRMED", [], "The second seed has 36 of 551 caps in the donor arm and 29 in its replay-only control (seed 1: 5 and 2): the cap level depends on the seed of the continuation, with or without the donor. The claim is withdrawn in ACQ_READOUT.md (17:05); the earlier text is kept.",
    mitigation="Caps are read per seed against the control of the same seed; stage EXTW (trimmed parent) and the third seed give more runs.")

add("OWN-34", OWN, "pre-disconnect verification 18:15", "HIGH", "queue / ops", "On worker 2 (worker safeguards v1: no dependency propagation) the stages of the second part waited for 'the previous stage's gate, whatever its outcome': a stage whose smoke failed would leave its gate PENDING for ever and strand every later stage, the reuse panels and the morning tables. (Worker 1, safeguards v2, blocks such a gate, and BLOCKED is an accepted outcome there.)",
    "VERIFIED", [], "Found while checking that a failed gate cannot strand unrelated work. The three order-only dependencies between stages were removed from the PENDING entries on worker 2 with ops/qundepend.py (previous value kept in the entries, queue file copied first): the list order alone sequences the stages. Dependencies inside a stage (smoke -> gate -> training -> evaluation) are untouched. Checked on the live queue: every later stage is admissible independently of the earlier ones.",
    "cc0ecc7", [QS + "test_order_only_dependencies_can_be_dropped_and_nothing_else"], [], ["TESTS-REPO"])
amend("OWN-32", "CONFIRMED", "Owner instruction 18:10: every phonetic readout now reports alignment coverage (scored / expected tokens, expected = positions scored on the real recordings), the paired difference on common scored sentences, and the range of the difference over ALL expected tokens with every missing token counted against / for the system (xz_table.py; the morning tables run it for every arm / control pair). Second seed: q of the donor arm over its control +.53 on common sentences, +.49 .. +.54 over all tokens: robust to the unscored files.",
      tests=["tests/test_xz_table.py::test_coverage_and_conservative_bounds_count_every_missing_token_against_the_system"])

add("OWN-35", OWN, "revision-4 validation 18:50", "MEDIUM", "check", "The CPU validation script of revision 4 waited for 'no process named v4/run_audit_evidence.sh' while the shell that had started it carried that name on its own command line: it waited for itself for 90 minutes and nothing ran.",
    "VERIFIED", [], "Seen in the process list (the validation's first run directory never appeared). The two processes were stopped by exact PID, the wait removed, the validation restarted; a later chain waits on one exact PID. No result was produced by the stuck attempt (its log is kept).",
    "none: scratch harness on the worker (staging_v4/validate_v4.sh, copy kept)", [], [], ["R4-EQUIVALENCE"])
add("OWN-36", OWN, "revision-4 validation 19:05", "MEDIUM", "check", "The first equivalence verdict of revision 4 required payload_compare's `identical` flag, which is false for ANY telemetry difference; revision 4 adds one telemetry field by design (the measured margin noise level), so the verdict FAILED although checkpoints, evaluation records and every other telemetry field were bit-identical.",
    "VERIFIED", [C4D], "The failed verdict is kept (r4_equivalence_HYB2.attempt1_FAILED_verdict_criterion.json). The criterion was wrong, not the runs: revision_equivalence.py requires bit-identical checkpoints (steps 3 and 6) and evaluation records, and telemetry equal apart from fields DECLARED as new, absent from the earlier revision and at their neutral value on every line of the later one; any other difference fails. Recomputed on the same two runs: COMPLETE.",
    "2f7cd76", [OT + "test_revision_equivalence_states_the_declared_difference_and_nothing_else"], [], ["TESTS-REPO", "R4-EQUIVALENCE"])
F[-1]["validated_revision"] = DIGEST4

# Neon's review of revision 4 (NEON_R4_REVIEW.md)
add4("NR4-01", NR4, "finding 1 (BLOCKER)", "BLOCKER", "check", "The test of 'nothing drawn when the option is off' compared the function with itself; the mutation that draws when off survived.",
     "VERIFIED", [C4D], "Confirmed by the worker's own mutation run (NOT_DETECTED). The reference is now the list of revision 3's draws replayed in the test, in training and evaluation mode.", "204758a",
     [T3 + "test_contrast_without_history_noise_draws_exactly_what_revision3_drew"], ["mutation:contrast_history_noise_draws_when_off"])
add4("NR4-02", NR4, "finding 2 (BLOCKER)", "BLOCKER", "check", "The noise test looked at a loss that changes anyway (the extra draw shifts every later draw) and at a level computed from the draw, not from what the backbone gets; the 'ignored' mutation survived.",
     "VERIFIED", [C4D], "Confirmed (NOT_DETECTED). The test now records the history tensor both texts receive: equal, valid frames noised at the reported level, padding untouched, clean when off or in evaluation mode; the level is measured on (history - clean history).", "204758a",
     [T3 + "test_contrast_history_noise_is_one_shared_draw_on_inputs_only_and_only_in_training"], ["mutation:contrast_history_noise_ignored", "mutation:contrast_history_noise_wrong_level_reported", "mutation:contrast_history_noise_on_padding"])
add4("NR4-03", NR4, "finding 3 (BLOCKER)", "BLOCKER", "check", "The per-text mutation drew inside the shared backbone draws, so both texts still got the same noise: it tested nothing.",
     "VERIFIED", [C4D], "Confirmed (NOT_DETECTED). The mutation now gives the twin another history outside the shared draws.", "204758a",
     [T3 + "test_contrast_history_noise_is_one_shared_draw_on_inputs_only_and_only_in_training"], ["mutation:contrast_history_noise_per_text"])
add4("NR4-04", NR4, "finding 4 (HIGH)", "HIGH", "check", "The CPU validation script could end 0 on a failure, did not show that the option reaches the margin pass end to end, compared only the last checkpoint, and nothing covered the CUDA generator.",
     "VERIFIED", [C4D], "Accepted. The script exits non-zero on any failed part, verifies both deployed revisions, compares checkpoints 3 and 6, requires the measured margin noise level on every step of the three resume runs. The CUDA path is the revision-4 GPU resume smoke (history noise and margin on) and the stage smoke (measured level on the real model): required evidence of the stage.", "204758a",
     [], [], ["R4-EQUIVALENCE", "CPU-RESUME-R4"])
add4("NR4-05", NR4, "finding 5 (MEDIUM)", "MEDIUM", "trainer", "Revisions 3 and 4 take the same options with another meaning (history noise + margin): a revision-3 checkpoint resumed under revision 4 would change the objective mid-run; a negative history noise was accepted.",
     "VERIFIED", [C4D], "Accepted. The configuration records the margin's history regime; a run with both options refuses to continue a checkpoint without that record; negative values are refused.", "204758a",
     [T3 + "test_resume_across_revisions_is_refused_when_the_margin_history_would_change"])
add4("NR4-06", NR4, "finding 6 (MEDIUM)", "MEDIUM", "check", "No test of padding frames or of a frame fraction with the margin noise.",
     "VERIFIED", [C4D], "Accepted: both are in the test (padding frames exactly untouched; frame fraction 0.25 with clean targets).", "204758a",
     [T3 + "test_contrast_history_noise_is_one_shared_draw_on_inputs_only_and_only_in_training"], ["mutation:contrast_history_noise_on_padding", "mutation:contrast_history_noise_on_targets"])
add("NR4-07", NR4, "finding 7 (LOW)", "LOW", "telemetry", "The measured level would be NaN on a batch without valid frames; the main pass logs no such level.",
    "PATCHED", [], "Guarded (0.0 on an empty mask). No test builds an empty batch; the main pass's level is not logged (unchanged objective code of revision 3).", "204758a")

add("OWN-37", OWN, "revision-5 validation 20:05", "MEDIUM", "check", "The first verdict of the revision-5 validation FAILED on its own criterion, as the revision-4 one had (OWN-36): the stored configuration lists every option, so revision 5 carries one key more (the new option, False), which payload_compare reports as a configuration difference. Also, the first worker run of the revision-5 mutations left one mutation undetected (padding index of the grown table).",
    "VERIFIED", [C6ZA], "Both failed results are kept (r5_validation_HYB2.attempt1_FAILED_verdict_criterion.json, tests_worker_v5.attempt2_one_mutation_survived.json). The verdict was recomputed on the same finished runs ignoring ONLY the sources and the one declared key, which must be absent from the revision-4 run and False in the revision-5 run: the four comparisons (feature parent and atomic parent, steps 3 and 6) are identical. The test now asserts the padding index of the grown table; all 28 mutations are detected.",
    "91c665b; scratch harness kept in validation_scripts/", [T3 + "test_atomic_extension_edges_found_by_the_independent_review"], ["mutation:atomic_padding_row_trained"], ["R5-VALIDATION"])
F[-1]["validated_revision"] = "473ee7de3339333123d818a6fdaf9f694868540ad01028680b4a8adc5edfb5d0"

add("OWN-38", OWN, "pre-disconnect verification 20:10", "HIGH", "queue / ops", "Disk, not budget, bounds the night on worker 1: every arm wrote 13 GB (checkpoints at steps 0, 500 and 1000) and every smoke case about 4.7 GB; with 238 GB free and the launcher's 125 GB reserve the queued work (about 270 GB) would have been refused by the free-space check from the middle of the night on. The coverage calculation counted hours only.",
    "PATCHED", [], "Measured on the finished arms (du). Nothing was deleted. The trainings that had not started (16 entries on worker 1, 6 on worker 2; three of them superseded HELD entries that will never run) now keep only their final checkpoint and write no step-0 checkpoint (ops/qsave_final_only.py: previous commands kept in the entries, queue files copied first; run with / without the initial save compared bit for bit earlier, ledger NA-D07). Projection on worker 1 after the change: the revision-3 stages need about 115 GB against 113 GB usable above the reserve (borderline: the last stage may be refused), the revision-4 and revision-5 stages do not fit without freed space. Freeing or moving finished artifacts (CPU validation runs, smoke run directories, intermediate checkpoints of evaluated arms: about 170 GB on worker 1) needs the owner's decision.",
    "see the commit of qsave_final_only.py", [QS + "test_final_checkpoint_only_touches_unstarted_trainings_and_nothing_else_in_them"], [], ["TESTS-REPO"])

amend("OWN-38", "PATCHED", "Owner GO 20:25 for categories A (completed smoke tests) and B (completed CPU validation runs), not C (scientific checkpoints, kept, intermediate ones included). Executed on worker 1 at 20:28 with ops/prune_validation_artifacts.py: manifest written first (summaries/cleanup_20261210/prune_manifest_w1.json: 86 checkpoint payload files of 47 revision-3+ validation runs, 187.1 GB, each with its sha256 and reason); no RUNNING / PENDING / HELD entry of any queue and no ledger evidence named a selected file or read a checkpoint of a selected run; configuration, telemetry, results, logs, source hashes, checkpoint index files and every verdict stay; the earlier campaign's smoke runs, every scientific run, parents, datasets and listening packs were not matched. Free space 226 -> 401 GB; the pinned sources and the stage gates are unchanged after it. Worker 2 was not cleaned (about 80 GB above its reserve). Retention from now on: a stage smoke whose verdict PASSED removes its 2-step checkpoint copies itself (index with sha256 kept, a line in RETENTION.txt); a failed smoke keeps everything.",
      "see the commits of prune_validation_artifacts.py and of the stage-smoke retention", [QS + "test_pruning_removes_only_checkpoint_files_of_finished_validation_runs_and_refuses_anything_in_use"])

# Neon's review of revision 5 (NEON_R5_REVIEW.md): atomic vocabulary extension
DIGEST5_ = "473ee7de3339333123d818a6fdaf9f694868540ad01028680b4a8adc5edfb5d0"
NR5 = "Neon revision-5 review"


def add5(*a, **k):
    add(*a, **k)
    if F[-1]["status"] == "VERIFIED":
        F[-1]["validated_revision"] = DIGEST5_


R5C = "23881f7"
add5("NR5-01", NR5, "finding 1 (BLOCKER)", "BLOCKER", "trainer", "A run that extended the atomic vocabulary could be resumed WITHOUT the option: the student loads the grown vocabulary, the anchor teacher keeps the parent's (other ids), and the configuration loses the record of the rows.",
     "VERIFIED", [C6ZA], "True (read). The option must be given exactly when the run being continued extended the vocabulary; teacher and student vocabularies are compared in every atomic run.", R5C,
     [T3 + "test_atomic_extension_is_checked_before_training_and_on_resume"], ["mutation:atomic_resume_flag_not_required"])
add5("NR5-02", NR5, "finding 2 (HIGH)", "HIGH", "trainer", "The resume check with the option compared the checkpoint's record with the checkpoint's own vocabulary and never looked at the donor segments or the exclusions of the command.",
     "VERIFIED", [C6ZA], "True. Every donor segment used must have a row, no excluded segment may have one, the recorded rows must be donor segments of this command (a pure function, tested; the locked options already refused changed row caps / exclusions).", R5C,
     [T3 + "test_atomic_extension_is_checked_before_training_and_on_resume"], ["mutation:atomic_held_out_row_accepted", "mutation:atomic_missing_row_accepted", "mutation:atomic_resume_rows_not_compared"])
add5("NR5-03", NR5, "finding 3 (HIGH)", "HIGH", "trainer", "add_segments given a STRESSED key whose base is known would create a row copied from <unk> while the segment used its base row before: the parity claim would be false.",
     "VERIFIED", [C6ZA], "True for a direct call (the trainer passes stress-free keys). Stressed keys are refused.", R5C,
     [T3 + "test_atomic_extension_edges_found_by_the_independent_review"], ["mutation:atomic_stressed_key_accepted"])
add("NR5-04", NR5, "finding 4 (HIGH)", "HIGH", "readout", "The <unk> row, which is what the held-out segment IS in the atomic control, is trained on donor rows by unk_dropout (1 %), also inside the margin pass (where an emphatic dropped to <unk> is pushed away from its plain twin): the floor is not frozen and can drift towards the emphatics.",
    "CONFIRMED", [], "True by construction (the dropout is the parent's recipe, shared between true and twin text). Not changed in the trainer: the atomic arms keep the parent's recipe, matched to the other encoders. Stated in the plan before any result.",
    mitigation="Reading rule (OVERNIGHT_PLAN third addendum): the atomic held-out result is read with the drift of the <unk> row against the parent's (norm and cosine, from the checkpoints) and with the count of evaluation tokens that are <unk> without being the held-out segment; an ablation with unk_dropout 0 in both atomic arms is prepared as a morning decision if the atomic arm shows a held-out gain.")
add5("NR5-05", NR5, "finding 5 (MEDIUM)", "MEDIUM", "trainer", "The grown embedding was created with a random initialisation (drawn from the run's random stream, then overwritten) and lost a frozen state.",
     "VERIFIED", [C6ZA], "True. The weight is built from the old tensors; no random number is drawn; requires_grad is kept.", R5C,
     [T3 + "test_atomic_extension_edges_found_by_the_independent_review"], ["mutation:atomic_random_init_drawn"])
add5("NR5-06", NR5, "finding 6 (MEDIUM)", "MEDIUM", "check", "validate_v5.sh dropped its last return code (slice off by one), its 'rows moved' check could pass with untrained rows, the atomic code path with the option off was not compared, EMA and parent facts were not read.",
     "VERIFIED", [C6ZA], "True. Eight return codes are read; the option-off equivalence is also run on the atomic parent; the checkpoint is checked for: padding row zero, new rows distinct from each other, EMA embedding of the grown size, the parent's vocabulary as a prefix, added rows unknown to the parent.", R5C,
     [], [], ["R5-VALIDATION"])
add("NR5-07", NR5, "finding 7 (MEDIUM)", "MEDIUM", "readout", "Geminate variants are separate atomic rows (a seen consonant met only as singleton in training is <unk> as a geminate at evaluation); the donor keys come from the rows before the audio cache filter; twin targets absent from parent and donor stay <unk>.",
    "CONFIRMED", [], "True; the same holds for the parent's own vocabulary (length marks are part of its keys). Not changed.",
    mitigation="The evaluator already counts unknown atomic segments per generated sentence: the readout reports how many <unk> tokens are NOT the held-out segment (they share its row). The twin targets of the campaign's pairs are plain consonants of the parent's languages.")
add("NR5-08", NR5, "finding 8 (MEDIUM)", "MEDIUM", "trainer", "Integration points outside the diff could be wrong: EMA built before the extension, packs cached before it, the anchor pulling new rows back to <unk> on donor rows.",
    "REJECTED", [], "Read in acquire3.py: the extension runs right after the language is added, before the audio cache, the packs, the optimiser and the EMA are built (EMA from the grown parameters; the validation reads the EMA embedding's size from the checkpoint); the anchor is computed on replay rows only, and the atomic stage runs without anchor.",
    rationale="None of the three applies to the code as written; the EMA size is nevertheless checked by the validation (NR5-06).")
add5("NR5-09", NR5, "finding 9 (MEDIUM)", "MEDIUM", "check", "The tests and mutations missed: padding row in a padded batch, key order, duplicates, the shuffled arm, a vocabulary list shared with the parent, and every trainer-side check.",
     "VERIFIED", [C6ZA], "True. Each has a test and a mutation now (ten encoder mutations, four trainer mutations). Device / dtype other than CPU float32 is not unit-tested: the stage smoke runs the extension on the GPU.", R5C,
     [T3 + "test_atomic_extension_edges_found_by_the_independent_review", T3 + "test_atomic_extension_is_checked_before_training_and_on_resume"],
     ["mutation:atomic_padding_row_trained", "mutation:atomic_sorted_order", "mutation:atomic_shared_vocab_edited", "mutation:atomic_extension_on_any_arm"])
add5("NR5-10", NR5, "finding 10 (LOW)", "LOW", "trainer", "Bookkeeping edges: vocabulary list edited in place, empty keys, docstring of the key function.",
     "VERIFIED", [C6ZA], "Corrected with NR5-03 / NR5-09.", R5C, [T3 + "test_atomic_extension_edges_found_by_the_independent_review"], ["mutation:atomic_shared_vocab_edited"])
amend("OWN-28", "VERIFIED", "Corrected in trainer revision 5 (v5/ beside revisions 3 and 4): UPBEncoder.add_segments and --atomic-add-donor-segments. Each donor segment used gets a row copied from <unk> (the encoder's output is bit-identical right after the extension); the excluded segment stays <unk>. Independent review: NR5-01..10. Evidence on revision 5: tests and mutations on the worker; option off bit-identical to revision 4 on a feature parent and on the atomic parent; option on: stop / resume and rerun bit-identical, vocabulary facts read from the checkpoint. The stage smoke on the GPU is required evidence of stage C6ZA.",
      "ca407b5, 23881f7", [T3 + "test_atomic_extension_keeps_the_parent_function_and_separates_seen_from_held_out", T3 + "test_atomic_extension_survives_a_checkpoint_and_is_refused_on_other_encoders"],
      ["mutation:atomic_new_rows_not_unk", "mutation:atomic_old_rows_lost", "mutation:atomic_ids_shifted", "mutation:atomic_vocab_not_recorded"], ["R5-VALIDATION"], revision=DIGEST5_)

# Luna's review of queue safeguards v3 (LUNA_INFRA_V3_REVIEW.md): verdict 'do not deploy as supplied'
add("L3-01", L3, "finding 1 (BLOCKER)", "BLOCKER", "queue / ops", "No production launcher passed --gpu-lock: two v3 workers would only have taken per-lane locks.",
    "VERIFIED", [W2], "True. The option is mandatory (or waived explicitly), start_worker.sh passes one absolute path per machine, the heartbeat records it.", "f560073",
    [QS + "test_launcher_passes_the_machine_gpu_lock_and_the_worker_refuses_to_start_without_a_choice"], [], ["TESTS-REPO"])
add("L3-02", L3, "finding 2 (BLOCKER)", "BLOCKER", "queue / ops", "A rolling deployment is unsafe: an old worker on another lane does not take the machine lock; an entry declared CPU-only can run a GPU command.",
    "CONFIRMED", [W2], "True by construction. Not a code defect: a deployment must stop every worker of the machine first and start all lanes on v3 (no lane-by-lane upgrade). The dry run lists the entries declared CPU-only for inspection. The stop-the-world procedure is written as a DRAFT (W2_DEPLOY_RUNBOOK.md); it is not reviewed independently and not authorised: the deployment stays blocked.")
add("L3-03", L3, "finding 3 (BLOCKER)", "BLOCKER", "queue / ops", "Inherited lock descriptors are not process lifetime: a child started with closed descriptors, a detached or setsid process can drop the lock while it runs, or keep it for ever after escaping the group kill.",
    "PATCHED", [W2], "True in general. Owner GO 19:00: per-job supervision by control group. With --job-scope systemd every command of an entry runs in its own systemd user scope: a timeout kills the whole group, processes left at exit are killed and recorded, no GPU entry starts while a GPU scope of the machine is active, the recovery tools read the lane's scopes. Executed on a Linux worker with real processes that leave their session, group and descriptors (killed on timeout; killed and reported at exit; GPU held through the group while the descriptor lock is free; the same case WITHOUT supervision starts a second job, the test's own mutation). PATCHED, not VERIFIED: the second-round independent review of this change is pending and lingering is not enabled on the workers (a deployment precondition).",
    "1b76745", [QS + "test_a_process_that_escapes_session_group_and_descriptors_is_still_killed_and_reported", QS + "test_a_job_that_dropped_its_lock_descriptors_still_holds_the_gpu_through_its_control_group", QS + "test_the_worker_refuses_supervision_it_cannot_provide"], [], ["TESTS-LINUX"])
add("L3-04", L3, "finding 4 (HIGH)", "HIGH", "queue / ops", "RUNNING is saved before the process exists; a worker restart did not recover it and later entries could run past it.",
    "VERIFIED", [W2], "True. A worker admits nothing while its own queue holds a RUNNING entry; start_worker.sh runs qrecover.py before every worker start; the attempt id is recorded at dispatch, so an attempt that never created its directory is recovered on that evidence.", "f560073",
    [QS + "test_a_worker_never_steps_over_a_running_lease_and_names_the_attempt_before_the_process"], [], ["TESTS-REPO"])
add("L3-05", L3, "finding 5 (HIGH)", "HIGH", "queue / ops", "The liveness check failed open: without a heartbeat a surviving job of an older worker looked dead and would be duplicated.",
    "VERIFIED", [W2], "True. Recovery now needs positive evidence of death per entry (reboot after its start, the dead process group of THAT entry, an attempt that never started) or a recorded operator statement; the last job's identity is kept apart from the heartbeat a restarted worker overwrites.", "f560073",
    [QS + "test_recovery_of_the_revision3_trainer_keeps_a_verified_checkpoint_and_moves_a_bad_one_aside", QS + "test_a_worker_never_steps_over_a_running_lease_and_names_the_attempt_before_the_process"], [], ["TESTS-REPO"])
add("L3-06", L3, "finding 6 (HIGH)", "HIGH", "queue / ops", "A result written under the default {run_dir} path was invisible to recovery (the queue held the template); a same-second retry could reuse an attempt directory.",
    "VERIFIED", [W2], "True. The resolved result path and a unique attempt id are stored at dispatch and read by qrecover.py; an attempt directory is never reused.", "f560073",
    [QS + "test_a_worker_never_steps_over_a_running_lease_and_names_the_attempt_before_the_process"], [], ["TESTS-REPO"])
add("L3-07", L3, "finding 7 (HIGH)", "HIGH", "trainer launcher", "The checkpoint check before a recovery is self-consistency of file and index, and the launcher does not re-check it before loading.",
    "DEFERRED", [], "Partly true. Not self-evident from the review: the trainer refuses to resume a checkpoint of another parent, other options or a step beyond the run (acquire3 resume validation), and a torn file does not load.",
    rationale="A trainer-written manifest re-validated by the launcher changes the pinned launcher and trainer: a new revision with its own validation, not justified for one night.", mitigation="Queue-level digest check (LO-11); resume validation in the trainer; nothing writes into a run directory between recovery and launch.", overlaps=["LO-11"])
add("L3-08", L3, "finding 8 (HIGH)", "HIGH", "queue / ops", "power_recover.sh starts the workers and never the serial gate: after a reboot ordinary PENDING entries can start before a gated one.",
    "DEFERRED", [], "True for a machine that still used the serial gate.", rationale="Under safeguards v3 the exclusion is the machine GPU lock; the serial gate only ordered lanes and is not part of a v3 deployment. Until then each machine runs ONE active campaign lane (list order).",
    mitigation="No SERIAL hold in any campaign entry since 2026-12-10; the dry run lists held entries and what releasing them would start.", overlaps=["NA-I12a"])
add("L3-09", L3, "finding 9 (HIGH)", "HIGH", "queue / ops", "The serial gate releases an entry whose dependency is still waiting (possible deadlock between ordered entries), ignores `requires`, and scans the queues without a lock.",
    "DEFERRED", [], "True (read).", rationale="Same as L3-08: the gate is retired by the machine GPU lock and is not corrected further.", mitigation="Not used by any current entry; a v3 deployment procedure must not start it.", overlaps=["LO-01", "NQ-F10b"])
add("L3-10", L3, "finding 10 (HIGH)", "HIGH", "queue / ops", "qretry.py retried verdicts and definitive blocks (FAIL, INCONCLUSIVE, a failed preflight or gate).",
    "VERIFIED", [W2], "True. Only technical failures are retried; anything else needs a recorded override.", "f560073", [QS + "test_retry_is_for_technical_failures_only"], [], ["TESTS-REPO"])
add("L3-11", L3, "finding 11 (HIGH)", "HIGH", "queue / ops", "The idempotent replay of qrelease could release a freshly held, edited entry under an old gate.",
    "REJECTED", [], "Read against the code: the replay branch applies only to an entry that is NOT held (it reports it as already released and changes nothing). An entry held again with this stage's reason is released by the normal path, i.e. only against a gate file computed on the current ledger, which the gate job recomputes before calling the tool.",
    rationale="No release happens in the replay branch. The preflight string check is a guard against mistakes of a trusted operator, not an authentication.")
add("L3-12", L3, "finding 12 (MEDIUM)", "MEDIUM", "queue / ops", "The retry history is still not a complete attempt record (command, host, provenance).",
    "DEFERRED", [], "True.", rationale="The history carries the attempt's run id; the attempt's provenance.json and the registry hold the rest.", mitigation="Run directories and the registry are never deleted.", overlaps=["LO-15"])
add("L3-13", L3, "finding 13 (MEDIUM)", "MEDIUM", "queue / ops", "Malformed-entry handling stops at the worker: the other tools raise on a non-object or id-less item; the heartbeat did not carry the count.",
    "VERIFIED", [W2], "True. qrecover / qstale / qretry / qrelease / qhold / qtimeout / qenv work around malformed items without touching them, qadd refuses to add one, the heartbeat carries the count. The serial gate is not corrected (not part of a v3 deployment, L3-08).", "f560073, e771481",
    [QS + "test_queue_editors_work_around_malformed_items_and_never_add_one", QS + "test_malformed_entries_never_run_and_never_crash"], [], ["TESTS-REPO"])
add("L3-14", L3, "finding 14 (MEDIUM)", "MEDIUM", "queue / ops", "The worker resolved the queue path for the lock only: through a final symlink it locked one file and replaced another.",
    "VERIFIED", [W2], "True. The path is resolved once for locks, reads and writes.", "f560073", [QS + "test_the_queue_is_read_and_written_through_a_final_symlink"], [], ["TESTS-REPO"])
add("L3-15", L3, "finding 15 (HIGH)", "HIGH", "queue / ops", "qdryrun `may_start` was unsound: an entry hard-blocked at admission (missing dependency or producer) was not modelled as BLOCKED, so what accepts BLOCKED behind it was missed; duplicates were indexed before the quarantine.",
    "VERIFIED", [W2], "True (the review's example reproduced). Corrected and tested exhaustively over every outcome combination on small queues.", "f560073",
    [QS + "test_may_start_contains_every_entry_any_combination_of_outcomes_can_start"], [], ["TESTS-REPO"], regression_of=["LO-05"])
add("L3-16", L3, "finding 16 (HIGH)", "HIGH", "readout", "The corrected token identity was weaker than stated: counts collapsed in a set, an evaluation scored on files the reference did not score could not be checked, two earlier-schema sides needed only an intersection, the schema was read off a reference record, a directory could be its own reference.",
    "VERIFIED", [READ], "True. Counts are compared, unverifiable files and an empty common set are problems, two earlier-schema sides must be equal, reference records are skipped before the schema is read, a directory is never its own reference (the morning tables check the reference against a second checked evaluation). Not adopted: an abstention policy (OWN-32, an acceptance criterion for the owner).", "f560073",
    [OT + "test_token_identity_counts_tokens_and_refuses_what_it_cannot_check"], [], ["TESTS-REPO"], regression_of=["OWN-31"])
add("L3-17", L3, "finding 17 (HIGH)", "HIGH", "queue / ops", "The budget guard did not count attempts cut by a power loss, and a stale peer snapshot hid the peer's later jobs.",
    "VERIFIED", [], "True. Interrupted attempts are counted from the recovery record; the keeper stamps each snapshot and the guard charges the whole age of a snapshot older than 20 minutes; with the extended ceiling an unreadable peer refuses the stage.", "f560073",
    [QS + "test_budget_counts_interrupted_attempts_and_rejects_a_senseless_authorisation"], [], ["TESTS-REPO"], regression_of=["OWN-29"])
add("L3-18", L3, "finding 18 (HIGH)", "HIGH", "queue / ops", "The authorisation file is not authenticated; it accepted a non-finite ceiling and a negative margin.",
    "VERIFIED", [], "The validation part is corrected and tested (finite ceiling within a sane bound, non-negative margin). A signed record is not adopted: the file is placed by the operator on the owner's machines after an owner authorisation recorded in the ledger (OWN-29) and in the plan; anyone who can write it can edit the queue itself.", "f560073",
    [QS + "test_budget_counts_interrupted_attempts_and_rejects_a_senseless_authorisation"], [], ["TESTS-REPO"])
add("L3-19", L3, "finding 19 (MEDIUM)", "MEDIUM", "check", "The power-cut end-to-end test is narrower than its claim: no cut during a checkpoint write or rename, no real boot with lock files on disk, no queue-write cut, no result already present, not through power_recover.sh / start_worker.sh, the launcher is the production one.",
    "CONFIRMED", [], "True; the ledger states what was executed (LO-10) and what was not (LO-21). The launcher under test IS the pinned production launcher on purpose. power_recover.sh has its own test with stubbed tools (Linux).", overlaps=["LO-21"])
add("L3-20", L3, "finding 20 (HIGH)", "HIGH", "check", "The first v3 test file left the main deployment failures uncovered (launcher option, the PENDING dependency case, liveness without heartbeat, retry of verdicts, budget and readout tools, final symlink).",
    "VERIFIED", [W2], "True, case by case. Each named gap has a test now (see L3-01, LO-04, L3-05, L3-10, L3-17, L3-16, L3-14). Still without a test: malformed queues in the editors (L3-13), a replayed release of an edited entry (L3-11, rejected).", "f560073",
    [QS + "test_launcher_passes_the_machine_gpu_lock_and_the_worker_refuses_to_start_without_a_choice", QS + "test_retry_is_for_technical_failures_only", QS + "test_the_queue_is_read_and_written_through_a_final_symlink"], [], ["TESTS-REPO"])


# ---------------------------------------------------------------------------------------------------------------------
# I. Second round of the infrastructure review (LUNA_INFRA_V3_REVIEW2.md, 2026-12-10 19:30): per-finding judgement of the
#    corrections (applied here as amendments of L3-xx), new defects (L4-Bnn) and the deployment procedure (L4-Cnn).
#    Verdict: do not deploy. Nothing of safeguards v3 is deployed.
L4 = "Luna infrastructure review v3, round 2"
R2C = "63b882e, ab96e4a"
amend("L3-01", "VERIFIED", "Round 2: PARTLY (the explicit --no-gpu-lock waiver exists; the worker does not check that every lane uses the same path). The waiver is needed by isolated tests and stays explicit; the path is one constant in start_worker.sh and is shown in every heartbeat (procedure step 10 compares them).")
amend("L3-03", "PATCHED", "Round 2: PARTLY, with new defects L4-B01..B05. Corrected since: unit and lane names are digests (no collision or truncation), an existing unit is never started into or killed, a silent manager means busy (worker) / alive (recovery tools), a group that cannot be emptied makes the entry a technical failure. Open: termination on timeout still goes through the client's process group first (the group kill follows), leftovers of a command are always killed (L4-B05). A third review is needed before VERIFIED.", R2C)
amend("L3-04", "PATCHED", "Round 2: PARTLY. Corrected: recovery exits 5 while any RUNNING entry remains, so no worker is started onto a lease it cannot resolve. By design and still true: after a worker crash without a reboot and without a recorded job identity the lane stops until a human states the job dead (fail closed).", R2C)
amend("L3-05", "PATCHED", "Round 2: PARTLY. Corrected: under supervision the recorded pid is the scope's client, so death needs the lane's control groups to be empty too, and a silent manager is not evidence. Open: 'attempt directory absent' as evidence relies on nobody deleting it (L4-B07).", R2C)
amend("L3-06", "PATCHED", "Round 2: PARTLY. The attempt id is time + pid + microseconds (not a UUID), a relative result path is stored as given, an external result path can be shared by two entries (the campaign's preflights refuse an existing result).")
amend("L3-11", "VERIFIED", "Round 2: WRONGLY REJECTED, and the reviewer is right on one path: the tool could be called by hand with an OLD passing gate file for an entry held again. A gate file now releases only within ten minutes of its computation (the gate job computes it and releases in one command); a missing or old time releases nothing.", "ab96e4a",
      [QS + "test_a_repeated_gate_job_does_not_fail_on_entries_it_already_released"], evidence=["TESTS-REPO"], rationale="")
amend("L3-15", "VERIFIED", "Round 2: NOT RESOLVED (a requirement pinned to the run id of a producer still RUNNING was treated as unsatisfiable). Corrected and tested.", R2C, [QS + "test_second_round_review_corrections"])
amend("L3-16", "PATCHED", "Round 2: PARTLY. Open: token positions are not part of the identity (counts are), the reference is not bound to a provenance record, and a model may abstain on files the reference scored (reported, and bounded by the missing-sample sensitivity; an abstention limit is an acceptance criterion for the owner, OWN-32).")
amend("L3-17", "PATCHED", "Round 2: PARTLY. Open: without the authorisation file an unreadable peer still passes (first-part behaviour; the file is present on both workers), a snapshot without its stamp is not charged, a RUNNING entry without a start time counts zero.")
amend("L3-18", "DEFERRED", "Round 2: WRONGLY REJECTED (finite bounds do not authenticate the file).", rationale="Binding the authorisation to an owner signature is an owner decision about key handling on the workers; anyone who can write the file can already edit the queues.",
      mitigation="The file is written once per owner authorisation, its text is in the ledger (OWN-29) and in the plan; the guard's output records the file it used; values are bounded.")
amend("L3-20", "PATCHED", "Round 2: NOT RESOLVED (more gaps named: scope collisions, a silent manager, result-present startup, empty override, pinned RUNNING producer). Tests added for those; still without a test: launcher quoting executed for real, heartbeat freshness, peer unreadability without authorisation.", R2C, [QS + "test_second_round_review_corrections"])
for _id, _sev, _st, _desc, _ver in (
    ("B01", "BLOCKER", "VERIFIED", "Scope names could collide after sanitising / truncation, and a failed start into an existing unit was followed by killing that unit as a leftover.", "Names are digests of lane and attempt; an existing unit is never started into or killed (the command is not run: SCOPE_CONFLICT)."),
    ("B02", "BLOCKER", "VERIFIED", "A missing user manager or a failing query raised inside the queue lock in the worker, and was read as 'no scopes' (dead) by the recovery tools.", "Worker: unknown = busy, nothing starts, the worker stays up. Recovery tools: a lane recorded as supervised whose manager is silent is alive. Tested with no systemctl reachable."),
    ("B03", "HIGH", "PATCHED", "Scopes are found by name pattern, not by a stored exact unit.", "The pattern now holds the lane's digest; exact unit names are not persisted per attempt yet."),
    ("B04", "HIGH", "CONFIRMED", "On a timeout the TERM / KILL goes to the systemd-run client's process group; the control group is killed only by the later leftover check.", "True: the group kill follows in the same function (and its failure now fails the entry), but the grace period applies to the client's group only."),
    ("B05", "HIGH", "PATCHED", "Leftover processes of a command are always killed (a helper a command starts on purpose dies), and a failed kill could still end PASS.", "A group that cannot be emptied now makes the entry a technical failure. Killing every leftover is the stated contract of a supervised entry (no campaign launcher leaves one); not configurable."),
    ("B06", "HIGH", "VERIFIED", "Startup recovery could deadlock: exit 0 with a result-present RUNNING entry started a worker that waits for ever on its own lease.", "Recovery exits 5 while a RUNNING entry remains; start_worker.sh starts a worker only on 0. Tested."),
    ("B07", "HIGH", "CONFIRMED", "'Attempt directory absent' as evidence of death depends on nobody removing it; legacy start times without a zone are ambiguous against the boot time.", "True. Run directories are never deleted by any tool of the campaign; an atomic dispatch record is the complete answer (not written)."),
    ("B08", "HIGH", "CONFIRMED", "Attempt ids are time + pid + microseconds; a collision raises and the final update would write a null id; a retry leaves the previous resolved result path.", "Partly true: qrecover removes the resolved path, qretry does not. No UUID yet."),
    ("B09", "HIGH", "VERIFIED", "qretry accepted any FAILED whatever its taxonomy and an empty override reason.", "FAILED needs a technical (or absent) taxonomy; the override needs a non-empty reason. Tested."),
    ("B10", "HIGH", "VERIFIED", "qdryrun missed a consumer pinned to the run id of a RUNNING producer.", "Corrected and tested (see L3-15)."),
    ("B11", "HIGH", "PATCHED", "The budget guard can certify incomplete accounting (see L3-17).", "See L3-17."),
    ("B12", "HIGH", "PATCHED", "Readout identity remains forgeable by a constructed directory (see L3-16).", "See L3-16."),
    ("B13", "MEDIUM", "VERIFIED", "Auxiliary state of another JSON shape (a list as heartbeat) raised in the recovery tools.", "Ignored as describing nothing. Tested."),
    ("B14", "MEDIUM", "VERIFIED", "qrecover replaced the queue without fsync of file and directory.", "Both are synced before and after the rename.")):
    add("L4-" + _id, L4, "task B, item " + _id[1:].lstrip("0"), _sev, "queue / ops", _desc, _st, [W2], _ver, R2C if _st in ("VERIFIED", "PATCHED") else "",
        [QS + "test_second_round_review_corrections"] if _st == "VERIFIED" else [], [], ["TESTS-REPO"] if _st == "VERIFIED" else [])
for _id, _sev, _desc in (
    ("C01", "BLOCKER", "The procedure checks that the machine is idle BEFORE stopping what admits work: a job can start in between."),
    ("C02", "BLOCKER", "Installation is file by file: an interruption leaves mixed versions. A complete versioned tree switched by one pointer is needed."),
    ("C03", "HIGH", "The start check can accept a dead start (tmux session exists, heartbeat is an old one)."),
    ("C04", "HIGH", "Ending the tmux sessions does not end a detached job tree of the old workers."),
    ("C05", "HIGH", "Lingering alone does not prove a healthy user manager and bus from the cron environment."),
    ("C06", "HIGH", "The obsolete-work check relied on a dry run that could miss starts (corrected in the tool: L4-B10; the procedure text is unchanged)."),
    ("C07", "HIGH", "The review of entries declared CPU-only is manual; nothing enforces it (see L3-02)."),
    ("C08", "HIGH", "'Exactly one matching scope' does not prove the scope holds the intended attempt."),
    ("C09", "HIGH", "Start / finish times of the first entries do not prove GPU exclusion (external GPU users, misdeclared entries)."),
    ("C10", "HIGH", "Roll back can leave scopes and v3-only queue fields for the old worker."),
    ("C11", "MEDIUM", "Backups omit runtime metadata and lock state and have no verification."),
    ("C12", "MEDIUM", "Tools the procedure uses (qhold, qstat, lanes.env, keeper) are not in the verified set.")):
    add("L4-" + _id, L4, "task C, item " + _id[1:].lstrip("0"), _sev, "process", _desc, "CONFIRMED", [W2],
        "True on reading W2_DEPLOY_RUNBOOK.md. The draft is NOT corrected yet: it must be rewritten (stop admission first, one versioned tree, fresh-heartbeat and cgroup checks, a canary with GPU observation, a rollback that drains scopes) and reviewed again before any authorisation.")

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
# revision 4 (v4/ beside v3) and the queue-managed recovery
DIGEST5 = "473ee7de3339333123d818a6fdaf9f694868540ad01028680b4a8adc5edfb5d0"    # sha256 of the deployed v5/SOURCES.sha256 (revision 5)
REVISIONS = {"r4": {"sources_digest": DIGEST4, "sources_file": "v4/SOURCES.sha256"}, "r5": {"sources_digest": DIGEST5, "sources_file": "v5/SOURCES.sha256"}}
STAGE_REVISION = {C4D: "r4", C6ZA: "r5"}
STAGE_INCLUDES[C4D] = [R10, LATER]
EVIDENCE.update({
    "TESTS-LINUX": {"kind": "tests", "where": "repo", "on_demand": True, "path": "peer/runs/AUDIT-EVIDENCE/tests_linux.json"},
    "TESTS-WORKER-R5": {"kind": "tests", "where": "worker", "revision": "r5", "path": "runs/AUDIT-EVIDENCE/tests_worker_v5.json"},
    "R5-VALIDATION": {"kind": "record", "sources_bound": True, "revision": "r5", "path": "runs/AUDIT-EVIDENCE/r5_validation_HYB2.json"},
    "STAGE-SMOKE-C6A": {"kind": "peer_run", "revision": "r5", "path": "runs/AUDIT-EVIDENCE/stage_smoke_C6A.json"},
    "ARM-COMMANDS-C6ZA": {"kind": "record", "sources_bound": True, "revision": "r5", "path": "runs/AUDIT-EVIDENCE/arm_commands_C6ZA.json"},
    "QUEUE-POWERCUT": {"kind": "peer_run", "path": "peer/runs/AUDIT-EVIDENCE/queue_powercut_FLATQ2.json"},
    "TESTS-WORKER-R4": {"kind": "tests", "where": "worker", "revision": "r4", "path": "runs/AUDIT-EVIDENCE/tests_worker_v4.json"},
    "R4-EQUIVALENCE": {"kind": "record", "sources_bound": True, "revision": "r4", "path": "runs/AUDIT-EVIDENCE/r4_equivalence_HYB2.json"},
    "CPU-RESUME-R4": {"kind": "run", "revision": "r4", "path": "runs/ACQ3-CPURESUME-R4HYB2A/cpu_resume.json", "config": "runs/ACQ3-CPURESUME-R4HYB2A/train/config.json"},
    "SMOKE-R4": {"kind": "run", "revision": "r4", "path": "runs/ACQ3-SMOKE-R4FA/smoke.json", "config": "runs/ACQ3-SMOKE-R4FA/train/config.json"},
    "STAGE-SMOKE-C4D": {"kind": "peer_run", "revision": "r4", "path": "runs/AUDIT-EVIDENCE/stage_smoke_C4D.json"},
    "ARM-COMMANDS-C4_DONOR": {"kind": "record", "sources_bound": True, "revision": "r4", "path": "runs/AUDIT-EVIDENCE/arm_commands_C4_DONOR.json"}})
STAGE_EVIDENCE[C6ZA] = ["TESTS-WORKER-R5", "R5-VALIDATION", "STAGE-SMOKE-C6A", "ARM-COMMANDS-C6ZA"]
# day of 2026-12-11 (owner GO: 60 GPU-hours): replications and a second held-out segment. Revision 3, option combinations
# already exercised by the stage smokes of C6ZH / C6ZS / C6ZF (held-out segment + reduced margin list) with another seed
# or another segment of the same option: as for EXT / EXT2, the stage's own evidence is its arm-command record.
DAY = ["REPH", "XSH", "REPS", "XSF"]
STAGES += DAY
for _st in DAY:
    STAGE_INCLUDES[_st] = [R10, LATER]
    EVIDENCE[f"ARM-COMMANDS-{_st}"] = {"kind": "record", "sources_bound": True, "path": f"runs/AUDIT-EVIDENCE/arm_commands_{_st}.json"}
    STAGE_EVIDENCE[_st] = [f"ARM-COMMANDS-{_st}"]
STAGE_EVIDENCE[C4D] = ["TESTS-WORKER-R4", "R4-EQUIVALENCE", "CPU-RESUME-R4", "SMOKE-R4", "STAGE-SMOKE-C4D", "ARM-COMMANDS-C4_DONOR"]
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
    "ARM-COMMANDS-EXT": {"path": "runs/AUDIT-EVIDENCE/arm_commands_EXT.json"}, "QUEUE-POWERCUT": {"path": "runs/AUDIT-EVIDENCE/queue_powercut_FLATQ2.json"}, "TESTS-LINUX": {"path": "runs/AUDIT-EVIDENCE/tests_linux.json"}}}
# 2026-12-12: revision 5 deployed on worker 2 as a byte copy of worker 1's v4/ and v5/ (same source digests). Its
# worker tests ran on worker 2 itself (local path, no override); the revision-5 validation record is worker 1's and is
# bound to the source digest, so worker 2 reads it where peer_sync put it.
EVIDENCE_BY_WORKER["w2"]["R5-VALIDATION"] = {"path": _P + "AUDIT-EVIDENCE/r5_validation_HYB2.json"}


# Neon's review of the QUALITY of the fixes of 2026-12-10 (NEON_FIX_QUALITY_REVIEW.md, read at 20:35 UTC). Every
# finding read against the code; the in-use ones also against the workers' real queues and exports. NOTHING of this
# is installed on the workers: the corrected tools are in the repository only (installing gate and readout tools on
# running workers needs the owner's GO); the morning readout is recomputed with the corrected table from a scratch copy.
NFQ = "Neon fix-quality review"
XT = "tests/test_xz_table.py::"
add("NFQ-01", NFQ, "finding 1 (BLOCKER)", "BLOCKER", "readout", "xz_table.py printed the false-alarm sensitivity best case first under a label (and a docstring) promising the worst case first: for false alarm lower is better, so the first number was the favourable one.",
    "PATCHED", [], "Confirmed by reading. Both ranges are now [missing counted against the system, missing counted for it] and the line says so; the JSON names the order (schema upb-xz-table/2). The table DEPLOYED on the workers tonight still prints the old order: every FA range of the automatic morning tables is read as (for, against) and the report recomputes it with the corrected tool.",
    "9a4741e", [XT + "test_coverage_and_conservative_bounds_count_every_missing_token_against_the_system"])
add("NFQ-02", NFQ, "finding 2 (BLOCKER)", "BLOCKER", "readout", "xz_table.py coverage: (a) without scored real recordings the expected inventory fell back to the model's own tokens (coverage 100 % whatever was lost); (b) tokens the probe cannot score on the real recording either are in no inventory, and unscored reference files were not reported; (c) the paired sensitivity subtracted two rates with their own denominators.",
    "PATCHED", [], "Confirmed by reading; on the workers' real exports (six evaluations inspected) the real recordings are scored identically in every export (901 positions, 5 files the text mapping cannot handle, 9 flagged tokens), every token has a position and none is duplicated, so no number read so far is affected. Corrected: no coverage without scored real recordings; the paired sensitivity uses ONE shared inventory; the real recordings' unscored files and tokens are counted and printed (the limit of (b) is stated in the tool, not removed).",
    "9a4741e", [XT + "test_coverage_is_never_computed_against_the_models_own_tokens", XT + "test_paired_sensitivity_uses_one_inventory_and_reports_unscored_real_recordings"])
add("NFQ-03", NFQ, "finding 3 (BLOCKER)", "BLOCKER", "queue / ops", "qsave_final_only.py appended --no-initial-save at the END of the command: for a command that continues after the training (&&, pipe) the flag goes to the last program.",
    "PATCHED", [], "Confirmed by reading. Live queues inspected (20:35): of the 22 commands it rewrote, two are compound (wait_files.sh && run_acq3_train.sh ..., both superseded HELD entries) and there the training is the LAST program, so the flag landed correctly; no command was damaged. The flag is now inserted beside --save-every; two trainings in one command, another program's options and the = form are refused.",
    "9a4741e", [QS + "test_final_checkpoint_only_touches_unstarted_trainings_and_nothing_else_in_them"])
add("NFQ-04", NFQ, "finding 4 (BLOCKER)", "BLOCKER", "check", "budget_guard.py failed open: without the authorisation file an unreadable peer queue counted zero; an authorisation file that exists and is broken (for example a lowered ceiling with a typo) fell back to the command's ceiling with no margin and no peer check.",
    "PATCHED", [], "Confirmed by reading (first part already recorded as open in L3-17). On both workers the file is valid and the peer snapshot readable, so tonight's gates are not on these paths. Corrected: every queue named must be readable, a peer queue must carry its snapshot time, an existing invalid authorisation refuses. Trial on both workers' real queues from a scratch copy: COMPLETE, 11.87 h used against 12.07 h by the deployed guard (the difference is NFQ-08). Deployed guard unchanged.",
    "9a4741e", [OT + "test_budget_guard_fails_closed_and_charges_a_stale_peer_once", OT + "test_budget_guard_counts_finished_running_and_retried_entries_and_refuses_over_the_ceiling"], overlaps=["L3-17"])
add("NFQ-05", NFQ, "finding 5 (BLOCKER)", "BLOCKER", "check", "audit_ledger.py compares repository test evidence with the final revision's commit even when the evidence names a later revision.",
    "PATCHED", [], "Read: no such evidence exists (repository tests are bound to the ledger's own commit by design; revisions carry no commit), so nothing was mis-checked. The combination is now refused by the consistency check instead of being checked against the wrong commit.",
    "9a4741e", ["tests/test_audit_ledger.py::test_the_real_ledger_is_consistent_and_rendered"])
add("NFQ-06", NFQ, "finding 6 (HIGH)", "HIGH", "queue / ops", "qundepend.py judged 'order only' by the id prefix: it would also drop a dependency that must PASS or whose artifact is required.",
    "PATCHED", [], "Confirmed by reading. Live queue of worker 2 inspected: the three dependencies removed tonight each allowed every outcome of the dependency (PASS, FAIL, FAILED, INCONCLUSIVE, BLOCKED, SKIPPED) and required no artifact: order only. The tool now refuses a dependency that must succeed or whose artifact is required.",
    "9a4741e", [QS + "test_order_only_dependencies_can_be_dropped_and_nothing_else"], overlaps=["OWN-34"])
add("NFQ-07", NFQ, "finding 7 (HIGH)", "HIGH", "readout", "readout_check.py: (a) a candidate that aligns a file the reference abstained on is refused; (b) scored-token presence; (c) token positions and the real recordings, on which the table's coverage is built, were not checked; blank lines crashed it.",
    "PATCHED", [], "(a) is the stated criterion (the reference must be a scoring without alignment abstention; on the real exports the only abstentions are 5 files the TEXT mapping cannot handle, identical in every export and in the real recordings) and stays: CONFIRMED as a limit, OWN-32. (b) REJECTED as written: check_dir requires at least 100 scored model tokens; the scored counts of every directory and of the reference are now reported. (c) corrected: positions present and unique, scored real recordings present and identical to the reference's; blank lines accepted. Trial on real exports: COMPLETE.",
    "9a4741e", [OT + "test_readout_check_identity_against_a_checked_reference"], overlaps=["OWN-32", "L3-16"])
add("NFQ-08", NFQ, "finding 8 (HIGH)", "HIGH", "check", "budget_guard.py: a stale peer snapshot holding a RUNNING entry was charged twice (to now, plus the snapshot's age); a missing or unreadable snapshot stamp charged nothing; a naive or malformed timestamp crashed the guard without a verdict; an entry with a start, no end and no RUNNING status was billed for ever; two machines passing their gates inside one synchronisation interval do not see each other's new stage.",
    "PATCHED", [], "Confirmed by reading; the live queues hold no naive timestamp and no started-unfinished entry that is not RUNNING. Corrected except the last point, which is CONFIRMED and stated in the tool: the margin (0.5 h) covers a running job, not a stage released on the peer inside the same 20-minute interval; the stage estimates are upper bounds and the projection of the night (35.6 of 36 h) leaves no room for it, so the report states the hours really used.",
    "9a4741e", [OT + "test_budget_guard_fails_closed_and_charges_a_stale_peer_once"], overlaps=["L3-17"], mitigation="Hours really used are read from the queues in the morning report; a stage over the ceiling would be reported as such.")
add("NFQ-09", NFQ, "finding 9 (HIGH)", "HIGH", "check", "audit_ledger.py: test evidence bound to the stage's revision was loaded only when named again as stage evidence; a stage could include a stage of another revision.",
    "PATCHED", [], "Confirmed by reading; both fail closed and neither occurs in the ledger (the revision-bound test evidence is named by its stages; no stage includes a revision-bound stage; a finding verified on a later revision that blocks an unbound stage was already refused). Corrected. Trial on worker 1 from a scratch copy: the corrected gate returns the deployed gate's verdict, field for field, for C3, C4, C6ZF, EXTW, C4_DONOR and C6ZA.",
    "9a4741e", ["tests/test_audit_ledger.py::test_a_later_revision_beside_the_final_one_binds_its_own_stage_and_evidence"])
add("NFQ-10", NFQ, "finding 10 (MEDIUM)", "MEDIUM", "readout", "xz_table.py: hits were summed over token records and the inventory counted as a set of positions: a token without a position or a duplicated position gave bounds above 1.",
    "PATCHED", [], "Confirmed by reading; not present in the real exports (NFQ-02). Rates of the bounds now come from the position map; a scored token without a position or a position scored twice makes the coverage unavailable.",
    "9a4741e", [XT + "test_coverage_is_never_computed_against_the_models_own_tokens"])
add("NFQ-11", NFQ, "finding 11 (HIGH)", "HIGH", "queue / ops", "Undeployed worker: the check for an existing unit BEFORE the command was not protected: a silent service manager raised out of run_command with the entry RUNNING.",
    "PATCHED", [W2], "Confirmed by reading. Now a technical failure (SCOPE_UNKNOWN), command not started.", "0ce45dc", [QS + "test_third_review_corrections_of_the_undeployed_worker"], regression_of=["L3-03"])
add("NFQ-12", NFQ, "finding 12 (HIGH)", "HIGH", "queue / ops", "qlive.py: death evidence looked up the control groups of the EMPTY lane name when the job record held none (a living supervised job declared dead); with both runtime records missing and a silent manager the lane counts as unsupervised (fail open); a lane switched from supervised to unsupervised stays 'supervised' until its next job.",
    "PATCHED", [W2], "First point confirmed and corrected (the runtime directory's name, as the liveness check). Second and third CONFIRMED, not corrected: they need the supervision mode stated to the recovery tool instead of read from the last job record (deployment procedure).", "0ce45dc", [QS + "test_third_review_corrections_of_the_undeployed_worker"], regression_of=["L3-05"])
add("NFQ-13", NFQ, "finding 13 (HIGH)", "HIGH", "trainer", "Revision 5: with the option on, an excluded segment that already has a row in the PARENT's atomic vocabulary refuses the run.",
    "REJECTED", [], "Read: that is the requirement of the control, not a regression. The atomic control reads the held-out segment as <unk>; a parent that already holds a row for it cannot serve as that control, and the run must not start. With the option off the behaviour is revision 4's, bit for bit (R5-VALIDATION), which is why the rule is not applied there. The stage smoke C6A runs the excluded case on the real atomic parent before the gate.",
    rationale="Intended refusal: a pre-existing row for the held-out segment invalidates the atomic control (OVERNIGHT_PLAN third addendum).")
add("NFQ-14", NFQ, "finding 14 (HIGH)", "HIGH", "trainer", "Revision 5: list(cfg.atomic_vocab) on non-atomic arms and donor keys computed with the option off would crash.",
    "REJECTED", [], "Read: EncoderConfig.atomic_vocab defaults to an empty list (never None), and the donor keys are computed only for the atomic encoder from manifest rows that always carry their IPA. The revision-5 validation ran a feature parent with the option off, bit-identical to revision 4.",
    rationale="The two crashes need values the code cannot produce; executed evidence R5-VALIDATION covers the non-atomic path.")
add("NFQ-15", NFQ, "finding 15 (HIGH)", "LOW", "trainer", "Revision 5: add_segments replaces the vocabulary LIST but rebinds it on the same configuration object: two encoders sharing one configuration OBJECT would both see the grown vocabulary; the comment claims more than the code does.",
    "CONFIRMED", [], "Confirmed by reading; not reachable in the trainer: every encoder is built on a deep copy of its checkpoint's configuration (fresh_encoder), student and teacher included. Revision 5 is pinned and is not edited for a comment; to be corrected (copy of the configuration) in the next trainer revision.",
    mitigation="fresh_encoder deep-copies the configuration for every encoder the trainer builds.")
add("NFQ-16", NFQ, "findings 16-18, 20 (MEDIUM / LOW)", "MEDIUM", "queue / ops", "Undeployed recovery tools: qrecover --dry-run never returns 5 and its directory fsync is unguarded; qretry read an id as the override reason, retries a FAILED entry without taxonomy and accepts a blank reason; qrelease accepts a replay inside its ten-minute window and only one timestamp format; qdryrun's pinned branch does not check the artifact state.",
    "CONFIRMED", [W2], "Read: confirmed as described. Corrected: the override parsing (" + "0ce45dc" + "). The rest is open and belongs to the deployment review of the queue safeguards (third round).", "0ce45dc", [QS + "test_third_review_corrections_of_the_undeployed_worker"])
add("NFQ-17", NFQ, "finding 19 (MEDIUM)", "MEDIUM", "check", "revision_equivalence.py: the 'every line' rule for a declared new telemetry field holds only for lines with a twin term; the sources digest it stamps is not compared with the runs' recorded sources; comparisons are keyed by file name.",
    "CONFIRMED", [], "Confirmed by reading. The two verdicts it produced (R4-EQUIVALENCE, and the revision-5 validation's own script) were also checked by hand at the time (OWN-36, OWN-37) and the runs' sources are checked by the gate through the run evidence (CPU-RESUME-R4, SMOKE-R4, stage smokes). Not corrected tonight: the tool is evidence-producing and a change needs the verdicts recomputed.",
    mitigation="Gate evidence of kind run / peer_run checks each run's recorded sources against the revision's file list independently of this tool.")
add("NFQ-18", NFQ, "section 3 (cross-tool)", "LOW", "queue / ops", "Cross-tool inconsistencies: heartbeat omits the lane token and qlive recomputes it; scopes started before a cutover to digest names are not seen; queue editors did not fsync the directory.",
    "CONFIRMED", [W2], "Read: confirmed. The two live queue editors now fsync the directory (" + "9a4741e" + "); the cutover point is covered by the deployment procedure's stop-the-world (no job runs across the installation); the heartbeat field is open.", "9a4741e")


# ---------------------------------------------------------------------------------------------------------------------
# Morning of 2026-12-11: failed evaluations of the night, their recovery, and the independent review of the recovery
NEL = "Neon evaluation-loader review"
TX, TE = "tests/test_xz_table.py::", "tests/test_eval_contract_check.py::"
add("OWN-39", OWN, "queue dgx1r9x, 05:15-05:46 UTC", "HIGH", "readout", "Stage C6ZA: the six evaluations of the two revision-5 atomic checkpoints (four standard readouts, two held-out panels) were refused by the evaluator "
    "(CONTRACT_VIOLATION: it imports the revision-3 upbn package next to itself; the training record holds the revision-5 encoder hash). The refusal is correct; the entry generator "
    "(make_overnight4_entries.py) queued revision-5 checkpoints on the revision-3 import path and no smoke exercised the EVALUATION of a revision-5 checkpoint. Harness defect, not a trainer defect; "
    "both trainings completed and their checkpoints are unchanged.",
    "PATCHED", [], "Read from the runs' process logs. Recovery without touching the evaluator or the checkpoints: an import root (evalroots/v5: neon_cpe -> the default root's package, upbn -> v5/upbn) "
    "passed with the evaluator's own --cpe-root; the evaluator's source-identity check then compares the imported files with the training record. End-to-end smokes on both checkpoints "
    "(runs/AUDIT-EVIDENCE/atomeval_smoke_{A4K,XZ}, 8 rows, real generation): every evaluator check PASS, sources = training record = v5 package, checkpoint hash identical before / after / index, "
    "vocabulary 257 / 255 rows, language schema, inference configuration equal to the reference readout; rechecked with the stricter check after the review (atomeval_smoke_*_recheck_r2.json) and with the "
    "cross-arm check (atomeval_cross_SMOKE.json: unknown-row count of the held-out arm minus the seen arm = zˤ tokens on each of 8 rows, 2 of them holding zˤ). The six failed entries stay FAILED in the queue; "
    "their partial directories were moved to runs/_moved_aside/*.contract_violation_20261211T0616Z. Not VERIFIED until the full readouts and their cross checks have run.",
    "aa925e6, 4a8a57b", [TE + "test_a_consistent_run_passes_for_a_seen_and_for_a_held_out_arm", TE + "test_each_departure_from_the_training_record_fails_its_own_check",
                          TE + "test_cross_arm_unknown_count_equals_the_held_out_tokens_row_by_row"])
add("OWN-40", OWN, "queues dgx1r9x / dgx2r9z, R10p-XZ-*", "HIGH", "readout", "Held-out zˤ panel: 13 readouts ended SCORING_FAILED with 46 of 146 rows generated. The panel file was passed as the evaluator's whole manifest and "
    "the evaluator takes a row's prompt from a same-speaker row of the manifest with another recording and text: 100 rows (123 speakers in 146 rows) had none inside the panel. The wrapper's completeness "
    "check (one recording per panel row) failed the runs, as designed. Harness defect (panel construction), found by the gate; no number of the 46 rows was reported as the panel's result.",
    "PATCHED", [], "Read from the runs' contracts (rows.skipped.no_independent_mate = 100). In the whole evaluation manifest every one of the 146 rows has an independent same-speaker recording, and one whose text "
    "does not hold zˤ. Replacement panel, declared as such (build_xz_panel2.py -> panels/acq_xz/kab_zx2.jsonl: 146 rows, 151 tokens, 0 left out, 0 prompts holding the segment; the first panel and its 13 "
    "failed entries are kept). Completeness is not relaxed (and is stricter since 4a8a57b). The 46 generated rows are read separately as a partial, declared readout (summaries/morning_20261211/"
    "xz46_table.*): their prompts are other panel rows, i.e. they HOLD zˤ spoken by the same speaker, so the 46-row numbers are not comparable with the replacement panel's.",
    "aa925e6, 4a8a57b", [TX + "test_replacement_panel_takes_prompts_from_the_whole_manifest_and_marks_prompts_holding_the_segment"])
add("OWN-41", OWN, "comparison of the two workers, 2026-12-11", "MEDIUM", "readout", "The Kabyle probe scorer differs between the workers (kab_probe_score.py: sha c9eca6c9 on worker 1, 51e2df00 on worker 2). Same scoring core "
    "(score, judged = score > 0); worker 2's token export is the older one (no file / spans / position records), so readouts scored there have no coverage and no tail verdict, and the held-out table prints "
    "'coverage: not available' for them.",
    "CONFIRMED", [], "Diff of the two files read: the differences are in the export only. Not installed on worker 2 (a readout tool is not replaced without its own evidence).",
    mitigation="Every system of the replacement held-out panel is generated and scored on worker 1 (peer checkpoints copied box to box and verified against their index). Standard readouts scored on worker 2 "
               "are read for rates only; coverage statements are restricted to worker 1's exports.")
add("OWN-42", OWN, "own analysis, 2026-12-11", "LOW", "readout", "threshold_replay.py (new, EOS screening): its 'early' column compared the first crossing with the reference recording's length; the references carry "
    "leading / trailing silence, so the served rule itself scored 100-160 of 551 items as early.", "PATCHED", [], "Seen in the first output, before any use: the column is now documented as NOT a truncation "
    "estimate; only 'never' (exact) and 'late' are read.", "aa925e6")
add("NEL-01", NEL, "finding 1", "HIGH", "check", "The loader smoke takes 8 rows of the standard panel: a slice without zˤ would fail the held-out arm's smoke falsely and would pass the seen arm's without exercising zˤ.",
    "PATCHED", [], "Verified on the smokes that had already run: the fixed slice holds 2 rows with zˤ (the selection is deterministic), both smokes ran on the same 8 rows. The scenario is real for another "
    "slice; the cross-arm check now requires rows holding the segment and is run on the smokes and, as queue entries, on the 200 standard rows and the 146 panel rows.", "4a8a57b",
    [TE + "test_cross_arm_unknown_count_equals_the_held_out_tokens_row_by_row"])
add("NEL-02", NEL, "finding 2", "HIGH", "check", "eval_contract_check.py: a self-comparison (held-out segment against the same configuration file), any() over rows for the added segments, checks skipped when a "
    "configuration key is missing, the six evaluator checks not required to be present, evaluator file and weights not checked, unit tests on a drifted fixture.",
    "PATCHED", [], "Read: confirmed. Corrected: six checks required, evaluator file equal to the reference's, vocabulary keys required for the atomic arm, ALL rows of the smoke slice on their own rows, "
    "weights recorded, cross-arm check; fixture aligned with the real schema and six new negative cases. The self-comparison stays as a consistency line; the discriminating evidence is the cross-arm check. "
    "Not read from the checkpoint file itself (that needs the 4.7 GiB load): the evaluator's recorded row count and per-recording unknown counts are used.", "4a8a57b",
    [TE + "test_each_departure_from_the_training_record_fails_its_own_check"])
add("NEL-03", NEL, "finding 3", "MEDIUM", "readout", "v2/run_eval.sh lists the revision-3 upbn files in preserve/source_hashes.sha256 also when the evaluator ran through another import root.",
    "CONFIRMED", [], "Read: confirmed. The wrapper is shared by every readout and is not changed today.",
    mitigation="Each atomic readout records the import root's files in import_root_hashes.sha256; the authoritative record is the evaluator's own contract (gen/results.json: contract.sources), which holds the "
               "hashes of the files actually imported.")
add("NEL-04", NEL, "finding 4", "HIGH", "readout", "run_xz_eval.sh reused any existing kab/results.json: a retry after a refusal skipped generation, and a retry with another panel / checkpoint / weights could "
    "score the old audio under new provenance.", "PATCHED", [], "Read: confirmed (no such retry had happened: every output directory of the replacement panel is new). A generation is reused only if it is "
    "complete and is this panel and this checkpoint by hash; otherwise it is moved aside and regenerated; new entries refuse an existing output directory.", "4a8a57b",
    [TX + "test_run_check_refuses_foreign_stale_empty_and_partly_scored_readouts"])
add("NEL-05", NEL, "finding 5", "HIGH", "readout", "run_xz_eval.sh called a readout complete on the row count and a non-empty token file: empty recordings, an empty probe summary, a foreign manifest or a partly scored "
    "panel would pass.", "PATCHED", [], "Read: confirmed. xz_run_check.py (evaluator status, six checks, panel and checkpoint by hash, exactly the panel's rows, frames and audio per row, a scored file record "
    "per row) is part of the wrapper's verdict and is run on the readout that had started under the previous wrapper.", "4a8a57b",
    [TX + "test_run_check_refuses_foreign_stale_empty_and_partly_scored_readouts"])
add("NEL-06", NEL, "finding 6", "MEDIUM", "readout", "Import precedence: a upbn / neon_cpe package under the pocket or phoneme roots would shadow the import root; the evaluator's identity check covers three upbn files; "
    "serving and pocket_tts sources are recorded or not, never compared with training.", "CONFIRMED", [], "Preconditions verified on worker 1: neither root holds such a package; the import root's upbn has an "
    "(empty) __init__.py, so nothing falls through to the revision-3 package; revision 5's pinned source list is intact. The three checked files are every upbn file the atomic inference path imports "
    "(encoder, phonetics_v2, schema_v3). The wider coverage gap of the evaluator is older than today and applies to every arm equally.",
    mitigation="Smoke preflight checks the import root and the revision's pinned sources; the smoke compares the imported hashes with the training record and with the package.")
add("NEL-07", NEL, "finding 7", "MEDIUM", "queue / ops", "Budget estimates of the entries (0.25 h standard readout, 0.15 h held-out panel) said to be 3-6 times too low.",
    "REJECTED", [], "Measured on the night's 100+ readouts: standard readout 0.15-0.30 h of job wall time, held-out panel 0.04 h for 46 rows. The standard estimate was raised to 0.3 h anyway.",
    rationale="The reviewer estimated from the wrapper's text, not from the recorded durations.")
add("NEL-08", NEL, "finding 8", "MEDIUM", "readout", "Replacement panel: self_prompt / split keys carried over, durations outside the evaluator's window, guard concatenation, unverified row counts in the entry text.",
    "REJECTED", [], "Checked on the built panel and the generated entries: no row has those keys, durations 2.1-10.0 s, the guard ends with '&& ', the panel's info file says 146 rows, 0 left out, 0 prompts "
    "holding the segment. The evaluator's explicit-prompt branch does not check the speaker: by design the builder does, and its test covers it.",
    rationale="None of the scenarios applies to the files in use.")
add("NEL-09", NEL, "finding 9", "LOW", "readout", "A refusal of the evaluator leaves the queue's result file unwritten (classified NO_RESULT) and can leave the background scorers of run_acq_eval.sh running.",
    "CONFIRMED", [], "Read: confirmed; older than today (the night's refusals were classified NO_RESULT, FAILED). Not changed: the standard wrapper is shared by every readout.")
add("NEL-10", NEL, "finding 10", "LOW", "queue / ops", "fetch_peer_ckpt.sh: configuration file not in the preflight, non-atomic fetch record, EMA path not in the smoke.",
    "CONFIRMED", [], "Read: confirmed, no effect on the five fetches (all verified against their index). The EMA path is the evaluator's common path, exercised by every parent readout.")
amend("OWN-38", "PATCHED", "2026-12-10 21:30 UTC, owner GO for worker 2: categories A / B (prune_manifest_w2.json: 54 files, 29 runs, 104.8 GiB) and the returned smoke tree (--tree mode, "
      "prune_manifest_w2_returned_smokes.json: 39 files, 18 sub-runs, 152.1 GiB), manifests first, no refusal; free space 267 -> 512 GB; pinned sources and the C5B gate verdict identical before and after. "
      "The 12 GiB of takeover evidence in /tmp archived with verified hashes (originals kept). Lifecycle proposal written (reviews/20261210_storage_audit), nothing of it implemented.", "d434111")

NCR = "Neon checks review"
add("NCR-01", NCR, "finding 1", "HIGH", "readout", "xz2_contrasts.py: the one-sided missing-token bound was conservative only for the first system of a difference; with the claimed winner second it was anti-conservative.",
    "PATCHED", [], "Read: confirmed. No reported number was affected (coverage 150/150 for every system of the panel so far). Two-sided bounds now, missing counts per system.", "856d0d2",
    [TX + "test_direct_contrasts_are_paired_by_token_and_the_recovered_fraction_is_relative_to_the_parent"])
add("NCR-02", NCR, "findings 2, 3, 5", "MEDIUM", "readout", "xz2_contrasts.py: members pooled by prefix, any non-reference role read as the system, inventory intersection only noted on stderr, intervals dependent on the order and number of systems (one sequential generator), plain-member speaker count hidden, the standard panel reconstructed instead of read.",
    "PATCHED", [], "Read: confirmed. Explicit member symbols (geminates included, anything else left out and named), duplicate and NaN records refused, inventory differences recorded in the output, one set of speaker resamples per subset and member, plain-member speakers printed, the standard readout's own records used. Intervals of hybrid / flat moved in the third decimal.", "856d0d2",
    [TX + "test_direct_contrasts_are_paired_by_token_and_the_recovered_fraction_is_relative_to_the_parent"])
add("NCR-03", NCR, "finding 4", "HIGH", "readout", "The parents do not discriminate zˤ from z (recall about equal to false alarm), so 'recall minus parent recall' and the recovered fraction mix a bias shift with acquisition; the hybrid seen arm has a high false alarm (0.33).",
    "PATCHED", [], "Confirmed on the data: parent recall - FA is 0.05 (hybrid), 0.06 (flat), -0.02 (shuffled); AUC about 0.5. The analysis now reports recall - FA and the AUC of the probe score per system and their difference between held-out arms; the recovered fraction is kept as a secondary figure and is to be read with them.", "856d0d2",
    [TX + "test_direct_contrasts_are_paired_by_token_and_the_recovered_fraction_is_relative_to_the_parent"])
add("NCR-04", NCR, "findings 6-9", "HIGH", "experiment", "Alternative explanations of the hybrid held-out result that the current checks do not exclude: the probe keys on pharyngealisation, not on the identity of the consonant (a collapse onto a trained emphatic would score); emphasis spreading from other emphatics in the sentence; allophonic emphatic z in kept training rows; parents on EMA and arms on raw weights; one training seed; 24 plain tokens, all in sentences that hold zˤ; same-speaker Kabyle prompts.",
    "CONFIRMED", [], "Partly answered on CPU: the result holds in the 93 sentences with no other emphatic (hybrid held-out 0.66 [0.56, 0.75], flat 0.17, shuffled 0.13) and in the 78 rows whose prompt holds no emphatic. Open: consonant identity (voicing / place) of the realised segment, acoustic exposure in kept rows, raw-weight parents, seeds, non-Kabyle prompts, a larger plain-z sample.",
    mitigation="The report words the result as a single-seed hypothesis and lists these as limitations; the next-stage plan orders the decisive checks (feature ablation at inference, pseudo-emphatics, analogical atomic control, raw parents, seeds).")
add("NCR-05", NCR, "findings 10, 11, 14", "MEDIUM", "check", "xz_run_check.py does not bind the scoring files to the generation (a token export of another run would pass); eval_contract_check.py accepts either weights, compares with the admissible count, and its cross-arm check passes on a partial overlap.",
    "CONFIRMED", [], "Read: confirmed. Not exploitable by today's entries (each output directory is new and written by one wrapper run), not corrected today.",
    mitigation="Readout directories are created by the wrapper only and refuse to exist beforehand; the wrapper's own verdict requires the panel row count separately.")
add("NCR-06", NCR, "findings 12, 13", "MEDIUM", "check", "exposure_audit.py: equivalent spellings not covered (zʕ, retracted mark, upper case), only the first non-empty phone field scanned, orthography not scanned, manifest hashes not recorded, the base model's data not audited; the panel builder matches the segment by raw substring.",
    "CONFIRMED", [], "Read: confirmed. The orthography (ẓ) and the alternative G2P field of the kept donor rows were checked ad hoc (0 rows); the parents' manifest holds no pharyngeal symbol of any kind. The base model's training data is not on these machines: NOT VERIFIED, stated as such.")
add("NCR-07", NCR, "findings 15, 16", "MEDIUM", "readout", "cap_anatomy.py classes are estimates (forced alignment over a capped recording, transcript length ratio); threshold_replay.py ignored that below the served threshold the stop frame is exact.",
    "PATCHED", [], "Read: confirmed. truncation_check.py adds the exact stop-frame screen against the aligned content end and the paired trailing-deletion check; cap_anatomy's classes stay labelled as estimates.", "856d0d2")

add("OWN-43", OWN, "day plan 2026-12-11", "MEDIUM", "process", "The day's training stages (REPH, XSH, REPS, XSF) have no stage smoke of their own: they reuse the option combination of C6ZH / C6ZS / C6ZF "
    "(--exclude-donor-segments with a reduced --twin-pairs list, joint scope) with seeds 2 and 3 or with sˤ as the held-out segment, and write the final checkpoint only (--save-every 1000 --no-initial-save, as the night's entries after OWN-38).",
    "CONFIRMED", [], "Decision recorded before the entries were queued: a seed is not a new code path; another segment of the same option is the same code path with another value (the exclusion counts rows by substring, sˤ is a segment of the donor inventory). "
    "Each stage keeps the budget guard, the arm-command check on the pinned revision-3 sources and the ledger gate.",
    mitigation="Each arm's training result records donor_rows_removed_excluded and excluded_segments; the readouts check their contract; a held-out arm that removed no row is invalid by its own record.")

add("OWN-44", OWN, "pre-disconnect verification 2026-12-11 09:15 UTC", "HIGH", "queue / ops", "night_keeper.sh (cron, every 10 minutes) stopped on worker 1 at 03:40 UTC: when it started the page-cache guard, the lock descriptor was closed "
    "on the helper's command only, so the shell that backgrounded it kept the keeper's flock for as long as the helper lived; every later run exited at the flock. For 5.5 hours worker 1 had no queue snapshot for the peer "
    "(worker 2's budget guard charged a stale snapshot once, +2.1 h, conservative), no worker restart and no peer-sync restart. The worker itself kept running; no job was affected.",
    "PATCHED", [], "Found by reading the snapshot ages before the owner's disconnection; the lock holder (the keeper's own waiting shell, exact PID) was ended, the helper kept running. The three helper starts now close the descriptor "
    "in the subshell itself (exec 7>&-). Installed on both workers (previous file kept); on worker 1 two consecutive runs wrote their log line and a fresh snapshot. Not VERIFIED: no test starts a helper under the lock.", "see the following commit")

# ---------------------------------------------------------------------------------------------------------------------
# Neon design and methodology review of the next-stage capabilities (2026-12-11, before implementation), each point
# read against the sources by us. New code of this cycle lives in experiments/r9/next and is NOT deployed.
NDR = "Neon design review"
NX = "tests/test_"
add("NDR-01", NDR, "sections 1.B and 6.1", "HIGH", "experiment", "The shuffled control does not derange the segments that are new in the acquisition language: its map is built from the parents' corpus and an unmapped segment keeps its true features.",
    "CONFIRMED", [], "Measured on CPU (checkpoint R10-SHUF-XZ, read only): the map has 158 entries, none an identity; 28 of the 67 Kabyle segment types of the evaluation manifest are not in it (12.1 % of tokens): every emphatic (zˤ sˤ tˤ ðˤ rˤ and their geminates), ħ ʕ β ç ʝ and all geminates; plain z is mapped to ʁ. So in the shuffled arm the emphatics keep true cores and the true modifier bit, while their plain twins are deranged.",
    mitigation="No retraining. The hybrid - shuffled contrast is reworded: the shuffled held-out arm had an intact emphatic sub-system and a deranged plain z, i.e. it controls for the availability of the trained BASE consonant, not for feature structure as a whole. The report and FINDINGS carry this; a fully deranged control needs a new map and a new arm (a decision for the owner).")
add("NDR-02", NDR, "sections 1.A and 6.6", "HIGH", "readout", "The probe's token spans are the recogniser's emission spikes (non-blank Viterbi frames), not acoustic boundaries, and the alignment forces the token to exist: an identity check on those frames would be circular and blind to deletions; thresholds calibrated on real recordings do not transfer to codec output without a copy-synthesis calibration.",
    "CONFIRMED", [], "Read in kab_probe_score.py (frames of a phone = Viterbi states >= 0; pair members share one symbol). experiments/r9/next/identity.py implements the decision on the inter-spike window plus the unconstrained decoding aligned by edit distance, with a calibration gate that needs real AND copy-synthesised tokens and fails closed; the recogniser-side extractor and the calibration run do not exist yet.",
    tests=[NX + "identity.py::test_window_is_inter_spike_clamped_and_always_holds_the_centre", NX + "identity.py::test_calibration_fails_closed", NX + "identity.py::test_cells_and_both_recalls"],
    mitigation="No identity statement is made until the rule is validated; the held-out result stays worded as 'judged pharyngealised at the expected position'.")
add("NDR-03", NDR, "sections 1.D and 2 (alternative mechanisms)", "HIGH", "experiment", "Holding out zˤ alone leaves ðˤ (voiced, fricative, emphatic: one place feature away) in training: the held-out result could be interpolation from the nearest trained neighbour; q ħ ʕ test the additive core, not the modifier lane, and need a feature-level exposure audit.",
    "CONFIRMED", [], "Feature vectors read: zˤ and z differ by the single bit mod_pharyngealized; ðˤ shares voicing, manner and the modifier. experiments/r9/next/holdouts.py accepts several held-out segments per entry, lists the seen neighbours by feature distance and refuses a holdout whose evidence is incomplete.",
    tests=[NX + "holdouts.py::test_neighbours_and_feature_exposure", NX + "holdouts.py::test_exposure_must_have_read_every_corpus_and_searched_every_segment"],
    mitigation="The joint holdout {zˤ, ðˤ} is the next compositional arm proposed (scored on the validated zˤ|z probe); the sˤ arm running today is read as a second single-segment holdout, with its medial-only probe and 60 tokens stated.")
add("NDR-04", NDR, "sections 1.D and 4.5", "HIGH", "readout", "24 plain-z tokens cannot characterise false alarms (seen hybrid arm 8 of 24), and all of them sit in sentences that hold zˤ; the recovered fraction compares arms on words that only the seen arm trained on.",
    "CONFIRMED", [], "Counts as reported by xz2_contrasts. experiments/r9/next/build_twin_panel.py builds the plain-twin panel from the whole evaluation manifest with the held-out panel's prompt rule and tags the strata (emphatic in the token's word / sentence / prompt). The panel is not built on the workers yet; the word-novelty restriction of the recovered fraction is not implemented.",
    tests=[NX + "holdouts.py::test_twin_panel_excludes_marked_rows_and_tags_strata", NX + "holdouts.py::test_twin_panel_subset_is_model_independent_and_keeps_manifest_order"],
    mitigation="False alarms are reported with their token count; the recovered fraction is labelled as not restricted to unseen words.")
add("NDR-05", NDR, "section 2 (launcher vs sibling evaluator), 6.3", "HIGH", "evaluation", "Interventions through a launcher that patches the encoder in memory leave the pinned evaluator writing a standard schema with passing source-identity checks: a false provenance attestation; a reviewed sibling evaluator was recommended instead. Also claimed: the evaluator's own directory precedes the import root.",
    "REJECTED", [], "Read: the provenance hazard is real and is answered inside the launcher (marker file written before the evaluator starts, existing output directory refused, the result rewritten under schema upb-native-eval-intervened/1 with the evaluator's contract block re-labelled, the evaluator's own results.json renamed so that no standard consumer finds one, a guard function for consumers). The sibling evaluator is not adopted: a second copy of the generation loop needs the same bit-parity proof and can drift from the pinned file. The import-order claim is wrong: the evaluator inserts its directory first and --cpe-root after it, so the import root precedes (this is how the revision-5 atomic readouts run).",
    rationale="The recommended remedy (a sibling evaluator) is replaced by an equivalent guarantee with less duplicated generation code; the underlying hazard is accepted and handled.",
    tests=[NX + "intervene_spec.py::test_standard_readout_guard"])
add("NDR-06", NDR, "section 2 (decisive set, sites)", "HIGH", "experiment", "The planned ablations lacked: the split between removing the modifier-lane contribution and removing the modifier feature (the interaction term reads the full feature vector), a positive injection on plain z, a norm-matched random control, a base swap, and a second site after the context blocks (target position versus neighbours).",
    "CONFIRMED", [], "Read in upbn/encoder.py (inter_in takes all features; two context blocks, kernels 3 and 5; final normalisation). experiments/r9/next/intervene.py declares all of them (features, modifier_scale, interaction_scale, gate, random_vector, out_patch with target / neighbours and spherical interpolation, language). Pure tests pass; the tensor tests and the null-parity run on a worker have NOT run.",
    tests=[NX + "intervene_spec.py::test_new_operations_validate_and_are_not_null", NX + "intervene_spec.py::test_check_substitution_accepts_only_the_declared_change", NX + "intervene_spec.py::test_patch_positions_target_and_neighbours"],
    mitigation="No intervened run is queued before tests/test_intervene_torch.py passes on a worker and a null intervention reproduces a pinned readout bit for bit.")
add("NDR-07", NDR, "sections 1.C, 3 and 6.4, 6.8", "HIGH", "EOS", "Head refit hazards: the head reads the guidance-combined state (a fit at one guidance value does not hold at another); a raw-fitted head must not be copied into the EMA weights; a labeller that rejects high-error items can drop the capped items it is meant to cure; a one-parameter bias shift must be the baseline; replacing out_eos by a wrapper module would rename state keys; the stop rule breaks before keeping the triggering frame.",
    "CONFIRMED", [], "Read in the pinned evaluator (z = uncond + cfg * (cond - uncond); EMA keys 'model.<name>'; countdown order). The standard readouts use one guidance value (the wrapper passes the selected one). experiments/r9/next/eos_replay.py replays the rule in the evaluator's order (tested against a copy of the loop on random traces), treats stopped trajectories as censored, records the bias grid, audits rejections by group and compares candidates on a replay split. The trajectory dump (forward hook, not a wrapper) and the derived-checkpoint tool do not exist yet.",
    tests=[NX + "eos_replay.py::test_stop_frame_equals_the_evaluator_loop_on_random_traces", NX + "eos_replay.py::test_censored_trajectory_cannot_be_replayed_later_than_its_stop", NX + "eos_replay.py::test_screen_selects_on_fit_and_reads_on_replay_with_rejections_counted"],
    mitigation="No head is refitted or derived until the dump exists and the bias-only baseline has been read on the 7 parent languages as well as Kabyle.")
add("NDR-08", NDR, "sections 1.E and 4.1-4.4", "HIGH", "readout", "Cross-voice numbers are not interpretable until the probe's validity under voice / language shift is bounded on real speech and a speaker-similarity measure shows the host voice is kept; every headline measure comes from one recogniser (no human listening validation, no independent acoustic measure, no probe false alarm on the parents' plain z / k after acquisition).",
    "CONFIRMED", [], "True of the current readouts: the reuse tables report recall with host voices and the q acoustic measure, no speaker similarity and no probe drift bound. Nothing implemented in this cycle.",
    mitigation="Cross-voice results stay worded as partial and probe-dependent; the listening laboratory is the route to the human validation; the measures are listed first in the next-stage plan.")
add("NDR-09", NDR, "section 1.F", "MEDIUM", "experiment", "Recovering the two hypotheses lost to defects: the cross-voice invariance term as designed (donor audio after a host prompt) teaches the backbone to ignore the prompt even when implemented correctly; representation alignment must not target the recogniser that the probe reads.",
    "DEFERRED", [], "Read against RV-06 and RV-10: agreed. Neither is run in this campaign.",
    rationale="Both need trainer changes, frozen while the campaign runs, and the accessibility factorial has to say first whether the cross-voice drop is acoustic at all.",
    mitigation="If the factorial shows a real acoustic collapse with host voices, the first test is voice dropout / speaker-consistent augmentation with a speaker-similarity gate; alignment only with an independent speech encoder and a bit-identical zero-weight baseline.", overlaps=["RV-06", "RV-10"])
add("NDR-10", NDR, "section 6.6, 6.5, 6.7", "MEDIUM", "readout", "Scorer and evaluator properties that an edited text would break silently: G2P flags are dropped when a row's IPA differs from the manifest (token sets stop being comparable), the scorer's own interval resamples utterances, its novelty label is tied to one plan, the evaluator logs per-row statistics with the null language, and a fallback prompt is not checked for the held-out segment.",
    "CONFIRMED", [], "Read in kab_probe_score.py and the pinned evaluator: all true. Consequences here: interventions are made in the encoder, the row text stays the manifest's (flags kept); the contrasts tool resamples speakers and does not use the scorer's interval or novelty label; panels carry explicit prompts chosen without the segment.",
    mitigation="An intervention that edits the row text is not used for a token-level comparison with an unedited run.")

# ---------------------------------------------------------------------------------------------------------------------
# Luna implementation review of the gap-cycle code (2026-12-11, read-only on a sanitised bundle), each point read
# against the code. PATCHED here means: corrected with regression tests on the laptop; none of this code has run on a
# worker, so nothing is VERIFIED before the validation runbook (reviews/20261211_gap_cycle/VALIDATION_RUNBOOK.md).
LIR = "Luna implementation review (gap cycle)"
NEXTP = "see the following commit"
add("LIR-01", LIR, "finding 1", "LOW", "review harness", "In the review bundle the new files were copied flat, so the twin-panel builder's import and the tests' paths did not resolve there.",
    "REJECTED", [], "Read: an artefact of the bundle we assembled (files copied without their repository paths), not of the repository, where the tests and the mutation run pass.",
    rationale="Not a defect of the code under review; the final review receives the sources with their repository paths.")
add("LIR-02", LIR, "findings 2, 7", "MEDIUM", "intervention", "intervene.py accepted non-finite numbers in a specification, and a substitution keyed on a geminate was applied to the text and then refused by its own check.",
    "PATCHED", [], "Confirmed by reading. Every number of a specification must be finite; substitution keys and images may not carry a length mark (the geminate of a key is substituted with it, as documented).", NEXTP,
    [NX + "intervene_spec.py::test_non_finite_values_and_length_marks_in_substitutions_are_refused"], ["mutation:intervene:nan_feature_accepted", "mutation:intervene:length_mark_in_substitution_accepted"])
add("LIR-03", LIR, "finding 3", "HIGH", "intervention", "random_vector does not scale its norm by the token's own feature value: on a plain token (feature 0) it still adds a vector.",
    "REJECTED", [], "Read: that is the operation's purpose. It is the control for the INJECTION of the modifier on a plain token: a random direction with the norm the gated modifier contribution has when the feature is 1. The documentation said 'would have' and was ambiguous; it now states the definition, and a tensor test checks the norm and the orthogonality (not yet run on a worker).",
    rationale="Documented behaviour, wording clarified; scaling by the token's feature would make the control vanish exactly where it is needed.",
    tests=[NX + "intervene_torch.py::test_random_vector_has_the_norm_of_the_gated_modifier_and_is_orthogonal_to_it"])
add("LIR-04", LIR, "finding 4", "HIGH", "intervention", "The output-site interpolation clamped sin(theta) and blew up for nearly opposite vectors; alpha 0 did not necessarily return the original.",
    "PATCHED", [], "Confirmed by reading. Interpolation rewritten: exact at alpha 0 and 1, directions interpolated on the sphere with linearly interpolated norms, nearly parallel vectors linearly, nearly opposite vectors refused with an error at the patched positions.", NEXTP,
    [NX + "intervene_torch.py::test_out_patch_dose_endpoints_and_norm", NX + "intervene_torch.py::test_out_patch_target_equals_the_alternative_at_the_token_and_nothing_else_changes"])
add("LIR-05", LIR, "finding 5 and the verdict on NDR-05", "HIGH", "intervention", "The launcher caught only SystemExit: another exception left the evaluator's results.json next to the marker; no standard consumer enforces the marker; the evaluator's internal parity compares two paths through the same intervened encoder.",
    "PATCHED", [], "Confirmed. Any exception is now caught, the output quarantined (renamed) and the exception re-raised; the same in the dump launcher. The clean-versus-null comparison is a separate validation step (validation/iv_compare.py parity, queue entry V-PARITY). RESIDUAL, stated in the file: a process killed between the evaluator's final write and the rename leaves a standard-looking file; existing consumers (the probe scorer, the readout checks) do not call standard_readout_guard.", NEXTP,
    [NX + "validation_compare.py::test_parity_needs_identical_audio_trace_and_record_set", NX + "intervene_spec.py::test_standard_readout_guard"], ["mutation:compare:audio_not_compared"],
    mitigation="Intervened runs are written only under a directory tree no standard consumer reads; a queue entry checks the launcher's own verdict file. Adding the guard to the deployed consumers is a change to the running campaign's tools and waits for it to end.", overlaps=["NDR-05"])
add("LIR-06", LIR, "finding 6", "HIGH", "panel", "The plain-twin panel counted the plain symbol as a substring: d͡z, or the z inside zˤ, counted as plain z; the word stratum had the same flaw.",
    "PATCHED", [], "Confirmed. Rows are now segmented with the encoder's segmenter and compared by stress-free key (a geminate with its singleton). The held-out panel builder of the running campaign (build_xz_panel2.py) still selects rows by substring of the MARKED segment: unchanged on purpose (panel of record), see NCR-06.", NEXTP,
    [NX + "holdouts.py::test_twin_panel_counts_segments_not_substrings"], ["mutation:twin:substring_counting"], overlaps=["NCR-06"])
add("LIR-07", LIR, "findings 8-11", "HIGH", "readout", "Identity decision: a decoded 'match' on a symbol outside the class was accepted; calibration could validate with a required distractor class missing or underpowered, counted unread tokens as rejected, took a threshold one rank too low, and the extractor wrote only the eight largest symbols while class scores sum over all symbols.",
    "PATCHED", [], "All five confirmed by reading. The decoded symbol must belong to the class for both ops; calibration takes the list of distractor classes it MUST reject, each needing its own read tokens per condition, unread tokens are counted apart; the threshold is the largest that keeps ceil(min_recall * n); the extractor writes every symbol above a recorded floor.", NEXTP,
    [NX + "identity.py::test_a_match_on_a_symbol_outside_the_class_is_not_identity", NX + "identity.py::test_every_required_distractor_class_needs_its_own_read_tokens", NX + "identity.py::test_unread_distractors_are_not_counted_as_rejected", NX + "identity.py::test_threshold_is_the_largest_that_keeps_the_required_share"],
    ["mutation:identity:match_outside_class_accepted", "mutation:identity:distractor_classes_pooled", "mutation:identity:unread_counts_as_rejected", "mutation:identity:threshold_off_by_one"])
add("LIR-08", LIR, "findings 12-14", "HIGH", "EOS", "Trajectory dump: failed with the parent-text control, allowed the evaluator's two default seeds against its one-seed contract, could accept a wrong tail alignment if the head were called after the main loop, and did not quarantine its output on an exception.",
    "PATCHED", [], "Confirmed. Exactly one guidance value, seed and language mode must be given; the parent-text control is refused; the number of head calls before the main loop must be that of the parity probe; exceptions are quarantined and re-raised. The alignment is additionally checked against a served run in validation (eos_dump_check.py).", NEXTP,
    [NX + "eos_replay.py::test_split_log_refuses_a_short_log_and_any_mismatch", NX + "validation_compare.py::test_dump_parity_checks_prefix_and_stop"], ["mutation:dump:log_cut_from_the_start", "mutation:compare:dump_prefix_not_checked"])
add("LIR-09", LIR, "findings 15, 16", "HIGH", "checkpoint derivation", "The equality proof of a derived checkpoint covered three state groups and five metadata keys only (no optimiser state, no other keys), a failed proof left a usable checkpoint with its index, and the head's size was checked after reshaping.",
    "PATCHED", [], "Confirmed. The proof now walks the WHOLE checkpoint recursively (every key, tensors by dtype, shape and value, a key on one side only is a difference); the file gets its name, index and configuration only after the proof passed, otherwise it is kept under .FAILED_PROOF; sizes are checked first. Both derivation tools use it. RESIDUAL: the pinned evaluator cannot refuse a raw-derived directory evaluated with EMA weights; check_weights is provided for wrappers.", NEXTP,
    [NX + "derive_proof.py::test_every_other_difference_is_found", NX + "derive_proof.py::test_only_the_allowed_tensors_may_differ", NX + "derive_proof.py::test_publish_names_the_file_only_after_a_passed_proof", NX + "derive_proof.py::test_check_weights_refuses_the_other_weight_set_and_failed_derivations"],
    ["mutation:derive:missing_key_ignored", "mutation:derive:allowed_matches_any_key_name", "mutation:derive:failed_proof_published", "mutation:derive:weights_not_checked"],
    mitigation="No derived checkpoint exists yet; the first wrapper that evaluates one must call check_weights (to be written with that wrapper).")
add("LIR-10", LIR, "finding 17", "MEDIUM", "EOS", "The bias shift could be selected from a single judged fit item.",
    "PATCHED", [], "Confirmed. A shift is eligible only with a minimum number of judged fit items and a maximum share of items that could not be judged (parameters recorded in the output).", NEXTP,
    [NX + "eos_replay.py::test_no_shift_is_selected_from_too_few_judged_items"], ["mutation:eos:selection_from_any_number_of_items", "mutation:eos:unjudged_share_ignored"])
add("LIR-11", LIR, "findings 18, 19", "HIGH", "experiment design", "The holdout gate did not use feature-level exposure (a segment whose feature was never seen could be READY as a composition test), and the power estimate depended on the order of the speakers and accepted zero counts.",
    "PATCHED", [], "Confirmed. The gate requires the feature-exposure evidence and reads it by lane (modifier: no unseen feature; core: the unseen features must be the declared ones), refuses a seen exact combination, and requires every seen segment one feature away to be acknowledged; the power estimate sorts its input and refuses non-positive counts.", NEXTP,
    [NX + "holdouts.py::test_feature_level_exposure_is_required_and_read_by_lane", NX + "holdouts.py::test_core_lane_holdout_must_declare_its_new_features", NX + "holdouts.py::test_mdd_does_not_depend_on_speaker_order_and_refuses_bad_input"],
    ["mutation:holdouts:feature_exposure_not_required", "mutation:holdouts:core_lane_undeclared_features_pass", "mutation:holdouts:mdd_order_dependent"])
add("LIR-12", LIR, "finding 20", "HIGH", "experiment", "The shuffled control leaves the acquisition language's new segments with their true features.",
    "CONFIRMED", [], "The same defect as NDR-01, found independently from the encoder source. Impact note and corrected maps: reviews/20261211_gap_cycle/NDR01_SHUFFLED_CONTROL.md.",
    mitigation="See NDR-01.", overlaps=["NDR-01"])
add("OWN-45", OWN, "preparing the validation commands, 2026-12-11", "HIGH", "intervention", "The intervention launcher required the encoder package to come from --cpe-root; in standard readouts the evaluator imports it from its own directory, so every standard intervened run would have been refused (or, worse, a different copy imported).",
    "PATCHED", [], "Found while writing the validation commands. The launcher now resolves the package in the evaluator's own precedence (the last inserted root that holds it) and asserts the imported file is that one.", NEXTP,
    [NX + "intervene_spec.py::test_upbn_root_follows_the_evaluators_precedence"], ["mutation:intervene:upbn_precedence_reversed"])

# ---------------------------------------------------------------------------------------------------------------------
# Neon final review of the gap-cycle code (2026-12-11). Its input was truncated by the tool (it states it did not see
# the pinned evaluator, the specification files or the ledger decisions); every point below was re-read against the
# code by us. PATCHED = corrected with regression tests on the laptop; nothing has run on a worker.
NFR = "Neon final review (gap cycle)"
add("NFR-01", NFR, "F-01", "HIGH", "intervention", "The random direction of random_vector was created on the CPU when the intervention is installed; the evaluator moves the encoder to the GPU afterwards, so the first generation would fail with a device error. No test or smoke exercised it.",
    "PATCHED", [], "Confirmed by reading the evaluator (build_encoder(...).to(device)). The direction is moved to the device and dtype of the vector it is added to at use; the launcher refuses an encoder built without its weights; a tensor test changes the dtype after installation; the GPU smoke V-CAUSAL now includes a random_vector specification.", NEXTP,
    [NX + "intervene_torch.py::test_random_vector_survives_a_dtype_change_after_installation"])
add("NFR-02", NFR, "F-02", "HIGH", "checkpoint derivation", "The whole-checkpoint proof treated a numpy array as a tensor and would hand it to torch.equal (a checkpoint that stores a numpy random state makes the proof crash).",
    "PATCHED", [], "Confirmed by reading. Arrays are compared by numpy (dtype, shape, values); an array on one side and a tensor on the other is a difference.", NEXTP,
    [NX + "derive_proof.py::test_numpy_arrays_are_compared_by_numpy_not_handed_to_the_tensor_comparison"], ["mutation:derive:numpy_array_given_to_tensor_comparison"])
add("NFR-03", NFR, "F-03, section 4", "HIGH", "validation", "The GPU smoke's locality check was empty: every row of the held-out panel holds the segment, so no untouched recording existed; the output-site patch logged no positions, so its locality was not checked at all; a missing recording counted as a change; the null parity executed none of the intervention arithmetic.",
    "PATCHED", [], "All confirmed. The smokes run on 4 rows with and 4 rows without the segment; the launcher logs patched positions per text; the comparison fails on a missing file, counts untouched recordings and requires at least one; parity is run three times (null, the front recomputed with factors 1, the output site with dose 0).", NEXTP,
    [NX + "validation_compare.py::test_effect_needs_untouched_recordings_and_never_counts_a_missing_file_as_a_change", NX + "intervene_torch.py::test_out_patch_logs_the_patched_positions_per_text"],
    ["mutation:compare:untouched_not_required", "mutation:compare:missing_file_counts_as_change"])
add("NFR-04", NFR, "F-04, section 2", "HIGH", "experiment design", "The two corrected shuffled maps do not deliver the control they were presented as: SCRAMBLED may map the held-out emphatic onto another emphatic or strip its modifier by the luck of the seed; CONSISTENT collides a geminate with its singleton where the image already carries length and sends consonants to vowels; and both extend a parent that was pretrained without any modifier relation, so a low CONSISTENT result would not show that phonetic truth is needed.",
    "CONFIRMED", [], "Agreed after reading the map facts (t -> a long aspirated vowel in the measured map). The extension tool now reports per added segment the modifiers its image loses, refuses a map with collisions unless told to, and takes the union of the inventories; the note presents both maps as diagnostics and names the decisive control (a new parent pretrained with a structure-preserving derangement). No arm is proposed as decisive on the extensions.",
    tests=[NX + "shuffle_audit.py::test_extension_reports_what_each_image_loses_and_geminate_collisions", NX + "shuffle_audit.py::test_merge_sums_inventories_and_the_command_refuses_collisions"],
    mitigation="Nothing is queued; the claim 'the hybrid advantage needs phonetically true features' is listed as not supported in FINDINGS and in the note.", overlaps=["NDR-01"])
add("NFR-05", NFR, "section 2 (impact table)", "HIGH", "interpretation", "Our own note read the hybrid - shuffled held-out difference as isolating the trained base consonant with the modifier lane held equal. That is not licensed: the shuffled parent was pretrained without modifier relations, the trained emphatics had no minimal pairs and sat on cores learned as other sounds; and the shuffled 0.22 is not a rate of the segment.",
    "PATCHED", [], "Agreed (it follows from the derangement by construction). The note and FINDINGS are corrected the same day: the difference stands as measured with no single-factor reading; 0.22 is 'judged marked at the expected position'; seeds 2 and 3 of the shuffled arms share one parent and one map and replicate acquisition noise only. The first wording is kept in the git history.", NEXTP,
    regression_of=["NDR-01"])
add("NFR-06", NFR, "F-05", "HIGH", "intervention", "modifier_scale removes the WHOLE modifier lane of a token: on a geminate emphatic also length, so it was not the 'pharyngeal modifier lane only' intervention it was used as.",
    "PATCHED", [], "Confirmed in encoder.front (one product over all modifier bits). New operation modifier_feature_scale scales ONE modifier's gated contribution and leaves the feature for the interaction input; the specification of the 1a intervention uses it; the whole-lane operation stays under its own name.", NEXTP,
    [NX + "intervene_torch.py::test_one_modifier_of_the_lane_can_be_removed_leaving_length_and_the_interaction_input", NX + "intervene_spec.py::test_modifier_feature_scale_is_an_operation_and_hybrid_only"])
add("NFR-07", NFR, "F-06", "HIGH", "intervention", "The output-site substitution replaced substrings of the text: substituting a plain segment in a sentence that also holds its emphatic or an affricate changed those too and the run was refused.",
    "PATCHED", [], "Confirmed (the refusal was fail-closed, but it made the plain-segment patch unusable on real sentences). Substitution is now made segment by segment with the encoder's segmentation, stress and length kept. The neighbours specification already used radius 3 (kernels 3 and 5).", NEXTP,
    [NX + "intervene_spec.py::test_substitute_text_replaces_segments_not_substrings", NX + "intervene_torch.py::test_out_patch_on_a_plain_segment_leaves_segments_that_contain_its_symbol"], ["mutation:intervene:substring_substitution"])
add("NFR-08", NFR, "F-07", "HIGH", "EOS", "The content-end label took the later of the recogniser's and the energy-based end with no upper limit: on a capped item (content, then seconds of babble) every stop in the tail counted as good and no frame was labelled 'stop', i.e. the labeller neutralised exactly the items a refit must cure.",
    "PATCHED", [], "Confirmed. When the energy continues more than a set gap after the last aligned phone, the label is the recogniser's end alone and the item is flagged non_speech_tail; an energy end beyond the audio is rejected.", NEXTP,
    [NX + "eos_replay.py::test_a_long_tail_after_the_last_phone_is_not_the_content_end"], ["mutation:eos:tail_gap_ignored", "mutation:eos:energy_beyond_audio_accepted"])
add("NFR-09", NFR, "F-08", "HIGH", "EOS", "Bias selection: on stopped trajectories different shifts were judged on different items; a pooled early rate hid a language whose speech is cut; 30 items is too few for a 2 % limit; the command always treated logits as rounded.",
    "PATCHED", [], "Confirmed. Selection refuses a fit split with stopped trajectories, checks the early rate per language as well, needs 100 judged items by default, and the command takes --logits rounded|exact. The screen remains a screen: the rate is established by the free-running confirmation.", NEXTP,
    [NX + "eos_replay.py::test_selection_refuses_stopped_trajectories_and_checks_every_language", NX + "eos_replay.py::test_no_shift_is_selected_from_too_few_judged_items"],
    ["mutation:eos:per_language_limit_ignored", "mutation:eos:censored_fit_accepted"])
add("NFR-10", NFR, "F-09", "HIGH", "experiment design", "The power estimate bootstrapped ONE random realisation of speaker outcomes and could return 0 (a READY gate from luck); the gate accepted a non-numeric exposure count, did not require speakers on the plain-twin panel nor that the identity rule was the marked segment's.",
    "PATCHED", [], "Confirmed. The estimate is now the closed form for fully correlated tokens within a speaker (worst-case rate 0.5 by default, at least two speakers, never zero); the gate requires twin-panel speakers, the identity rule of the marked segment, a positive finite power value and integer exposure counts.", NEXTP,
    [NX + "holdouts.py::test_mdd_is_the_closed_form_and_never_zero", NX + "holdouts.py::test_gate_needs_twin_speakers_the_right_identity_rule_and_a_positive_mdd"],
    ["mutation:holdouts:mdd_ignores_cluster_sizes", "mutation:holdouts:twin_speakers_not_required", "mutation:holdouts:identity_of_another_segment_accepted", "mutation:holdouts:non_numeric_hits_pass", "mutation:holdouts:zero_mdd_passes"], regression_of=["LIR-11"])
add("NFR-11", NFR, "F-10", "HIGH", "readout", "Identity rule: no limit on unread tokens; class scores summed per-symbol maxima taken at different frames (larger classes favoured, values above 1); the decoded symbol was not reported when the window passed and the decoding failed; the extractor finished with rc 0 when the audio directory was wrong; the threshold is fitted and read on the same tokens; real distractors are aligned with their true transcript, not as the target.",
    "PATCHED", [], "The first four are corrected (maximum over a class's symbols; a ceiling on the unread share per condition; the decoded symbol or 'deleted' reported; the extractor exits 4 when an aligned file has no audio). The last two are limits of the calibration PROTOCOL, not yet removed: they are stated in the file, the calibration output is marked threshold_fitted_in_sample, and the four-cell table refuses a calibration that does not record as-if-target alignment.", NEXTP,
    [NX + "identity.py::test_class_score_is_bounded_whatever_the_size_of_the_class", NX + "identity.py::test_too_many_unread_tokens_fail_the_calibration", NX + "identity.py::test_cells_refuse_a_calibration_without_as_if_target_alignment"],
    ["mutation:identity:class_score_is_a_sum", "mutation:identity:unread_share_unlimited", "mutation:identity:as_if_alignment_not_required"],
    mitigation="No identity number exists yet; the calibration run must produce the as-if-target export and a held-out split before any is quoted.", regression_of=["LIR-07"])
add("NFR-12", NFR, "F-11", "HIGH", "readout", "The accessibility verdict could return ACCESSIBLE for a contrast the donor cell does not show, for a host cell with a high twin false alarm, for a reversed interval or with non-finite numbers, and treated a missing reference false alarm as zero.",
    "PATCHED", [], "Confirmed. Every number must be finite; cells need a minimum of marked and plain tokens; a donor without a net contrast is NOT_ACQUIRED; a cell that marks its plain twins is INCONCLUSIVE; the interval must be ordered and contain the point gap; no false alarm means no net value; the similarity to the host prompt has an absolute floor.", NEXTP,
    [NX + "access_gate.py::test_no_access_verdict_without_an_acquired_contrast_or_with_marked_plain_twins", NX + "access_gate.py::test_intervals_and_numbers_are_validated"],
    ["mutation:access:unacquired_contrast_is_accessible", "mutation:access:high_false_alarm_cell_read", "mutation:access:reversed_interval_accepted", "mutation:access:host_similarity_floor_ignored"])
add("NFR-13", NFR, "F-12, F-13, F-14, F-15", "MEDIUM", "validation", "Validation and hygiene: the compatibility check passed an output-site specification that changed nothing; the dump launcher patched a class method with a plain function and both launchers read the first of repeated options; the dump check did not require a recording that really stopped; the derivation self-test used an identical head; the checkpoint hash was compared after the verdict was written and a missing selection file fell back to a default guidance; stress marks were accepted in a selection.",
    "PATCHED", [], "Confirmed and corrected: a specification that touches no token of the given texts fails the compatibility check; options must be given once in two-argument form; the patched loader is a static method; the dump parity needs at least one stopped recording; the self-test uses a head with bias + 1 and checks the difference; the hash is compared before the verdict; the guidance must be read from the selection file; stress marks are refused. Not done (low): atomic writes of the derivation's side files.", NEXTP,
    [NX + "intervene_spec.py::test_arg_refuses_repeated_and_equals_forms", NX + "intervene_spec.py::test_stress_marks_and_bad_feature_scales_are_refused", NX + "validation_compare.py::test_dump_parity_checks_prefix_and_stop"],
    ["mutation:intervene:repeated_option_accepted", "mutation:intervene:stress_mark_in_selection_accepted", "mutation:compare:vacuous_dump_parity"])
add("NFR-14", NFR, "section 3", "HIGH", "interpretation", "Reading interventions through the pair probe: the row text stays the manifest's, so a removal that garbles the token is not distinguishable from one that yields plain z; an injection on plain z is reported by the scorer as a FALSE ALARM rate and must be read on the plain-twin panel; a base swap cannot be read from the marked rate at all; the wrong-modifier and random controls are outside the probe's calibration.",
    "CONFIRMED", [], "Agreed; nothing in the code is wrong, the reading rules are. They are written into the validation runbook's 'after validation' list: every intervention is read with the unread rate and the identity cells next to the marked rate, injections on the plain-twin panel, the base swap by identity only.",
    mitigation="No intervened readout exists; the causal table is not produced before the identity rule is calibrated.")
add("NFR-15", NFR, "section 5 (the two rejections) and scope note", "LOW", "review", "The final review judged the two earlier rejections sound (launcher kept instead of a sibling evaluator; norm of the random control), with residual risks: the kill window of the launcher, the norm match ignoring the interaction term's share of an injected feature, one random direction only. Its own input was truncated: it did not see the evaluator, the specifications or the ledger decisions.",
    "CONFIRMED", [], "Recorded. The residual risks are stated in intervene.py (kill window) and here (norm match): the random control should be run with two or three seeds and the cosine to the interaction difference logged when the causal table is produced.",
    mitigation="The parts the reviewer could not see (launcher against the pinned evaluator) are exactly what the worker validation exercises: V-PARITY, V-CAUSAL, V-EOSDUMP.", overlaps=["NDR-05", "LIR-03"])


# ---------------------------------------------------------------------------------------------------------------------
# Afternoon of 2026-12-11 (Mac off the LAN; nothing run on a worker, nothing deployed). Three review inputs, each
# read against the code before anything was changed: the completion of the truncated final review on a size-checked
# bundle (reviews/20261211_afternoon/NEON_FINAL_PART2.md), an independent research-level assessment
# (NEON_RESEARCH_ASSESSMENT.md) and our own work on findings that can be advanced without a worker (LEDGER_TRIAGE.md).
def amend_pm(fid, status, note, patch=None, tests=(), mutations=(), rationale=None, mitigation=None):
    f = next(x for x in F if x["id"] == fid)
    if f["status"] != status:
        f["status_history"] = f.get("status_history", []) + [f["status"]]
        f["status"] = status
    f["verification"] = (f["verification"] + " | 2026-12-11 afternoon: " + note).strip(" |")
    if patch:
        f["patch"] = (f["patch"] + ", " + patch).strip(", ")
    f["regression_tests"] += list(tests); f["mutation_tests"] += list(mutations)
    if rationale:
        f["rationale"] = rationale
    if mitigation:
        f["mitigation"] = mitigation
    f.pop("validated_revision", None)


NP2 = "Neon final review, completion (gap cycle)"
PM1, PM2 = "0ad8afc", "9a5ef0b"
IS, VC = NX + "intervene_spec.py::", NX + "validation_compare.py::"
add("NP2-01", NP2, "finding 1", "HIGH", "intervention", "The base-swap specification (voicing bits of zˤ set to 0, 'expected sˤ-like') was not verified against the schema: an explicit voiceless bit or any other differing feature would make it an unattested core; and the standard readout cannot tell a swap to sˤ from a loss of the modifier.",
    "REJECTED", [], "Checked against the schema: features(zˤ) minus the two voicing bits IS features(sˤ), element for element (voicing is privative); likewise z plus the pharyngeal bit is zˤ. A test now asserts both. The reading-rule half of the finding is real and is NFR-14.", PM1,
    [IS + "test_the_base_swap_specification_gives_exactly_the_vector_of_the_voiceless_emphatic"], rationale="The specification gives exactly the vector of sˤ; verified on the schema and pinned by a test.", overlaps=["NFR-14"])
add("NP2-02", NP2, "finding 2", "HIGH", "validation", "The reference step of the GPU smoke requires every contract check to be PASS; a checkpoint without recorded training sources gives NOT_RECORDED and would fail the smoke falsely.",
    "REJECTED", [], "The smoke's checkpoint is a revision-3 acquisition checkpoint, which records its sources; the campaign's own run check (acq/xz/xz_run_check.py) requires the same six checks to be PASS and passes on it. Accepting NOT_RECORDED would weaken the check.",
    rationale="Not applicable to the checkpoints the smoke reads; the stricter rule is the campaign's own.")
add("NP2-03", NP2, "finding 3", "HIGH", "validation", "The GPU smoke never ran the spherical interpolation (doses 0 and 1 return early), the interaction path, the flat arm or a language override; the effect comparison passed with one changed recording of four touched ones; locality inside a touched utterance is not visible to a comparison of recordings.",
    "PATCHED", [], "Confirmed by reading. The causal smoke adds the half-dose output patch and the interaction removal and requires every touched recording to change; token-level locality inside an utterance is covered by the tensor tests, which run in the CPU validation step. Still not in the GPU smoke: the flat arm and the language override (CPU compatibility step and tensor tests only).", PM1,
    [VC + "test_strict_effect_requires_every_touched_recording_to_change"], ["mutation:compare:touched_may_stay_identical"])
add("NP2-04", NP2, "finding 4", "HIGH", "intervention", "A language override leaves the evaluator's record labels at the manifest language, and with two language modes the same intervened audio is generated twice under two condition names.",
    "PATCHED", [], "Confirmed against the pinned evaluator. An override (an explicit null tag included) is refused unless exactly one language mode is given; the run record and the relabelled result carry language_override and effective_language.", PM1,
    [IS + "test_runs_that_could_not_be_read_are_refused_before_anything_is_written"], ["mutation:intervene:override_under_several_modes", "mutation:intervene:null_tag_not_an_override", "mutation:intervene:equals_form_of_lang_mode_missed"])
add("NP2-05", NP2, "finding 5", "MEDIUM", "intervention", "The launchers took the evaluator's directory with abspath; the evaluator resolves symbolic links before putting its directory on the import path.",
    "PATCHED", [], "Confirmed (Path(__file__).resolve() in the evaluator). Both launchers use the resolved path. No symbolic link is involved on the workers today; no dedicated test.", PM1)
add("NP2-06", NP2, "finding 6", "MEDIUM", "intervention", "tokens_selected_total counted every featurisation call (the evaluator featurises a text several times): not a number of tokens.",
    "PATCHED", [], "Confirmed. tokens_selected_unique_texts and featurize_calls are recorded beside it; the comparison tools read the per-text record, not the total.", PM1)
add("NP2-07", NP2, "finding 7", "MEDIUM", "intervention", "The evaluator's own result was kept as evaluator_output.unlabelled.json with its standard schema and a passing contract; the guard for standard readouts did not know the dump's markers.",
    "PATCHED", [], "Confirmed. The kept copy is wrapped under another schema with the sha256 of the original (an unreadable result is kept byte for byte under a non-JSON name); the guard refuses every marker of an intervened or head-silenced run.", PM1,
    [IS + "test_the_evaluators_result_is_kept_under_another_schema_and_the_guard_sees_every_marker"],
    ["mutation:intervene:quarantine_keeps_the_schema", "mutation:intervene:quarantine_leaves_the_result", "mutation:intervene:guard_ignores_the_dump"], overlaps=["LIR-05"])
add("NP2-08", NP2, "finding 8", "MEDIUM", "intervention", "The parent-text control generates through a path no intervention reaches and its records have no EOS trace: the comparison tools fail on it.",
    "PATCHED", [], "Confirmed. The launcher refuses the option before anything is written.", PM1, [IS + "test_runs_that_could_not_be_read_are_refused_before_anything_is_written"], ["mutation:intervene:parent_text_control_accepted"])
add("NP2-09", NP2, "finding 9", "MEDIUM", "experiment design", "Injection on plain z switches on the modifier lane AND the interaction term while its random control matches the lane only; no specification injected through the lane alone; the wrong-modifier control may be gated to nothing on this core; one random direction per control.",
    "PATCHED", [], "Agreed. Added: injection with the interaction term off and its control, lane removal with the interaction term off, two more random seeds for each random control; validation/mod_norms.py reports on the real checkpoint the size of the lane path, of the interaction path and of the wrong modifier's lane contribution (CPU, tonight). The wrong-modifier cell is not read before that file exists.", PM1 + ", " + PM2,
    [IS + "test_every_declared_specification_validates_and_only_the_null_ones_are_null", NX + "intervene_torch.py::test_injection_without_the_interaction_term_is_core_plus_gated_modifier"], overlaps=["NDR-06"])
add("NP2-10", NP2, "finding 10", "MEDIUM", "experiment design", "Removing the feature in the flat arm on the HELD-OUT segment cannot test necessity: its recall is already at the floor.",
    "PATCHED", [], "Agreed. A specification on a TRAINED emphatic (sˤ) of the flat arm is added; the held-out one stays as a sensitivity check only.", PM1)
add("NP2-11", NP2, "finding 11", "LOW", "intervention", "A selector with a length mark under ignore_length never matched its singleton; keys were not NFC-normalised; feature-named operations were accepted on the shuffled arm, where the selected segment carries another segment's vector.",
    "PATCHED", [], "All three confirmed and refused or normalised at validation / installation. The fourth point (a non-canonical modifier order skipped by the substitution) is caught by the existing substitution check: no change.", PM1,
    [IS + "test_a_length_mark_under_ignore_length_is_refused_and_keys_are_normalised", NX + "intervene_torch.py::test_feature_named_operations_are_refused_on_the_shuffled_arm"],
    ["mutation:intervene:length_mark_under_ignore_length", "mutation:intervene:keys_not_normalised"])
add("NP2-12", NP2, "finding 12", "LOW", "EOS", "The dump check never opened the saved head inputs and ignored dump records the served run does not hold.",
    "PATCHED", [], "Confirmed. Shape, finiteness and the index's frame count are checked per trajectory; extra or repeated index rows fail. That the saved state is what the head read is proved where a head is available: eos_fit_adapter.py refuses a head that does not reproduce the dumped logits.", PM1 + ", " + PM2,
    [VC + "test_dump_parity_checks_the_saved_states_and_the_record_set", NX + "eos_fit_adapter.py::test_the_head_must_reproduce_the_dumped_logits"],
    ["mutation:compare:saved_states_unchecked", "mutation:compare:extra_dump_records", "mutation:compare:repeated_index_rows"])
add("NP2-13", NP2, "finding 13", "LOW", "validation", "Smoke script robustness: a panel row without prompt_ipa raised; unquoted argument expansion; a result written non-atomically.",
    "PATCHED", [], "The missing field is handled. The other two are left: the arguments hold no spaces on the workers and the result is read only after the script ends.", PM1)

NRA = "Neon research assessment (2026-12-11)"
RS, TS = NX + "relational_shuffle.py::", "tests/test_tonight_entries.py::"
add("NRA-01", NRA, "section 3, point 1", "MEDIUM", "feature representation", "The interaction term is dropped per token in training (30 %) without the inverse scaling: read as a train / inference mismatch that enlarges the non-compositional residual at inference.",
    "REJECTED", [], "Read in the encoder: true as a description, not a defect. The whole residual of a token is on or off; at inference every token is in the 'on' state it had in 70 % of its training occurrences, with the same scale. Rescaling would change every existing parent's function. What follows from it is an experiment, not a correction: an acquisition arm with the interaction modules frozen, only if the causal table shows the interaction term carrying the held-out segment.",
    rationale="Per-token stochastic depth without rescaling is in-distribution at inference; no parent is changed for it.", mitigation="zx_interaction_zero and mod_norms.py measure the interaction path before any recipe change.")
add("NRA-02", NRA, "section 1.B.1", "MEDIUM", "documentation", "'Symmetric margin: genuine negative' is too wide: the measured arm rejects the tested form (a hinge that raises the error of the twin text on plain-phone audio, over whole utterances unless frame selection was on), not frame-local or warmed-up bidirectional contrast.",
    "CONFIRMED", [], "Agreed on the wording. FINDINGS keeps the measured number; the class becomes NEGATIVE FOR THE TESTED FORM. To read on the worker: whether the arm ran with frame selection (its recorded command).",
    mitigation="No claim that bidirectional contrast cannot work; no budget on it now.")
add("NRA-03", NRA, "section 1.B.2", "MEDIUM", "documentation", "'Head-only and body-only scopes worse than joint' was measured on q; an earlier body-only hybrid arm (revision 2) acquired the emphatics and not q: the negative is contrast-specific, and the natural surgical scope (encoder + flow head + upper layers, speaker projection frozen) was never run.",
    "CONFIRMED", [], "Agreed on the wording: NEGATIVE for q, not measured for the emphatics on the corrected trainer. --freeze-modules speaker_proj exists in the trainer and was never used: recorded as an untested option, gated behind the cross-voice measurement prerequisites (NDR-08).")
add("NRA-04", NRA, "section 2.A", "HIGH", "experiment design", "The reading table of the relational / full parent controls had four holes: a relational image of the held-out base far from the images of the trained emphatic bases (a floor would not show that true cores are needed); no identity requirement (two arms can score the same 'marked' rate on different consonants); a full derangement moves modifier bits onto pretraining segments, so the parents differ in the modifier lane's history; one map is one draw.",
    "PATCHED", [], "All four confirmed by reading our own builder. The report gives the spread of the declared pairs' bases truly and under the map and the search can bound it; every emphatic pair is declared so the checks cover all of them; the modifier lane's token counts in the pretraining corpus are reported truly and under the map; two seeds are prepared for each mode; the plan requires the identity cells for every arm of the table.", PM2,
    [RS + "test_the_spread_of_the_pair_bases_is_reported_and_can_be_limited", RS + "test_the_full_map_reports_the_modifier_bits_it_moves_into_pretraining"], overlaps=["NDR-01", "NFR-04"])
add("NRA-05", NRA, "section 2.B", "HIGH", "experiment design", "Two new 8,000-step parents (7-8 GPU-hours) were the only prepared control of the composition claim; a control on the existing hybrid parent that removes the base + modifier link for the acquisition language decides the first question for about a tenth of the cost.",
    "PATCHED", [], "Agreed and made precise. The reviewer's derangement of the emphatics would make the held-out floor a tautology (the objection of NFR-04); the control implemented keeps every emphatic's true core and gives each core a modifier no other core uses and no corpus trained, on a derived copy of the hybrid parent (tensors proved equal; arm label and map only). Prepared with its reading rule; NOT run.", PM2,
    [NX + "unshared_modifier.py::test_every_marked_segment_keeps_its_core_and_gets_a_modifier_no_other_core_has", NX + "unshared_modifier.py::test_a_partial_map_goes_on_a_hybrid_parent_only", TS + "test_held_out_arms_exclude_their_segments_from_the_rows_and_from_the_margin"])
add("NRA-06", NRA, "section 2.C", "MEDIUM", "experiment design", "sˤ is a weak second holdout (one voicing bit from zˤ, 42 medial tokens); more diagnostic: a core-lane holdout (q, ʕ) and a cross-manner modifier holdout (tˤ, rˤ).",
    "CONFIRMED", [], "Agreed. Prepared: q held out (probe validated, 444 tokens) and the joint holdout {zˤ, ðˤ}. Not prepared: tˤ (its probe was REJECTED in calibration) and rˤ, ʕ (no validated cell as a holdout pair): a holdout whose probe is not validated is INCONCLUSIVE by rule, so they wait for calibration.",
    mitigation="Today's sˤ result is reported as a same-neighbourhood replication, not as generality.", overlaps=["NDR-03"])
add("NRA-07", NRA, "sections 4 and 6", "HIGH", "experiment design", "Cross-voice training variants should stop until the probe's shift under host voices is measured on real speech and a speaker-similarity readout exists; the corrected invariance objective proposed is a same-speaker counterfactual shift (marked minus plain text under one voice, matched to the detached donor shift), and the first experiment a timbre-perturbed donor set applied identically to prompt and target.",
    "CONFIRMED", [], "Agreed with the order; consistent with NDR-08 and with access_gate.py, which refuses a verdict without both measurements. Neither the objective nor the perturbation tool is implemented: no real host-language recordings of the contrast are on the workers as far as recorded (NOT VERIFIED from here), and a new objective in the trainer is a new trainer revision.",
    mitigation="No cross-voice arm is in tonight's entries.", overlaps=["NDR-08", "NDR-09", "RV-06"])
add("NRA-08", NRA, "section 3, points 2-4", "MEDIUM", "feature representation", "Design observations on the hybrid encoder: modifier rows start at about twice the core's scale before the layer norm, one scalar scales every modifier, the modifier gate is trained only on the cores that carry a modifier, the context blocks can carry phonotactic cues.",
    "DEFERRED", [], "Read in the encoder: accurate as descriptions (initial std 0.5 for modifier rows, scalar mod_scale, gate bias 2 with zero weights, two context blocks). None is a defect of a measured result.",
    rationale="A change of the encoder needs a new parent; nothing measured so far asks for one.", mitigation="validation/mod_norms.py reports the gate and path sizes on the real checkpoint; freezing the gate / the interaction modules / the context blocks during acquisition are conditional arms named in TONIGHT_PLAN.md.")

EA2 = NX + "exposure_audit2.py::"
amend_pm("NCR-06", "PATCHED", "second version written (next/exposure_audit2.py; the first stays): encoder segments instead of substrings, every phone field, equivalent spellings each under its own name, declared orthography, manifest hashes, corpora that could not be read listed; rows without a phone field block the holdout gate. Real manifests: tonight (CPU). The base model's data is not auditable on the workers: stated in every gate result.", PM1,
         [EA2 + "test_every_phone_field_is_scanned_not_the_first", EA2 + "test_equivalent_spellings_are_exposure_each_under_its_name", EA2 + "test_orthography_is_scanned_for_declared_equivalents", EA2 + "test_rows_the_audit_could_not_search_block_the_gate"],
         ["mutation:exposure:first_field_only", "mutation:exposure:spellings_ignored", "mutation:exposure:orthography_ignored", "mutation:exposure:substring_counting", "mutation:exposure:gate_ignores_unsearched_rows"])
for _f in ("NQ-F02", "LU-P02", "LU-P24"):
    amend_pm(_f, "PATCHED", "the content column of the --no-capped variant now leaves the capped recordings out by file name and counts them, or prints NOT FILTERED when the content items carry no recording name (no unfiltered mean under the filtered title). The standard table is unchanged. The workers' copy is the old one until the next installation.", PM2,
             [RT + "test_content_under_no_capped_leaves_out_capped_recordings_by_name_or_says_it_cannot"], ["mutation:reuse:capped_items_averaged", "mutation:reuse:unfiltered_mean_under_filtered_title"])
for _f in ("NQ-F32", "LU-P32"):
    amend_pm(_f, "PATCHED", "the request (alphas, target names, existing targets) is validated before anything is read or written. No pure test (the file imports torch): to run on the worker.", PM2)
amend_pm("NDR-01", "PATCHED", "corrected controls PREPARED, none run: maps over the whole declared inventory before pretraining (full; relational = cores deranged, modifier lane true) with a launcher that gives the unmodified parent trainer a declared map, and the unshared-modifier control on the existing hybrid parent (NRA-05). The historical arms keep the reading of NDR01_SHUFFLED_CONTROL.md.", PM1 + ", " + PM2,
         [RS + "test_relational_keeps_the_modifier_lane_and_every_relation_and_no_true_core", RS + "test_full_leaves_no_true_vector_and_breaks_every_declared_pair", RS + "test_the_replacement_returns_the_whole_declared_map_and_refuses_an_uncovered_corpus_key"],
         ["mutation:shuffle:relational_drops_the_modifiers", "mutation:shuffle:true_vector_not_a_problem", "mutation:parent:uncovered_corpus_key_accepted", "mutation:parent:map_restricted_to_the_corpus"])
amend_pm("NDR-03", "PATCHED", "the joint holdout {zˤ, ðˤ} is prepared as a HELD stage (XJH) with its exposure audit in the CPU preparation; not run.", PM2, [TS + "test_held_out_arms_exclude_their_segments_from_the_rows_and_from_the_margin"])
amend_pm("NDR-06", "PATCHED", "the specification set now separates feature removal, lane removal with and without the interaction term, injection with and without it, specificity and three random seeds (NP2-09); panel-level wrapper and HELD entries prepared; not run.", PM1 + ", " + PM2,
         [IS + "test_every_declared_specification_validates_and_only_the_null_ones_are_null", TS + "test_the_minimal_causal_table_runs_first_in_its_declared_order_behind_the_validation"])
amend_pm("NDR-07", "PATCHED", "the fit reuses the existing D1 tool through an adapter that refuses a head for another weight set or several guidance values, refuses a head that does not reproduce the dumped logits, never fits on the replay split and records what the head is valid for; derive_eos_ckpt.py writes it into one weight set. Not run.", PM2,
         [NX + "eos_fit_adapter.py::test_a_head_is_valid_for_one_checkpoint_weight_set_and_guidance_value", NX + "eos_fit_adapter.py::test_join_names_what_forbids_a_fit"],
         ["mutation:refit:head_of_the_other_weight_set", "mutation:refit:several_guidance_values", "mutation:refit:fit_and_replay_share_texts"])
amend_pm("NR5-04", "CONFIRMED", "reading aid written (next/unk_drift.py): the <unk> row's move against the parent, relative to the typical row, and its component along marked - plain for the trained emphatics; a held-out segment with a row fails. To run on the two atomic arms tonight (CPU).", PM2,
         [NX + "unk_drift.py::test_a_move_towards_the_marked_member_is_measured_along_the_pair_direction"], ["mutation:unk:direction_reversed", "mutation:unk:held_out_row_accepted"])
amend_pm("NFR-15", "CONFIRMED", "the part of the final review that the tool had cut was completed on a bundle that states its own size and ends with a marker the reviewer must confirm (build_inline.py; 131,737 bytes, 25 files, marker confirmed): findings NP2-01..13.", PM1)
amend_pm("NFR-04", "PATCHED", "superseded as controls by maps built over the whole inventory before pretraining (NDR-01) and by the unshared-modifier control (NRA-05); the two extensions stay diagnostics.", PM2)

# stages prepared for the evening: revision 3, option combinations exercised by the stage smokes of C6ZH / C6ZS
# (a held-out segment list with a reduced margin list; a shuffled-arm parent) under new values. As for the day's
# stages, each stage's own evidence is its arm-command record.
NIGHT3 = ["UNSH", "XQH", "XJH"]
STAGES += NIGHT3
for _st in NIGHT3:
    STAGE_INCLUDES[_st] = [R10, LATER]
    EVIDENCE[f"ARM-COMMANDS-{_st}"] = {"kind": "record", "sources_bound": True, "path": f"runs/AUDIT-EVIDENCE/arm_commands_{_st}.json"}
    STAGE_EVIDENCE[_st] = [f"ARM-COMMANDS-{_st}"]

# stages of the night of 2026-12-11/12 (owner GO in the evening: 80 GPU-hours): revision 3 again, the option
# combinations of the day's stages (a held-out list, a parent given by path) under new values and new parents.
NIGHT5 = ["XJF", "XZS", "RELS", "RELT", "P2H"]
STAGES += NIGHT5
for _st in NIGHT5:
    STAGE_INCLUDES[_st] = [R10, LATER]
    EVIDENCE[f"ARM-COMMANDS-{_st}"] = {"kind": "record", "sources_bound": True, "path": f"runs/AUDIT-EVIDENCE/arm_commands_{_st}.json"}
    STAGE_EVIDENCE[_st] = [f"ARM-COMMANDS-{_st}"]

# Next research cycle, stage 1 (docs/NEXT_CYCLE.md; PREPARED on 2026-12-12, nothing launched): arms launched from the
# standalone checkout, whose acquisition trainer is revision 5 (the same bytes as the deployed v5/). The stage is
# therefore bound to r5 and requires r5's worker tests and validation record (with the added options off, r5
# reproduces r3: R5-VALIDATION). It has no arm-command record: the checks that record stood for (budget guard and
# gate in every training command) are made by the standalone launchers themselves (D12-07), which also refuse a gate
# whose stage is bound to another trainer revision than the checkout's (D12-11).
NC1 = "NC1"
STAGES += [NC1]
STAGE_INCLUDES[NC1] = [R10, LATER]
STAGE_REVISION[NC1] = "r5"
STAGE_EVIDENCE[NC1] = ["TESTS-WORKER-R5", "R5-VALIDATION"]


# Focused final review of the scientific implementations (reviews/20261211_afternoon/NEON_FOCUSED_FINAL.md; bundle
# 133,815 bytes, 13 files, end marker confirmed). Read against the code before anything was changed.
NFF = "Neon focused final review (2026-12-11)"
PM3 = "see the commit 'Correct the prepared experiments after the two final reviews'"
FA_T, TT = NX + "eos_fit_adapter.py::", "tests/test_tonight_entries.py::"
add("NFF-01", NFF, "finding 1", "HIGH", "EOS", "The dump wrapper writes two dumps per checkpoint (donor rows, preservation panel) and the fit adapter read one directory: given the parent directory it failed, given one sub-dump it fitted without the parents' languages.",
    "PATCHED", [], "Confirmed by reading both. The adapter takes several dumps of ONE checkpoint, refuses dumps that differ in checkpoint, weight set or guidance, and resolves each trajectory in its own dump.", PM3)
add("NFF-02", NFF, "finding 2", "HIGH", "EOS", "The dumps are the standard readout's own items, so a 'confirmation on items in neither split' had no items left; with 12 items per language a per-language early-stop limit of 5 % cannot be certified.",
    "PATCHED", [], "Confirmed. Items are split fit / replay / confirm BY SPEAKER (deterministic), the adapter refuses a speaker or a text in two splits and never reads the confirm split offline; the confirmation is free-running on the confirm speakers only. The dump takes up to 60 items per language and the plan calls a language with fewer than 20 replay items INCONCLUSIVE.", PM3,
    [FA_T + "test_the_three_way_split_is_by_speaker_and_deterministic", FA_T + "test_join_names_what_forbids_a_fit"], ["mutation:refit:speaker_in_two_splits", "mutation:refit:empty_split_accepted"])
add("NFF-03", NFF, "finding 3", "HIGH", "intervention", "The panel wrapper called a non-null intervention COMPLETE even when it selected no token (a silent no-op would read as 'the control does nothing').",
    "PATCHED", [], "Confirmed for the wrapper: a non-null specification that touched no token now FAILS. The example given (random controls with the zx_ prefix on the plain-z panel) is not a defect: those specifications select plain z, as their names' text and the specification test say.", PM3, overlaps=["NP2-06"])
add("NFF-04", NFF, "finding 4 and verdict", "HIGH", "experiment design", "The unshared-modifier control confounds 'no shared modifier' with 'an untrained random row at the token' (which can garble it; the pair probe cannot tell that from a plain z), and once the causal table shows necessity its floor is nearly implied: the pharyngeal row is untrained in the hybrid parent too and only the other emphatics can train it.",
    "CONFIRMED", [], "Agreed; it was our own doubt, stated in the review prompt. The stage stays prepared but is OPTIONAL and LAST in the generated entries and in the plan; nothing waits for it. NRA-05's 'decides the first question' is withdrawn: the causal table decides it at a third of the cost.",
    mitigation="If ever run: read with the unread rate and against the hybrid arm's other emphatics; no 'floor' from an interval alone.", overlaps=["NRA-05"])
add("NFF-05", NFF, "finding 5", "HIGH", "interpretation", "The decision rule of the minimal causal table was ambiguous about the random-vector cell (added to the token, not replacing its modifier) and lacked the guards: unread rate under feature removal, lane against interaction, neighbours.",
    "PATCHED", [], "Agreed. The plan states that the random vector is ADDED with the modifier intact (so the supported pattern is 'stays high'), requires the unread rate not to rise under feature removal, reports lane / interaction and target / neighbours as localisation, and calls the minimal table 'necessity' only: sufficiency on the plain-z panel follows it.", PM3,
    [TT + "test_necessity_then_sufficiency_run_first_as_one_serial_chain_behind_the_validation"])
add("NFF-06", NFF, "finding 6", "HIGH", "EOS", "Adapter: empty or single-speaker splits accepted, repeated runs with another L2 could select on the replay split, file names derived from ids could collide or confuse the fit tool, and the fit tool's file format beyond 'zc' is unknown.",
    "PATCHED", [], "Confirmed. Empty splits and shared speakers are refused; file names are neutral serial stems with a recorded table; the L2 value is fixed before the run by rule (documented, not enforceable by the tool). The fit tool's exact input is NOT VERIFIED off the worker: its first use is a dry run.", PM3,
    [FA_T + "test_join_names_what_forbids_a_fit"])
add("NFF-07", NFF, "finding 7", "HIGH", "experiment design", "Full-derangement check: a plain twin that received the pair's modifier passed; a marked segment outside the declared pairs (a geminate) could keep the modifier; an image the schema does not know passed. The parent launcher promised to check the map's sha256 and did not.",
    "PATCHED", [], "All confirmed by reading. Each is a problem now; the map's sha256 is written in its report and verified by the launcher.", PM3,
    [NX + "relational_shuffle.py::test_full_mode_refuses_a_plain_twin_or_an_undeclared_geminate_that_carries_the_modifier", NX + "relational_shuffle.py::test_the_report_binds_the_map_file_and_the_launcher_refuses_another_file"],
    ["mutation:shuffle:plain_twin_may_carry_the_modifier", "mutation:shuffle:undeclared_marked_keeps_modifier", "mutation:parent:map_sha_unchecked"])
add("NFF-08", NFF, "finding 8", "MEDIUM", "experiment design", "A tight bound on the spread of the pair bases sends coronals to coronals (partial phonetic truth in the 'no true core' control) and a mean can hide one outlying image.",
    "CONFIRMED", [], "Agreed. The preparation builds one unconstrained map and one mildly bounded map (0.25) and both reports are read (distances, images) before either is used; no bound of 0. Not added: per-base overlap metrics (read from the map itself).",
    mitigation="Two maps before a relational result is read; the bound is declared before any model output.")
add("NFF-09", NFF, "finding 9", "HIGH", "interpretation", "Decision rules lacked branches: no quantitative gate after today's replications and no branch for the sˤ holdout failing or the analogical atomic control succeeding; the joint holdout removes the only two voiced-obstruent emphatics; the q holdout had no rule when the seen arm does not separate q or the parent already realises it.",
    "PATCHED", [], "Agreed; the plan's parts 1 and 4d are rewritten with these branches and scopes.", PM3)
add("NFF-10", NFF, "finding 10", "MEDIUM", "queue / ops", "Generated entries: the dumps waited for the optional stage's gate, later cells were not chained serially, the q-panel readouts did not require the CPU preparation, and the estimate left out the peer panels.",
    "PATCHED", [], "Confirmed. One serial chain; the dumps depend on the dump smoke only; the q panels require the preparation; estimates corrected (core 6.65 h). The exclusion of geminates with a held-out segment was read in the trainer (length is stripped before matching).", PM3,
    [TT + "test_the_optional_stage_is_last_and_the_dumps_do_not_wait_for_it", TT + "test_peer_fetches_come_after_the_core_gpu_work_of_the_lane"])
add("NFF-11", NFF, "finding 11", "MEDIUM", "intervention", "Panel wrapper: a failed conversion ended the script before the verdict file; the verdict did not record the checkpoint.",
    "PATCHED", [], "Confirmed and corrected (checkpoint path, sha256 and weight set recorded). Not changed: the scorer's manifests (the plain-z panel is drawn from the evaluation manifest it is given) and the weights option (the evaluator's default, as in every standard readout).", PM3)
add("NFF-12", NFF, "finding 12", "MEDIUM", "experiment design", "Edge cases: admissibility checked on an un-normalised string; symbols of neither class that share a vector were not all listed as identity; the unshared map checked two lanes, not the whole vector.",
    "PATCHED", [], "Confirmed and corrected; the whole vector is asserted.", PM3)
amend_pm("NRA-05", "PATCHED", "superseded in priority by NFF-04: the stage is optional and last.")


# Independent implementation review of the afternoon's code (reviews/20261211_afternoon/LUNA_IMPL_REVIEW2.md; a
# sanitised copy of the repository paths; the reviewer could read, its sandbox could not run the tests). It read the
# revision BEFORE the relational map was reworked and before the focused review's corrections.
LI2 = "Luna implementation review 2 (2026-12-11)"
PM4 = "see the commit 'Correct the prepared experiments after the two final reviews'"
add("LI2-01", LI2, "findings 1, 2, 7, 14, 17", "MEDIUM", "review", "Five points that are not defects: test files 'missing' from staging (they were not in the review bundle; they exist in the repository); the CPU preparation runs the tensor tests (on the worker, where they are meant to run); the smoke refuses a NOT_RECORDED source check (NP2-02); locality inside a touched recording (tensor tests, NP2-03); the interpolation tool writes its INCOMPATIBLE report (its documented output, NQ-F14).",
    "REJECTED", [], "Each read against the repository.", rationale="Bundle artefact, intended behaviour, or already decided with its reason (NP2-02, NP2-03, NQ-F14).", overlaps=["NP2-02", "NP2-03", "LIR-01"])
add("LI2-02", LI2, "finding 3", "HIGH", "experiment design", "A relational map reported COMPLETE while moving a tone mark with its vowel (a˥ -> u): the tone lane was not preserved.",
    "PATCHED", [], "Confirmed on the reviewed revision; found independently and corrected before the review returned (commit 83ea091): tone is carried like a modifier, the split is found on the feature vectors, the permutation is a constrained matching.", "83ea091",
    [NX + "relational_shuffle.py::test_marks_in_front_tone_marks_and_precomposed_letters_are_carried_not_deranged"], ["mutation:shuffle:tone_not_carried", "mutation:shuffle:marks_may_change_meaning_on_the_image"])
add("LI2-03", LI2, "findings 4, 5", "HIGH", "checkpoint derivation", "The parent launcher accepted an edited map of the same length and never compared the trained checkpoint's map; the partial-map derivation accepted any map (one that strips the modifier, one naming a segment that does not exist).",
    "PATCHED", [], "Confirmed. The map's sha256 is in its report and verified (NFF-07); after the run the launcher reads the map back from the last checkpoint and fails if it differs (torch: not run); a partial map is accepted only with the COMPLETE report of unshared_modifier.py that holds exactly that map.", PM4,
    [NX + "unshared_modifier.py::test_a_partial_map_must_be_the_one_its_report_describes", NX + "relational_shuffle.py::test_the_report_binds_the_map_file_and_the_launcher_refuses_another_file"], ["mutation:partial:report_not_required", "mutation:parent:map_sha_unchecked"], overlaps=["NFF-07"])
add("LI2-04", LI2, "findings 6, 18", "HIGH", "data integrity", "The CPU preparation audited the whole donor manifest under another name, so the holdout gate (which requires the corpus acquisition_kept) could never be READY, and a required corpus listed as not audited did not block the gate.",
    "PATCHED", [], "Confirmed. The audit filters a corpus as the trainer filters the donor rows (encoder segments, length ignored) and reads what remains under the required name; a required corpus listed as not audited is a reason.", PM4,
    [NX + "exposure_audit2.py::test_the_donor_corpus_is_read_as_the_trainer_keeps_it"], ["mutation:exposure:donor_rows_not_filtered_as_the_trainer", "mutation:exposure:gate_ignores_an_unaudited_required_corpus"], overlaps=["NCR-06"])
add("LI2-05", LI2, "findings 9, 10", "HIGH", "EOS", "A non-finite state or logit passed the head-consistency check (nan > tolerance is False); an input with no replay item could complete.",
    "PATCHED", [], "Confirmed; both refused.", PM4, [NX + "eos_fit_adapter.py::test_the_head_must_reproduce_the_dumped_logits", NX + "eos_fit_adapter.py::test_join_names_what_forbids_a_fit"],
    ["mutation:refit:non_finite_values_consistent", "mutation:refit:empty_split_accepted"], overlaps=["NFF-06"])
add("LI2-06", LI2, "findings 8, 11, 12, 13, 15, 16, 19", "MEDIUM", "validation", "Smaller points: the causal smoke runs seven interventions against an estimate for five; the unknown-row drift completed without shared rows; an unknown language fell back to the null profile silently; a no-op intervention or a repeated record could complete a panel; one nameless content item was averaged under the filtered title; a repeated served record was overwritten silently.",
    "PATCHED", [], "All confirmed and corrected (estimate 0.55 h; refusals).", PM4,
    [NX + "unk_drift.py::test_without_shared_rows_there_is_no_typical_move_to_read_against", RT + "test_content_under_no_capped_leaves_out_capped_recordings_by_name_or_says_it_cannot"], ["mutation:unk:no_typical_row_accepted", "mutation:reuse:unfiltered_mean_under_filtered_title"], overlaps=["NFF-03"])


# Third review round, asked by the owner on the final revision (commit 6e9d270): a code review by each reviewer
# (reviews/20261211_afternoon/NEON_CODE_REVIEW3.md: bundle 139,006 bytes, 14 files, end marker confirmed;
# LUNA_CODE_REVIEW3.md: a sanitised copy of the tree with every test). Each point read against the code.
NC3, LC3 = "Neon code review 3 (2026-12-11)", "Luna code review 3 (2026-12-11)"
PM5 = "see the commit 'Correct the prepared code after the third review round'"
RSH, EX2, TTE = NX + "relational_shuffle.py::", NX + "exposure_audit2.py::", "tests/test_tonight_entries.py::"
add("NC3-01", NC3, "finding 1", "HIGH", "experiment design", "The CPU preparation declared q|k as a pair for the shuffled-parent maps: a core contrast has no modifier difference, so 'relation kept' was false on every seed, both relational maps would have been REFUSED and the preparation's summary FAILED, blocking every prepared entry.",
    "PATCHED", [], "Confirmed by reading check(). The pair is removed from the preparation, and a declared pair without a modifier difference is refused at once with that reason instead of exhausting the seed search.", PM5,
    [RSH + "test_a_declared_pair_without_a_modifier_difference_is_refused_at_once"], ["mutation:shuffle:core_pair_not_refused"])
add("NC3-02", NC3, "findings 2, 4, 18", "HIGH", "queue / ops", "Generated entries of worker 1: the later causal cells had lost their dependency on necessity + sufficiency (it was overwritten by the peer readouts), the peer readouts fanned out from one entry, and the optional stage did not require the CPU preparation that builds its parent.",
    "PATCHED", [], "Confirmed for the dependency and the preflight. The later cells wait for the core to PASS, the peer readouts are one serial chain, the optional stage's gate and training require the preparation. Not a defect: 'several GPU jobs at once' (a lane runs one entry at a time); the dumps are meant to be independent of the causal chain.", PM5,
    [TTE + "test_the_lane_is_one_order_and_later_cells_wait_for_necessity_and_sufficiency"], ["mutation:tonight:later_cells_not_waiting_for_the_core"], overlaps=["NFF-10"])
add("NC3-03", NC3 + "; " + LC3, "Neon 3, 8; Luna 1, 2", "HIGH", "experiment design", "Map search: the feature function was recomputed for every candidate seed (hours at thousands of tries on a real inventory); the decomposition asked for vectors of NFD strings; an inventory key not in NFC would give a map entry the encoder never looks up; the matching recurses once per unit.",
    "PATCHED", [], "Confirmed (the cost by the second reviewer's probe: about 87,000 feature calls per attempt on 424 keys). Vectors are cached for the whole search, parts are NFC before their vector is asked for, a key that is not NFC is refused, the recursion limit is raised, the preparation asks for 2,000 tries. The inventory tool already writes NFC keys.", PM5,
    [RSH + "test_an_inventory_key_that_is_not_nfc_is_refused", RSH + "test_the_search_is_deterministic_for_a_seed"], ["mutation:shuffle:non_nfc_key_accepted"])
add("NC3-04", NC3 + "; " + LC3, "Neon 5, 12; Luna 6, 7, 8, 9", "HIGH", "data integrity", "Exposure audit: any capital letter in a phone string doubled every hit; a decomposed orthographic letter counted its bare base; no corpus at all was 'complete'; a repeated corpus name or a mistyped --kept name was accepted; the tool exited 0 when rows could not be searched; the gate accepted a record without the count of unsearched rows.",
    "PATCHED", [], "All confirmed (the double count by a probe: zˤ Zˤ gave 3). Corrected; the tool exits 4 when a corpus could not be searched (a corpus DECLARED not audited is reported, not a failure); the gate wants the second-version record.", PM5,
    [EX2 + "test_an_unrelated_capital_does_not_double_the_count", EX2 + "test_a_decomposed_orthographic_letter_is_one_equivalent_and_no_corpus_is_not_complete", EX2 + "test_cli_refuses_repeated_or_malformed_corpora_and_an_unknown_kept_name", EX2 + "test_the_gate_wants_a_second_version_record_and_the_cli_fails_on_unsearchable_rows"],
    ["mutation:exposure:upper_case_counted_twice", "mutation:exposure:old_record_accepted_by_the_gate", "mutation:exposure:cli_passes_unsearchable_rows"], overlaps=["NCR-06", "LI2-04"])
add("NC3-05", NC3 + "; " + LC3, "Neon 6, 13; Luna 10, 11, 12", "HIGH", "EOS", "Fit adapter: dump rows without a text all counted as one shared text (every fit refused); rows without a speaker made the speaker check empty; the supplied split labels were trusted; an empty trajectory was 'consistent'; a head left by a failed fit kept its usable name; no check of the refitted head's shape and finiteness.",
    "PATCHED", [], "All confirmed and corrected: a missing text is not a shared text, a missing speaker is a refusal, every supplied split is checked against the speaker rule, the confirm split is also kept disjoint by text. Not done: one failure report for every exception path (a crash still raises; the output directory then has no COMPLETE record, which is fail-closed).", PM5,
    [NX + "eos_fit_adapter.py::test_supplied_splits_are_checked_against_the_speaker_rule_when_asked", NX + "eos_fit_adapter.py::test_missing_texts_are_not_a_shared_text_and_an_empty_trajectory_is_not_consistent"],
    ["mutation:refit:split_not_checked_against_the_speaker", "mutation:refit:missing_speaker_accepted"], overlaps=["NFF-06"])
add("NC3-06", NC3 + "; " + LC3, "Neon 9; Luna 4", "HIGH", "checkpoint derivation", "Parent launcher: the trainer exits 0 also when stopped early, and the launcher then reported success; the marker never said COMPLETE and stayed at STARTED after a crash; the checkpoint to check was the lexically last file; an abbreviated --res option passed the refusal.",
    "PATCHED", [], "Confirmed against the trainer (status STOPPED with exit 0). The trainer's own result decides: COMPLETE only when it says so, STOPPED_EARLY for a short run (a test, never a parent), a crash is recorded; the checkpoint checked is the one the result names (numeric order otherwise); option prefixes are refused. Torch path: not run.", PM5,
    [RSH + "test_launcher_refuses_what_would_not_be_the_declared_control"], ["mutation:parent:resume_accepted"], overlaps=["LI2-03"])
add("NC3-07", NC3 + "; " + LC3, "Neon 7, 10, 11, 14, 15, 16, 17; Luna 3, 13, 14, 15, 16, 17", "MEDIUM", "validation", "Smaller confirmed points: a negative modifier scale gave a negative 'size' and an --also feature outside the modifier lane indexed another row; the unshared map accepted a feature of another lane or marked segments on one core; the derived directory's config kept the source arm; the unknown-row check missed geminate or stressed rows of a held-out segment; the path-size tool did not check that a member is one segment (and its header called the bits word-medial); the panel wrapper lost the converter's exit code, crashed on a cut-short JSON and compared row counts, not rows; an empty dump could be COMPLETE; the preparation exited 0 on failure and took any RUN path; the pretraining report left tone out.",
    "PATCHED", [], "All confirmed and corrected.", PM5,
    [NX + "unshared_modifier.py::test_a_feature_outside_the_modifier_lane_or_one_shared_core_is_refused", NX + "unk_drift.py::test_a_geminate_or_stressed_row_of_the_held_out_segment_is_a_row_of_it"], ["mutation:unshared:non_modifier_feature_accepted", "mutation:unk:held_out_row_accepted"])
add("NC3-08", LC3, "finding 5", "LOW", "experiment design", "The unshared-modifier map refuses precomposed marked vowels (one code point: no removable character).",
    "REJECTED", [], "True and intended: the tool refuses what it cannot re-code exactly; the control is declared for the emphatics, which are spelled with a separate mark.", rationale="A refusal, not a wrong map; no use of the control on precomposed symbols is planned.")


# ---------------------------------------------------------------------------------------------------------------------
# First execution of the code of 2026-12-11 on a worker (evening of 2026-12-11). Evidence is on worker 1 under
# fable-upb-staging/gap_cycle_20261211*/runs (three CPU runs: revisions 86ad941 FAILED, 55f4de0 FAILED, 7e7b822
# COMPLETE; the failed stagings are kept beside the passing one) and copied to reviews/20261211_evening/. None of it
# is a registered evidence id of this ledger, so nothing below is VERIFIED here: the status says PATCHED and the
# note says what ran.
HW = "first execution on a worker (2026-12-11 evening)"
HWC = "55f4de0"
add("HW-01", HW, "CPU validation run 1, step tests", "MEDIUM", "tests", "Two tensor tests of the intervention launcher failed on their first execution: one asked the shuffled arm for a feature-named operation with an empty selection, the other called the intervened front on a pack featurised before the installation. Both contradict guards added later the same day (the tests were never run after those guards).",
    "PATCHED", [], "The guards are the intended behaviour; the tests were wrong. Corrected; a test now also asserts the refusal on the shuffled arm. Worker 1, staging 7e7b822: step tests rc 0 (267 tests with the tensor suite).", HWC,
    ["tests/test_intervene_torch.py::test_the_shuffled_arm_refuses_an_operation_naming_a_feature_even_with_an_empty_selection"], regression_of=["NP2-11"])
add("HW-02", HW, "CPU validation run 1, steps compat_*", "MEDIUM", "validation tooling", "The checkpoint compatibility check crashed on the hybrid arm (it read a log field that output-site entries do not carry) and on the shuffled arm (its non-selecting specification named a feature, which that arm refuses).",
    "PATCHED", [], "Corrected. Worker 1, staging 7e7b822: compat_hybrid, compat_flat, compat_shuffled rc 0 on the real checkpoints (24 specifications; null and non-selecting bit-identical; every active one selects, changes, stays finite and local).", HWC)
add("HW-03", HW, "CPU validation run 1, steps shuf_*", "LOW", "validation tooling", "The validation named the shuffled parent by its path on worker 2; on worker 1 it exists only as the verified peer copy. Six steps failed on the missing file.",
    "PATCHED", [], "Path corrected to the peer copy. Worker 1, staging 7e7b822: the parent's and the arm's maps are byte-equal (shuf_maps_equal rc 0); audit and both extensions written.", HWC)
add("HW-04", HW, "CPU validation run 1, step compat_flat", "LOW", "validation tooling", "The flat arm's necessity specification on a TRAINED emphatic (sˤ) selected no token: none of the sampled texts held sˤ, so the check could not exercise it.",
    "PATCHED", [], "The sˤ panel is added to the sampled texts. Worker 1, staging 7e7b822: compat_flat rc 0.", HWC)
add("HW-05", HW, "CPU validation runs 1 and 2, step identity_extract", "MEDIUM", "evaluation tooling", "The identity extractor reported half the aligned files as missing: a probe export holds the real references and a system, whose recordings live in different directories, and the tool took both.",
    "PATCHED", [], "New option --model keeps one model's files; an export without such a file is refused. Worker 1, staging 7e7b822: 146 files, 738 tokens, none missing. Format and coverage only: identity is still NOT calibrated (NDR-02).", "7e7b822")
add("HW-06", HW, "generated entries read against worker 2", "HIGH", "queue entries", "The joint and uvular holdout stages generated for worker 2 named the hybrid parent by its path on worker 1; worker 2 had no such file and the training entry's preflight did not test for it.",
    "PATCHED", [], "Found before anything was queued. The parent was copied box to box and verified against its training index (sha256 0eedf70c…29e5, fetch.json beside it); the generator names that copy for worker 2.", "b4136f8",
    ["tests/test_tonight_entries.py::test_worker_2_trains_the_hybrid_arms_from_its_own_verified_copy_of_the_parent"])
add("HW-07", HW, "day table tool", "LOW", "readout tooling", "The morning table tool tabulates only reuse panels named FLAT-R10*: the two hybrid cross-voice panels of 2026-12-11 were generated and scored but appeared in no table.",
    "CONFIRMED", [], "Read in night/morning_tables.sh (glob). The two tables were produced by hand with the same reuse_table.py (reviews/20261211_evening/results/w2). The glob is not changed on the workers.", mitigation="Tabulate by hand until the tool is next redeployed.")
add("HW-08", HW, "exposure audit 2, first run", "HIGH", "experiment design", "The uvular holdout is not a held-out segment for the parents: 13 of the 11,412 pretraining rows hold q. The kept donor rows of the zˤ holdout hold 6 sequences z ʕ in 3 rows, those of the joint holdout 24 sequences ð ʕ and 2 z ʕ in 13 rows (a plain consonant followed by the pharyngeal consonant: not another spelling of the emphatic, no ẓ / ḍ in the orthography of those rows).",
    "CONFIRMED", [], "reviews/20261211_evening/prep/exposure_*.json. By the rule written before the run a hit in the parents' corpus forbids a READY holdout: the uvular holdout stage (XQH) is NOT released. The z ʕ / ð ʕ sequences are the same in every arm and are reported as a coarticulation limit of both emphatic holdouts.", mitigation="XQH stays HELD; a q holdout needs parents without q (owner decision).")

EVR = "evening reviews of 2026-12-11 (Neon High, Codex Luna Max: reviews/20261211_evening/review)"
add("EVR-01", EVR, "Neon A2, A3; Luna 2, 3", "HIGH", "checkpoint derivation", "The parent launcher trusted the trainer's status without the step count (a short run could be recorded COMPLETE), wrote an open status vocabulary (TRAINER_EXIT_n) that the queue entries did not list, verified whichever checkpoint sorted last, and left its marker at STARTED when the verification crashed.",
    "PATCHED", [], "Confirmed in the code (the deployed trainer does write STOPPED for --stop-at, so the canary as queued was not affected). COMPLETE now needs a run asked to go to the end whose record is at the planned step; closed vocabulary; the checkpoint the trainer names, at the planned step; FAILED_CHECKPOINT_READ on a crash.", "d74ac09",
    [NX + "relational_shuffle.py::test_a_short_run_is_never_recorded_as_a_parent", "tests/test_relational_entries.py::test_every_status_the_launcher_can_write_is_known_to_the_entries"])
add("EVR-02", EVR, "Neon A1; Luna 1", "HIGH", "launch wrapper", "The parent wrapper passed any trailing option to the trainer (another --out, --steps, --seed, a holdout) and ignored the environment overrides the matched parents' wrapper honours; it accepted any COMPLETE map.",
    "PATCHED", [], "Only '--stop-at N' may follow; POOL_OVERRIDE / TRAIN_MANIFEST / DEV_MANIFEST / LANGS set = refused; the map report must be a full derangement (no identity unit, no true vector; a relational map with no true core and a true modifier lane). Shell: syntax checked; first execution is the canary.", "8f1c733")
add("EVR-03", EVR, "Neon A4; Luna 4", "MEDIUM", "readout tooling", "The intervention table gave no bounds of a paired difference when tokens are unread, netted unread tokens of the two sides, accepted duplicate reference records and an empty common inventory.",
    "PATCHED", [], "Bounds of the difference, unread counts on each side, refusal of duplicates and of an empty inventory, count of recordings outside the panel.", "d74ac09",
    ["tests/test_iv_table.py::test_unread_tokens_on_different_sides_do_not_cancel", "tests/test_iv_table.py::test_exports_with_no_common_token_are_refused"])
add("EVR-04", EVR, "Neon A5; Luna 5", "HIGH", "evaluation tooling", "The identity extractor published its output under the final name before returning a failure for missing audio, and succeeded with zero tokens.",
    "PATCHED", [], "A partial or empty output is kept as OUT.incomplete and the exit code is 4. Token records without a file or spans record are still not counted as failures: to be closed with the identity calibration.", "d74ac09")
add("EVR-05", EVR, "Neon B9; Luna 9", "MEDIUM", "claims", "READOUT.md: coverage statement too wide, the decision rule quoted as met against atomic on three seeds (one atomic seed exists), 'not different from zero' for the parents, the flat recovery ratio without its false-alarm change, the shuffled arm described without its deranged plain twins, XQH still named as a clean holdout.",
    "PATCHED", [], "Wording corrected the same evening; no number changed.", "8f1c733")

add("HW-09", HW, "night chain, worker 1, 21:27 UTC", "HIGH", "operations", "A CPU storage scan (full hashes of large files, idle I/O priority) filled the page cache of the unified-memory machine; the queue entry R10t-IV-ZX-ZX-OUT-TARGET died at model load with a CUDA out-of-memory error between two actions of the page-cache guard, and the fifteen entries behind it were BLOCKED.",
    "PATCHED", [], "Cause read in cache_guard.log (free 0-1 GB with 100 GB cached at 21:25 and 21:28). The scan was stopped by PID on both workers, the failed output moved aside, the entries retried with the reason recorded (qretry). The hasher now advises each file out of the page cache as it reads; docs/storage.md says when it may run. The hashing itself has not been rerun on a worker.", "see the commit 'Keep bulk hashing out of the page cache'")
add("HW-10", HW, "night chain, worker 1", "MEDIUM", "queue entries", "A peer-fetch entry appended for the q readout kept its generated dependency on an entry in the middle of the lane: it could have started early and waited hours for a checkpoint that did not exist yet, with the GPU idle.",
    "PATCHED", [], "Noticed when the entries were listed, before the entry became runnable: held with the reason recorded (qhold) and replaced by a pair that depends on the end of the lane.", "none: queue operation on the worker, recorded in the queue entries")

EV2 = "second evening reviews of 2026-12-11 (Neon High, Codex Luna Max: reviews/20261211_evening/review/*REVIEW2.md)"
add("EV2-01", EV2, "Neon 20; Luna 21-23", "HIGH", "queue entries", "Night chain: the first entry of each block waited on a ledger-held arm of the previous block; had a parent or a gate failed, the arm would have stayed HELD (the worker cascades BLOCKED through PENDING entries only) and the rest of the lane would never have started.",
    "PATCHED", [], "Verified in scripts/queue_worker.py (reconcile_dependencies, admission: first admissible PENDING entry in list order). Live queues repaired before any block boundary was reached (qredepend.py: four entries, previous dependencies kept, queue files backed up); the generator makes every block wait on a gate.", "see the commit 'Make every block of the night chain wait on a gate, never on a ledger-held arm'",
    ["tests/test_night5_entries.py::test_no_block_waits_on_an_entry_that_the_ledger_may_hold_for_ever", "tests/test_qredepend.py::test_only_waiting_entries_change_and_a_refusal_writes_nothing"])
add("EV2-02", EV2, "Neon 21-23; Luna 21, 23", "MEDIUM", "queue entries", "Night chain, not repaired in the queues: the relational parents' own panel is not generated; release conditions are checked by the operator, not by the entries; a peer fetch waits up to seven hours for a checkpoint that a failed run will never write.",
    "CONFIRMED", [], "Written in NIGHT_PLAN.md as limits of this chain before any result.", mitigation="Parent panels queued by hand when the parents exist; a fetch is held by hand when its run fails.")
add("EV2-03", EV2, "Neon 15-19; Luna 18-20", "HIGH", "evaluation tooling", "EOS dump labeller, first version: a truncated item followed by babble could get a confident content end; the end could snap to an earlier occurrence of the last phone; the stop label had no margin over the last phone; the test allowed a non-exact last phone.",
    "PATCHED", [], "Rewritten before any label was used (the first run was stopped; its partial output is kept as superseded): whole text against a prefix of the hypothesis, last phone matched exactly, end of the text almost intact, no insertion or long gap before it, one end position, margin after it, energy end robust to clicks and noise floors, the probe's pair merging on both sides.", "see the commit 'Make the EOS dump labeller reject cut, garbled and ambiguous ends'",
    ["tests/test_eos_label_dump.py::test_cut_items_are_rejected_whatever_follows", "tests/test_eos_label_dump.py::test_an_end_that_could_be_two_places_or_a_garbled_end_is_rejected"])
add("EV2-04", EV2, "Neon 1-8; Luna 1-9", "HIGH", "storage tooling", "Storage lifecycle tool, first version: a removable cache could be the retained copy of a redundant file (both removed); the prune ran without the policy; references through links, other names of a hardlinked file and non-ASCII paths were missed; same-second replacement was not seen; archives got their final name before verification and a truncated one crashed.",
    "PATCHED", [], "Nothing had been pruned or archived on any machine. Closed as listed in the commit; a path with a space is still recognised only up to the space (stated in the tool).", "9b589e2",
    ["tests/test_storage_lifecycle.py::test_a_cache_copy_is_never_the_retained_copy_of_a_redundant_file", "tests/test_storage_lifecycle.py::test_references_through_links_other_names_and_unusual_characters_protect_a_file", "tests/test_storage_lifecycle.py::test_the_command_line_prune_needs_the_policy"])
add("EV2-05", EV2, "Neon 9-14; Luna 10-17", "HIGH", "coordination", "Broker and tick wrapper, first version: no lock between the checks and the release; the plan was read twice (hash, then content); approvals accepted any second field; the guard requirement was a substring test with an exemption by name; NaN passed the numeric checks; the tick saved the digest of BEFORE the turn, so a writing turn re-triggered itself; unreadable counters reset the cap.",
    "PATCHED", [], "Neither tool was deployed. Closed as listed in the commit; tests pass on a Linux worker (the tick test needs flock and GNU df). Still not an access control (same Unix user): a separate user for the agent, with the queues writable only through the broker, is the measure both reviews name.", "see the commit 'Close the review findings on the broker and the tick wrapper'",
    ["tests/test_broker.py::test_selection_refuses_ids_outside_the_plan_queued_ids_unknown_dependencies_and_unguarded_gpu_entries", "tests/test_broker.py::test_tick_skips_refuses_and_pauses"])
add("EV2-06", EV2, "Neon 24; Luna 24", "MEDIUM", "claims", "NIGHT_PLAN.md let an interval spanning zero read as 'suffices', a position inside a three-seed spread as replication across parents, and one outcome of the joint sibilant holdout as attribution to the remaining emphatics.",
    "PATCHED", [], "Reworded before any result of the chain: 'no detectable difference', 'observed on a second parent', no attribution.", "see the commit that records these findings")

NT = "own discoveries and the review of the night of 2026-12-11/12 (reviews/20261211_evening/NIGHT_READOUT.md, reviews/20261212_night6/)"
add("NT-01", NT, "own discovery, readout section 11", "HIGH", "evaluation tooling", "Intervention table: an export whose scoring had not finished holds fewer reference tokens and silently shrank the inventory of EVERY system in the table (111 plain tokens read as 66); the JSON did not record it.",
    "PATCHED", [], "No published table was affected (each was read after its scoring ended; inventories 150 and 111). The table now exits 5 on differing reference inventories unless --common-inventory is given, and then records the size per export and the tokens dropped.", "b9ae981",
    ["tests/test_iv_table.py::test_an_export_with_a_smaller_reference_inventory_is_refused_unless_declared"])
add("NT-02", NT, "own discovery, readout section 10c", "MEDIUM", "evaluation tooling", "Completion controls: the larger parent-language run used the cross-voice panel, whose rows are pairs of one sentence with an edited reference, so the appended 'other speech' was often the same sentence and half of the references did not match their audio.",
    "CONFIRMED", [], "The run is recorded as invalid and none of its numbers is used. No completion rule has passed its controls; no stop-head refit was released.", mitigation="A control set with unique texts, appended speech from another text and another language, at 100+ recordings per language, as a STIT capability with fixtures.")
add("NT-03", NT, "Neon 2 (night-6 review)", "MEDIUM", "claims", "Seed replication of the joint sibilant holdout: the reading rule had no twin false-alarm condition, narrowed the endpoint to zˤ after seed 1 without saying so, and left the interval, a floor on the hybrid rate and the mixed outcome undefined.",
    "PATCHED", [], "Rewritten before any result: raw rates, 95 % speaker bootstrap, false-alarm condition, floor, sˤ as its own statement, one of two seeds = NOT REPLICATED.", "f36ee03")
add("NT-04", NT, "Neon 3, 5 (night-6 review)", "MEDIUM", "queue entries", "Seed replication: the worker-1 fetches could have waited four times seven hours had worker 2's gate refused the stage; the next fetch depended on only one of the two panels of the previous arm.",
    "PATCHED", [], "Worker-1 entries were made PENDING only after worker 2's gate had passed (04:45 UTC); each fetch now depends on both panels.", "f36ee03",
    ["tests/test_night6_entries.py::test_worker_1_reads_every_arm_on_both_panels_in_one_serial_chain_that_survives_failures"])
add("NT-05", NT, "Neon 1, 4 (night-6 review)", "LOW", "queue entries", "Claimed: panel entries enforce a stale 60-hour ceiling; the two workers share a gate id and evidence file names for stage XZS.",
    "REJECTED", [], "Checked against budget_guard.py and the budget files of the night (ceiling_h 80 with 60 on the command).",
    rationale="The ceiling on the command is a fallback: a valid audit/budget_ceiling.json (80 h on both workers) replaces it. Evidence files are per machine and the budget guard sums each queue file separately.")
add("NT-06", NT, "own discovery, readout section 16", "MEDIUM", "claims", "A prediction written before the joint sibilant holdout (sˤ pulled toward a voiced sibilant) failed; the donor account of the base consonant was stated more broadly than the evidence allows.",
    "PATCHED", [], "Recorded as failed in the readout; the account is narrowed to a hypothesis (a held-out emphatic keeps its base only if a trained emphatic obstruent shares its voicing) with its direct test named.", "f04df07")

D12 = "day of 2026-12-12: readout sections 21-23, storage recovery, standalone validation (reviews/20261212_storage/, reviews/20261212_standalone/)"
add("D12-01", D12, "own readout, section 23", "HIGH", "claims", "Core-lane holdout: with every q donor segment excluded the hybrid arm does not produce a q the probe marks (0.05 against 0.09 for the parent and 0.78 when q is seen). The hypothesis that the factorised encoder composes beyond the modifier lane failed in this arm.",
    "CONFIRMED", [], "Recorded as a failed prediction with its limits (one parent, one seed, 13 pretraining rows with the symbol q, no flat arm with q held out). FINDINGS.md states what is validated (modifier marking) and what is not.", mitigation="A design question for the next cycle (roadmap section 5, point 4); no claim of core-lane composition anywhere.")
add("D12-02", D12, "Neon and Codex, review rounds 8-9 of the storage tool", "HIGH", "storage tooling", "Automated pruning tool: reference discovery was not fail-closed (links that cannot be followed vanished, scan errors could be waived, skipped directories were bound by path only) and a queue job could write a dependency during a run.",
    "PATCHED", [], "Changes applied with tests (quiet-machine lock, scan errors refuse, skipped directories bound to the state of their records, lock handling). NO reviewer has seen the final code: not verified, and the tool is not used. The cleanups of 2026-12-12 used the manual allowlist procedure instead.", "07c6211",
    ["tests/test_prune_manifest.py::test_a_scan_error_is_never_waived_by_an_authorisation", "tests/test_prune_manifest.py::test_a_record_written_under_an_accepted_skipped_directory_refuses_the_execution", "tests/test_prune_manifest.py::test_the_queue_locks_are_held_for_the_whole_execution_and_a_busy_lock_refuses_it"])
add("D12-03", D12, "own discovery, campaign-tree manifest", "MEDIUM", "storage tooling", "The retention manifest treats a checkpoint smaller than 90 % of its run's largest as a crash stub and leaves the whole run 'unknown'; every acquisition run has a legitimately smaller step-0 checkpoint (written before the optimizer exists), so 254-336 GiB per machine were left unclassified.",
    "CONFIRMED", [], "Handled in the manual allowlist builder by a per-run verification (only step 0 short, highest step whole, newest and indexed). The manifest tool itself is unchanged.", mitigation="Teach the manifest the step-0 case when the automated tool is resumed.")
add("D12-04", D12, "own audit (standalone migration)", "HIGH", "reproducibility", "R9 / R10 execution depended implicitly on another project's workspace: its Python environment, its hub cache for the foundation model, and code that existed only on the workers (the encoder package the trainer imports, the queue worker actually run, the probe scorer).",
    "PATCHED", [], "Standalone layer in the repository; own environment and foundation by hard links; validated as queue entries on both workers: 664 tests pass, GPU smoke with stop and resume, audio of an existing checkpoint byte-identical to the previous path (12 of 12 on each machine), snapshot generation byte-identical (4 of 4). Not covered: full-length run, probe scoring stage, power-cut recovery, budget guard for the standalone queue.", "78b7b51")
add("D12-05", D12, "own discovery (standalone validation)", "MEDIUM", "evaluation contract", "The pinned evaluator was deployed beside an older encoder file than the repository's head; a checkpoint is accepted only with the encoder revision it records. Evaluating from the checkout without selecting the revision is refused (both directions were met).",
    "PATCHED", [], "The generation launcher rebuilds the deployed bundle from git history with hash checks and takes the encoder revision explicitly; the contract check is untouched and produced both refusals.", "36c5b7b")
add("D12-06", D12, "owner's correction and own verification", "MEDIUM", "records", "Records of 2026-12-12 said 'nothing published from the Mixed line' and gave the GPU budget as 62-66 hours; an AFR7 optimizer file was listed as kept although it never existed on the machine.",
    "PATCHED", [], "Mixed23 N@14250 inference weights are published (branch v3-wip, tag v3-mixed23-n-14250; hash equal to the local file); the budget guard reads 68.66 of 80 hours; the AFR7 record is corrected in the removal evidence.", "7494411")

add("D12-07", D12, "owner's instruction and own implementation", "HIGH", "safeguards", "Standalone entries could reach the GPU without the budget guard or a ledger gate: the guards lived only in the commands of generated campaign entries, and the guard did not count the standalone queue.",
    "PATCHED", [], "The standalone GPU launchers run the campaign's guard themselves over campaign and standalone queues of both machines with the owner's authorisation file (ceiling 0 on the command), and a training beyond a bounded smoke needs a passing gate result from the configured ledger. Validated on both workers: five refusals of five, nothing created. Not covered: the acceptance path of a gate for a new stage; an agent with a shell can still call the trainer directly (the launchers are a checked path, not an access control).", "ece6d34")
add("D12-08", D12, "own discovery (contract validation)", "MEDIUM", "evaluation tooling", "The two workers hold different revisions of the Kabyle probe scorer and machine 2's earlier token exports hold no per-token records, so scoring parity with the previous path can be shown on machine 1 only (52 of 52 tokens identical there).",
    "CONFIRMED", [], "Recorded; the standalone scorer is machine 1's pinned revision on both workers.", mitigation="Panel readouts stay on machine 1 until a scorer identity check passes on machine 2 (OWN-41).")
add("D12-09", D12, "own discovery (joint identity reading)", "HIGH", "scientific claim", "Marking alone overstated two results of the day: read jointly with the decoded base, the joint-holdout hybrid's held-out z-emphatic is at the flat arm's level in one of three acquisition seeds (25 against 26 of 150), and relational parent 2's marking gain comes with the base lost (15 marked and decoded as z against its parent's 32).",
    "CONFIRMED", [], "Recorded as failed predictions in the readout (section 24); the marking verdicts are kept as written and the joint counts appended. Exploratory decode, no intervals.", mitigation="Every arm is reported as marking AND base identity jointly; a calibrated identity rule is still missing.")
add("D12-10", D12, "own discovery (joint identity reading)", "HIGH", "evaluation tooling", "The q|k probe marks 338 of 433 q tokens of the seen arm, but the phone recogniser decodes q in 27 of them (p in 121, k in 113; real recordings 33 of 54) and the arm's plain k twins are decoded as a voiced stop as often as k: the probe's q marking is not an established q.",
    "CONFIRMED", [], "Recorded (section 24). The seen arm's q capability is UNVERIFIED and the held-out comparison is against an unverified reference.", mitigation="Listening check and a place measurement on the seen arm; a calibration case for the q|k cell before it decides anything.")
add("D12-11", D12, "own discovery (gate acceptance path)", "HIGH", "safeguards", "The standalone launcher trains with the checkout's acquisition trainer, which is revision 5, while its header said revision 3 and its gate check accepted a passing gate of ANY stage: a gate that vouches for the revision-3 sources could release a training by other sources.",
    "PATCHED", [], "The launcher's gate check now reads the stage's trainer revision from the ledger and compares the pinned source list with the checkout's trainer files; a gate of a stage bound to another revision is refused. Stage NC1 (next cycle, bound to revision 5) added. Validation: queue entries of the gated set on the workers (docs/STANDALONE.md).", "06beb6c", mitigation="New arms are trained by revision 5 with the added options off; R5-VALIDATION states that this reproduces revision 3, on one parent.")
add("D12-12", D12, "own discovery (handover check)", "HIGH", "safeguards", "The standalone budget guard counts queue entries by id prefix (R10, SA): a standalone entry with another id would have used GPU time that no later guard reading counts.",
    "PATCHED", [], "The guard refuses when the local or the peer's standalone queue holds an entry whose id does not start with SA-. Checked by direct calls (three malformed queues refused, a well-formed one accepted) and by a guard reading on a worker; no queue ever held such an entry.", "61b1133", mitigation="Entry ids of standalone work start with SA- (STATE.md, handover steps).")
add("D12-13", D12, "owner's instruction (enable both workers)", "MEDIUM", "deployment", "Worker 2 held no trainer revision 4 or 5, so no gate of a revision-5 stage could pass there and gated standalone trainings were confined to worker 1.",
    "PATCHED", [], "v4/ and v5/ copied from worker 1 and verified file by file (source digests b007b630 and 473ee7de, equal to the ledger's); the revision-5 worker suite ran on worker 2 (91 passed, every mutation detected); the option-off equivalence of revisions 4 and 5 was run on worker 2's CPU; the atomic-option part of the validation was NOT repeated there (no atomic parent on that machine; the option is not used by stage NC1) and the ledger reads worker 1's validation record for it.", "none: deployment of pinned bytes, no code change", mitigation="Stage NC1 does not use the atomic option; a stage that does must repeat that part on worker 2.")
add("D12-14", D12, "own discovery (release reconciliation)", "MEDIUM", "documentation", "The README and the model registry stated that no UPB release exists, while a UPB research preview is public since 2026-12-02 (hub repository pocket-tts-upb, tag v0.1.0: phonetic encoders over the frozen Mixed23 backbone). A release numbering proposed without it would have collided with the public line.",
    "CONFIRMED", [], "Found on the worker's staged release and in the historical log. README, registry, release registry and policy corrected in the same change; the numbering of UPB-native previews continues that repository's line (v0.2.x).", mitigation="docs/RELEASE_REGISTRY.md is the list of what is public; it is checked against the hub before any new tag is proposed.")
add("D12-15", D12, "independent deep review (Neon, part A, section 5)", "HIGH", "evaluation tooling", "The calibrated two-class identity rule gave the value 0 to a token whose two symbols were both below the extraction floor, so it passed any threshold below zero, and a two-class rule cannot see a third sound: the seen arm's q was reported judged q in 0.70 of the tokens and the joint holdout's seed 2 above the flat arm.",
    "PATCHED", [], "Confirmed in the code and the numbers. A token without the positive symbol is never positive; a one-against-the-rest rule is calibrated the same way (validated for q and z). Corrected readings: seen q 0.35; seed 2 of the joint holdout at the flat level (30 against 31). Readout section 27 withdraws the earlier correction.", "ea484dd", mitigation="Identity statements use the one-against-the-rest rule; a codec (copy-synthesis) condition is still missing.")
add("D12-16", D12, "independent deep review (Neon, part A, section 3)", "HIGH", "training objective", "The twin-margin term of the acquisition objective backpropagates through the plain twin's branch without a detach or an anchor: the margin can be met by raising the plain twin's error. Observed with it: plain k decoded as a voiced stop (26 of 73) and plain h no longer decoded h (0 of 31) in the seen arm.",
    "CONFIRMED", [], "Confirmed by reading objective3 (both branches carry gradients; the anchor term covers replay rows only). Not corrected: a change of the objective is a new trainer revision with its own smoke, review and stage.", mitigation="Plain twins (decoded identity and false alarms) are reported for every arm; the corrected term is the first proposed experiment of the next session.")


# 2026-12-12, afternoon: trainer revision 6 (v6/ beside v5; ledger D12-16), its independent review, cycle NC1's
# evaluator finding, the supervised track's review. Revision 6 is deployed on both workers as the same bytes
# (one source digest); each worker ran its own test evidence and its own validation.
DIGEST6 = "922655d92027d8f817bb64d2a6fec28482a7f99f484047742120afb06cdf4055"    # sha256 of the deployed v6/SOURCES.sha256
REVISIONS["r6"] = {"sources_digest": DIGEST6, "sources_file": "v6/SOURCES.sha256"}
EVIDENCE.update({
    "TESTS-WORKER-R6": {"kind": "tests", "where": "worker", "revision": "r6", "path": "runs/AUDIT-EVIDENCE/tests_worker_v6.json"},
    "R6-VALIDATION": {"kind": "record", "sources_bound": True, "revision": "r6", "path": "runs/AUDIT-EVIDENCE/r6_validation_M1.json"}})
EVIDENCE_BY_WORKER["w2"]["R6-VALIDATION"] = {"path": "runs/AUDIT-EVIDENCE/r6_validation_M2b.json"}      # each worker ran its own validation
R6P = "R6P"
STAGES += [R6P]
STAGE_INCLUDES[R6P] = [R10, LATER]
STAGE_REVISION[R6P] = "r6"
STAGE_EVIDENCE[R6P] = ["TESTS-WORKER-R6", "R6-VALIDATION"]
T6 = "tests/test_objective6.py::"
NR6 = "Neon revision-6 review (reviews/20261212_r6_objective/NEON_REVIEW.md)"
NTS = "Neon review of the supervised track (reviews/20261212_track_s/NEON_REVIEW.md)"
R6C = "f78ed83, eeddb19, 0dd8312"
amend("D12-16", "PATCHED", "2026-12-12 afternoon: trainer revision 6 implements the correction behind options that are off by default (hinge with the twin detached; local anchor of the twin text to the stage-start model under the null language; retention by edited text). Evidence on worker 2: option-off runs bit-identical to revision 5 at steps 3 and 6; the terms run end to end (both anchors exactly zero at step 1, positive after training steps); mutations detected. Cycle NC1 adds the outcome evidence for the defect: plain h decoded h in 0, 0 and 1 of 31 in the three arms whose last stage trains the pair, 20 of 31 in the three arms that never train it. NOT VERIFIED: no GPU arm of revision 6 has been read; the pilot (docs/OBJECTIVE_R6.md) decides.",
      R6C, [T6 + "test_detached_twin_cannot_be_met_by_changing_the_twin_branch", T6 + "test_keep_anchors_the_twin_text_under_the_null_language_on_the_hinge_frames", T6 + "test_retention_anchors_the_edited_text_on_the_frames_the_teacher_separates"],
      ["mutation:r6_twin_error_differentiated", "mutation:r6_keep_on_true_text", "mutation:r6_keep_under_donor_language", "mutation:r6_retention_target_true_text"], ["TESTS-WORKER-R6", "R6-VALIDATION"],
      mitigation="Plain twins are read in every arm; revision 5 stays the trainer of every arm until the pilot's rules are met.")
add("D12-17", NR6, "section 5, finding 1 (HIGH)", "HIGH", "trainer", "A checkpoint trained with revision-6 terms could be resumed without the flags: the resume contract did not know the new options, so the run would have continued silently as revision 5 (repulsive gradient back, anchors gone).",
    "VERIFIED", [R6P], "Both directions are refused (asking for the terms on a resume; resuming a checkpoint whose stored configuration has them). Shown end to end on worker 2: both attempts stop with their message.", R6C,
    [T6 + "test_resume_is_refused_in_both_directions"], ["mutation:r6_checkpoint_resumed_as_revision5", "mutation:r6_resume_with_terms_allowed"], ["TESTS-WORKER-R6", "R6-VALIDATION"])
F[-1]["validated_revision"] = DIGEST6
add("D12-18", NR6, "sections 5 and 6 (MEDIUM)", "MEDIUM", "trainer", "Review of the first revision-6 implementation: the anchor term travelled as a tensor inside the metrics dictionary; an empty frame selection wrote NaN; pair options were not validated (malformed, self-mapping, reversed direction, no donor rows); the anchor read the twin text under the donor language (it would hold the new language's own row at its untrained value); four tests survived mutations (wrong branch anchored, wrong text retained, selection by the student, missing scale).",
    "VERIFIED", [R6P], "Each corrected; the tests compare against independent computations; eleven objective mutations and five trainer mutations of revision 6 are detected on the worker.", R6C,
    [T6 + "test_revision6_options_leave_the_value_and_the_random_stream_unchanged", T6 + "test_retention_is_zero_at_the_stage_start_keeps_the_stream_and_survives_an_empty_selection", T6 + "test_pairs_are_validated", T6 + "test_local_anchor_is_scale_free_and_acts_only_on_the_selected_frames"],
    ["mutation:r6_tensor_in_the_metrics", "mutation:r6_empty_selection_writes_nan", "mutation:r6_self_mapping_pair_accepted", "mutation:r6_reversed_pairs_accepted", "mutation:r6_retention_without_donor_rows", "mutation:r6_keep_on_all_frames", "mutation:r6_retention_selected_by_student", "mutation:r6_anchor_not_scale_free", "mutation:r6_anchor_shifts_the_random_stream"], ["TESTS-WORKER-R6"],
    mitigation="Known limits kept and stated in docs/OBJECTIVE_R6.md section 6 (the hinge is a gated extra weight; no anchor on the flow head or the stop head; student-chosen frames).")
F[-1]["validated_revision"] = DIGEST6
add("D12-19", D12, "own discovery (revision-6 deployment, attempt 1)", "LOW", "check", "The first worker test evidence of revision 6 FAILED: the retention pass repeated two lines of the main pass word for word, so two mutation checks of revisions 3-5 found two sites instead of one and reported MUTATION_SITE_NOT_FOUND. A regression of the corrective patch on the checking apparatus, not on behaviour.",
    "PATCHED", [], "The retention pass uses its own names; second evidence run: every mutation detected. The first deployment and its evidence are kept (v6.attempt1_two_mutation_sites_ambiguous, tests_worker_v6.attempt1_FAILED_two_sites_not_found.json).", "0dd8312", evidence=["TESTS-WORKER-R6"])
add("D12-20", NTS, "section 3, finding 2 (verified in upbn/train.py)", "MEDIUM", "trainer", "The EMA restarts when an arm is forked: the decay is min(0.999, (1 + step) / (10 + step)), so at step 1 of an acquisition it is 2/11 and the arm's EMA forgets the parent's EMA at once (decay 0.965 at step 250, 0.991 at step 1,000). The EMA weights of every acquisition arm average only its own last steps.",
    "CONFIRMED", [], "Read in the code. Not corrected in the pinned revisions. Readouts of cycle NC1 use raw weights and are not affected; EMA readouts of arms (the report's EMA columns) and any export made from an ARM are.", mitigation="No arm is exported or released; an EMA warm-up that continues the parent's is a change for the next trainer revision of the supervised track.")
add("D12-21", NTS, "sections 3 and 4 (verified in upbn/acquire3.py)", "LOW", "trainer", "Acquisition recipe facts that were not stated: constant learning rate by default (no cool-down), the encoder's shared parameters at 20 times the backbone's rate, and one random stream for donor and replay draws (arms with different donor pools draw different replay rows, so 'identical replay exposure' across dose arms is false).",
    "CONFIRMED", [], "Read in the code; the claim of identical replay draws is withdrawn in docs/SUPERVISED_TRACK.md. Not changed: the supervised track's first arm is matched to the existing seen arm on purpose.", mitigation="A stabilised recipe is its own arm; per-stream generators are a change for the next revision.")
add("D12-22", D12, "cycle NC1, rule 2 (readout section 28.2)", "HIGH", "evaluation", "The pre-registered control of the second capability failed: the arm that never saw the pharyngeal fricative reaches a probe margin of 0.70 (ceiling for 'absent': 0.40) while its ħ is decoded f in 42 of 72 tokens. The ħ|h pair probe does not separate 'has the sound' from 'has not'.",
    "CONFIRMED", [], "From the tables of the cycle. Every statement about that capability (acquisition, retention, order) is labelled UNSUPPORTED in the readout and decides nothing.", mitigation="Reusable replacement in STIT (stit.identity: absolute identity with deletion accounting, negative controls); an h / ħ rule needs more real plain-h speech before it can be calibrated.")
add("D12-23", D12, "own discovery (release validation and merge harness)", "LOW", "harness", "Four defects of new harness code found by its first runs: the inference parity check rounded floats itself and differed by one 16-bit step on every item; the reduced-precision path of the loader stopped on a type error; the matched panel imported generation 0's script instead of the loader of the same file name; the merge tool refused every real pair of arms (an appended language changes the encoder configuration), twice, the second time after a queue entry that a CPU check would have caught.",
    "PATCHED", [], "Each corrected and rerun (parity: 12 of 12 identical through the evaluator's writer; bfloat16 measured; third system generated; merge derivation checked on CPU with the real checkpoints before the third queue entry). The failed attempts stay in the queues' records.", "5cdc458, ffaaad8",
    mitigation="A derivation or loader step is run once on CPU with real inputs before it is queued.")
add("D12-24", NTS, "section 10 (documentation)", "LOW", "documentation", "The first text of the supervised track overstated or miscounted: exposure per hour of French wrong by a factor of three (rows average 14.9 s), rules underpowered for their thresholds, a cross-recogniser efficiency comparison, a legacy row cited without a metric.",
    "PATCHED", [], "Corrected in the document with the review's dispositions (reviews/20261212_track_s/RECONCILIATION.md).", "e744773")


# --- independent code reviews of 2026-12-13 (three rounds) and the coordinator outage ----------------------------------
CR = "Neon code review of 2026-12-13, three rounds (reviews/20261213_code_review/: NEON_UPB.md, NEON_STIT.md, NEON_FOLLOWUP.md, NEON_THIRD.md; dispositions RECONCILIATION.md, RECONCILIATION_THIRD.md)"
CRT = "tests/"
add("D13-01", CR, "round 1, UPB findings 1-5; round 3, item 1j", "HIGH", "evaluation", "Cycle verdict tool (experiments/nc1/verdicts.py): a count BELOW the absent level was called PARTIAL (two-sided rule), a joint measure never checked that its control arm reads absent, an unknown capability kind took contradictory branches, rows with nothing read counted as zero, counts were not validated. Third round: plan thresholds still accept infinities, booleans and out-of-range margins.",
    "PATCHED", [], "Rounds 1-2 patched with tests that fail on the code before the fix (reproduction/). Operationally unaffected: the NC1 verdicts were recomputed and are unchanged; plan_nc1.json holds finite in-range thresholds. The third-round threshold validation is OPEN (not patched).", "4750aa1 and earlier commits of 13 December", [CRT + "test_nc1_verdicts.py::test_case_a_count_below_the_never_trained_arm_is_absent_not_partial"])
add("D13-02", CR, "round 1, UPB findings 6-9; round 2 (critical: step count beyond 64 bits skipped the gate); round 3, items 1a-1e", "CRITICAL", "launcher", "Standalone launcher and guards: a trailing option could override what the guards had checked; step counts were read differently by the shell and the trainer and a count beyond 64 bits wrapped negative and skipped the gate; a gate of another stage was accepted; trainer files unknown to the pinned list were not noticed; partial donor settings were accepted; the receipt's language was checked only together with a development manifest; the donor guard ran after gate, disk and budget.",
    "PATCHED", [], "Three rounds. The reviewer's third reading: no high or critical bypass left in guards.sh / run_train.sh (GO WITH CHANGES). The third-round medium items (language check, guard order, receipt variable, dated records) are patched in e145331 with tests that fail on the previous code (reproduction/guards_third_review_fail_before.txt). NOT VERIFIED: the corrected launcher has not run on a worker; one assertion needs GNU df and has not executed. No run used any bypass found. STATED LIMITS, not closed: stage, estimate and UPB_* paths come from the caller's environment (the launchers are not an access control).", "4750aa1, e145331", [CRT + "test_standalone_guards.py::test_case_the_language_of_the_receipt_is_checked_without_a_development_manifest", CRT + "test_standalone_guards.py::test_case_the_launcher_calls_the_donor_guard_before_gate_and_budget_and_reads_steps_with_an_equals_sign", CRT + "test_standalone_guards.py::test_case_step_counts_that_bash_and_the_trainer_read_differently_are_refused"], mitigation="Until the corrected launcher has run on a worker its guarantees are PROVISIONAL; results launched through the deployed one are valid as runs.")
add("D13-03", CR, "round 3, item 1b and mutation list (guards)", "LOW", "launcher", "The comparison of trainer files with the pinned list ignores sourceless .pyc files and symlinked directories under upbn/; run_train.sh hashes upbn/*.py non-recursively; removing .so / .pyd from the compared suffixes or the dated gate history is not caught by a test.",
    "CONFIRMED", [], "Read in the code; not patched.", mitigation="The deployed trees are checked-out copies without bytecode outside __pycache__ or symlinks (to be shown by a listing on each worker before this is closed).")
add("D13-04", CR, "round 1, UPB finding 14; round 3, items 1g, 1h, 1i", "HIGH", "harness", "Transfer of generations from the peer (experiments/nc1/fetch.sh): an interrupted transfer was later taken as complete (round 1); the corrected byte comparison went through awk's default number format (six significant digits on mawk above 2^31 bytes and on POSIX awk above 10^6) and ignored find failures; under errexit a failed pipe ended the caller before the quarantine; no keep-alive.",
    "PATCHED", [], "Rewritten in 9aec756: per-file SHA-256 list compared with the peer's, verified list kept, no step can end an errexit caller, keep-alive; 17 tests (truncated, altered at equal size, dropped, corrupt, checksum failure, with and without errexit). Only the equal-size alteration is a platform-independent failure of the old helper (reproduction/fetch_third_review_fail_before.txt). RETROSPECTIVE, EXECUTED on worker 1 (2026-12-12 21:29 UTC): all 56 generation directories that exist on both workers are identical file by file (SHA-256) to the peer's, the scorer's own probe_input.json excluded ($UPB_RUNTIME/exp/nc1/logs/fetch_integrity_20261212T212942Z.txt). NOT VERIFIED: the rewritten helper is not deployed and has not run on a worker.", "9aec756", [CRT + "test_nc1_fetch.py::test_a_bad_transfer_publishes_nothing_and_is_set_aside", CRT + "test_nc1_fetch.py::test_a_complete_transfer_is_published_with_its_manifest"])
add("D13-05", CR, "round 1, UPB findings 13, 15-24", "MEDIUM", "readout", "Analysis, preservation scoring, retention and merge tools: several conditions of one readout overwrote each other; unchecked preparation failures and a DONE marker written after a failed step; a failed generation set aside would have been converted; an EMA tensor present in one arm stayed unmerged; group norms left out unchanged tensors.",
    "PATCHED", [], "Patched on 13 December. Operationally unaffected, shown: published tables come from single-condition readouts and a re-run of an analysed arm gives the same numbers; the NC1 merge's cosines are per group. Affected and stated: relative norms of groups with unchanged tensors were overstated.", "4750aa1 and earlier commits of 13 December")
add("D13-06", CR, "round 1, UPB findings 25-28", "MEDIUM", "data", "Dose builder and selection curves (experiments/s1/): prompts drawn from all of a reader's recordings, path filter on the raw line, held-out TEXTS not excluded in the curves, COMPLETE with an empty development set.",
    "PATCHED", [], "Patched. French subsets shown unaffected in substance (no held-out text in training by the builder's own leakage check; 223 of 235 rows of P1 shared with the corrected selector). The first curves are SUPERSEDED by selection_curves_fr_v2.json. OPEN OBSERVATION of 2026-12-12 (recovery): a rebuild with the recorded source, seed and hours does NOT reproduce the trained subsets (different evaluation readers): the exact invocation of the original build is not recorded in REPORT.json.", "commits of 13 December", mitigation="The trained subsets themselves are kept with their hashes (identical on both workers); record the full command line in the builder's report from the next build.")
add("D13-07", CR, "round 1, UPB findings 10-12, 29-34", "MEDIUM", "release", "Matched panel, inference parity check, standalone loader and queue entries: models of the previous system stayed on the GPU; modules imported by a baseline are reused by the next system; crash when the first precision failed; sampling steps not forwarded; negative stop countdown; an estimate of 0 dropped.",
    "PATCHED", [], "Patched except the shared-process limit of the matched panel (STATED LIMIT). Parity 12 of 12 VALID; the published error rates VALID; the per-system memory figure of that run INVALID and not used.", "commits of 13 December")
add("D13-08", CR, "NEON_STIT.md findings 1-19; follow-up; round 3, items 1k-1q", "HIGH", "evaluation", "STIT stit.select and stit.identity as consumed by UPB: repeated units in a row over-counted (P1 of the French round was selected with that version); held-out texts compared without normalisation; a cell validated without negative controls; a sentinel for missing evidence inverted rates; tie-breaking and termination defects introduced by the fixes; version 4 rounded gains to nine decimals (gains under 5e-10 became zero); the finite-threshold test did not exercise its loop.",
    "PATCHED", [], "Selector versions 2-4 and identity versions 2-3 on STIT main (66eb14b). Third round: selector version 5 (relative precision) and a known-answer threshold test on a LOCAL STIT branch (868c3cd, not pushed, not installed as the pin); the two new selector tests fail on version 4 and the threshold test fails on the reverted loop. RETROSPECTIVE, EXECUTED on worker 2 CPU: the same French build under versions 4 and 5 selects the same 237 rows for P1. P1's measured coverage is unaffected (separate function); P1 is not the optimum of the documented objective (stated). stit.identity is not used for any UPB verdict yet.", "STIT 66eb14b; STIT branch fix/third-review-select-identity 868c3cd", mitigation="docs/DATA_OUTCOMES.md records the selector version per run.")
add("D13-09", "own discovery (coordinator outage of 2026-12-12; reviews/20261213_coordinator_outage/RESILIENCE.md)", "recovery", "MEDIUM", "operations", "The standalone queue worker ends at its runtime limit and nothing restarts it; conditional continuation and every collection are started from the development machine. During an outage both GPUs sat idle about two hours each with valid work known.",
    "CONFIRMED", [], "Measured from the queue files. A keeper (standalone/keeper.py, 15 tests) is written and NOT installed: its independent review is pending.", mitigation="Queues restarted by hand on 2026-12-12 21:07-21:10 UTC; a worker-side readout chain collects and scores without the development machine.")
add("D13-10", "own discovery (recovery of 2026-12-12)", "STIT trees on the workers", "LOW", "provenance", "The two workers do not hold the same STIT trees: (a) $UPB_RUNTIME/stit/current is 986d853 on worker 1 (the bootstrap install) and 66eb14b on worker 2; (b) the historical scoring tree differs in three files dated 3 December (capabilities.py, rescore.py, segmentation.py).",
    "CONFIRMED", [], "Operationally unaffected, shown: (a) the only consumer of stit/current is the dose builder and the selection curves, all run on worker 2, and the subset files are byte-identical on both workers; worker 1 has no consumer. (b) the probe scorer imports stit.ctc_tail only, whose file and whose imports (observation, phonetics) are identical on both workers; the recognition stage imports no STIT; every probe scoring of cycle NC1 and Track S ran on worker 1.", mitigation="Align the installed pin and record one digest of the historical tree per worker in the score provenance at the next safe boundary; no active environment is changed while chains run.")
add("D13-11", "Neon review of the recovery (reviews/20261213_coordinator_outage/NEON_RECOVERY_REVIEW.md)", "item 3", "MEDIUM", "provenance", "standalone/run_score.sh records the sha256 of the repository's runtime/probe/kab_probe.py, but kab_probe_score.py puts the staging tree first on its import path and imports kab_probe from there, and takes the historical STIT tree from a fixed home-relative path: the score provenance names a file that was not the one imported.",
    "CONFIRMED", [], "Reproduced by reading the scorer. Operationally unaffected, shown on both workers on 2026-12-12: the repository copy and the imported copy of kab_probe.py have the same sha256 (e121f233...). Not patched: the scorer is pinned by hash.", mitigation="At the next scorer revision: record the files actually imported (module __file__ and their hashes) and one digest of the STIT tree used.")
add("D13-12", "Neon review of the recovery (reviews/20261213_coordinator_outage/NEON_RECOVERY_REVIEW.md)", "items 1b, 1c, 2b", "HIGH", "operations", "Recovery practice: three chains were queued from specifications written on a worker and absent from the repository; the first worker-side readout scripts wrote their DONE marker whatever the exit status of their steps, waited without bound and recognised only three of the six final statuses; pre-registrations were committed before their runs but pushed after them; prose timestamps were estimated by hand and ran ahead of the commits.",
    "PATCHED", [], "Specifications and queue entries copied to reviews/20261212_nc1/specs/; the second readout script replaced before it did anything (bounded waits, every final status, FAILED marker); timestamps replaced by commit times (readout section 31.3). The first readout script (c7) was left running as it was: its logs are read for errors before any of its tables is used, and it can hang if an entry it waits for ends INCONCLUSIVE.", "this commit", mitigation="From now on a pre-registration is pushed before its chain is queued and its commit id goes into the specification.")
AR = "adversarial reviews of 2026-12-12: Muse (cold start) audited by Neon (reviews/20261213_adversarial/NEON_ADVERSARIAL_REVIEW.md, RECONCILIATION.md)"
add("D13-13", AR, "U-06, U-07", "HIGH", "evaluation", "Cycle verdict tool: a joint count alone decided ACQUIRED / RETAINED — an arm that marked every plain twin, or whose probe scored two thirds of its tokens, passed; plan thresholds were not validated (booleans, infinities, out-of-range margins, a missing spread).",
    "PATCHED", [], "34ff79d: a joint capability needs coverage_min, twin_false_alarm_max and twin_preserved_min in its plan; TWIN_DAMAGED and INCONCLUSIVE verdicts; every threshold finite and in range. Three new tests fail on the previous tool. Operationally unaffected for the past: the NC1 verdicts were read beside twin and coverage numbers and are reproduced only in a labelled count-only mode. Not used yet on a real readout.", "34ff79d",
    [CRT + "test_nc1_verdicts.py::test_case_a_joint_count_with_every_twin_marked_or_two_thirds_coverage_is_not_a_success", CRT + "test_nc1_verdicts.py::test_case_a_plan_without_gates_or_with_unusable_thresholds_is_refused"])
add("D13-14", AR, "U-08, U-17, U-18, U-20, N-5", "HIGH", "trainer", "Acquisition trainer: a resume did not verify that the four manifests are the ones the run started with; NaN float arguments passed every range check and switched their term off; an excluded segment given with a length mark excluded nothing; twin pairs were parsed loosely unless a retention term was on.",
    "CONFIRMED", [], "Corrected on the branch trainer-rev7 (25ccef3; upbn/argcheck.py with pure tests; the trainer's torch tests pass on a worker's CPU in an isolated copy). NOT a pinned revision: no stage is bound to it, the revision-6 trainer on the workers is unchanged and no run so far used a resume with other manifests, a NaN argument or a length-marked exclusion (historical holdouts excluded unmarked segments, whose behaviour is kept).", mitigation="Becomes PATCHED when trainer revision 7 is pinned with its stage, after independent review.")
add("D13-15", AR, "U-22", "MEDIUM", "harness", "Transfer helper: a directory already present with a results.json was returned as fetched and verified whatever it held.",
    "PATCHED", [], "0e01ed4: a directory with a verified list must still equal it (locally added files are not part of the transfer); one without a list is compared with the peer and gets its list, or is accepted as generated here when the peer lacks it; an unreachable peer is an error. Three new tests fail on the previous helper. Not deployed. The 56 directories on the workers were verified by checksum on 2026-12-12 (D13-04).", "0e01ed4",
    [CRT + "test_nc1_fetch.py::test_case_a_directory_already_here_is_not_verified_by_its_results_file_alone"])
add("D13-16", AR, "U-23, U-25", "MEDIUM", "launcher", "Launcher: the default (Kabyle) donor set was never verified and the record copied into its runs has no manifest hash; argparse abbreviations of --save-every and --resume were invisible to the launcher.",
    "PATCHED", [], "a80ed93: standalone/receipts/kab_default.json carries both manifest hashes (identical on both workers on 2026-12-12), language and licence status and is verified on the default path; abbreviations of the options the launcher reads are refused. Not deployed. Runs so far used the campaign's manifests, whose hashes are the ones now recorded (each run's source_hashes.sha256 holds them).", "a80ed93",
    [CRT + "test_standalone_guards.py::test_case_the_default_donor_set_is_verified_against_its_receipt_too", CRT + "test_standalone_guards.py::test_case_abbreviations_of_options_the_launcher_reads_are_refused"])
add("D13-17", AR, "U-24", "MEDIUM", "launcher", "The gate's pinned source list covers upbn/ only: the data-preparation code under the CPE root (train_cpe_distill.py, neon_cpe/*.py) is hashed into each run's record but not compared with a pin.",
    "CONFIRMED", [], "Read in guards.sh and run_train.sh. Not patched: the pinned list defines a stage, so it changes with the stage of trainer revision 7.", mitigation="Each run's source_hashes.sha256 records those files: a difference between runs can be found after the fact.")
add("D13-18", AR, "U-16 (and the stopping review)", "HIGH", "claims", "Promotion gates of the supervised track let a generation pass with an uncalibrated language degrading or with no identity measure, 'stated on its card', and measure stopping by the frame cap only on raw weights.",
    "CONFIRMED", [], "Documentation, not code. No generation has been promoted.", mitigation="docs/SUPERVISED_TRACK.md section 14 states what must be defined before any consolidated run: EMA semantics, stopping metrics beyond the frame cap, no pass by a stated gap.")
add("D13-19", AR, "N-1", "HIGH", "claims", "Hypothesis: in the hybrid encoder the modifier is added to the core before the front normalisation, so a modifier of comparable norm compresses the base's share — a mechanism for the trade-off between marking and base identity. Measured by the reviewer on an INITIALISED encoder only.",
    "OPEN", [], "A read-only probe of trained checkpoints (experiments/r9/next/front_norm_probe.py) reproduces the reviewer's numbers at initialisation; trained checkpoints are being read. Nothing is concluded yet; encoder geometry is not acoustics.")
add("D13-20", AR, "N-2", "HIGH", "trainer", "Stop loss: binary cross-entropy averaged over all frames (about 50 non-stop frames to 1 for 4-second rows, about 186 to 1 for 15-second rows) with weight 0.1, while every other term excludes the stop slot; long donor rows shift the positive prior; telemetry sums both classes.",
    "OPEN", [], "Read by the reviewer; the arithmetic is not re-derived here. No change to a trainer that runs.", mitigation="Trainer revision 7: log positive and negative stop loss apart (no training change); a class weight only after a calibrated experiment.")
add("D13-21", AR, "N-3", "HIGH", "provenance", "main imported stit.receipt, which existed only on an unmerged STIT branch: the dose builder crashed on import against the documented STIT pin.",
    "PATCHED", [], "STIT main is fac6630 (receipt, selector 5; published 2026-12-12). From fresh clones of STIT main and of this repository the pure tests pass, the rebuild test included. The workers' installed STIT is older and is not moved while chains run: the dose builder must not be run there before the pin is.", "STIT fac6630")
add("D13-22", AR, "N-4", "MEDIUM", "evaluation", "The calibrated identity rule picks the lowest threshold of a flat optimum (strict improvement, ascending scan): the most permissive operating point, which can inflate false alarms on ambiguous synthesised stops.",
    "CONFIRMED", [], "Read in experiments/r9/next/identity_calib.py. Not patched: the rule produced the published calibrated counts and stays as it is (a change is a new version with both readings side by side).", mitigation="In stit.identity: midpoint of the optimal plateau, stability on independent calibration and evaluation halves, threshold-free separation reported beside the counts.")

# 2026-12-16: trainer revision 7 (v7/ beside v6; section 28 ANCHOR-EOS), its independent implementation review
# (reviews/20261216_eos28impl/). Revision 7 differs from revision 6 only in upbn/objective3.py and
# upbn/acquire3.py (the anchored EOS-logit matching option, off by default); v7's run_audit_evidence.sh
# additionally runs tests/test_anchor_eos28.py. Deployed identical on both workers.
DIGEST7 = "277f5540eb7f8c8c51dc2eb438629a26247c70d09119215f349f430ab67e6508"    # sha256 of the deployed v7/SOURCES.sha256
REVISIONS["r7"] = {"sources_digest": DIGEST7, "sources_file": "v7/SOURCES.sha256"}
EVIDENCE.update({
    "TESTS-WORKER-R7": {"kind": "tests", "where": "worker", "revision": "r7", "path": "runs/AUDIT-EVIDENCE/tests_worker_v7.json"},
    "R7-VALIDATION": {"kind": "record", "sources_bound": True, "revision": "r7", "path": "runs/AUDIT-EVIDENCE/r7_validation_M1.json"}})
EVIDENCE_BY_WORKER["w2"]["R7-VALIDATION"] = {"path": "runs/AUDIT-EVIDENCE/r7_validation_M2.json"}
ANCHOR28 = "ANCHOR28"
STAGES += [ANCHOR28]
STAGE_INCLUDES[ANCHOR28] = [R10, LATER]
STAGE_REVISION[ANCHOR28] = "r7"
STAGE_EVIDENCE[ANCHOR28] = ["TESTS-WORKER-R7", "R7-VALIDATION"]
AE28 = "Neon section-28 implementation review (reviews/20261216_eos28impl/NEON_RAW_IMPL_20261216.txt)"
T28 = "tests/test_anchor_eos28.py::"
add("AE28-01", AE28, "findings B1+B2 (fixed)", "HIGH", "trainer",
    "Section 28 ANCHOR-EOS option: the step-0 calibration pass ran with autograd enabled (pinning a full forward graph for the whole run) and its note omitted the lambda factor, so the recorded ratio could not calibrate lambda; smoke-step ratios are warmup-suppressed and quadratic in drift.",
    "VERIFIED", [ANCHOR28],
    "Fixed: calibration under torch.no_grad() into a separate anchor_calibration.json (train_telemetry.jsonl keeps one schema per step); anchor_eos_weighted_ratio = lambda * anchor_eos_ratio logged per step; step-0 record demoted to fork-identity sanity check; lambda preregistered from the measured B3@500 drift scale (SUPERVISED_TRACK section 28 addendum, lambda=0.0012). GPU smoke SA-E1-DGX-ANCHORSMOKE: fork anchor exactly 0.0, weighted ratios at steps 3-5 in [0.13, 0.24].",
    "8e4f3475", [T28 + "test_anchor_eos_weighted_ratio_is_lambda_times_ratio", T28 + "test_anchor_eos_ratios_are_zero_when_native_eos_weight_is_zero", T28 + "test_flag_off_is_numerically_unchanged_at_the_loss_dict_level"], [], ["TESTS-WORKER-R7", "R7-VALIDATION"])
F[-1]["validated_revision"] = DIGEST7
add("AE28-02", AE28, "findings NB3+NB4+NB5 (fixed)", "MEDIUM", "trainer",
    "EOS-only anchoring attached 0.0 * a_z to the autograd graph (wasted backward, NaN risk if a_z were non-finite); the negative-weight guard accepted NaN/+inf; the config limitation keys were emitted only for the EOS weight.",
    "VERIFIED", [ANCHOR28],
    "Fixed: the z term is added only when z_weight > 0; finite-and-nonnegative weight guard; donor-share range guard when the anchor is on; limitation keys emitted whenever either anchor weight is on. The GPU smoke config carries both keys (anchor_eos_pass, anchor_cfg_limitation).",
    "8e4f3475", [T28 + "test_eos_only_mode_adds_lambda_times_anchor_eos_and_ignores_z", T28 + "test_cli_anchor_eos_defaults_off_and_is_resume_locked"], [], ["TESTS-WORKER-R7", "R7-VALIDATION"])
F[-1]["validated_revision"] = DIGEST7
add("AE28-03", AE28, "registration", "MEDIUM", "trainer",
    "Trainer revision 7 must differ from revision 6 only by the section-28 anchor option: any other file drift would silently change the trainer the stage's evidence vouches for.",
    "VERIFIED", [ANCHOR28],
    "v7/SOURCES.sha256 is v6 with exactly the upbn/objective3.py and upbn/acquire3.py digests updated (615d5e46..., 232add33...); deployed identical on both workers (digest 277f5540...); v7's run_audit_evidence.sh additionally runs tests/test_anchor_eos28.py (not a pinned source). Flag-off equivalence through native_loss3 is test-pinned; with the option off the trainer behaviour is revision 6.",
    "8e4f3475", [T28 + "test_flag_off_is_numerically_unchanged_at_the_loss_dict_level"], [], ["TESTS-WORKER-R7", "R7-VALIDATION"])
F[-1]["validated_revision"] = DIGEST7

# 2026-12-17: trainer revision 8 (v8/ beside v7; velocity distillation anchor, sections 37/42 design),
# Neon implementation reviews #8 + #8b (reviews/20261217_neon8/). Revision 8 differs from revision 7 only in
# upbn/objective3.py and upbn/acquire3.py (anchor_vel_term + CLI wiring, off by default); v8's
# run_audit_evidence.sh additionally runs tests/test_anchor_vel.py. Deployed identical on both workers.
DIGEST8 = "48f38c1c1ecfd26439459ad49f9079ee33e7dadc2e98065c2ce7e7e8a64a8343"    # sha256 of the deployed v8/SOURCES.sha256
REVISIONS["r8"] = {"sources_digest": DIGEST8, "sources_file": "v8/SOURCES.sha256"}
EVIDENCE.update({
    "TESTS-WORKER-R8": {"kind": "tests", "where": "worker", "revision": "r8", "path": "runs/AUDIT-EVIDENCE/tests_worker_v8.json"},
    "R8-VALIDATION": {"kind": "record", "sources_bound": True, "revision": "r8", "path": "runs/AUDIT-EVIDENCE/r8_validation_M1.json"}})
EVIDENCE_BY_WORKER["w2"]["R8-VALIDATION"] = {"path": "runs/AUDIT-EVIDENCE/r8_validation_M2.json"}
VELDIST8 = "VELDIST8"
STAGES += [VELDIST8]
STAGE_INCLUDES[VELDIST8] = [R10, LATER]
STAGE_REVISION[VELDIST8] = "r8"
STAGE_EVIDENCE[VELDIST8] = ["TESTS-WORKER-R8", "R8-VALIDATION"]
AE8 = "Neon r8 implementation + fix-confirm reviews (reviews/20261217_neon8/NEON_RAW8_20261217.txt, NEON_RAW8B_20261217.txt)"
T8 = "tests/test_anchor_vel.py::"
add("AE8-01", AE8, "velocity distillation option (reviewed)", "HIGH", "trainer",
    "Revision 8 adds anchor_vel_term: frozen-parent instantaneous-velocity matching on replay rows (the section-42 SEQ consolidation candidate), with optional unconditional-branch null rows. Risks: RNG-stream interference, interpolant mismatch student/teacher, silent no-op when masked rows are empty.",
    "VERIFIED", [VELDIST8],
    "Implemented per Neon #7 Q4 spec (~30 lines objective3 + CLI wiring); Neon #8 surgical fixes applied (domain-separated RNG draws bit-identical when off, null weight invariant to replay count, sliced null pass, units verified per-dim on real pocket source). Worker evidence: tests_worker_v8.json 156 passed 0 failed both workers (digest 48f38c1c...); GPU smokes SA-E1-DGX-R8SMOKE / SA-E1-DGX2-R8SMOKE22: anchor_vel exactly 0.0 at fork step 1 on both workers, growing smoothly thereafter. Flag-off equivalence through native_loss3 test-pinned (bit-identical total/dict/stream).",
    "8e4f3475", [T8 + "test_anchor_vel_term_zero_at_identity_and_zero_grads", T8 + "test_vel_zero_is_bit_identical_to_the_pre_r8_anchor_dict", T8 + "test_anchor_vel_null_is_zero_at_identity"], [], ["TESTS-WORKER-R8", "R8-VALIDATION"])
F[-1]["validated_revision"] = DIGEST8
add("AE8-02", AE8, "registration", "MEDIUM", "trainer",
    "Trainer revision 8 must differ from revision 7 only by the velocity-distillation option: any other file drift would silently change the trainer the stage's evidence vouches for.",
    "VERIFIED", [VELDIST8],
    "v8/SOURCES.sha256 is v7 with exactly the upbn/objective3.py and upbn/acquire3.py digests updated (2750ad38..., 9dc709db...); deployed identical on both workers (digest 48f38c1c...); v8's run_audit_evidence.sh additionally runs tests/test_anchor_vel.py (not a pinned source). With vel_weight=0 the trainer behaviour is revision 7 (test-pinned bit-identity).",
    "8e4f3475", [T8 + "test_vel_positive_leaves_native_terms_and_stream_bit_identical"], [], ["TESTS-WORKER-R8", "R8-VALIDATION"])
F[-1]["validated_revision"] = DIGEST8

# 2026-12-26: trainer revision 9 (v9/ beside v8). The r7/r8 pinned source lists photograph the
# e58f996-era trainer; the committed checkout has since changed upbn/encoder.py, upbn/schema_v3.py
# and upbn/train.py and added upbn/grad_probe3.py, so no current checkout can pass those gates
# (observed live: PLAST trainings refused under ANCHOR28/r7 and VELDIST8/r8, fail-closed, nothing
# trained). r9 pins the current checkout exactly (v8 list refreshed from the dgx1 checkout plus
# grad_probe3.py, 20 files); registration changes no trainer behaviour. r7/r8 and their stages are
# left intact for the historical entries that trained under them.
DIGEST9 = "aa4c2458332410ae45b7185ffeab804621df8a08dbe5bbdb5a22c2b70f5b53d5"    # sha256 of the deployed v9/SOURCES.sha256
REVISIONS["r9"] = {"sources_digest": DIGEST9, "sources_file": "v9/SOURCES.sha256"}
PLAST9 = "PLAST9"
STAGES += [PLAST9]
STAGE_INCLUDES[PLAST9] = [R10, LATER]
STAGE_REVISION[PLAST9] = "r9"
STAGE_EVIDENCE[PLAST9] = []

# 2026-12-28: trainer revision 10 (v10/ beside v9). The D3 guided-EOS supervision (Neon-reviewed
# 2026-12-28, reviews/20261229_night/review/) changed upbn/objective3.py and upbn/acquire3.py after
# the r9 pin, so no current checkout passes the r9/PLAST9 or r8/VELDIST8 gates (observed live: the
# three M0 pilot trainings refused in seconds, fail-closed, nothing trained). r10 = the v9 list with
# those two hashes refreshed (20 files); registration changes no trainer behaviour beyond the pin.
# r8/r9 and their stages are left intact for historical entries.
DIGEST10 = "1ec9000e628d610793152c7676a6e209df7672f3b19521a99764e8224aa38339"    # sha256 of the deployed v10/SOURCES.sha256
REVISIONS["r10"] = {"sources_digest": DIGEST10, "sources_file": "v10/SOURCES.sha256"}
GUIDED10 = "GUIDED10"
STAGES += [GUIDED10]
STAGE_INCLUDES[GUIDED10] = [R10, LATER]
STAGE_REVISION[GUIDED10] = "r10"
STAGE_EVIDENCE[GUIDED10] = []

# 2026-12-29: trainer revision 11 (v11/ beside v10). The C2 progress supervision (Neon-High reviewed
# 2026-12-29, reviews/20261229_night/c2review/) changed upbn/train.py (collate label slicing),
# upbn/objective3.py (masked progress/ending heads on z) and upbn/acquire3.py (flags, coverage gate,
# resume lock) after the r10 pin, so the GUIDED10 gate refuses the current checkout (observed live:
# both C2 arms refused in seconds, fail-closed, nothing trained). r11 = the v10 list with those three
# hashes refreshed plus upbn/progress_labels.py pinned (21 files); registration changes no trainer
# behaviour beyond the pin. r10 and its
# stage are left intact for historical entries.
DIGEST11 = "4e7cfe7df34dc683d57c0f463f6307bbb36d23766d11cf76e38f9d6ff8a86bd0"    # sha256 of the deployed v11/SOURCES.sha256
REVISIONS["r11"] = {"sources_digest": DIGEST11, "sources_file": "v11/SOURCES.sha256"}
C2PROG11 = "C2PROG11"
STAGES += [C2PROG11]
STAGE_INCLUDES[C2PROG11] = [R10, LATER]
STAGE_REVISION[C2PROG11] = "r11"
STAGE_EVIDENCE[C2PROG11] = []

add("G11-01", "Coordinator gate audit 2026-12-29 (C2 shootout enqueue)", "reviews/20261229_night/c2review/NEON_RECONCILIATION.md", "MEDIUM", "trainer",
    "Trainer revision 11 registered for the C2 progress-supervision change: objective3.py gained masked progress/ending linear heads on z_cond (weights 0 bit-identical), train.py collate gained fail-closed label slicing, acquire3.py gained --progress-weight/--ending-weight/--lr-progress-heads with coverage gate and resume lock; all Neon-High reviewed with 5 blocking findings fixed before queueing. The GUIDED10/r10 gate refuses the current checkout (fail-closed; both C2 arms refused in seconds, nothing trained, verified in their run logs).",
    "VERIFIED", blocks=[], verification="worker install: ledger_install/install.sh gate comparison on dgx1 (C2PROG11 COMPLETE after install, zero COMPLETE->not-COMPLETE regressions vs the previous ledger; deployed-file check 21/21 files equal to the v11 list beside it); C2 smoke SA-N28-C2SMK-S2 PASS is not training evidence for this stage (smoke bypasses the >10-step gate) and is not claimed as such",
    patch="v11/SOURCES.sha256 (DIGEST11) + C2PROG11 stage in this ledger; deployed to the dgx1 audit tree with the previous ledger backed up by install.sh",
    tests=("tests/test_objective3.py::test_c2_off_is_bit_identical_and_unreported",
           "tests/test_objective3.py::test_c2_gradients_flow_to_heads_and_backbone",
           "tests/test_objective3.py::test_c2_force_null_rows_never_supervise",
           "tests/test_objective3.py::test_c2_weights_are_resume_locked_with_legacy_defaults"),
    evidence=())

add("G10-01", "Coordinator gate audit 2026-12-28 (M0 pilot enqueue)", "reviews/20261229_night/review/NEON_D3_RECONCILIATION.md", "MEDIUM", "trainer",
    "Trainer revision 10 registered for the D3 guided-EOS change: objective3.py gained the guided-EOS term (eligible-row null pass, body_rng-shared draws) and acquire3.py the --guided-eos-weight/--guided-cfg options, both Neon-High reviewed with defects fixed before queueing. r9/PLAST9 and r8/VELDIST8 gates refuse the current checkout (fail-closed; the three pilot trainings of 2026-12-28 were refused in seconds, nothing trained, verified in their run logs).",
    "VERIFIED", blocks=[], verification="worker dry-run: audit_ledger gate GUIDED10 COMPLETE against the redeployed ledger (correct evidence root, zero problems); deployed-file check passes (20/20 files equal to v10 list beside it); all three pilot trainings admitted past the gate and ran to completion (dgx1, 2026-12-28T21:53Z onward, progress.jsonl step 500)",
    patch="v10/SOURCES.sha256 (DIGEST10) + GUIDED10 stage in this ledger; deployed to dgx1 audit tree with the previous ledger backed up",
    tests=("tests/test_objective3.py::test_guided_manual_recompute_kills_null_aliasing",
           "tests/test_objective3.py::test_guided_gradient_matches_finite_difference",
           "tests/test_objective3.py::test_guided_dropped_rows_are_excluded"),
    evidence=())

# 2026-12-17 night-6: entry-design defect found by the Rule-0 preparation subagent and
# coordinator-verified on worker configs (docs/SUPERVISED_TRACK.md section 46 addendum).
add("SEQ46-01", "Rule-0 preparation audit + coordinator config verification (reviews/20261217_rule0/REPORT.md; dgx train/config.json of SEQREP/SEQANCH/SEQDIST/SEQDISTNULL)",
    "entry design", "HIGH", "evaluation",
    "All section-37-family arms (SEQREP, SEQANCH, SEQDIST, SEQDIST2, SEQDISTNULL, SEQZ1) silently excluded the DE slice of the capability replay manifest: the trainer default --replay-languages (en,it,hi,xh,yo,sw,cs) was never overridden in the entries, so 724 DE rows never entered training or anchoring (replay_rows=2099, zero de in replay_rows_by_language).",
    "CONFIRMED", [NC1],
    "Retrospective impact: the section-37 DE-capability-replay hypothesis was never tested — its recorded falsification is INVALID (superseded by SUPERVISED_TRACK section 46 addendum). Matched comparisons among the arms remain valid on the effective PV-only replay, and the velocity-distillation gain is measured on PV-replay rows only. Corrected single-variable screen SEQDIST-DEREPLAY (replay-languages plus de) queued 2026-12-17. Future entries that build a mixed-language replay manifest must pass --replay-languages explicitly and the readout must verify replay_rows_by_language against the manifest intent.",
    "8e4f3475", [], [], [])
add("SEQ46-02", "Coordinator deployment audit 2026-12-17 night (standalone/run_train.sh hashes dgx 84dcd9bf vs dgx2 b0567aea; reviews/20261217_seqz_t3sh/REPORT.md config diff)",
    "deployment", "HIGH", "trainer",
    "dgx2 deployed standalone/run_train.sh hard-coded the replay manifest to r9pool7s, ignoring UPB_REPLAY_MANIFEST (repo and dgx honour the env var; experiments/nc1/run.sh identical on both workers). Entries queued on dgx2 with a custom replay manifest silently trained on r9pool7s instead.",
    "CONFIRMED", [NC1],
    "Fixed 2026-12-17 by symmetric deployment of the repo run_train.sh (84dcd9bf) to dgx2 at an idle boundary, hash-verified; no process was active from the tree. Retrospective scope: SEQDIST-S23 ran the r9pool7s replay rather than the section-45 seqrep recipe (vs-parent replication stands, exact-recipe claim withdrawn); SEQZ1 combined r9pool7s with anchor_z 0.5, so its anchor_z attribution is INCONCLUSIVE though its section-37 pass as-run stands. Arms intending the default replay are unaffected. Clean attribution/replication arms queued (section 47). Deployment verification must include standalone/run_train.sh hashes, not only upbn sources.",
    "8e4f3475", [], [], [])
add("SEQ46-03", "Retrospective SEQ46 sweep (reviews/20261218_retro46/REPORT.md, 122 arms scanned)",
    "entry design", "HIGH", "evaluation",
    "TRIM-S23 (dgx2, section 44) was donor-only trimmed: the entry intended a trimmed replay manifest but SEQ46-02 silently substituted the untrimmed r9pool7s replay. The recorded two-seed TRIM reading (caps 1/7, seed-variable) is confounded.",
    "CONFIRMED", [NC1],
    "Retrospective impact: section-44 TRIM verdict is INCONCLUSIVE (only s11 fully treated: caps valid-only 1; s23 donor-only caps 7 cannot attribute to trimming completeness). STATE night-5 wording superseded by SUPERVISED_TRACK section 52 addendum reference. Corrected SEQTRIM screen (both manifests trimmed, verified inputs) queued 2026-12-18. Sweep otherwise: SEQ46-01 signature confined to the 5 intended-DE section-37 arms (+3 by-design PV-only clean arms + 2 smokes, unaffected); SEQ46-02 confined to 4 trained dgx2 arms (2026-12-17 window); B1/B3/PTACQ/FRNAS dgx2 families verified unaffected.",
    "8e4f3475", [], [], [])


add("S58-01", "Coordinator entry audit 2026-12-20 (reviews/20261220_neon14/REPORT.md section 59 stage-1 notes; reviews/20261219_step5read/)",
    "entry design", "MEDIUM", "entries",
    "Section-58 A1 generation entries pointed at checkpoint_000500.pt, a step the 1000-step training run never saved (save-every 1000): gens failed on a nonexistent checkpoint; recovered with R2 entries at checkpoint_001000.pt in distinct -R2-EMA dirs.",
    "PATCHED", [NC1],
    "Retrospective impact: none on verdicts (A1/A2 diagnostics completed from R2 artifacts; §58 DIAGNOSTIC_FAIL stands on the corrected readout). Section-60 builders assert checkpoint-step consistency fail-closed (build_r1.py asserts ck in command per curve step). Generic preflight hardening (checkpoint existence vs save-every) still owed, hence PATCHED not VERIFIED.",
    "reviews/20261220_s60/build_r1.py (see verification)", [], [], [])
add("S58-02", "Coordinator deployment audit 2026-12-20 (reviews/20261219_step5read/)",
    "symmetric deployment", "MEDIUM", "provenance",
    "Asymmetric worker staging: ar500_eval_manifest.jsonl present on dgx2 but missing on dgx, so the A2 AR generation failed on dgx. Repaired by hash-verified copy (aa618dc7...) via Mac relay.",
    "PATCHED", [NC1],
    "Retrospective impact: none on verdicts (generation recovered identically). Symmetric-deployment rule requires SHA-256 + environment fingerprint parity proof per worker; a standing manifest-presence parity check is still owed, hence PATCHED not VERIFIED.",
    "coordinator relay copy 2026-12-20", [], [], [])
add("S59-01", "Coordinator entry audit 2026-12-20 (reviews/20261220_neon14/REPORT.md; reviews/20261220_s60/)",
    "entry design", "MEDIUM", "entries",
    "Section-59 PV47S cloned score entries kept the parent expect glob *__s47.wav while cloning seeds 53-71: generations completed (188 wavs each) but scores stayed BLOCKED (glob never matched).",
    "PATCHED", [NC1],
    "Retrospective impact: caps 8-seed counts initially unavailable for dgx-cloned arms; scores completed manually via validated preserve_score.sh (R0P7 precedent), queue files untouched, and the retried Stage-1 reading (caps retracted as sampling variance) rests on those artifacts. Section-60 builders assert glob/seed consistency; regression tests/test_s60_seed_glob.py (2 passed locally). First GPU evidence is the running section-60 B3EOS chain, hence PATCHED not VERIFIED.",
    "719eae7e, a22382b9", ["tests/test_s60_seed_glob.py::test_b3eos_seed_globs_renamed", "tests/test_s60_seed_glob.py::test_r1_curve_checkpoints_and_seed"], [], [])
add("S61-01", "Coordinator entry audit 2026-12-20 (reviews/20261220_s60/REPORT.md)",
    "entry design", "MEDIUM", "entries",
    "Section-60 builder replaced --save-every 2000 with 500 assuming a period; acquire3 --save-every is a step LIST (default 250,500,1000), so R1 run1 saved only {500,2000} and curve GENs at 1000/1500 failed closed on missing checkpoints.",
    "PATCHED", [NC1],
    "Retrospective impact: dose-curve intermediate points missing from run1 (C500 point recovered); endpoint panels unaffected. R1B retrain with --save-every 500,1000,1500,2000 queued (builder asserts the list and per-step checkpoint presence in GEN commands). GPU evidence pending R1B completion, hence PATCHED not VERIFIED.",
    "reviews/20261220_s60/build_r1b.py", [], [], [])
add("S61-02", "Coordinator entry audit 2026-12-20 (reviews/20261220_trackc/REVIEW_RECONCILIATION.md; queue_worker classify)",
    "entry design", "MEDIUM", "entries",
    "Coordinator diagnostic entries wrote {run_dir}/result.json without pass_statuses; the standalone worker reads results.json (plural) and entry pass_statuses, so completed cells (smoke, falsifier-1, R1 TRAIN) classified NO_RESULT/INCONCLUSIVE despite complete artifacts (expect READY).",
    "PATCHED", [NC1],
    "Retrospective impact: queue labels only; all harvests read output artifacts directly (section-57 dgx2 precedent). Builders fixed (results.json + pass_statuses COMPLETE); fixed-form entries (ARPROBE scorers) classify PASS. Already-queued entries keep old labels by design (no mid-flight queue edits).",
    "26d9477c", [], [], [])
add("S62-01", "Coordinator entry audit 2026-12-20 (reviews/20261220_s61prep/INCIDENT_D3B_ENQUEUE.md)",
    "entry design", "MEDIUM", "entries",
    "D3b entries first appended to dgx2 worker/standalone/queue.json (non-live); the keeper reads queues/standalone.json and a sync copy overwrote the append within seconds (entries silently absent).",
    "PATCHED", [NC1],
    "Retrospective impact: none on artifacts (append never ran); recovery re-appended to the live file with backup recorded. Forward rule: confirm the keeper --queue argument before every enqueue. VERIFIED 2026-12-21: D3b chain ran to completion on the live queue (panels/curve/dumps PASS).",
    "reviews/20261220_s61prep/INCIDENT_D3B_ENQUEUE.md", [], [], [])
add("S62-02", "Coordinator entry audit 2026-12-20 (reviews/20261220_s61prep/INCIDENT_D3B_ENQUEUE.md)",
    "entry design", "MEDIUM", "entries",
    "EOS dump entry commands ran mkdir -p <outdir> before eos_dump.py --out <outdir>; eos_dump refuses a pre-existing out dir (rc 6, fail-closed), so R1 EOS dumps (dgx) and inherited D3A-C1000/2000 dumps failed in seconds after their trains.",
    "PATCHED", [NC1],
    "Retrospective impact: R1 EOS diagnose delayed; fixed retries (fresh out dirs, no mkdir) enqueued as EOSDUMP-R1B on dgx; D3A-C1000/2000/3000 dump retries owed at D3a harvest. VERIFIED 2026-12-21: all retry dumps PASS and diagnoses recorded (eosdiag receipts).",
    "reviews/20261220_s61prep/INCIDENT_D3B_ENQUEUE.md", [], [], [])
add("S62-03", "Coordinator entry audit 2026-12-20 (reviews/20261220_s61prep/INCIDENT_D3B_ENQUEUE.md)",
    "evidence validity", "MEDIUM", "environment",
    "Diagnostic module upbn/grad_probe3.py deployed into the dgx2 worker checkout changed the hashed trainer tree, so the r8/VELDIST8 ledger gate refused the D3b train in 4 s (fail-closed, correct behaviour).",
    "PATCHED", [NC1],
    "Retrospective impact: D3b train delayed ~15 min; module preserved byte-identical (sha256 c0be1a52) outside the checkout under staging-step4/held-from-checkout/, both worker trainer trees symmetric again, retry train passed the gate. No gate edited. Forward rule: diagnostics deploy outside upbn/ or via a reviewed gate revision bump. VERIFIED 2026-12-21: D3b train+panels completed under the r8 gate.",
    "reviews/20261220_s61prep/INCIDENT_D3B_ENQUEUE.md", [], [], [])
add("S62-04", "Coordinator entry audit 2026-12-21 (reviews/20261220_s61prep/HARVEST_NOTES.md)",
    "entry design", "HIGH", "entries",
    "D3a/D3b builders cloned B3b panel GEN entries without retargeting the checkpoint: endpoint generations ran checkpoint_002000.pt on a 3000-step train, so first-pass endpoint readouts/probes duplicated the C2000 curve cell (token files byte-identical).",
    "PATCHED", [NC1],
    "Retrospective impact: first-pass endpoint numbers relabeled @2000 (valid same-seed retrain measurements); curve points C500-C2500 unaffected (own targets). VERIFIED 2026-12-21: corrected @3000 endpoint entries (checkpoint asserted) PASS both workers; readouts/probes recorded in D3_REPORT. Forward rule: builders assert checkpoint step == arm step in every GEN command.",
    "reviews/20261220_s61prep/HARVEST_NOTES.md", [], [], [])
add("S62-05", "Coordinator entry audit 2026-12-21 (reviews/20261220_s61prep/D3_REPORT.md)",
    "entry design", "MEDIUM", "environment",
    "dgx2 lacked ar_probe_score.py at the canonical regression path and most CV17 Arabic wav files (pool manifest present, audio asymmetric): section-62 generations on dgx2 failed CONTRACT_VIOLATION on missing prompt audio.",
    "PATCHED", [NC1],
    "Retrospective impact: section-62 B3B23/D3B23 cells delayed ~1 h. Recovery: scorer deployed byte-identical (sha256 acaa e40d verified), 170 missing audio files relayed dgx->dgx2 via Mac with placement verified (0 missing), retry cells PASS. Symmetric-deployment gap recorded here; audio inventory should be hash-checked before assigning eval cells to a worker.",
    "reviews/20261220_s61prep/D3_REPORT.md", [], [], [])
add("S64-01", "TF counterfactual smokes 2026-12-22 (reviews/20261222_tfsmoke/, reviews/20261222_neon_h8/)",
    "entry design", "MEDIUM", "entries",
    "tf_eos.py arming assumed (a) prompt_audio unique per manifest row (prompts are shared, up to 5 rows), (b) generation in manifest order (pinned evaluator generates in choose_rows sha256(filename) order after duration filtering), (c) every row carries prompt_audio (pv panel rows derive prompts via assign_prompts speaker mates; unpromptable rows are skipped by the evaluator). Smoke pt11 failed on (a), pt11r2 failed closed on (b) via armed-vs-trace filename verification, pv11 entries failed KeyError on (c).",
    "PATCHED", [NC1],
    "Fixes: per-prompt FIFO arming with audio-stem assert and fail-closed filename verification (2153bdf2); exact choose_rows replication validated against the r2 trace order (705ce626, smoke r3 PASS both arms pt); exact assign_prompts replication (a4c64dec). Retrospective impact: none published (all failures pre-science, fail-closed); TF v1 pt results stand on the r3 revision for ordering, pv cells on the a4c64dec revision pending completion. Forward rule: wrappers over the pinned evaluator must replicate its row preprocessing/ordering or verify armed identity against evaluator-emitted filenames.",
    "reviews/20261222_tfsmoke/TF_RECEIPT_r3.json", [], [], [])
add("S65-01", "Track C A3 readout 2026-12-22 (reviews/20261222_a3impl/A3_READOUT_RECEIPT.md)",
    "entry design", "LOW", "entries",
    "A3 readout was recorded blocked in the early 2026-12-22 window: the exporter search covered worker home trees (upb, upb-runtime, fable-upb-staging, evacuation tree, maxdepth 6-7 on dgx2) and missed both the repo copies (reviews/20261218_ptnasal/) and the live worker copies (/tmp/ptpatch_read exporter set and /tmp/ptnasal18 R1 pools on dgx2, where the Gate-0a/0b readouts had run).",
    "PATCHED", [NC1],
    "Located the same window from the Gate-0a commit record and the repo copies; SHA-256 identical across checkout and both workers after symmetric deploy (exporter 73a3e6b0, feat 1db156b2, probe 6fe1c27d, pt_nasal_export c4d5bf1b). Readout executed: 15 pairs, 180 cell items, verdict INCONCLUSIVE (c1_median_below_25pct_of_clean_gap) under the locked sec.8 rule; embedded and locally recomputed decisions agree. Retrospective impact: readout delayed within the window; no published result was wrong (no A3 claim had been made). Forward rule: readout input searches include /tmp staging dirs named in prior readout commits before declaring an exporter missing.",
    "reviews/20261222_a3impl/A3_READOUT_RECEIPT.md", [], [], [])
add("S66-01", "Sec.66 freeze-trunc cell crash on short-Tend items 2026-12-22 (reviews/20261222_neon_h1/Q2_FINAL_RECEIPT.md)",
    "entry design", "MEDIUM", "entries",
    "The sec.66 FREEZE_TRUNC pv cell failed 19 s after start: stretch_plan raised a plain ValueError for tend_eff=36/ins=18/tail=18<=K=25, converted to a cell-fatal RuntimeError in vl_wrap. The pv panel median Tend_GT is 52.5 frames, so most items have tail<=K; the pt smoke had passed only because pt items are long (median 146).",
    "PATCHED", [NC1],
    "Fix: distinct StretchTailRefusal(ValueError) for exactly the freeze-trunc tail condition; vl_wrap feeds the BASE stream and marks the item unapplied (paired denominators already restrict to applied items); other refusals still crash fail-closed; all-refused runs still fail via n_stretched==0 (reviewed PASS WITH FINDINGS, tests/test_tf_eos_stretch.py). Retry pvftrunc2 COMPLETE (104 stretched / 96 tail-refused), hash 2f2fcdaf. Retrospective impact: the failed entry produced no usable cell (crash on item 1); no result was published from it. Forward rule: panel-geometry refusals (Tend distribution vs manipulation constants) must be census-checked before queueing a manipulation cell.",
    "reviews/20261222_neon_h1/Q2_FINAL_RECEIPT.md", [], [], [])
add("S66-02", "Sec.66 Q2 EOS mechanism readout 2026-12-22 (reviews/20261222_neon_h1/Q2_FINAL_RECEIPT.md)",
    "measurement", "LOW", "entries",
    "Pause/stretch TF probe (Tend_GT-anchored, items_gt verified 124/124 vs Phase-0 audit) on D3A3000, pv primary (n=159; freeze-trunc applied n=104) + pt secondary (n=100): pre-insert identity exact in every cell. Insertions shift firing by exactly K (median d_orig +25, d_manip 0 both panels); FREEZE_TRUNC fires at the original clock (pv median d_orig 0, pt +1.5) but with strongly depressed EOS logits vs BASE (median delta-k3 approx -2.0 both panels); DELETE is panel-divergent (pv remaining-completion clock, pt d_manip +58.5 with window 22/100) under its known size-scaling caveat; no silence-cue separation in during-insert fires.",
    "CONFIRMED", [NC1],
    "Reading: mixed mechanism — an elapsed-time component (pauses delay firing by exactly their length; truncated stream still crosses first near original Tend) gated by content-progress evidence (depressed logits when completion content is missing). Pure open-loop timer rejected as the whole mechanism; H8-lite stays excluded (sec.64c reopening trigger not met). Retrospective impact: TF v3 branch A1 stands under its preregistered clock with the Phase-0 caveat that its bounds were misaligned vs GT (median pt -0.96 s); sec.66 cells used the corrected Tend_GT clock.",
    "reviews/20261222_neon_h1/Q2_FINAL_RECEIPT.md", [], [], [])
add("S67-01", "H1 target-end-truth screen readout 2026-12-22 (reviews/20261222_neon_h1/H1_EOS_READOUT_RECEIPT.md)",
    "measurement", "LOW", "entries",
    "H1T01@1000 (speech-bounds-trimmed replay, verbatim donor per sec.67 amendment, parent PAR23) vs D3a@1000 matched EOS dumps: PV late rate identical (0.459 both, paired delta 0.000 CI95 [-0.059,+0.059], silent-tail median worse 0.35->0.52 s); PT premature 0.258->0.323 (paired delta +0.065 CI95 [0,+0.161]). Phase-0 recorded estimator divergence (32.8% trim-decision flips on replay) and an energy guard holding 290 replay tails verbatim; dose shift -1.62%.",
    "CONFIRMED", [NC1],
    "Verdict INCONCLUSIVE under the locked sec.67 rule (no branch fires; no 3000-step continuation without a design change; checkpoint not promoted). Queue INCONCLUSIVE taxonomy for the train entry is an expect-count artifact (2 checkpoints saved vs count 1 declared); producer COMPLETE verified from results.json. Retrospective impact: target-end-truth labelling remains adopted for pool builds on census evidence, but the training-side hypothesis is unsupported at 1000 steps on this screen (single seed, PV n=85 / PT n=31 judged).",
    "reviews/20261222_neon_h1/H1_EOS_READOUT_RECEIPT.md", [], [], [])
add("S68-01", "Track C A2 segment-final steering readout 2026-12-22 (reviews/20261222_neon_h1/A2_READOUT_RECEIPT.md)",
    "measurement", "LOW", "entries",
    "Sec.68 A2 LOPO steering at L12 on the A3 pairs: A2-C1 median +3.384 vs clean gap +3.430 (floor 0.857), S=+2.954 CI95 [1.118,3.602], dose C2 +1.277 <= C1, C9 identity exact (mean and per-token; 1 cap-excluded). A3 A1 suffix site on identical pairs read C1 median +0.212 INCONCLUSIVE. Geometry check on Gate-0A/Gate-0B captures: LOPO attenuation median 0.38 own-units at the A1 suffix row (d+1) vs 0.64 at the differing segment (d). Runner change: DESIGN_A3 sec.4 A2-steering refusal lifted for sec.68 at k=1 (reviewed, deployed dgx1 9237dea2; dgx2 not updated tonight by allocation).",
    "CONFIRMED", [NC1],
    "Verdict SUPPORTED-directional under the locked sec.68 rule (primary + specificity + dose; C1 CI95 lower bound 0.798 sits just below the floor, recorded). Scope: probe_frozen leg on 15 PT pairs — directional causal control at the differing segment, not compositional generalisation or acoustic realisation. Retrospective impact: A3 INCONCLUSIVE verdict unchanged (same measurement chain; the site, not the machinery, was dose-limiting).",
    "reviews/20261222_neon_h1/A2_READOUT_RECEIPT.md", [], [], [])
add("S69-01", "Track C A2 acoustic-realisation leg measurer failure 2026-12-23 (reviews/20261223_a2acoustic/ACOUSTIC_LEG_RECEIPT.md)",
    "measurement", "LOW", "entries",
    "Sec.69 lv60 CTC contrastive measurer: coverage 8/15 (6 pairs abstain on unmapped PT nasal phones), clean-anchor calibration FAILED (clean_mod median M < 0 on total-LL and both span variants, 0/8 positive). Sec.69b fallback (LDA on frozen lv60 L12 segment-mean features, trained on real PT pool speech, speaker-disjoint): held-out real AUC 0.529 (gate >= 0.80), train 1296 / held 509 segments, generated-wav coverage 4/15 (empty spans + unmapped) -> decision INCONCLUSIVE-coverage. PT grapheme xlsr-53 snapshot rejected (orthographic vocab).",
    "CONFIRMED", [NC1],
    "Leg verdict INCONCLUSIVE-measurer under the locked sec.69 rule: no acoustic claim either way; sec.70 held-out composition NOT started (condition unmet). Sec.68 SUPPORTED-directional stands at the representation leg only (rung c); acoustic realisation (rung d) remains untested. Descriptive uncalibrated values (C1>C9 in 3/4 scored pairs) recorded in the receipt for measurer diagnostics, explicitly not evidence. Sec.69 NEGATIVE-rule defect (CI containing 0 read as negative) corrected in sec.69c to an equivalence bound; SUPPORTED hardened with a >=0.25*G_ac floor and degradation/random controls. Retrospective impact: none on sec.68 numbers; sec.69c front-end sweep on real speech only replaces sec.69b.",
    "reviews/20261223_a2acoustic/ACOUSTIC_LEG_RECEIPT.md", [], [], [])
add("S69-02", "Corrigendum to S66-02: elapsed-time component not identified by FREEZE_TRUNC 2026-12-23 (reviews/20261223_neon_arch/RECONCILIATION.md)",
    "measurement", "LOW", "entries",
    "Neon consultation #2 identified, and re-reading Q2_FINAL_RECEIPT confirms: in sec.66 FREEZE_TRUNC, Tend_manip == Tend_orig by construction (insert K + truncate K), so firing at d_orig ~= 0 with depressed logits (delta-k3 approx -2.0) is equally predicted by a pure progress x acoustic-silence detector with no timer. The S66-02 reading 'mixed mechanism — elapsed-time component + content-progress gating' is therefore corrected: pure open-loop TIMER remains rejected (FREEZE/SILENCE shift firing +K exactly, both panels); timer-vs-pure-progress is OPEN; FREEZE_TRUNC logit depression evidences incomplete-progress modulation only. Measured sec.66 values unchanged.",
    "CONFIRMED", [NC1],
    "Discriminating cells preregistered as sec.71b: TRUNC_ONLY (Tend_manip = Tend_orig - 25, fed silence >= 50) and RATE_SLOW (1.25x warp, full content), predictions locked in SUPERVISED_TRACK sec.71b. Also recorded: sec.66 pv FREEZE_TRUNC window rate compared 104 tail-sufficient items vs full-panel BASE without matched common-sample BASE (descriptive only; no verdict rested on it). H8-lite stays excluded pending sec.71/sec.71b joint pattern. Retrospective impact: S66-02 verdict narrowed, not reversed; TF v3 branch A1 unaffected.",
    "reviews/20261223_neon_arch/RECONCILIATION.md", [], [], [])
add("S69-03", "Sec.69c acoustic front-end sweep: no front-end calibrates 2026-12-23 (reviews/20261223_a2acoustic/ACOUSTIC_LEG_RECEIPT.md)",
    "measurement", "LOW", "entries",
    "Sec.69c sweep on real PT pool speech (speaker-disjoint, selection blind to steered cells): lv60 layers {6,8,10,12,16,20} x pooling {mean, centre3} LDA held-out AUCs 0.522-0.579, best per-pair 0.629 — none meets the locked gates (overall >= 0.80, per-pair >= 0.70). Diagnosed failure mode: lv60 CTC viterbi span collapse on real PT (median aligned vowel span 1 frame; mean == centre3 features identically), nasal segments 58/1805, empty-span abstentions 1816.",
    "CONFIRMED", [NC1],
    "No front-end locks; acoustic leg remains INCONCLUSIVE-measurer (S69-01 stands) and sec.70 stays blocked. Candidate measurer of record is now blind human A/B listening on the 15 pairs under its own preregistration (owner labelling pending); a peak-window front-end is recorded as a future §69d option. Hardened decide69c + acoustic_probe69c.py are implemented and unit-tested, ready for any calibrating measurer. Retrospective impact: none on sec.68 (representation leg) or sec.69/69b verdicts.",
    "reviews/20261223_a2acoustic/ACOUSTIC_LEG_RECEIPT.md", [], [], [])
add("S71-01", "Sec.71/71b EOS mechanism readout + Part A decomposition 2026-12-23 (reviews/20261222_neon_h1/S71_READOUT_RECEIPT.md, S71B_READOUT_RECEIPT.md)",
    "measurement", "LOW", "entries",
    "Sec.71 (DELETE_ABS D=25 fixed, FREEZE50, FREEZE_TRUNC50, pv+pt): FREEZE50 shifts firing exactly +50 (d_manip 0) both panels; DELETE_ABS no cross-panel convergence (pv d_manip +33.5 dk3 -5.54, pt +8.0 dk3 -6.18, windows 42/104 and 51/100 vs BASE 143/159 and 96/100); FREEZE_TRUNC50 depression monotone in K (pv -3.82 n=28, pt -2.77). Sec.71b (TRUNC_ONLY K=25 fed-silence-50, RATE_SLOW 1.25x warp): RATE_SLOW fires at warped completion (d_manip 0 both panels, BASE-like logits); TRUNC_ONLY suppresses firing far past manip end and Tend_orig (d_orig +61/+47, windows 17/159 and 22/100, dk3 -10.85/-9.07). Part A (pv11/pt11 dumps, STIT bounds + lv60 alignment): alignment classifier certifies complete 0/23 on-time stops -> trigger INCONCLUSIVE-measurer.",
    "CONFIRMED", [NC1],
    "Joint reading supersedes S69-02's open timer-vs-progress: pure elapsed timer rejected (RATE_SLOW exact content tracking, no discontinuity confound); pure progress-x-silence also rejected (TRUNC_ONLY suppression); EOS behaves as content-plan completion x acoustic-end with missing-content suppression. DELETE family retired as a probe (derailment at any D). H8-lite stays excluded (sec.64c trigger unmet); H1 not reopened; no promotion. Explicit-progress-readout architecture trigger NOT fired (Part A measurer-limited; TF evidence shows plan tracking already present). Ops: first sec.71b dispatch failed x4 on staged-import (moved aside, ~0.9 GPU-h), redeploy f817653e + retry PASS; sec.71 first dispatch WORKER_EXCEPTION braces (S69 record in STATE), zero GPU-h. Window budget 202.099 -> 207.654/380.",
    "reviews/20261222_neon_h1/S71B_READOUT_RECEIPT.md", [], [], [])
add("S69-04", "Corrigendum: viterbi state-encoding bug in sec.69-family measurers + Part A 2026-12-23 (reviews/20261223_mac_research/MEASURER_RECOVERY.md)",
    "measurement", "LOW", "entries",
    "STIT ctc_tail.viterbi_states returns phone indices (-1 blank, 0..L-1; pinned blob 8b9631f identical, verified from local STIT repo). All sec.69-family consumers (acoustic_leg.measure_wav/_path_score, acoustic_probe69/69c segment_features, sweep69c spans, freerun_decomp71b last-phone test) assumed extended-state indices (s == 2j+1). Consequences measured: ~50% empty spans by construction (1816/3621), wrong-phone segment features, garbled total-LL path scores, Part A final-phone test unsatisfiable (complete impossible by construction). Historical consumers (completion_calib phone_frame s == index) use the correct convention; blast radius is only the sec.69-family tools written 2026-12-22/23. Fixed locally with regression test (12 passed).",
    "CONFIRMED", [NC1],
    "Dispositions: S69-01/S69-03 INCONCLUSIVE-measurer verdicts stand (no acoustic claim was made) but their stated reasons are SUPERSEDED — recogniser calibration for PT nasals was never tested with correct spans; sec.69c layer ranking void. S71-01 Part A trigger evaluation INVALID (decomp_trigger fired fraction was vacuous); trigger must be re-evaluated after a fixed rerun on DGX. Sec.68 A2 untouched (probe_frozen path, no viterbi spans). Sec.70 correctly remains blocked. Next: D0 deployed-hash/synthetic check, D1 fix-only sweep rerun discriminating bug vs CTC peakiness vs representation (MEASURER_RECOVERY sec.3).",
    "reviews/20261223_mac_research/MEASURER_RECOVERY.md", [], [], [])
add("S69-05", "STIT-UPB contract audit + consumer fixes; STIT pin-lineage helper branch 2026-12-23 (reviews/20261223_mac_research/CONTRACT_AUDIT.md)",
    "measurement", "LOW", "entries",
    "Systematic STIT-UPB contract audit (producer contracts at pin 8b9631f3...949442844ff vs all UPB consumers): no remaining 2j+1 consumer in scope besides fixed sec.69 family; STIT producer bugs F-13 (NFC inventory collision silent overwrite), F-14 (viterbi blank-in-targets producing wrong spans), F-15..F-17 (ragged verify keys, greedy split, divergent segmentations); UPB consumer bugs incl. F-4 paired_recognition UNCALIBRATED leak (fixed + regression tests), F-5 abstentions scored CER 1.0, F-6 frozen valid-language set, eos_label_dump per-item mapping switch, NEW-1 Part A measured full-cap head-silenced wav instead of stop-sliced audio (fixed), NEW-2 viterbi-None crashes (fixed). Neon #4: pin-bump+rerun plan insufficient as scoped; highest-risk unexamined seam = worker-only kab_probe/score_recognition.",
    "CONFIRMED", [NC1],
    "Fixes landed locally: F-4 leak (per-readout set), None-guards + empty-span counters in probes, Part A stop-slicing/offset/None handling, blank-in-targets test fix (14 passed). STIT candidate branch upb-pin/8b9631f-contract-fixes (0bc58f9): owner-aware fail-closed phone_frames/phone_spans + viterbi blank/OOV validation + map_phones NFC refusal; full suite 558 passed on pin lineage; UPB pin UNCHANGED pending explicit owner decision + byte-identical fixture replay. Divergent research-branch helper superseded. Retrospective: F-4 leak affects multi-pair paired_recognition denominators (rescorable from stored artifacts on DGX); F-5/F-6 caveat independent/secondary readouts; sec.68/S71 TF conclusions unaffected (no span consumers). Roadmap D0-D5 encodes sequenced recovery.",
    "reviews/20261223_mac_research/CONTRACT_AUDIT.md", [], [], [])


add("S72-01", "M1 progress-probe screen + Rank-0 forensics + variant-(a) frozen screen 2026-12-24/25 (reviews/20261224_night/M1_RECEIPT.md)",
    "measurement", "LOW", "entries",
    "Frozen D3A3000 TF captures (ptbase/slow/fast/pause/trunc/suffix/mismatch + text-side suffix/mismatch/extend, DE mirrors; step-tagged residual L4-L23 + z_pre_eos). BASE-only and deconfounded linear probes and MLP probes all fail terminal discrimination on audio-side AND text-side divergence cells (AUC 0.29-0.52 PT+DE, FC 0.89-1.00): Level I-a (explicit cursor) FALSIFIED. Rank-0 forensics: direct counterfactual classifier on terminal h_t separates TEXT_MISMATCH AUC 0.845 vs length baseline 0.509 and TARGET_MISMATCH 0.879 vs 0.453 (speaker-disjoint) — divergence information IS present in frozen h_t (Level I-c NOT closed); paired rel. distance L12 base-vs-textmismatch median 0.61; eos_head terminal logits do not false-fire on text mismatch (paired diff +0.05) and keep TRUNC suppression (-0.32), consistent with S71-01. Variant-(a) 2-channel frozen screen: m_hat terminal AUC 0.95-0.99 on full mismatch passes, but p_hat gates fail (text-suffix advance 0.22-0.26 > 0.08; text-mismatch max p_hat ~1.08 > 0.20) and suffix m AUC only 0.71-0.72 — partial, no serving use. STIT ctc_completeness DEV screen (ES cache 241 items): tail_margin AUC 0.989/0.982, extra_tail 0.926/0.918, internal_del 0.550/0.582 (word-span re-screen 0.552/0.585 — floor, not spans); tau_term feasible, omit/tail/insert taus infeasible on DEV-A.",
    "CONFIRMED", [NC1],
    "Neon branch review (reviews/20261224_night/neon_branch/): FALSIFY I-a / HOLD I-c closure for forensics / M3 next (1.0-1.5 GPU-h) / Level-II (c) design-only HOLD launch pending R_oracle + owner GO. M2 patching and narrow (b) closed; (a) survives only as m-channel refinement + free-running read-only test. Never-conclude list intact: learnability, M3, TF EOS coupling untouched. Budget 214.676 -> 217.396/380 this window.",
    "reviews/20261224_night/M1_RECEIPT.md", [], [], [])
add("S72-02", "Georgian ejective screen CPU gates + Neon HOLD 2026-12-25/26 (reviews/20261225_phonetic/NEON_RECONCILIATION.md)",
    "measurement", "LOW", "entries",
    "FLEURS ka_ge pinned rev 70bb2e84 census: 16519 ejective tokens/2879 rows (tʼ 5753, kʼ 2842, pʼ 2652, tsʼ 2645, qʼ 2253, tʃʼ 374), donor slice 1500 rows/16784 s id-hash holdout (speaker-disjointness NOT assertable, no speaker_id). Pinned recognizer wav2vec2-xlsr-53-espeak-cv-ft@2c733782da: vocab has zero ejective tokens, NEUTRAL none; representable() FAIL all six ejectives; strict PER measurable 0/100 eval rows; collapse-PER (ejectives mapped to plain twins, labelled diagnostic not floor) 0.583 (6273 err/10764 ref). Prereg section 9.1 STOP recorded (>0.40), no training queued, no gate weakened. Neon High (marker-confirmed): HOLD; aspiration-shortcut control mandatory (Georgian plain series is aspirated, SELECTION S1 corrected); qʼ 2253 tokens leak H3 kʼ holdout + AR q coupling; slice/pass math contradicted (1500 vs ~500 assumed); FS0-analog unmatched at 1000; S9.2 bar BA>=0.70 weaker than ATLAS 0.85; speaker audit protocol specified (official splits + SV clustering tau_loose quarantine). Recognizer inadequacy, NOT H1/H2/H3 falsification.",
    "CONFIRMED", [NC1],
    "Next: owner-visible re-rank Amharic snapwre (493 verified speakers, PER floor .483 INVALID) vs Georgian for a recognizer-independent downgraded screen, or recognizer repair; receipted MIT IPA route still blocking (letter route not MIT output); SV speaker audit + codec round-trip probe tier required before any queueing.",
    "reviews/20261225_phonetic/NEON_RECONCILIATION.md", [], [], [])
add("S72-03", "Variant-(a) heads free-running evaluation 2026-12-25/26 (reviews/20261225_eosinv/VARIANT_A_FREERUNNING_NOTE.md)",
    "measurement", "LOW", "entries",
    "tf_freecap captures FREECAP/pt (D3A3000, 100 items, natural EOS -1.0) + FREECAP/pt_mismatch (100, deterministic IPA derangement 0 fixed points); step-tagged H (L4-L23 + z_pre_eos) + generated Z aligned 100/100 vs evaluator traces. TF-trained heads (screen_a recipe retrained closed-form) on correct free-running text: terminal p_hat mean 0.900 (z) / 0.881 (z+L12+L20), clock MAE 0.121/0.077 — specificity holds. Deranged-prefix mismatch: TF-transfer terminal AUC 0.499/0.503; free-trained speaker-disjoint all arms (z/Z/z+Z/zL12L20/ZL12L20/all) AUC 0.41-0.52 — measured null by construction (faithful generation of wrong plan has no internal mismatch). Natural premature-proxy stops (ratio<0.8, n=18 vs 80 in-band): terminal p_hat AUC premature-lower 0.615 (z) / 0.724 (z+L12+L20), medians 0.841 vs 0.885 — no jump to 1.0 at EOS, no fall to realized fraction; m_hat frame-max AUC 0.42/0.38 (null/wrong direction). Advisory/diagnostic only; INDUCTION serving gates unmet; Level-II gates (L*>=12, H-PARALLEL, R_oracle>=0.50) still unmet, no training launched.",
    "CONFIRMED", [NC1],
    "Future divergence tests must use natural defects vs own plan or audio-side manipulations; wrong-prefix generation cannot test m_hat. M3 latent tests pending REAL_MIMI_RT capture (M3_FEASIBILITY.md).",
    "reviews/20261225_eosinv/VARIANT_A_FREERUNNING_NOTE.md", [], [], [])
add("S72-04", "EOS-invariance proxy scan existing artifacts 2026-12-25/26 (reviews/20261225_eosinv/SCAN_ANALYSIS.md)",
    "measurement", "LOW", "entries",
    "Duration-ratio proxy scan (eosinv_scan.py, 0 GPU-h) over 15 existing evaluator artifacts. Matched panel G1-EMA vs A0-EMA (n=127, seed 11): premature<0.8 18 vs 21 (Wilson [.092-.213]/[.111-.240]), late>1.25 26 vs 26, cap 3 vs 1, median ratio 0.978/0.976 — DE/ES/PT cumulative steps leave EOS proxy bands indistinguishable. RAW vs EMA same panel: cap 23 vs 3, late 41 vs 26 (EMA materially reduces caps). FREECAP/pt D3A3000 n=100: premature 18 [.117-.267], late 2, cap 0/100 (upper 3.7% exceeds 2% caps gate at this n). Unmatched panels recorded without delta claims (A0PREV per-lang; AB6n cells incl. gen_qx premature 194/407). Proxies only (denominators include reference silence), not content verdicts.",
    "CONFIRMED", [NC1],
    "Permanent versioned EOS battery (reviews/20261225_eosinv/PROTOCOL.md) on matched panels per acquisition remains required; tonight is its P0 rescoring layer.",
    "reviews/20261225_eosinv/SCAN_ANALYSIS.md", [], [], [])
add("S72-05", "M3 emission step-2 feasibility screen word-granular 2026-12-25/26 (reviews/20261225_eosinv/M3_FEASIBILITY.md)",
    "measurement", "LOW", "entries",
    "REAL_MIMI_RT captures: pt100 (SA-E1-DGX-REALRT-PT6, 100/100, 0 failures) and pt196 anchor-pool items (SA-E1-DGX-REALRT-PT196, 196/196) encoded through Mimi into normalized (raw-mean)/std latent space identical to tf GT path and FREECAP Z space; item-aligned by evaluator trace order. Emission screen (m3_emission.py): 158 valid-words pt items, 28 speakers, speaker-disjoint even-split; features [z(t-1),z(t),z(t+1)] 96-d; word-granular labels SIL 19855 / ORAL 8434 / NASAL 492 frames (orthographic nasal regex, edges eroded 1 frame); one-vs-rest closed-form ridge. Held-out AUC: NASAL-vs-ORAL 0.681 (gate >=0.80 NOT MET), SIL-vs-ORAL 0.825, SIL-vs-NASAL 0.808, ORAL-vs-NASAL 0.572. Word-level training labels cap achievable AUC (NASAL words include oral phones), so phone-granularity separability is INCONCLUSIVE (neither proven nor killed); burden unmet. FREECAP generated-Z posterior sanity means SIL 0.66/ORAL 0.32/NASAL 0.016 (no eval100 labels, no gap claim).",
    "CONFIRMED", [NC1],
    "Next if pursued: phone-level emission labels from fixed-span recognizer alignment (training only) or nucleus anchors, then REAL_MIMI_RT vs FREE_RUN_GEN gap test; soft-DP only after emission gate passes at phone granularity.",
    "reviews/20261225_eosinv/M3_FEASIBILITY.md", [], [], [])
add("S72-06", "Georgian ejective downgraded screen dose readout 2026-12-26 (reviews/20261225_phonetic/KA_DOSE_READOUT_V1.md)",
    "measurement", "LOW", "entries",
    "Recognizer-independent per-place domain probes (frozen before readout; lab/cor RT-positives, vel real+RT; negatives RT ASP/VOI + TTS-PT plain) scored letter-route ka generations (ka_panel, prompt!=target, single pseudo-speaker, coverage 57/100 items aligned at every dose). EJ recall primary contexts: parent lab .062/vel .143; D100 .125/.286; D250 .375/.071; D500 .375/.286; D1000 .625/.500 (lab n=16, vel n=14 tokens). FS0 continuation control at D1000: lab .188, vel .071 (delta points +.437/+.429; preregistered paired-bootstrap CI-lo >= +.20 NOT established at this n). Velar ASP false-alarm in generations: parent .508 -> D1000 .016, FS0 .429 (donor suppresses aspiration shortcut; continuation does not). H1 recall point gates (>=.40) met at D1000 for lab+vel; STOP-flat not triggered. Screen promotes nothing; second seed requires H2 PASS (untested in form).",
    "CONFIRMED", [NC1],
    "Paired sentence-cluster bootstrap for delta legs and larger token counts required before any confirmatory claim; Manski bounds over 43% unaligned items outstanding.",
    "reviews/20261225_phonetic/KA_DOSE_READOUT_V1.md", [], [], [])
add("S72-07", "Georgian screen retention diagnostics AR dose interference 2026-12-26 (reviews/20261225_phonetic/KA_DOSE_READOUT_V1.md)",
    "measurement", "MEDIUM", "entries",
    "Paired collapse-PER retention diagnostics (100-item panels, pinned recognizer, parent vs donor D1000 vs FS0): PT .3004->.3034 (median delta 0), DE .1412->.1372 (0), ES .0905->.0900 (0), AR .3132->.3905 (+306 err/3956 ref, median +.062) with FS0 AR .3076 = parent. AR interference is donor-specific and monotone in dose (paired median dPER D250 +.022, D500 +.042, D1000 +.062). Replay plain-stop FA (frozen probes): PT D1000 lab .017/cor .005/vel .004, DE cor .143 (parent .184), ES D1000 <= parent per place — no donor-driven FA increase. EOS caps 0-.01 all arms. Preregistered section-62 dual-bulk H2 form (500-item panels DE/ES/PT/AR/PV conjunctive, AR q|k + pharyngeal legs, frozen anchors) NOT TESTED; PV outstanding.",
    "CONFIRMED", [NC1],
    "AR-specific retroactive interference at >=250 donor steps is the blocking retention question for any ka-line promotion design; resolve via H2-form panels or dose/replay redesign before seed 2.",
    "reviews/20261225_phonetic/KA_DOSE_READOUT_V1.md", [], [], [])
add("S72-08", "M3 phone-granularity emission, REAL-to-GEN gap, GEN-trained recovery, DP truncation blindness 2026-12-26 (reviews/20261225_eosinv/M3_GAP_SOFTDP_NOTE.md)",
    "measurement", "LOW", "entries",
    "Phone-granularity emission premise POSITIVE on REAL_RT latents (speaker-disjoint, pt196, 35611 frames): VOWNAS-vs-VOW .877, STOP-vs-FRIC .942, VOW-vs-STOP .890, NAS-vs-VOW .932 (deterministic rerun reproduced digits; sidecar with item boundaries exported). REAL-trained heads on FREECAP generated latents collapse (STOP-vs-FRIC .429, VOW-vs-STOP .357, NAS-vs-VOW .392 — below chance; domain shift, not information absence). GEN-trained heads (speaker/voice-disjoint, oracle-span labels on generated audio) recover AUC .835-.907. Viterbi DP on RT posteriors: WRONG_TARGET .787 / REVERSED .798 / SUFFIX_SWAP .672 but TRUNC25 .522 (chance); per-token functional .433, tail-residual .616 — alignment-likelihood functionals cannot verify terminal completeness at broad-class/12.5fps granularity. Negative for tested forms only.",
    "CONFIRMED", [NC1],
    "Any completeness verifier needs GEN-domain discriminative training (induced representation) with its own preregistration; do not deploy RT-trained or DP-likelihood verifiers.",
    "reviews/20261225_eosinv/M3_GAP_SOFTDP_NOTE.md", [], [], [])
add("S72-09", "EOS-suppression oracle Arabic replication 2026-12-26 (reviews/20261225_eosinv/EOS_ORACLE_NOTE.md addendum)",
    "measurement", "LOW", "entries",
    "ARORACLE-NAT/SIL (100 AR items, seed 11): duration-premature band (ratio<0.8) n=30 has natural-stop coverage median 1.0 and gains 0.0 from EOS suppression (0/30 gained >0.05), replicating PT/D3a exactly; complete band also 1.0/1.0. EOS logit at natural stop: premature median +3.83 vs complete +3.38; max pre-stop ~-5.9/-5.4 (no early spikes). Duration-ratio premature labels do not identify missing content on either panel; threshold-delay/suppression interventions have no measured headroom. Receipt oracle_ar_v1.json.",
    "CONFIRMED", [NC1],
    "EOS track: future interventions must first demonstrate content-labelled defects (alignment coverage), not duration proxies; permanent battery needs content leg primary (PROTOCOL.md).",
    "reviews/20261225_eosinv/EOS_ORACLE_NOTE.md", [], [], [])
add("S72-10", "AR replay-protection mitigation arm readout 2026-12-26 (reviews/20261225_phonetic/ARMITIGATION_READOUT.md)",
    "measurement", "MEDIUM", "entries",
    "Matched pair (seed 23, D1000): KAEJ2AR2 donor + replay pool replays_pvdeespt_trim plus 360 panel-disjoint AR train rows (v2 pool had ZERO ar rows; sampler row-uniform, ~639 expected AR draws) vs KAEJ2FS0AR replay-only control, same pool. Neon High review PROCEED WITH CHANGES applied pre-training (v3.1 dual gates). AR leg PASS: paired median dPER vs parent 0.0000, aggregate -0.0053 (err 1239->1218) vs unmitigated +.062/+306; FS0AR control median 0.0000 aggregate +0.0053 (no masking). ka leg FAIL points: lab EJ .562 (delta vs FS0AR +.500, Fisher p=.0059) but ASP-FA .115 > .10; vel EJ .357 < .40, delta +.214 (p=.38). Collateral PT/DE/ES retention median dPER <= +.0031 and replay-FA baseline-range; EOS caps 0. Pre-registered mitigation PASS form NOT MET (Pareto tradeoff); no share sweep under this amendment.",
    "CONFIRMED", [NC1],
    "Next ka-line design must preregister the share x dose frontier explicitly (intermediate AR share or protected dose extension); H2 registered form and seed-2 discipline unchanged.",
    "reviews/20261225_phonetic/ARMITIGATION_READOUT.md", [], [], [])
add("S72-11", "Budget guard cross-ledger double counting demonstrated 2026-12-26 (reviews/20261226_macwindow/BUDGET_RECONCILIATION.md)",
    "measurement", "MEDIUM", "entries",
    "Live budget_guard.py sums queue files independently with no cross-file deduplication: a synthetic attempt present in two ledgers (2h E1 + 1h E2 + 0.5h history = 3.5h real) charges 5.5h. Combined with stale-snapshot charge expiry on re-sync, used_h is non-monotonic across COMPLETE snapshots (observed 224.736 -> 222.552 across the 2026-12-26 night despite +1.2h new work; ceiling/authorisation unchanged, COMPLETE throughout). Tested proposal (budget_guard_dedup_proposal.py + test_budget_guard_dedup.py, Mac pure-python): dedup by (entry id, started_at) at max hours across files, history/interruption attempts keyed likewise; live 5.5 vs proposal 3.5, fail-closed preserved, existing 39 guard tests green on live code. Proposal NOT deployed (LAN-window review + deployment rules).",
    "CONFIRMED", [NC1],
    "Adopt dedup at next LAN window under review; until then treat decreases >0.5h between COMPLETE snapshots as reconciliation-required and always archive guard JSONs with per-queue breakdowns.",
    "reviews/20261226_macwindow/BUDGET_RECONCILIATION.md", [], [], [])
add("S72-12", "Ledger trainer-revision pins stale vs checkout, found live 2026-12-26 (reviews/20261226_night/NIGHT_NOTES.md)",
    "registration", "MEDIUM", "trainer",
    "Trainer revision pins r7 (stage ANCHOR28) and r8 (stage VELDIST8) photograph the e58f996-era trainer (upbn/encoder.py e01aa348...); the committed checkout has since changed upbn/encoder.py, upbn/schema_v3.py and upbn/train.py and added upbn/grad_probe3.py, so every gated training on a current checkout is refused fail-closed (observed twice live on PLAST clones, 2026-12-26; nothing trained under a mismatched trainer). The pins describe no deployable checkout until refreshed.",
    "PATCHED", [],
    "Revision r9 registered 2026-12-26 pinning the current checkout trainer exactly (v9/SOURCES.sha256, 20 files incl. grad_probe3.py, digest aa4c2458...; deployed on dgx1 regression tree, dgx2 mirror in a safe window) with stage PLAST9 (includes R10/LATER, no stage evidence). Registration changes no trainer behaviour; r7/r8 pins and stages left intact for historical entries. Verification: first PLAST9-gated training to run on dgx1.",
    "v9/SOURCES.sha256 digest aa4c2458...; PLAST9 stage in this ledger", [], [], [])
add("S73-01", "KABIG big-panel readout 2026-12-26 night (reviews/20261226_night/NIGHT_NOTES.md; worker staging-ka1/bootstrap_fs0_vs_*.json)",
    "measurement", "LOW", "entries",
    "389-row panel, paired cluster bootstrap (10000x seed23), measurer_domain_v2 legs PASS lab+vel: lab ejective acquisition CONFIRMED (FS0->D500 delta +0.271 CI95 [0.143,0.400] pt-route PASS; FS0->D1000 +0.427 [0.292,0.552] all legs PASS; FS0->AR2 +0.448 [0.333,0.561]). Velar leg INCONCLUSIVE-power at all doses (39 tokens in 3 sentence clusters; D1000 delta +0.154 CI95 includes 0; vel ASP-FA diagnostic collapses 0.373->0.015). Conjunctive lab+vel FAIL recorded under the locked rule; B1 frontier NOT activated (Stage-1 condition unmet for vel; Neon HOLD concurs, prospective blind KAVEL-V1 panel next cycle).",
    "CONFIRMED", [],
    "Dose curve lab FS0 .229 -> D500 .500 -> D1000 .656 -> AR2 .677. Vel power blocker is panel composition (3 clusters), not evidence of absence: point estimates positive at D500/D1000. No gate weakened; vel claim requires the prospective panel.",
    "reviews/20261226_night/NIGHT_NOTES.md", [], [], [])
add("S73-02", "PLAST DE->ES plasticity matrix readout 2026-12-26 night (reviews/20261226_night/NIGHT_NOTES.md; worker exp/nc1/PLAST-*_preserve/recognition.json)",
    "measurement", "LOW", "entries",
    "L1 encoder-only / L3 selective layers 0,13-23 / L4 joint, 500 steps, seeds 11+23, ES acquisition + DE retention PER (n=100 panels, trainer revision r9): L4 ES .0889/.0890 DE .1113/.1202; L3 ES .0881/.0922 (paired vs L4 -0.0026 / +0.0056), DE .1060/.0978 (paired -0.0040 [-0.0125,+0.0052] / -0.0209 [-0.0312,-0.0112]); L1 ES .1287/.1281 (paired vs L4 +0.038/+0.040, CIs exclude 0) DE .0835/.0843 (best retention).",
    "CONFIRMED", [],
    "Under Neon-adopted criteria (ES noninferiority +0.015 and DE superiority point <=-0.015 with paired CI-hi<0, both seeds, hitmax veto): L3 ES-NI met both seeds, DE superiority met seed23 only -> adoption gates NOT fully met (no hitmax veto either seed). L1 insufficient for acquisition both seeds despite best retention. Step-size confounder check (loss/drift trajectories, 0 GPU-h) owed before any selective-freezing claim; SEQDEESR r7 values are cross-revision context only.",
    "reviews/20261226_night/NIGHT_NOTES.md", [], [], [])
add("S73-03", "Tamil retroflex joint probe + screen readout 2026-12-26 night (reviews/20261226_night/NIGHT_NOTES.md; worker staging-ta1/probe_codec_v1.json, ta_permnull_v1.json, probe_gen_*.json)",
    "measurement", "LOW", "entries",
    "stop_voiceless intervocalic JOINT_CALIBRATED (REAL AUC .995 BA .98; codec AUC-lo95 .965+ BA .916+ FA_twin .045 FA_hull <=.0025; permutation null PASS 0/1000). Donor screen 500 steps reads JOINT_CALIBRATED on generated audio at saves 100/250/500 (recall .880/.940/.991, BA .939/.968/.994) vs FS0 stop recall .350/.316/.368 (deltas +0.530/+0.624/+0.624). Approximant MARKING_LEVEL_MAX (codec gates pass; PROVISIONAL twin-route cap). Lateral FAIL_REAL in both calibrations (measurer-blocked; GEN deltas descriptive only).",
    "CONFIRMED", [],
    "Frozen REAL thresholds, layer h8 primary (selected on dev), fixed-sequence 500->250->100 interpretation. Claim scope: intervocalic retroflex stop identity acquired from 1667 donor rows within 100 steps (descriptive dose curve, single seed); no lateral claim; no retention/transfer claim without a dedicated preregistered panel.",
    "reviews/20261226_night/NIGHT_NOTES.md", [], [], [])
add("S74-01", "Tamil screen inherited the zero-AR replay pool (builder-proved 2026-12-27 evening; reviews/20261227_evening/tamil/REPLAY_AUDIT.md)",
    "entry design", "HIGH", "entries",
    "ta_screen_entries.py clones the KAEJ1 entries (donor SA-E1-DGX-KAEJ1-TRAIN2) and contains zero replay-manifest overrides (coordinator-verified grep: 0 hits), so the TAMIL1 screen inherited replay_pvdeespt_trim.jsonl (3,021 rows, 0 AR rows) instead of the AR-protected replay_plusar.jsonl (3,381 rows) built after KAEJ1 damaged AR dose-dependently (S72-07 precedent: median dPER +.022/+.042/+.062, +306 errors, FS0 0.000). Worker as-run census BLOCKED-absent locally; checklist L0-L5 in REPLAY_AUDIT.md.",
    "CONFIRMED", [],
    "Builder-code fact confirmed on Mac; worker execution strings unverified at finding time. LAN-night update 2026-12-27: Stage-0 census on dgx1 (taps_census_pt.json) confirms the as-run claim; Gate1 AR-retention GEN then blocked fail-closed by eval-contract provenance identity (S74-06), so AR retention on this lineage remains unmeasured. Consequence: TAMIL1 checkpoints are research-only (never lineage parent) until the fail-fast retention panel (RETENTION_PANEL_PREREG.md amendment Gate 0/1) measures AR; if L1 confirms 0 AR rows, any anchor must be retrained on replay_plusar.jsonl. S73-03 acquisition numbers stand scoped to the zero-AR recipe, single seed/voice.",
    "reviews/20261227_evening/tamil/REPLAY_AUDIT.md", [], [], [])
add("S74-02", "Budget-guard dedup implemented Mac-only, NOT deployed (2026-12-27 evening; reviews/20261227_evening/budget/BUDGET_DEDUP_REPORT.md)",
    "recovery", "MEDIUM", "entries",
    "experiments/r9/v3/budget_guard.py now implements the reviewed C1-C5/C6-C8 design: unified (entry_id, started_epoch_us) attempt key (within-file sum, across-file max), used_h split into confirmed/reserved/stale/margin with timestamp-only (hence monotone) confirmed total, future-snapshot refusal (>now+300s), stale charged once per (st_dev,st_ino) sidecar, negative/future-duration refusal, bad-argv FAILED verdict instead of traceback over a stale PASS. 30 new pure tests pass on Mac (coordinator re-ran); test_budget_fail_closed year-2100 fixture updated to current epoch (53 passed across the three budget suites).",
    "PATCHED", [],
    "PATCHED not VERIFIED: no worker deployment, no GPU evidence, keeper transport/clock behaviour unverified; deployed miners still run the old guard. Confirmed cumulative consumption remains non-monotonic in historical snapshots (222.552 -> 221.355 recomputation) until redeploy; plan conservatively. 380 ceiling unchanged.",
    "reviews/20261227_evening/budget/BUDGET_DEDUP_REPORT.md", [], [], [])
add("S74-03", "Pipeline hardening: qdryrun crash, command brace rendering, panel self-prompt validation (2026-12-27 evening; reviews/20261227_evening/pipeline/PIPELINE_AUDIT.md)",
    "entry design", "MEDIUM", "entries",
    "qdryrun.py crashed on extensionless worker copies (spec_from_file_location returns None -> module_from_spec AttributeError at line ~140): SourceFileLoader fallback added. New standalone/cmdrender.py renders worker .format(run_dir=...) substitution fail-closed (validate-then-format, ValueError never KeyError; the Tamil SCORE brace failure class is structurally flagged). New experiments/r9/next/panel_validate.py gates panels fail-closed (realpath prompt!=target, prompt_ipa, prompt_source_filename, uniqueness, existence, required fields; exit 0/2) plus stale results.json detection via --gen-dir. 15 pure tests pass (coordinator re-ran).",
    "PATCHED", [],
    "PATCHED not VERIFIED: Mac-side only; worker copies need redeploy + smoke (one entry first). Builder migration to escape_literal still owed; hash-manifest Mac/worker divergence detector is design-only; deployed-ledger (428) vs repo-ledger (464) reconciliation procedure documented, deployed ledger untouched.",
    "reviews/20261227_evening/pipeline/PIPELINE_AUDIT.md", [], [], [])
add("S74-04", "PLAST step-size screen + interpolation screen 2026-12-27 night (reviews/20261227_prep/stage0/plast_screen.json; reviews/20261227_night2/)",
    "measurement", "MEDIUM", "entries",
    "L4@250 does not dominate L3@500 on either seed/language (ES S11 PER 0.0922 vs 0.0881; DE S11 0.1120 vs 0.1060; ES S23 0.0930 vs 0.0922; DE S23 0.1123 vs 0.0978; n=100/lang, floors es 0.1088/de 0.1092). EMA-space alpha interpolation between the L4@250-class update and full update (interp norms 2.6745/2.6764 vs L3 EMA 2.6760/2.6829) scores ES 0.0945/0.0966, DE 0.1049/0.1062 — between L4@500 and L3@500, beating L3 nowhere except DE S11 by 0.001. At matched @500 L4 vs L3 is seed-mixed on ES and L3-clear on DE S23 (0.0978 vs 0.1202).",
    "CONFIRMED", [],
    "Step-size reduction alone does not explain L3's advantage, but localization (L4) shows no consistent superiority either; L3 remains the adoptable plasticity arm and L4-LRA is not adopted. Scope: DEACQ parent, ES donor, EMA weights, cfg2 panels as run; no retention claim beyond DE donor-language PER.",
    "reviews/20261227_prep/stage0/plast_screen.json", [], [], [])
add("S74-05", "Residual-content screen in free-run domain FAILS preregistered G1 (2026-12-27 night, FREECAP27; reviews/20261227_prep/stage0/residual_freecap27.json)",
    "measurement", "MEDIUM", "entries",
    "Heads trained on backbone states fed with the model's own generated latents (FREECAP27/pt, oracle_v1 labels, bootstrap 1000): best plan arm EOS-tap ridge elapsed-matched AUC 0.835 equals the raw EOS-logit baseline exactly (margin 0.0 < 0.15 required), lo95 0.724 < 0.75, active-contrast AUC 0.746 < 0.80 (margin -0.016 vs baseline 0.762). L20 ridge 0.810 matched, below EOS logit; Z ceiling 0.704; clock matched 0.500 by construction.",
    "CONFIRMED", [],
    "Completion information in free-running states is carried by the existing EOS tap itself; no separate residual-content readout lifts over it. This closes E1 arm (a) as a serving-monitor route in preregistered form; it does not falsify supervised progress induction (Level-II-family questions stay separate). G2b TF-carried diagnostic not run.",
    "reviews/20261227_prep/stage0/residual_freecap27.json", [], [], [])
add("S74-06", "Gate1 Tamil-retention GEN blocked by eval contract; interp wrapper INCONCLUSIVE on complete artifacts (2026-12-27 night; reviews/20261227_night2/NIGHT2_RECEIPT.md)",
    "entry design", "MEDIUM", "entries",
    "SA-E1-DGX-TAMIL1G1-AR500-GEN FAILED rc2: results.json CONTRACT_VIOLATION, training_source_identity NOT_RECORDED for SEQSTEP5A2AR-S23@500, 0 wavs; SCORE BLOCKED by dependency. No contract bypass attempted; AR retention vs parent baseline 0.2648 remains unmeasured. Separately the four PLAST-L4I GEN entries completed (rc0, COMPLETE, 100 wavs each) but the queue wrapper marked them INCONCLUSIVE, blocking SCORE; stages were recovered by retrying only the scoring stage with correct {run_dir} substitution (all rc0), preserving producer artifacts unchanged.",
    "CONFIRMED", [],
    "UPDATE same night (supersedes the BLOCKED-on-identity reading): checkpoint identity WAS recorded (config.sources hashes in both checkpoints); violations were eval-bundle encoder mismatches — parent A2AR@500 trained with upbn/encoder e01aa348 (bundle e58f996…) vs the b43db463 bundle initially queued, and donor TAMIL1@500 trained with 0c97d8cf (bundle b43db463…) vs e58 in R3. With the matching bundle (both env UPB_EVAL_UPBN_REV and positional run.sh rev — R1 failed because the positional b43db463 overrode the env), parent-side R2 COMPLETED all contract checks PASS: AR PER 0.2798 (n=60, hit_max 0.017, valid). A second clone defect (silent checkpoint-substitution failure measuring the parent instead of the donor) was caught via checkpoint identity fields; donor+FS0 sides re-queued as R4 on b43db463. R4 (donor TAMIL1@500 + FS0 on b43db463, both slots) COMPLETED all contract checks PASS (60 wavs each). Final R-AR verdict in preregistered conjunctive form: median paired ΔPER (donor−parent, n=60) 0.0000 ≤+.010 PASS leg; aggregate Δ +0.0033 (0.2832 vs parent 0.2798) > 0 FAIL leg; FS0 sanity median −0.0125, aggregate −0.0097 (pool/continuation alone does not explain damage). Retention NOT claimed PASS; no material AR degradation detectable at this n; TAMIL1 remains research-only. Wrapper/producer status-taxonomy mismatch family = S74-03; worker redeploy still owed.",
    "reviews/20261227_night2/NIGHT2_RECEIPT.md", [], [], [])
add("S74-07", "KAVEL-V1: labial ejective acquired at ≤500 steps; velar ejective unestablished (2026-12-27 night; reviews/20261227_night2/)",
    "measurement", "MEDIUM", "entries",
    "Georgian panel (79 aligned items, coverage 0.658), parent FS0 EJ lab rates 0.333/0.292/0.396 (seeds 11/23/47) → D500 0.625/0.938/0.833 → D1000 0.833/0.812/0.750; paired bootstrap labial EJ deltas +0.29..+0.65 with CIs excluding 0 (Manski@1.0 excludes 0 only seed 23, both doses). Velar EJ: n=17 paired tokens, deltas ≈0 with CIs including 0 at D1000 and negative point estimates on 2/3 seeds at D500; Manski includes 0 throughout. Overall lab+vel verdict: D500 1/3 PASS, D1000 3/3 PASS. ASP false-alarm does not rise with dose; VOI ≈0 throughout.",
    "CONFIRMED", [],
    "Claim scope: ejective trait acquired on labial hosts within 500 steps from a parent that already realizes ejectives partially (FS0 lab 0.29-0.40) — this is trait strengthening/acquisition on observed hosts, NOT zero-shot composition to velar hosts and NOT full Georgian acquisition. Velar claim requires an enlarged velar cell. No retention claim from this panel. UPDATE same night: combined v1+v2 panel (219 sentences; v2 addendum exhausted the remaining 99 velar-EJ donor sentences, panel sha256 5e1d4cc6…) gives paired vel/EJ n=34: labial deltas +0.49/+0.51/+0.37 (CI exclude 0 all seeds; Manski@1.0 still includes 0), velar deltas +0.09/+0.15/−0.06 (CI and Manski include 0) — velar ejective remains unestablished at doubled n; overall lab+vel verdict FAIL/PASS/FAIL.",
    "reviews/20261227_night2/NIGHT2_RECEIPT.md", [], [], [])
add("S74-08", "Residual G2b TF→free carried diagnostic FAILS (2026-12-28 night; reviews/20261227_night2/staging-stage0/out/residual_freecap27_g2b.json)",
    "measurement", "MEDIUM", "entries",
    "EOS-tap ridge trained on teacher-forced captures (D3A3000/ptbase) and carried to free-running FREECAP27 states: elapsed-matched AUC 0.639 (lo95 0.486) < 0.75 gate, vs 0.835 for the same arm trained in-domain (S74-05) and panel baseline eos_logit_raw 0.835. 50 train items excluded for overlap per screen protocol; bootstrap 1000.",
    "CONFIRMED", [],
    "Diagnostic only (screen's own scope label): teacher-forced readouts do not transfer to free-running deployment states — the TF/free domain shift is large enough to void TF-calibrated completion monitors. Consistent with S74-05: any future progress readout must be trained/calibrated on free-running-distribution states with deployment-domain labels.",
    "reviews/20261227_night2/staging-stage0/out/residual_freecap27_g2b.json", [], [], [])
add("S74-09", "Amharic velar-ejective inventory claim corrected (2026-12-28 Mac audit; reviews/20261228_acquisition/SHORTLIST2.md §0.1)",
    "entry design", "LOW", "entries",
    "Inherited claim 'Amharic has no velar ejective' is refuted as stated: the repo census counted only ጠ/ጸ/ፀ/ጰ series and never the ቀ-series; documented Amharic inventory lists kʼ/kʷʼ (ቀ rows) and DONOR_ATLAS Mixed23 labels carry am kʼ (3,154). qʼ absence stands. Snapwre velar density is therefore UNKNOWN pending a ቀ-inclusive recount; series values require authority freeze (fidel ambiguities unresolved). Georgian train-split velar supply is exhausted (v1 120 + v2 99 sentences); dev/test remainder and Common Voice ka are the remaining velar supplies (counts/pins NOT verified this window).",
    "CONFIRMED", [],
    "Any Amharic/Georgian velar design must recount with the ቀ series included and freeze series values from a linguistic authority before panel construction. No acquisition claim changes; this corrects the candidate-selection premise only.",
    "reviews/20261228_acquisition/SHORTLIST2.md", [], [], [])
add("S74-10", "EOS failure taxonomy on 96-row pack + causal terminal-silence mitigation bound (2026-12-28 Mac forensics; reviews/20261228_forensics/)",
    "measurement", "MEDIUM", "entries",
    "Primary taxonomy (n=96, STIT speech_bounds pin-identical, rules frozen in code): complete_natural 74 (77.1%), complete_excess_terminal_silence 19 (19.8%), unmeasurable 1, repetition_babble_suspected 1, internal_omission_suspected 1 (low confidence); premature_stop/terminal_omission/frame_cap = 0 under stated evidence rules (duration alone never triggers premature). Excess concentrated en/sw/yo/xh (50% each). Offline mitigation simulation ( waveforms unmodified): oracle speech-bounds stop saves 85.2 s total (54.0 s on excess rows); causal gate (hangover 0.64 s + completion requirement + backstop) saves 52.2/28.2 s with 2 false cuts vs 6 without completion evidence; naive −35 dB trim saves 59.3 s but false-cuts 3 quiet endings and is non-causal. Completeness confidence medium 71/low 17/none 8 (ASR uncalibrated panel-wide).",
    "CONFIRMED", [],
    "Scope: D3b@3000 gallery population only; omission zeros are no-evidence-under-rules, not proof of absence; energy estimates are not calibrated VAD. PROVISIONAL pending independent review of the taxonomy code (author=measurer). The quantified bound motivates the factorised completion×acoustic-end experiment (Neon #5) and a serving-side causal gate baseline; silence mitigation never repairs missing content and raw evaluation audio stays unmodified.",
    "reviews/20261228_forensics/FORENSICS.md", [], [], [])
add("S74-11", "Terminal-silence gate v2 false-cut analysis: 4336 energy-only impossibility bound + proxy85 non-servable (2026-12-28 Mac forensics2; reviews/20261228_eos2/forensics/)",
    "measurement", "MEDIUM", "entries",
    "The two run-1 false cuts are different mechanisms: fr__5232_2432_000076_altB is a genuine content loss (0.92 s clause pause tripped the 0.64 s hangover, cutting 2.36 s resumed speech); fr__4336_3731_000004 stops inside a 17.52 s pause and is proved unavoidable by any energy-only causal hangover (<=17.52 s fires in the pause, longer saves 0 panel-wide) — its burst label (content vs repeated-tail babble) is unresolved without listening. Revised gate v2 (pause-adaptive hangover, dual-threshold allowance, completion-conditional backstop; parameters fixed a priori, focal-2 design-visible disclosed): avoids 5232 under proxy, cannot avoid 4336; check-94 0 false cuts preserved (not improved). v2_energy1 (no completion signal) recovers 46.14 s legit = v2_ideal bound, vs v2_proxy85 19.58 s (63.2% of v1-proxy legit; 23.0% of oracle) — proxy85 is reference-span-based and does not exist at serving. Neon round-2 (coordinator-verified in source): serving DROP as specified pending human/ASR audit of 4336, a servable causal completion signal, tier-2 dead-air ceiling (5-6 s), and an external first-long-pause panel; gate remains diagnostic comparator only, backbone gates score un-gated raw EOS.",
    "CONFIRMED", [],
    "Scope: same 96-row D3b gallery panel; within-panel split; no human listening; synthetic controls are level sequences not audio. The impossibility argument generalises beyond the panel; retention numbers do not. Amends S74-10 operating point without altering its taxonomy.",
    "reviews/20261228_eos2/forensics/FORENSICS2.md", [], [], [])
add("S74-12", "KA-VEL2 velar panel sizing correction + Amharic Q-series census gap (2026-12-28 Mac acquisition prep2; reviews/20261228_eos2/acquisition/)",
    "measurement", "MEDIUM", "entries",
    "Executed locally on the v2 panel: 99 sentences yield k_any=177 tokens but only 30 primary-context tokens in 18 rows, hence the 34 paired tokens / 20 clusters behind the unestablished velar result. Power for the preregistered gate (delta>=+0.30, CI-lo>=+0.20) at planning delta=0.35 requires >=150 paired primary tokens AND >=100 clusters; the SHORTLIST2 120-sentence unenriched target is therefore refuted — sentence count follows an enriched primary-context census with used-id subtraction and q'-exclusion accounting. Amharic: the prior census never counted the Q/QW fidel series (and missed CH tS' entirely); the local draft route maps Q->q while a documented web source maps the same fidel to /k'/, so no velar-ejective count can be stated until series values freeze (ambiguities A1-A8 listed with sources needed; orders 1/6 already arbitrated). Route-free codepoint-series counting (per series x order x split, order-8 separate, two-build SHA) is specified for the LAN census (CPU-only, 0 GPU-h).",
    "CONFIRMED", [],
    "Scope: counts executed on local v2 panel artifacts; VE1 remainder / VE2 (Common Voice ka) pin, yield and channel tiers NOT verified this window; enriched KA-VEL2 yield unknown until census. No acquisition or capability claim changes; this corrects panel sizing and the Amharic census premise (extends S74-09).",
    "reviews/20261228_eos2/acquisition/ACQUISITION_PREP2.md", [], [], [])
add("S74-13", "Arabic diagnostics-pack provenance gaps + REF/GEN timing divergence measured (2026-12-28 Mac audit; reviews/20261228_cont/arabic/)",
    "measurement", "MEDIUM", "entries",
    "All 10 ar rows of the Dec-27 diagnostics pack carry null per-row checkpoint_label/frontend_id/ipa_route/expected_ipa (route_not_recorded, non-authoritative); D3b@3000-R1 identity holds only via the pack identity field (SEQSTEP5D3BAR-S23R1). Four alt rows carry prompt_ipa byte-identical to the base variant while prompt_text differs (stale metadata, acoustic effect inconclusive); ar has no frontend code/table/receipt in upbn/ or experiments/ and appears in neither the historical-eSpeak nor MIT lists. Executed acoustics (energy proxies + pyin, deterministic rerun SHA-identical): GEN span < REF in 9/10 rows (median ratio 0.662), articulation proxy higher in 10/10, pauses present in REF 9/10 vs GEN 1/10; manifest PER 0.40-0.63 is NOT_VALIDATED_NO_FLOOR with no REF floor. Only 6 unique texts / 4 emphatic tokens / 1 seed: segmental pronunciation fidelity is UNVERIFIED (no listening this window).",
    "CONFIRMED", [],
    "Scope: diagnostics pack only (10 ar rows, raw audio); proxies are not calibrated VAD/ASR; no perceptual claim. LAN arms A/B(/C/D) gated on worker Sec.d checks + powered >=30-text panel + independent evaluator (ARABIC_DIAG errata post-Neon round-3).",
    "reviews/20261228_cont/arabic/ARABIC_DIAG.md", [], [], [])
add("S74-14", "IT REF->GEN compression on diagnostics pack + prompt rate-transfer absence recomputed (2026-12-28 Mac audit; reviews/20261228_cont/expressive/)",
    "measurement", "MEDIUM", "entries",
    "On the 2 IT rows (pvHi/pvLo variants of one text): GEN span compresses to 0.59/0.61x REF, word-rate proxy rises 1.98->3.38/3.25 w/s, total pause time roughly halves, pitch RANGE compresses (9.9 -> 7.2/5.7 semitones) while RMS dynamics are near-preserved (35.2 -> 34.8/33.5 dB); no emotion is inferred from F0. Both generations converge to ~3.3 w/s despite prompt register tracking in direction (prompt +2.20 st -> GEN +3.75 st, n=1 pair). Stored prompt-transfer correlations reproduce exactly at n=12 rows (F0 register r=0.8225, rate r=-0.19) but those are 7 unique texts/speakers with duplicated references; recomputed rate transfer is again absent (r=-0.29). A pyin octave-error artefact on Arabic prompts (scope value 0.12) is recorded as instrument failure, with YIN corroborating all 12 stored prompt F0 medians (<=4 Hz); it is not a refutation of F0-register transfer.",
    "CONFIRMED", [],
    "Scope: 2 IT texts in the diagnostics pack, energy/word-count proxies, no listening, prompt speaker unverified. Supports only hypothesis-generation for a shared temporal-encoding deficit; corpus rate/trim prior, universal punctuation stripping and prompt rate remain rival explanations (EXPRESSIVE2 Sec.c cells required).",
    "reviews/20261228_cont/expressive/EXPRESSIVE2.md", [], [], [])
add("S74-15", "eosfix v1 defects found by Neon round-3 and corrected pre-LAN (2026-12-28 Mac implementation; reviews/20261228_cont/eosfix/)",
    "entry design", "MEDIUM", "entries",
    "Coordinator-verified in source before adoption: deterministic_group_split nominated utterances then expanded by speaker (birthday-paradox collapse empties train); joint_aux_loss averaged its A-aux term over all frames while factorised_loss masks to C==1 (supervision-density confound in the label-matched control); cursor summaries lacked w*||v|| region masses and accepted 3D inputs silently under CFG; causal A fired on leading silence and strict sequential C crediting stalled silently on a single dropped phoneme. All corrected in code (speaker-first splits + text_id disjointness, a_aux_mask=c1 default, vw region masses + assume_row0 attestation, seen-speech A gate + deletion fail-closed C with explicit allow_skips) with regression tests: 30 passed on the dev Mac (24 pre-fix + 6 new).",
    "PATCHED", [],
    "Scope: pure-numpy CPU contracts only. Torch port, GPU/KV behaviour, threshold calibration and S0 parity numbers are NOT verified; eosfix stays PROVISIONAL until the LAN Stage-0/1 gates run on the deployed tree. PATCHED is not VERIFIED (AGENTS Rule 6).",
    "reviews/20261228_cont/eosfix/EOSFIX.md", [], [], [])
add("S74-16", "Pocket-TTS upstream audit re-verified (2026-12-28 night; reviews/20261229_night/upstream/)",
    "measurement", "MEDIUM", "entries",
    "All eight historically cited numbers are merged PRs verified from PR pages/patches this pass: #244 trainer debut (trail-trim born here), #309 bucketing (padding only), #311 robustness (prompt trim 0.5 s + final-period dropout 0.3, period only), #319 min-6 (public path only), #334 end_on_pause (80 ms), #353 Dora re-aligned student (weights only), #394/#397 loader end-guards (18/36->35/36 via #393/#398). Seven corrections to the Dec-17 audit recorded. Largest divergences: D1 UPB-native trains whole files vs upstream targets ending at last-word+0.2 s (SEQTRIM prevention SUPPORTED caps 5->0 3 seeds in a 69-97% trail regime; cure dose INCONCLUSIVE, replay-only -1.62% shift with adverse PT-premature point estimate); D3 serving EOS fires on CFG-guided z UPB never trains (cfg1->2 caps 54/100->1/100 measured; logit_null=-13.19 implied by 2*cond-guided, null-cancellation in silence a live hypothesis). Fine-tuners report the same family (#347, #393, Farsi v1->v2).",
    "CONFIRMED", [],
    "Scope: Mac/web audit; vendored worker tree (9c26eb08, ~/upb-remote-evacuation-20261129/upb-pocket-tts) NOT rechecked locally, exact commands in audit Sec.8; HF full discussions not exhausted. D1 dose-form continuation KILLED per Neon XHigh Q4 (reopen conditions in PLAN 13.44).",
    "reviews/20261229_night/upstream/UPSTREAM_AUDIT.md", [], [], [])
add("S74-17", "Permanent EOS battery frozen-parent baselines measured (2026-12-28 night; reviews/20261229_night/stage0/)",
    "measurement", "HIGH", "entries",
    "Preserve panel (94 items x seeds 11+29 = 188 gens/arm, bundle e58f996, clone_guard-verified entries): D3b@3000-R1 EMA cap 4.79%, STIT trail p50 0.84 s p90 6.48 s p95 13.32 max 17.12, >2 s 20.7% >5 s 11.7% >10 s 5.3%; D3A3000 raw cap 7.45%, p50 0.90 p90 7.48, >5 s 14.4%. Evaluator cap_rate identical; empty 0 both arms. yo catastrophic on both (cap 33-42%, trail p50 ~6-7 s); it clean (p50 0.20 s, >2 s 0%). Seed-discordant cap pairs 8/94 (EMA) and 12/94 (raw).",
    "CONFIRMED", [],
    "Scope: preserve/test8 panel only (self-prompt rows), 2 seeds, energy-based STIT trail (not recogniser-verified completion); pause/quiet-coda adversarial slices still owed before promotion gates; D3A3000-EMA canonical baseline queued PENDING at receipt. Zero empties is a finite-panel observation.",
    "reviews/20261229_night/stage0/BATTERY_BASELINE.md", [], [], [])
add("S74-18", "R1(ii) strict-coverage recomputation limits NEG-06 for PT (2026-12-28 night; reviews/20261229_night/negatives/)",
    "measurement", "MEDIUM", "entries",
    "Executed 0-GPU-h recomputation over existing oracle spans (counter/controls fail-closed): control gates pass (PT complete strict-complete k=2 0.9125, AR 0.9571). Premature-band strict-incomplete: PT k=2 4/18=0.222 [Wilson95 0.090-0.452] vs control 0.088 (+13.5pp); PT k=4 0.722 vs control 0.588 (same +13.5pp excess, overlapping intervals). AR: k=2 0.033 vs 0.043, k=4 0.333 vs 0.343 (no excess any k). Zero abstentions. Majority-truncation reopen rule (>=50% at k=2) not met on either panel.",
    "CONFIRMED", [],
    "Scope/correction: NEG-06 zero-premature-headroom downgraded VALID WITH LIMITED SCOPE for PT (consistent inconclusive +13.5pp excess, n=18; ~4 excess items/100-panel at k=2) and intact for AR. R1(i) Part-A trigger NOT executed (owed). Inherited recogniser calibration limits apply (spans not recomputed).",
    "reviews/20261229_night/negatives/R1_RECEIPT.md", [], [], [])
add("S74-19", "Arabic sec.d worker checks resolve prompt_IPA role and drop Arm C provisionally (2026-12-28 night; reviews/20261229_night/arabic/)",
    "measurement", "MEDIUM", "entries",
    "Pinned serving bundle (eval_0e369e6..._upbn_e58f996) reads prompt_ipa exactly once as a skip-guard (prompt_ipa==ipa -> prompt_shares_target_text); voice conditioning is voice_latents(prompt_audio) only, so stale prompt_ipa (S74-13) has no acoustic pathway (false-negative guard defeat remains a serving-hygiene hazard). Staged ar train file (10,074 rows) contains ZERO stress marks -> Arm C (explicit stress) dropped per round-3 gate; IPA convention carries length/gemination/emphatics in training. Diag ids: 24039826+24052986 in staged heldout (193 rows), 25190608/28272318/32907365/19532641 in neither staged train nor heldout.",
    "CONFIRMED", [],
    "Scope: ar_train_full_written.jsonl checked, NOT ar_donor/R1.jsonl byte-identity, and trainer ipa-vs-ipa_g2p field selection unverified - Arm C drop is PROVISIONAL until those CPU checks close. Sec.d.4 zipa REF floor NOT run. No perceptual claim.",
    "reviews/20261229_night/arabic/SEC_D_RECEIPT.md", [], [], [])
add("S74-20", "Amharic census executed and KA-VEL2 staged supply exhausted (2026-12-28 night; reviews/20261229_night/acquisition/)",
    "measurement", "MEDIUM", "entries",
    "Amharic census two-build byte-identical on snapwre snapshot 4861d64 (36 parquet = 28 train+4 test+4 validation; inherited expectation 32 noted): 16,866 rows / 493 speakers exact; arbitrated o1+o6 CH 3,187 tokens / 2,896 rows (gate >=200 tok/>=30 spk passes), Q 18,355 tokens (value UNFROZEN A1), QW 1 token (no supply); inherited order-1 counts TH 12,368 / TZ 844 / TS 2,597 / PH 4 reproduced exactly; pool sha256 4b03b4f6. KA-VEL2 census (ka_readout PRIMARY rule; anchor reproduces prep2 99/177/30/18 exactly): donor ka_donor.jsonl 461 rows, all 219 k' rows already used (KAVEL v1 120 + v2 99), remaining supply 242 rows with 0 k' tokens -> 0/150 primary tokens, 0/100 clusters.",
    "CONFIRMED", [],
    "Scope: KA-VEL2 BLOCKED-supply on dgx1 (FLEURS ka_ge absent from cache, CV-ka absent; donor provenance receipted CC-BY-4.0 in ka_donor.receipt.json) until download+rebuild. Amharic census passes counts only; A1 freeze still blocks AM-EJ1 (DESIGN-ONLY). Census JSONs on worker staging-night28 (am sha f260b428).",
    "reviews/20261229_night/acquisition/ka_census.py", [], [], [])
add("S74-21", "S0 free-run attention arming defect found and fixed; 3-way output parity PASS (2026-12-28 night; reviews/20261229_night/stage0/)",
    "entry design", "HIGH", "entries",
    "Armed free-capture entry (SA-N28-S0PAR-E1ARMED) PASSed with attn_calls_total=0: in free_capture mode vl_wrap returned before the TF attn arm/flush code, a silent no-op capture while the receipt reported attn=true. Fixed (per-item arm/flush mirroring probe logic + fail-closed zero-call checks; deployed sha256 04ce93d7 then 158d897c after GQA proxy fix). Fixed-code smoke (3 items): 8,986 real attn calls captured, outputs 3/3 bit-identical vs disarmed (wav sha + EOS traces + stops). Uninstalled baseline (EPLAIN3, plain pinned evaluator): 100/100 bit-identical vs disarmed taps capture. Gates (i) and (ii) PASS on outputs for tested configurations. Synthetic gate-(iii) core PASS (6/6 torch CPU tests: captured rows equal manual softmax recompute across decode/prefill/mask/GQA shapes, forward bit-identical); the test exposed a real proxy GQA-expansion bug (serving shapes matched-head, captures unaffected).",
    "PATCHED", [],
    "Scope: in-situ gate (iii) ((w@v) vs real layer output, 24 layers, serving shapes) still owed, as is the full-panel armed re-run with final code; cursor summaries PROVISIONAL until then. PATCHED not VERIFIED. Entry-construction failures tonight (quoting, {{ }} interpolation escapes, --languages kab default, stale-results stub skip) preserved as FAILED evidence with corrected v3 entries PASS.",
    "reviews/20261229_night/stage0/S0_RECEIPT.md", [], [], [])
add("S74-22", "E-B end_on_pause prompt-tail trim is a valid negative on the battery panel (2026-12-28 night)",
    "measurement", "MEDIUM", "entries",
    "Paired A/B (94 items seed11, D3BAR-EMA): prompts trimmed to STIT speech_end+0.08 s (94/94) vs identical battery control. Terminal-silence diff median 0.0 s mean -0.04 s; 86/94 ties, 3 improved, 5 worsened; tails identical (>2 s 20 vs 20, >5 s 9 vs 10, caps 1 vs 1); per-language medians all 0.0.",
    "CONFIRMED", [],
    "Scope: VALID NEGATIVE for prompt-tail trim form on self-split battery prompts (little tail silence exists to remove; upstream #334 targets fixed-5s prompt cuts, a different prompt policy not present here). Single seed, D3BAR parent. Serving mitigation by prompt trimming not adopted.",
    "reviews/20261229_night/stage0/EB_RECEIPT.md", [], [], [])
add("S74-23", "Arabic powered-panel GEN matches REF on recogniser-measurable classes; emphatics unevaluable (2026-12-28 night)",
    "measurement", "MEDIUM", "entries",
    "32 heldout rows with pool IPA (ar_g2p_v2; emphatic 12/pharyngeal 17/uvular 6/long-vowel strata), D3BAR-EMA seed11: caps 0/32, terminal trail p50 0.16 s p90 0.20 s, no duration outliers. XLSR-espeak CTC greedy scoring both sides (fail-closed evaluability): only 8/32 rows measurable (24 unevaluable on joint units s-emphatic/m-long/s-long absent from vocab); pharyngeal recall GEN 4/6 = REF 4/6; uvular GEN 4/6 vs REF 6/6 (tiny n); emphatic and long-vowel classes UNEVALUABLE on GEN and REF (zipa likewise emits no emphatic tokens on diag pack). Diag used_ipa byte-identical to pool IPA where checkable (24052986), so serving and training conventions agree on these texts.",
    "CONFIRMED", [],
    "Scope: powered readout is acoustic+measurable-class only; emphatic fidelity UNMEASURED by recogniser (owner listening on ARZH pack is the evaluator of record). No A-vs-B frontend contrast executed (identical inputs); Arm D gated on a larger measured realization deficit. Perceptual accent claims UNVERIFIED.",
    "reviews/20261229_night/arabic/AR_RECEIPT.md", [], [], [])

add("S74-24", "M0 pilot: guided-EOS supervision (D3) does not improve terminal silence at 500 steps (2026-12-28 night)",
    "measurement", "HIGH", "trainer",
    "Matched 500-step continuations of D3A3000 (EMA) under the D3A recipe: C0 (eos_weight 0.1), C2 (eos_weight 0.2 scale tie-breaker), D3 (eos_weight 0, guided_eos_weight 0.1 at cfg 2.0 on out_eos(z_guided), Neon-reviewed implementation). Permanent battery (preserve panel, 188 gens/arm, paired): trail>2s D3-C0 +2.13pp (95% bootstrap CI [0.00,+4.79]pp), trail>5s +2.13pp (CI includes 0), capped +2.13pp (C0 10, C2 13, D3 14); D3-C2 all endpoints within CI of 0. Medians: C0 0.52s, C2 0.56s, D3 0.48s (p90 6.26/7.02/7.20s). eos_null telemetry flat (no null-branch drift in 500 steps).",
    "CONFIRMED", [],
    "Scope: NEGATIVE for the tested form only (500-step teacher-forced guided supervision at weight 0.1/cfg 2 from an already-converged parent whose dev EOS BCE is ~0.005; dose may be far below the regime where the formulation matters). Plain EOS weight 0.2 matches D3 everywhere: the guided formulation is unnecessary at this dose. Pre-registered next mechanism is on-manifold (free-running) supervision (M1), not more weight tuning. ASR probe scoring executed on all three arms but yields no calibrated cells on the preserve panel (guardrail ASR component UNMEASURED); dur_ratio<0.6 proxy shows no premature-stop signal (D3-C0 -1.06pp).",
    "reviews/20261229_night/stage0/PILOT_RECEIPT.md", [], [], [])

add("S74-25", "Track A RMS-activity controller frontier: boundedness and content safety cannot both be met by decoded-RMS activity alone (2026-12-29)",
    "measurement", "HIGH", "measurement",
    "CTRL94 paired in-loop validation (94 items x seeds 11/29, D3A3000-EMA, 188 gens/arm): native trail>2s 12.77%, >5s 6.38%, p95 6.02s. v1 (winsorized causal-p90 activity, hangover 12f): served >2s 0.0%, p95 1.04s, activity-cuts 8/188, CTC-adjudicated content cuts 2/188 (it10446 long internal pause; it12428 final word). ONF (hangover 25f + EOS veto -8): served >2s 6.91%, >5s 0.0%, p95 2.08s, cuts 5/188 = 1 confirmed content (it12428) + 1 ambiguous (sw29791174) + 3 babble tails. FAILED_BOUNDED accounted in both arms (v1: 1, ONF: 2).",
    "CONFIRMED", [],
    "Scope: MEASURED frontier on battery94/D3A3000-EMA only; decoded-RMS activity is the binding constraint (quiet babble vs quiet speech inseparable). Neither config meets the joint bar (trail>2s ~0 AND p95<0.8s AND cuts <=~0.5%). Torture battery v1 (308 items x seeds 11/29, 616 gens) then adjudicated: served trail>2s 0/616 in all 12 languages (item-level upper bound ~0.97%), served p95 1.04s, adjudicated content cuts 11/616 (1.79%) — gates (1) PASS, (2)/(3) FAIL, v1 controller NOT adopted as release fail-safe. Controller remains fork-only (no serving integration). Torture panel v1 prompt repair (102 rows) and fast-fail R2 requeue recorded in the receipt.",
    "reviews/20261229_night/stage0/TRACKA_RECEIPT.md", [], [], [])

add("S74-26", "Standalone keeper expiry defect: 8h worker lifetime left a PENDING queue idle; liveness/heartbeat/renewal fix deployed (2026-12-29)",
    "entry design", "HIGH", "queue / ops",
    "2026-12-28 night: the queue worker's 8-hour session expired while PENDING entries remained; the GPU sat idle ~30 min (owner-spotted). standalone/keeper.py extended with classify_liveness (heartbeat fields written by queue_worker.py), --check HEALTHY/ATTENTION verdicts, and safe renewal (restart only when pending work exists and no live worker holds the lock; single-worker exclusion). Deployed hash-verified on dgx1; keeper cron log shows healthy rounds every 10 min; 16 liveness tests pass on dgx1 Linux (79+55 Mac).",
    "PATCHED", [],
    "Scope: PATCHED not VERIFIED — live renewal after an actual expiry is still unobserved (worker restarted manually 2026-12-29 ~05:06Z, expires ~13:06Z; cron renewal path must be observed once with PENDING work present). A PENDING queue with no live worker must never again read as healthy progress.",
    "standalone/keeper.py", [], [], [])

add("S74-28", "C2 progress-head shootout negative at 500 steps: TF fit does not move free-running tails (2026-12-29)",
    "measurement", "HIGH", "trainer",
    "Matched 500-step arms from D3A3000-EMA on labeled D1-clean pools (A0 plain vs A1 joint progress+ending heads on z_cond, weights 1.0/1.0, heads lr 1e-3; Neon-reviewed implementation, r11/C2PROG11 gate). A1 fits teacher-forced labels closely (progress MSE 0.0995->0.0026, ending BCE 0.691->0.0136) with flow loss +1.04% vs A0. Permanent battery (188 gens/arm, paired): trail>2s A1-A0 -1.06pp 95% CI [-4.26,+1.60], trail>5s -1.06pp [-3.19,+1.06], capped -0.53pp [-1.60,0.00] (4 vs 3), medians identical 0.34s, p90 2.48s vs 3.10s.",
    "CONFIRMED", [],
    "Scope: NEGATIVE for the tested form only (500-step TF joint supervision at frozen weights/lr from a converged parent). Pre-registered kill (ii) FIRED (primary CI includes 0); kill (iii) not fired (+1.04% < 2%); kill (i) subsequently MEASURED free-running: head MAE 0.039 vs clock 0.144 (CI excludes 0) — representation present-but-unused (no stop authority wired); AUC saturated at 1.0 for all signals. No post-hoc tuning per preregistration. Pattern matches M0/D3: TF supervision does not transfer to free-running stopping behaviour; next mechanisms per adopted ordering are M1 v2 on-manifold supervision or a preregistered head-as-controller-signal variant, each under its own falsifier.",
    "reviews/20261229_night/stage0/C2_READOUT_RECEIPT.md", [], [], [])

add("S74-27", "Gate-(iii) eager-attention clone NaN-poisoned by pocket NaN-pre-filled KV caches; fixed and decision-identical (2026-12-29)",
    "measurement", "MEDIUM", "measurement",
    "Naive explicit-softmax eager clone produced NaN from decode step 1 (EAGER2): pocket KV caches are allocated NaN-filled and masked slots carry NaN k/v, so 0*NaN poisons w@v (flash SDPA immune). Fix: nan_to_num on k/v in the clone (s0gate3_gen.py sha256 4680d23a..., deployed hash-verified). EAGER3 PASS; vs SDPA2 on 3 items stop frames identical 3/3 (125/125/22) and stop EOS agrees to 0.002, while full-trajectory maxdiff exceeds the pre-registered 1e-3 on en (eos 8.1e-2) through autoregressive amplification from bf16-quantum per-step diffs.",
    "CONFIRMED", [],
    "Scope: instrument defect found by the gate itself, fixed, evidence preserved (EAGER2 FAILED runs retained). Strict pre-registered <1e-3 full-trajectory criterion FAILS as written on en/yo-z; per-step fidelity and decision identity hold — recorded both ways, criterion not retroactively weakened. In-situ attention probe validated for per-step readout.",
    "reviews/20261229_night/stage0/TRACKA_RECEIPT.md", [], [], [])

add("S74-29", "C0-to-A0 control-arm gain is unexplained: identical-recipe control improved p90 trail 6.26s->3.10s and caps 10->4 on the CTC-filtered pool (2026-12-29)",
    "measurement", "HIGH", "trainer",
    "PILOT_RECEIPT (C0, unfiltered pool, 500-step control): trail median/p90 0.52/6.26s, capped 10/188. C2 readout (A0, progress weights 0 on the CTC-filtered D1-clean pool): p90 3.10s, capped 4/188. A0 received no progress/ending supervision, so neither the C2 loss nor TF fit explains the gain; candidate causes are D1-clean target-end trimming in the pool build, CTC-alignment subset selection, or pool composition.",
    "CONFIRMED", [],
    "Scope: numbers MEASURED from both receipts; cause UNRESOLVED. Preregistered LAN falsifier H3 (reviews/20261229_c3/LAN_PLAN.md step 5): matched trimmed-vs-untrimmed control from D3A3000-EMA; paired CIs including 0 kill the trimming attribution and redirect M1 v2 design to pool filtering. Largest overlooked lead in the C2 shootout (flagged by Helium XHigh adjudication, coordinator-verified against receipts).",
    "reviews/20261229_c3/helium/HELIUM_RECONCILIATION.md", [], [], [])

add("S74-30", "Within-item progress AUC is mathematically degenerate (saturated at 1.0); pooled cross-item PR-AUC replaces it (2026-12-29)",
    "measurement", "MEDIUM", "measurement",
    "C2 free-running readout: AUC 1.0 for head, clock, and every comparator. Cause: within one item, remaining-content fraction and elapsed-time clock are both monotone suffix functions, so rank separation is perfect by construction regardless of predictive value; only MAE discriminates (head 0.039 vs clock 0.144). Forensic audit (reviews/20261229_c3/C2_FORENSIC.md) adds: forced-CTC labels make ground-truth progress saturate by construction, so omissions/repetitions are undetectable in that metric.",
    "CONFIRMED", [],
    "Scope: measurement-practice correction. Future progress readouts report MAE and pooled cross-item PR-AUC with lag error (t_stop - t_complete), stratified by speech/pause/tail; within-item AUC is retired as evidence. Kill (i) verdict (representation present) rests on MAE only.",
    "reviews/20261229_c3/C2_FORENSIC.md", [], [], [])

add("S74-31", "C2 supervision pool hard-drops unaligned rows instead of masking them, biasing phonetic coverage (2026-12-29)",
    "entry design", "MEDIUM", "data",
    "C2 pool build retained 2541/4000 donor rows (reject_unmapped ~1.4k) and 2782/3021 replay rows; unaligned rows were excluded outright rather than admitted with progress_mask=False. Arabic audit shows the dropped mass concentrates in exactly the hard structures (emphatics, gemination, dialectal spellings) most needing supervision, and the torture battery contains zero Arabic items to catch the resulting blind spot.",
    "CONFIRMED", [],
    "Scope: CONFIRMED as built. Fix adopted for r12 pool semantics (mask-not-drop, Helium reconciliation section 5): unaligned rows stay in-pool for flow/EOS training with progress/ending loss masked. Historical C2 arms are NOT rerun for this alone; the fix rides the next preregistered mechanism (M1 v2 / H3 control).",
    "reviews/20261229_c3/ARABIC_AUDIT.md", [], [], [])

add("S74-32", "C0-to-A0 gain is a three-way pool confound (trimming x filtering x coverage) with EMA-window variance amplification; attribution requires the Stage-2 A0-L2 contrast (2026-12-29)",
    "measurement", "HIGH", "trainer",
    "Mac Stage-0a recomputation from committed batteries (188 paired): trail>2s 40->27 (-6.91pp, 95% CI [-11.70,-2.13], McNemar 17v4 p=0.007), capped 10->4, gain NOT yo-concentrated (non-yo -6.10pp CI excludes 0). Exact diff (reviews/20261229_h3/C0A0_DIFF.md): A0's pool was D1-retrimmed (1281 rows cut to speech_end+0.1s iff trail>0.25s) AND CTC-filtered pre-pool (1698 rows rejected outright, deviating from the preregistered mask-not-drop), plus unrecorded pilot replay-language flag/donor subset. UPB ramped EMA at step 500 averages ~57 steps (parent retention ~1.7e-18 vs upstream constant-0.999 0.606): all 218 replay repeats land inside that window, so delivery is high-variance even where C0/A0 share the fork.",
    "CONFIRMED", [],
    "Scope: gain MEASURED; cause UNRESOLVED. Helium-challenged LAN design (reviews/20261229_h3/helium/HELIUM_RECONCILIATION.md, LAN_PLAN step 5 revised): Stage-0 CPU preflights P1-P4+ (hard gate) -> Stage-1 gen-only probes (A0-raw volatility; parent-retention P9 recorded UNTESTED, raw-vs-EMA cannot test it) -> Stage-2 L2 first (A0-L2 = pure row-matched trimming contrast, A0 reused) -> Stage-3 one contingent arm. Credit requires >=65% of gap with McNemar + dlog1p agreeing; TOST for falsification. Happy path ~0.85 GPU-h.",
    "reviews/20261229_h3/C0A0_DIFF.md", [], [], [])

add("S74-33", "Silence-prior strong form refuted only relative to uncalibrated STIT speech_bounds ends; ordinary targets keep full tails with EOS dilution 1:~70-97 at weight 0.1 (2026-12-29)",
    "measurement", "MEDIUM", "trainer",
    "reviews/20261229_h3/SILENCE_PRIOR.md (+ analysis_c.py): D1-clean C2 pools bound trails <=0.25s by construction (acoustic-done gap mean 1.59-1.69 frames); >=81.8% of pilot attempts shared that bound, the <=18.2% tail-retained minority is BLOCKED-LAN. Batch padding refuted as silence teacher (masked). Ordinary training (UPB_TRIM_SILENCE unset -> trim_edges no-op) keeps full tails as flow targets while EOS positives run 1:~70-97 diluted x0.1 weight. STIT speech_bounds verified from source as an energy estimate ('not voice activity detection'), so D1 trimming may itself clip quiet finals within its 0.1s retained margin.",
    "CONFIRMED", [],
    "Scope: MEASURED bounds + code facts; L3 bailout mechanism remains HYPOTHESIS (median generated trail 0.34s already exceeds the <=0.25s pool median bound). EOS-aware preprocessing contract v0.1 adopted PROVISIONAL (reviews/20261229_h3/preprocess_contract.py; Neon ACCEPT WITH FIXES applied, Helium amendments test-pinned): STIT-only ends require corroboration, masked rows require quiet_final_verified, post_speech_start_frame naming, encode_rounding_policy declared. Detector calibration on worker audio LAN-pending.",
    "reviews/20261229_h3/SILENCE_PRIOR.md", [], [], [])

add("S74-34", "UPB ramped EMA is delivery-only with parent retention 1.7e-18 at 500-step forks; no paired RAW/EMA retention evidence exists; EMA does not explain late degradation (2026-12-29)",
    "measurement", "HIGH", "trainer",
    "Kernel derivation (reviews/20261229_ema/ema_diagnostics.py, 51 tests, closed form + product agree): fresh-fork parent contribution at 500 steps = 1.669e-18 (ESS 106, mean age ~50, 90% mass in last ~115 steps) vs fixed-0.999 parent 0.6064; true resume from step 3000 keeps 0.2504. Ramp (1+s)/(10+s) born with EMA in 0e369e68, never changed; Mixed-era delivery was raw. Shadow never feeds training in acquire3 (delivery-only via next fork's --parent-weights); C2 progress heads sit outside EMA (raw-only). Only clean paired RAW/EMA readout (D3A3000@3000, n=188): trail>2s -6.38pp CI excludes 0 but seed-11-only, caps CI includes 0; no paired retention/phonetic RAW-EMA evidence anywhere; seed noise floors large (caps flip 8-12/94 across gen seeds).",
    "CONFIRMED", [],
    "Scope: Helium-adjudicated verdicts (reviews/20261229_ema/EMA_RECONCILIATION.md): H-a early trough untestable-as-stated/implausible-as-lag (ramp mean-age 10-25 steps at N=100-250); H-b late degradation IMPLAUSIBLE (RAW@4k worse than EMA@4k in every transcribed cell; ramp resets prevent cross-fork ghosting); H-c EOS instability PLAUSIBLE only as secondary variance modifier; H-d simultaneous-gain via parent interpolation IMPLAUSIBLE (retention-dilution tradeoff). Cheapest decisive step: gen-only reads of existing French/PV/N2 RAW checkpoints (LAN_PLAN 5b E-hist) before any EMA arm; multi-decay shadow test deferred to a calibrated r12 fork (E3). No trainer policy changed.",
    "reviews/20261229_ema/EMA_HISTORY.md", [], [], [])

add("S74-35", "EOS-by-construction round: velocity-ODE/Kalman (H-v0) and queue-backbone migration (I-v1) withdrawn after Neon challenge; adopted M-R2 = C3-R_cap+ Tier-1 + decoupled G-50Hz-v2 Tier-2 (2026-12-29)",
    "measurement", "HIGH", "trainer",
    "Helium round-1 ranked H-v0 (content-velocity ODE + post-sample verifier) first; Neon XHigh verified fatal defects (zero-inflated spike target vs Gaussian NLL, m_t* unconstructible from consumed_counts, missing P_t propagation, monotone ratchet, fail-open H_tail, zero added exit capability vs G alone) and Helium withdrew H-v0 and I-v1 in revision round 2 (reviews/20261229_arch/). Converged minimal candidate M-R2: capped-remaining-phones label (constant 1/12 end-resolution) + fraction head for divergence (r_cap alone blind before last 12 phones) + dual-regime hangover + babble guard NOT conditioned on the ending head (ending positives are post-speech silence only: build_c2_pool acoustic_done) + out_eos removed from stop path (z_cond swap uncalibrated: cond never crossed in 2/18 factorial items). Coordinator DP prototype measured a further defect in G as drafted: CTC lattice phone-skip is FREE (zero-duration), making clean omissions invisible to LLR and Forward posterior alike; priced via kappa_skip minimum-duration prior in all tracks.",
    "CONFIRMED", [],
    "Scope: CPU prototypes implemented and tested this window (controller preset R, capped_remaining label, g50_dp.py known-text DP with latch/LLR-floor/OOV-wildcard; 174-test suite green). NOT verified: trained G-50Hz emissions, r_cap free-running end accuracy (<0.6 phone target), Mimi buffering lag, DP CPU latency. LAN sequence (LAN_PLAN 6b): Tier-1 frozen probe after Gate-0 (~0.3-0.5 GPU-h), Tier-2 offline falsification on refs + 616 torture waves before serving wiring (~1.5-2.5 GPU-h est.), I-0 zero-param guided-attention probe optional, I-v2 clean-room deferred to owner budget decision. No GO granted by any reviewer.",
    "reviews/20261229_arch/ARCH_RECONCILIATION.md", [], [], [])

add("S74-36", "G-50Hz DP v1 had a wrong CTC transition graph (free phone-skip, geminate merge, dilutable latch, broken shadow); v2 with backtrace latch is brute-force verified (2026-12-29)",
    "entry design", "HIGH", "trainer",
    "Helium+Neon reviews of g50_dp.py v1 (reviews/20261229_mr2/): kappa_skip charged on odd j penalized legal phone-to-phone transitions and let identical phones merge; utterance-mean LLR latch clears a single omission after >=0.54s clean speech (exact counterexample, coordinator-reproduced); shadow R1 had no back-edge and false-fired repetition on clean speech after ~26 phones; per-frame kappa_oov made long OOV phones cheaper to skip than emit; free CTC skip made clean omissions invisible to LLR and posterior (measured in prototype: delta=0.0 before pricing).",
    "PATCHED", [],
    "Scope: v2 rewrite (reviews/20261229_arch/g50_dp.py): skip arcs only into blank states, direct transitions only for distinct phones, geminate invariant, single Forward/Viterbi path measure (exact brute-force enumeration <1e-9), backtrace latch (non-OOV skips==0, OOV occupancy, per-word/window/mean floors, final-blank exit), one-time OOV entry penalty, rebuilt R1 with word back-edges, -inf fail-closed numerics, O(P) unconstrained track. Controller Tier-2 gating fixed likewise (authority pre-ingestion, failover disables Tier-2 failures, decoupled VAD counters, tail timeout, OOV bounds). 192-test suite green. PATCHED not VERIFIED: thresholds uncalibrated (LAN Stage 3), no trained emissions exist, Mimi lag unmeasured. Default inference path unchanged.",
    "reviews/20261229_mr2/MR2_RECONCILIATION.md", [], [], [])

add("S74-37", "M-R2 serving integration is opt-in and OFF-parity by construction; Neon found 11 blocking defects (native-EOS preemption, verifier lookahead, unstepped drain yield, fail-open loader) all fixed pre-commit; Helium NO-GO on feature certification (2026-12-29)",
    "entry design", "HIGH", "trainer",
    "Prep window 2026-12-29 (reviews/20261229_prep/): serving_mr2.py mirrors the bridge loop with per-frame controller steps and receipts; mr2=None delegates to the bridge unchanged (bit-exact by construction). Neon XHigh implementation review (ACCEPT WITH FIXES, B1-B11): native EOS preempted the controller unstepped (now opt-in authority), whole-chunk verifier feeding leaked future frames (now per-frame in-step), numerical Drain yielded unstepped audio (now discarded), +inf EOS classified COMPLETE_NATIVE_EOS (finiteness now first), controller loader failed open (now fail-closed, canonical module name). Helium XHigh Track-C challenge: feature-based certification of unseen phones rejected as certification (marginal features != joint identity; one-bit twins outvoted), U* requires categorical-group redesign, emphasis scoring must be post-alignment on (k,k+1) pairs; two g50_dp.py bugs found and fixed (OOV occupancy without VAD, _word_llrs off-by-one) with regression tests.",
    "PATCHED", [],
    "Scope: CPU-verified only (205-test prep suite green incl. stubs-only serving tests). NOT verified: real pocket_tts/weights/Mimi chunk parity, CUDA-graph regime, trained G emissions or r_cap accuracy, Mimi intrinsic lag, STIT pin re-check on worker. Tiny-verifier bench is feasibility-only (gru64 cheapest contextual; zero accuracy claim). Default public inference path unchanged; overnight LAN runbook appended to LAN_PLAN (F0-F8).",
    "reviews/20261229_prep/PREP_RECONCILIATION.md", [], [], [])



def _tool():
    import importlib.util
    spec = importlib.util.spec_from_file_location("audit_ledger", TOOL)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


AL_TOOL = _tool()


def main() -> int:
    commit = sys.argv[1] if len(sys.argv) > 1 else json.load(open(HERE / "AUDIT_LEDGER.json"))["final_revision"]["repo_commit"]
    ledger = {"schema": "upb-audit-ledger/1", "subject": "revision-3 acquisition trainer, its preflight, launcher, queue tools and readout tools",
              "sources": {"Luna infrastructure review v3": "LUNA_INFRA_V3_REVIEW.md", "Luna infrastructure review v3, round 2": "LUNA_INFRA_V3_REVIEW2.md", "Neon revision-4 review": "NEON_R4_REVIEW.md", "Neon fix-quality review": "NEON_FIX_QUALITY_REVIEW.md", "Neon evaluation-loader review": "../20261211_morning/NEON_V5_EVAL_REVIEW.md", "Neon checks review": "../20261211_morning/NEON_CHECKS_REVIEW.md", "Neon design review": "../20261211_gap_cycle/NEON_DESIGN_REVIEW.md", "Luna implementation review (gap cycle)": "../20261211_gap_cycle/LUNA_IMPL_REVIEW.md", "Neon final review (gap cycle)": "../20261211_gap_cycle/NEON_FINAL_REVIEW.md", "Neon revision-5 review": "NEON_R5_REVIEW.md", "Neon quick code review": "NEON_QUICK_CODE_REVIEW.md", "Neon implementation audit": "NEON_R3_IMPLEMENTATION_AUDIT.md", "Neon section-28 implementation review": "../20261216_eos28impl/NEON_RAW_IMPL_20261216.txt",
                          "Luna second review": "LUNA_SECOND_REVIEW.md", "Luna operations review": "LUNA_OPS_REVIEW.md", "Neon training review (verified R2 defect)": "../20261210_neon_training_review/RECLASSIFICATION.md",
                          "own discovery": "VERIFICATION.md, ../20261209_r9_recovery/ACQ_READOUT.md"},
              "final_revision": {"sources_digest": DIGEST, "sources_file": "v3/SOURCES.sha256", "repo_commit": commit,
                                 "repo_tree_digest": AL_TOOL.tree_digest(str(HERE.parents[1]), ["scripts/queue_worker.py", "experiments/r9", "tests"])},
              "revisions": REVISIONS, "stage_revision": STAGE_REVISION, "stages": STAGES, "stage_includes": STAGE_INCLUDES, "stage_evidence": STAGE_EVIDENCE, "evidence_by_worker": EVIDENCE_BY_WORKER, "evidence": EVIDENCE, "findings": F}
    (HERE / "AUDIT_LEDGER.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    rc = subprocess.run([sys.executable, str(TOOL), "check", str(HERE / "AUDIT_LEDGER.json")]).returncode
    subprocess.run([sys.executable, str(TOOL), "render", str(HERE / "AUDIT_LEDGER.json"), str(HERE / "AUDIT_LEDGER.md")], check=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
