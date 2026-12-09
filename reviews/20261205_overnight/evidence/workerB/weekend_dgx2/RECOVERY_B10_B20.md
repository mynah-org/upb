# B10 / B20 status: BLOCKED (missing prerequisite on worker B), recovery copy done 2026-12-05 ~01:05 UTC

Taxonomy (owner directive): TECHNICAL_FAILURE / BLOCKED / INCONCLUSIVE / FAIL are kept separate. B10 and B20 are BLOCKED
(not skipped, not scientific failures): their harnesses and data lived on worker A only. Supersedes the "B10F/B20F
INCONCLUSIVE" wording in B10_DECISION.md / B20_DECISION.md (content of those notes unchanged).

Recovery copy (CPU, bounded: 65 MB, 427 files, worker A -> worker B direct rsync --ignore-existing, read-only on A):
  ~/fable-upb-staging/recovered_workerA_20261205/  (sha256 list: ~/fable-upb-staging/recovered_workerA_20261205.SHA256SUMS)
  - B10: jobs/a9.sh, regression/short_utterance_20261202 (guidance_joint.py / guidance_joint_an.py: rules a-g, joint cfg
    schedules, prompt windows), regression/eos_refit_mixed23/fit_union_tv/head_refit.pt, regression/night/a9_guidance_joint.*
  - B20: regression/holdout_u3 (u3_realign.sh KR2/U3 recipe, u3_eval.sh, mk_u3_data.py, PREREG_U3), cross-audit/audit/neon/
    neon-experiments-fixed (train_cpe_distill.py of the recipe), jobs/kr_access.sh, jobs/cpe_realign.sh, jobs/cpe_eval*.sh,
    regression/kab_realign (access / preserve analysis), data/ta2_realign (train 4571, dev 601, train_replay_only 2300 rows;
    every audio path resolves on worker B: 0 missing), jobs/common.sh (reference copy; worker B keeps its own).
Nothing was installed over worker-B files: everything sits under the recovered_* directory.

Can they run on worker B at the weekend?
- B10: recoverable on worker B. Remaining steps (CPU, ~1 h): point guidance_joint.py at the B11 delta (it evaluates Mixed23 /
  UPB-23; the B11 table path needs the u7_gen delta loader), freeze weekend/shared/policy.jsonl (30 Tamil ta3_x + 30 legacy
  families + stress), CPU smoke and the two-key full-EOS no-op smoke; then ~50 GPU-min. Running it on worker A is equivalent
  (harness native there) if worker A has the B11 delta (it has the PX copies via its own evacuation tree: verify sha a65b2fed).
- B20: recoverable on worker B with one more artifact: a merged B11 backbone directory with MERGED_FROM.json and a
  forward-equivalence check (as worker A's checkpoints/kab1b_merged/hf_v3_kab_lora4000), plus a CPE-driven batch generator
  for the access eval (u3_eval.sh / kr_access.sh paths, worker-A runtime dirs hard-coded: dgx1 / dgx1b). ~1-2 h CPU of
  porting + 40 GPU-min training + eval. Running on worker A is the lower-risk option (recipe, generator and runtime dirs
  native there): it needs only the B11 delta and the exact-B11 data construction (data/ta2_realign is the same on both).

## B10 port assessment (2026-12-05 ~01:59 UTC, coordinator addition 1) -> stays BLOCKED
Inspected recovered_workerA_20261205/regression/short_utterance_20261202/guidance_joint.py + dualcfg.py + jobs/a9.sh.
Path / config changes alone do NOT give the B10 grid; the exact missing pieces are new driver code:
1. System: guidance_joint.py evaluates SYSTEMS = (mixed23, upb23_s1) only (generate_dual over the CPE path, or Mixed23's
   own table); B10 needs B11 (table path + the base-relative delta a65b2fed applied to tts.flow) -> new system loader.
2. EOS head: rules a-f are hard-wired to the refit-2 head through the Head wrapper (only rule g uses the original head);
   B10 needs the STOCK head (-1 / countdown 1) for every rule, with F as the six-frame floor -> new rule table and head
   wiring. HEAD1 (regression/eos_refit_mixed23/fit_l2_1e-3/head_refit.pt) is loaded unconditionally for the fit-text set
   and was not copied (only fit_union_tv exists on worker B) -> code change or an extra copy.
3. Prompt factor: the harness always uses the served prompt guard (prompt_guard.voice_latents, 10 s budget); B10 needs
   raw first 5 s vs speech window + safe gain as a paired factor -> new toggle.
4. Items: the harness builds its own onset / echo / short / sent23 sets from release packs; B10 needs the frozen
   weekend/shared/policy.jsonl (30 Tamil ta3_x + 30 legacy families + stress) -> new item loader.
5. Validation not yet possible: generate_dual vs serving parity on B11 (two-key full-EOS no-op smoke) needs pieces 1-2.
Estimate: ~100 lines of new driver + CPU smoke + GPU parity smoke (~1-1.5 h CPU, then ~50 GPU-min). Per the coordinator's
rule (new code beyond path / config -> keep BLOCKED), B10 is not queued tonight; the GPU stays unused after B30-rep
(reason recorded in RUNLOG). Weekend: write the driver on worker A where guidance_joint.py runs natively, or port with a
reviewed driver on worker B. B20 is handled on worker A (not duplicated here).
