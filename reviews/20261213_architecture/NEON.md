Confirmed: `END-OF-BUNDLE-MARKER-7Q4` is visible and the bundle was received untruncated. (In addition to the inlined bundle, I read the actual launcher, queue, keeper, broker, STIT-install, and analysis files in this checkout to verify every file-level recommendation.)

---

### 1. Remaining single points of failure (ordered by cost)

1. **Unmonitored 8-hour worker expiry (no installed keeper)** — *Cost: 1.9 GPU-h lost in the outage and recurs every 8 h unconditionally (`standalone/start_worker.sh` hard-codes `--max-runtime-s 28800`).*
   - **Smallest fix:** Reconcile the second review of [standalone/keeper.py](standalone/keeper.py), fix its fallback `--min-free-gb` default from `"100"` (line 258) to read `config/local.env` (`350`), and install a 10-minute cron job on both workers invoking `keeper.py` (with `--dry-run` for the first 24 h, then live). Do **not** blindly run `start_worker.sh` from `@reboot`; let `keeper.py` handle post-reboot starts so orphan `RUNNING` entries always halt cleanly.

2. **Coordinator-gated conditional continuation** — *Cost: 2.5 GPU-h idle on worker 2 during the outage; repeats at every multi-stage branch (R1→R2, S1→S3/S4).*
   - **Smallest fix:** Pre-queue conditional follow-on chains as `HELD`, commit a machine-readable rule file (`upb-branch-rule/1`, section 2 below), and run a deterministic worker-side evaluator `standalone/decide_branch.py` after the upstream readout finishes to release the matching `HELD` branch via `qrelease.py` (or leave it `HELD` on any ambiguity/control failure).

3. **Worker 1 as sole scoring, collection, and table-storage host (plus ad-hoc tmux scripts and a fail-open peer read in `budget.py`)** — *Cost: worker 2 cannot score its own panels (`kab_probe_score.py` on worker 2 was diverged `51e2df00…`), collections depend on hand-written `$UPB_RUNTIME/exp/nc1/logs/wait_c*.sh` scripts, result tables live on one disk until committed, and a single worker reboot halts both workers' budget checks.*
   - **Smallest fixes:**
     - Add a **second, CPU-only queue** (`~/upb-runtime/queues/cpu.json`, with its own worker + keeper) rather than putting 45-minute CPU readouts into `standalone.json` (which would block the GPU). Convert `wait_c7.sh` / `wait_c8.sh` into standard `collect` / `preserve-score` entries in `cpu.json` that depend on polling/verifying upstream `results.json` completion and append a verified `rsync`/`tar`+SHA-256 mirror of `$UPB_RUNTIME/exp/nc1/tables/` to the peer.
     - Deploy the pinned scorer (`runtime/probe/kab_probe_score.py`, `c9eca6c9…`) and calibrated probes on worker 2 (validated against worker 1 on one 12-item generation, 0 score delta) so scoring is symmetric.
     - Fix [standalone/budget.py](standalone/budget.py#L49): remove `2>/dev/null || echo '[]'` from the remote `cat ~/upb-runtime/queues/standalone.json`. Right now, if the peer's standalone queue path is missing or unreadable while SSH succeeds, `budget.py` silently treats the peer as having `0` GPU-hours used (fail-open). Require the file to exist or check `test -f` explicitly.

4. **Silent stalls when the development machine is offline (no worker-side alerting)** — *Cost: `KEEPER_ATTENTION`, orphan `RUNNING` entries, low disk, or a stalled peer fetch sit unnoticed for hours.*
   - **Smallest fix:** A 30-line cron script `standalone/heartbeat_alert.py` on both workers checking (a) presence of `KEEPER_ATTENTION`, (b) admissible `PENDING` entries with no held worker lock for > 20 min, and (c) free disk `< UPB_MIN_FREE_GB`, sending state-change-only alerts to a webhook/ntfy URL stored in `config/local.env` (git-ignored).

5. **Development machine as sole host for independent reviews, write-mode agents, and uncommitted context** — *Cost: review calls die on reboot, uncommitted work (`tools/release/prepublish_check.py`) is orphaned, and 25 min of conversation context was lost.*
   - **Smallest fix:** Owner installs `agy` on worker 2 (`bash ~/agent-cli/antigravity/install.sh`) and creates the unprivileged Unix user for Codex + [tools/coordinator/broker.py](tools/coordinator/broker.py) on worker 1 (`docs/coordinator.md`). Keep the stored-prompt convention (`PROMPT_*.md` written before calling the reviewer) and commit WIP tools to a non-main branch before starting long waits.

6. **Unchecked cross-worker drift in STIT trees, installed ledger, and `config/local.env`** — *Cost: silent split-brain between workers (already hit in ledger D13-10 and the 397-vs-407 ledger split).*
   - **Smallest fix:** Add a read-only `standalone/preflight_check.py` that reads one repo-tracked `config/pins.json` and verifies on both workers: checkout HEAD, `v6/SOURCES.sha256`, installed `UPB_LEDGER` SHA-256, STIT tree SHA-256, and `verify_env.sh` status before launching any new family.

---

### 2. Machine-readable decision rules for worker-side conditional continuation

#### Minimal file format (`schema: "upb-branch-rule/1"`)
Store each rule in the repo (e.g. `experiments/nc1/rules/<rule_id>.json` or `experiments/s1/rules/<rule_id>.json`) **committed before the upstream chain starts**, and record its SHA-256 in the owner/coordinator approval list (`~/upb-broker/approvals` or `$UPB_RUNTIME/approved_rules.txt`):

```json
{
  "schema": "upb-branch-rule/1",
  "rule_id": "r6-stage1-to-stage2",
  "plan_ref": "docs/OBJECTIVE_R6.md#section-5",
  "upstream_complete": {
    "local_queue": ["SA-nc1-B6d-TRAIN", "SA-nc1-B6-TRAIN"],
    "peer_queue": [],
    "collection_done_file": "$UPB_RUNTIME/exp/nc1/tables/c6_DONE"
  },
  "tables": {
    "hx_joint": {"path": "$UPB_RUNTIME/exp/nc1/tables/c6_hx.json", "schema": "upb-joint-table/1"},
    "qx_joint": {"path": "$UPB_RUNTIME/exp/nc1/tables/c6_qx.json", "schema": "upb-joint-table/1"},
    "qx_qk":    {"path": "$UPB_RUNTIME/exp/nc1/tables/c6_qx_qk.json", "schema": "upb-identity-apply/1"}
  },
  "evaluator_controls": [
    {"table": "qx_qk", "path": "status", "op": "==", "value": "COMPLETE"},
    {"table": "qx_qk", "path": "calibration_status", "op": "==", "value": "validated"},
    {"table": "qx_qk", "path": "systems.real.q.share", "op": ">=", "value": 0.90, "min_read_path": "systems.real.q.read", "min_read": 400},
    {"table": "qx_qk", "path": "systems.parent.q.share", "op": "<=", "value": 0.05}
  ],
  "predicates": {
    "B6d_h_ok":    {"table": "hx_joint", "path": "systems.B6d.ħ|h|ħ.twin_decoded_twin", "op": ">=", "value": 12, "min_read_path": "systems.B6d.ħ|h|ħ.twin_read", "min_read": 31},
    "B6d_k_ok":    {"table": "qx_joint", "path": "systems.B6d.q|k|q.twin_decoded_twin", "op": ">=", "value": 45, "min_read_path": "systems.B6d.q|k|q.twin_read", "min_read": 73},
    "B6d_g_ok":    {"table": "qx_joint", "path": "systems.B6d.q|k|q.twin_decodes.ɡ",    "op": "<=", "value": 8,  "default_if_absent_key": 0},
    "B6d_q_ok":    {"table": "qx_qk",    "path": "systems.B6d.q.share",               "op": ">=", "value": 0.32, "min_read_path": "systems.B6d.q.read", "min_read": 400},
    "B6d_kfa_ok":  {"table": "qx_qk",    "path": "systems.B6d.k.judged_positive",     "op": "<=", "value": 4,    "min_read_path": "systems.B6d.k.read", "min_read": 73},
    "B6d_q_grey":  {"table": "qx_qk",    "path": "systems.B6d.q.share",               "op": "in_open", "value": [0.15, 0.32]}
  },
  "ambiguous_if": ["B6d_q_grey"],
  "match_mode": "unique",
  "branches": [
    {
      "name": "release_stage2_from_B6d",
      "when": {"all": ["B6d_h_ok", "B6d_k_ok", "B6d_g_ok", "B6d_q_ok", "B6d_kfa_ok"]},
      "release_ids": ["SA-nc1-AB6n-TRAIN", "SA-nc1-AB6-TRAIN"],
      "entries_payload_sha256": "<sha256 of canonical JSON of those HELD entries>",
      "max_gpu_h": 0.85
    },
    {
      "name": "stop_stage1_failed",
      "when": {"not": {"any": ["B6d_q_ok"]}},
      "release_ids": [],
      "max_gpu_h": 0.0
    }
  ]
}
```
Note: [experiments/nc1/preserve_score.sh](experiments/nc1/preserve_score.sh) currently prints a text table and writes no machine-readable summary; add a 15-line JSON dump (`schema: "upb-preserve-summary/1"` containing `real_speech_floor`, `by_system[arm][lang] = {per, cap, items}`) so Track S rules read structured JSON, never parsed logs. Also have [experiments/nc1/analyze.sh](experiments/nc1/analyze.sh) write stable alias paths (or a collection manifest `c6_manifest.json` naming exact timestamped files + SHA-256s) instead of requiring timestamp guessing.

**What counts as ambiguous (releases NOTHING, writes `status: "AMBIGUOUS"` and leaves all branches `HELD`):**
- Any `ambiguous_if` predicate fires (e.g. a value falls in a pre-declared `PARTIAL` / grey band such as `0.15 <= q < 0.32` or `86 <= joint_z <= 99`, or two candidate arms both pass within the tie-break margin).
- `match_mode == "unique"` and either `0` or `> 1` branches match.
- Any paired bootstrap interval crosses `0` or the practical margin (e.g. French selection rule 4).

#### Two concrete campaign rules that ARE mechanical enough
1. **Track R — Revision-6 Stage 1 → Stage 2 release** ([docs/OBJECTIVE_R6.md](docs/OBJECTIVE_R6.md#L105-L127)): checks `hx_joint` (`twin_decoded_twin >= 12` of 31), `qx_joint` (`twin_decoded_twin >= 45` of 73 and `ɡ <= 8`), and `qx_qk` (`q.share >= 0.32`, `k.judged_positive <= 4` of 73) for `B6d` and `B6`, with explicit tie-break (`B6` vs `B6d`) to release pre-queued `HELD` entries for `AB6n` and `AB6` (cap `0.85` GPU-h). Notably, encoding all 4 rules mechanically would have prevented the prose oversight in `OBJECTIVE_R6.md` §5 line 126 (which originally said "rules 1 and 3" and omitted rules 2 and 4 until readout 30.4 item 7 caught it).
2. **Track S — French Round 1 calibration + sequential dose/stabilisation branching** ([docs/SUPERVISED_TRACK.md](docs/SUPERVISED_TRACK.md#L222-L234), [PLAN.md](PLAN.md#L25-L31)):
   - Control: `fr_summary.json` `real_speech_floor.fr <= 0.30` (else `UNCALIBRATED` → release nothing).
   - Branch A (passed early): `FR1@500.per.fr <= floor.fr + 0.05` AND `FS0@1000.per.fr - FR1@500.per.fr >= 0.05` → release `FR20m`/`FP20m` (cap `1.0` GPU-h).
   - Branch B (failed at 1 h): `FR1@1000.per.fr > floor.fr + 0.05` → release `FR3` (cap `0.8` GPU-h).
   - Branch C (stopping/retention regression): `preserve_summary.json` shows any calibrated parent (`cs, en, it, sw`) degraded `> 0.05` or `cap_delta > 2` over `FS0` → release `FR1s` (stabilised recipe, cap `1.0` GPU-h).

#### Two concrete decisions that MUST stay human / coordinator
1. **Generational consolidation & promotion (`PLAN.md` S6, [docs/SUPERVISED_TRACK.md](docs/SUPERVISED_TRACK.md#L100-L112))**: requires listening-pack judgment, weighing stopping regressions against acquisition gains, selecting the distant language(s) for S5/S6, licence sign-off, and owner approval of exact hashes.
2. **Scientific pivots and trainer/objective changes (`PLAN.md` R3 teacher-capped contrast fallback, R5 weak holdout seed diagnosis, or interpreting why `K0s` lost acquisition)**: requires diagnosing *why* a recipe failed, modifying trainer code (`upbn/objective3.py`), and running a new independent review before any GPU run. Readout 30.4 illustrates why: stage 2's scientific meaning changed from "candidate recipe" to "retention-term test" after inspecting the full `q|k` confusion pattern—a judgment call no threshold file can make.

#### Review, testing, and fail-closed boundaries
- **Review & testing (`HIGH` risk per `docs/REVIEW_POLICY.md`):** Split `standalone/decide_branch.py` into a pure evaluator `evaluate(rule, tables, queue_entries) -> Decision` and a tiny side-effecting releaser. Require:
  1. Known-answer fixtures mirroring hand-computed NC1/R6/French verdicts.
  2. Adversarial tests: failed evaluator control (`calibration_status != "validated"`, `floor > 0.30`, missing `real`/`parent` control), missing table/arm/field, `NaN`/`Inf`/`None`/boolean values, `target_scored == 0`, count-invariant violations (reusing [experiments/nc1/verdicts.py](experiments/nc1/verdicts.py#L31-L54) `counts()`), incomplete collection (`_INCOMPLETE_` file present or `_DONE_` missing), `AMBIGUOUS` overlap, modified `HELD` entry command hash, unapproved rule SHA-256, `sum(estimate_h) > max_gpu_h`, and `budget.py` refusal.
  3. Mutation tests killing mutations to every guard (dropping control check, loosening `>=` to `>`, ignoring `min_read`, ignoring `entries_payload_sha256`, releasing on `AMBIGUOUS`, skipping `budget.py`).
  4. Mandatory `--dry-run` replay on at least one completed historical stage (`c5` / `c6`) before enabling live release.
- **Fail-closed points (all 10 must pass or zero entries are released):** (1) rule JSON schema & finite-number check (`parse_constant=refuse`); (2) rule SHA-256 in owner/coordinator approvals file; (3) all `upstream_complete` entries `PASS` + collection `DONE` file present + no `_INCOMPLETE_` marker; (4) every `evaluator_controls` entry passes; (5) table count invariants pass (`verdicts.counts`); (6) every predicate's `min_read` / coverage bound met; (7) `ambiguous_if` empty and exact unique branch match; (8) target entries exist in local queue as `HELD` with exact `entries_payload_sha256`; (9) `sum(estimate_h) <= branch.max_gpu_h` AND `standalone/budget.py` exit 0 AND `upb_need_free` passes AND no `KEEPER_STOP`/`pause_file`; (10) immutable `decision_<rule_id>_<utc>.json` (with SHA-256 of rule and every input table) written and fsynced *before* calling `qrelease.py`.

---

### 3. Documentation as memory: contradictions, duplicated volatile facts, and restructuring `STATE.md`

#### Concrete contradictions & duplicated volatile facts still present today
| fact | conflicting locations |
|---|---|
| **R6 stage-1 readout status** | [STATE.md](STATE.md) contradicts *itself*: line 32 says `"READ and written: readout sections 30 (revision-6 stage 1, K0b), 30.4"`, while line 48 says `"its pilot stage 1 has run, its readout is NOT yet read"`. [docs/OBJECTIVE_R6.md](docs/OBJECTIVE_R6.md#L5-L7) and [docs/REVIEW_STATUS.md](docs/REVIEW_STATUS.md#L12) also still say stage 1 is unread / `"no GPU arm read yet"`. |
| **Canonical STIT commit** | `STATE.md` says `main @ 66eb14b` (plus unpushed `868c3cd` on worker 2); [docs/ECOSYSTEM.md](docs/ECOSYSTEM.md#L28) still says `main @ 986d853` in the interfaces table (contradicting line 22 of the same file!); [docs/STIT_CAPABILITY_MATRIX.md](docs/STIT_CAPABILITY_MATRIX.md#L84-L85) says worker 2 has `440efd3` (with wrong `SOURCE_COMMIT` `b48ea48`) and `986d853` is Mac-only. |
| **Track C vs Track R name** | `AGENTS.md`, `docs/ECOSYSTEM.md`, and `docs/SUPERVISED_TRACK.md` use **Track C**; `STATE.md` and `PLAN.md` use **Track R**. |
| **Budget reading** | `STATE.md` says `81.1 / 140` (21:06 UTC); [PLAN.md](PLAN.md#L21) still carries the stale `76.5 / 140` (16:35 UTC) reading despite `DISPOSITION.md` #5. |
| **Free-disk threshold** | `AGENTS.md` says `100 GB`; `config/standalone.env.example` & `docs/STANDALONE.md` say `UPB_MIN_FREE_GB=350`; [standalone/keeper.py](standalone/keeper.py#L258) defaults to `100` if env unset; [docs/storage.md](docs/storage.md#L25-L28) gives `1 TiB` working target / `500 GiB` healthy / `350` warning / `150` critical. |
| **Migration & Codex login state** | [docs/coordinator.md](docs/coordinator.md#L60-L68) marks migration stages 4–6 (`~/upb` checkout, compatibility, switching) as `NOT DONE` (contradicting `docs/STANDALONE.md` and `STATE.md`), and contradicts *itself* on worker-2 Codex auth (line 49: `"Logged in using ChatGPT"` vs line 75: `"Codex on worker 2 is NOT logged in"`). |
| **Machine-2 gated training & smoke cap** | [docs/STANDALONE.md](docs/STANDALONE.md#L126) still lists `"gated training on machine 2"` under `"Still not covered"` (worker 2 already completed `B6d`, `B6`, `K0L`, `AB6` under `R6P`). [config/standalone.env.example](config/standalone.env.example#L20) still defines dead variable `UPB_SMOKE_MAX_STEPS=10` even though [standalone/guards.sh](standalone/guards.sh#L15-L17) ignores it. |
| **Default gate stage** | [experiments/nc1/run.sh](experiments/nc1/run.sh#L35) defaults `STAGE=${UPB_GATE_STAGE:-NC1}`, which fails closed on revision 6 (`R6P` is required). |

#### Which files a fresh agent will misread
1. **`docs/coordinator.md`**: looks authoritative, yet marks completed standalone migration stages `NOT DONE` and contradicts itself on worker-2 Codex login.
2. **`docs/SUPERVISED_TRACK.md`**: append-only chronology where §4's experiment order is replaced by §10, §11.2's table is superseded by §11.3, and `### 11.3` is physically placed *after* `## 12. K0s` (lines 290–316). A fresh agent reading §4 or §11.2 without reading to line 352 will queue the wrong arm or cite superseded numbers.
3. **`STATE.md` itself**: the line-32 vs line-48 self-contradiction on R6 stage 1 and the stale `PLAN.md` budget figure immediately undermine trust in "one place for volatile facts."

#### Is `STATE.md` too long, and what belongs elsewhere?
It is not too long in bytes (~85 lines), it is **overloaded across four cadences**:
- **Move out of `STATE.md`:**
  - `START HERE` directory table → [docs/INDEX.md](docs/INDEX.md) (keep a 2-line pointer).
  - `"What is established today"` → delete from `STATE.md`; `FINDINGS.md` already owns this (eliminates the line-32 vs line-48 drift).
  - `"Research anchors"` → `docs/MODEL_REGISTRY.md` (1-line pointer).
  - `"Code written after the outage, NOT deployed"` & pending review list → [docs/REVIEW_STATUS.md](docs/REVIEW_STATUS.md) (add a `deployed` column: `checkout_only | w1 | w2 | both`).
- **Keep in `STATE.md` (~35–40 lines):** active chains + CPU tmux/queue scripts, unread readouts checklist, active blockers, owner-decision queue, and a pointer to **`config/pins.json`** — a single tracked JSON holding the 5 volatile machine pins (`trainer_revision`, `gate_stage`, `installed_ledger_sha256`, `installed_ledger_count`, `stit_commit`, `budget_ceiling_h`) so scripts and docs never drift apart. Pick one track name (`Track C` or `Track R`) and grep-replace the other across `AGENTS.md`, `STATE.md`, `PLAN.md`, `docs/ECOSYSTEM.md`, and `docs/SUPERVISED_TRACK.md`.

---

### 4. Repository boundaries, STIT pinning, and minimal provenance

#### Misplaced code across UPB / STIT / mynah-s2s
- **In UPB (or unreviewed `$UPB_STAGE`), belongs in STIT:**
  1. [experiments/r9/next/identity_calib.py](experiments/r9/next/identity_calib.py) & [joint_table.py](experiments/r9/next/joint_table.py): already ported to `stit.identity`, yet [experiments/nc1/analyze.sh](experiments/nc1/analyze.sh#L29-L43) still invokes UPB's copies. Switch `analyze.sh` to pinned `stit.identity` after a one-panel parity check, and freeze UPB's copies under `experiments/r9/legacy/`.
  2. `experiments/r9/next/identity_extract.py`: model-agnostic CTC posterior extraction at token windows; belongs beside `stit.identity`.
  3. [experiments/nc1/preserve_score.sh](experiments/nc1/preserve_score.sh#L10-L22): still invokes unreviewed legacy lab scripts outside both repos (`$UPB_STAGE/fable-experiments/bin/score_recognition.py`, `prepare_recognition_input.py`, marked `PROVISIONAL as code` in `REVIEW_STATUS.md`). Real-speech-floor calibrated PER scoring is core STIT (`stit.recognition`).
  4. Four inconsistent bootstrap implementations (`pdose_an.py`, `u7_readout.py`, `kab_probe_score.py`, `ar_u6_cells.py`, plus the planned French paired bootstrap in `SUPERVISED_TRACK.md` §11 rule 4) → consolidate into one reviewed `stit.paired`.
  5. Reader-disjoint eval/dev splitting, prompt-mate enforcement (`>= 2` rows/speaker), and leakage verification in [experiments/s1/build_dose.py](experiments/s1/build_dose.py#L53-L125), plus `experiments/r9/next/exposure_audit2.py` → move the generic splitting/leakage checks to `stit.select` / `stit.validate`, keeping only UPB JSONL formatting in `build_dose.py`.
- **In STIT, belongs in UPB (or as UPB config):**
  1. `stit.loss_audit.trainable_objective_weights` and `common_linear_drift` (`STIT_CAPABILITY_MATRIX.md` lines 100–101): auditing PyTorch trainer parameter prefixes and training-loop loss curves is UPB trainer-audit code, not speech measurement. Move to UPB's `upbn/` test suite so STIT stays strictly speech/dataset/evaluator-focused.
  2. Model-specific profile thresholds like `validate --profile pocket_tts_phonemic`: keep the generic silence/duration validator in STIT, move Pocket-TTS-specific threshold profiles to UPB config JSON.
- **UPB ↔ mynah-s2s:** boundary is clean and well-enforced (`RELEASE_POLICY.md`); no misplaced code found in the reviewed files.

#### Why the current STIT pin (`current` symlink + historical tree) is inadequate
1. [standalone/install_stit.sh](standalone/install_stit.sh) accepts any CLI commit with no repo-tracked pin to check against, mutates a floating `~/upb-runtime/stit/current` symlink, and does not verify a tree hash or clean worktree.
2. [standalone/env.sh](standalone/env.sh#L6) does not even check `UPB_STIT_CANONICAL` in its required-variables loop.
3. Neither [experiments/s1/build_dose.py](experiments/s1/build_dose.py#L133) (records only `S.NAME/VERSION/SCHEMA`, not commit or tree hash) nor [standalone/run_score.sh](standalone/run_score.sh#L18) (hashes `kab_probe*.py`, not `$UPB_STIT_HISTORICAL`) records the actual STIT bytes executed.
4. A mutable `current` symlink lets a concurrent `install_stit.sh` silently switch the STIT version under an already-queued job.

**Minimal fix:** Record `stit_canonical_commit`, `stit_canonical_tree_sha256`, and `stit_historical_tree_sha256` in `config/pins.json`. Have `install_stit.sh` read `config/pins.json` by default, verify the sorted-file SHA-256 of `src/stit/**/*.py`, and have jobs put `$UPB_RUNTIME/stit/<exact_commit>/src` on `PYTHONPATH` directly (never dereference `current` inside a job).

#### Minimal provenance record per scoring or selection run
Write a `"provenance"` block into every output JSON (`REPORT.json`, `*_probe.json` sidecar `*_score_provenance.json`, `joint_table` / `identity_calib` / `preserve_summary` JSON):

```json
{
  "schema": "upb-eval-provenance/1",
  "utc": "2026-12-13T00:00:00Z",
  "worker": "dgx1",
  "upb_commit": "<40-char>",
  "upb_dirty": false,
  "stit_commit": "<40-char or null>",
  "stit_tree_sha256": "<sha256 of sorted stit/**/*.py excluding __pycache__>",
  "stit_dirty": false,
  "tool_path": "experiments/s1/build_dose.py",
  "tool_sha256": "<sha256>",
  "tool_version": "stit.select/4",
  "env_lock_sha256": "<sha256 of ~/upb-env/requirements.lock>",
  "inputs": [{"role": "manifest|gen_results|calibration|probe", "path": "...", "sha256": "..."}],
  "outputs": [{"role": "subset|tokens|table", "path": "...", "sha256": "..."}]
}
```
Hashing `stit/**/*.py` directly makes stale `SOURCE_COMMIT` files or unpushed local trees (`stit/868c3cd`) impossible to conceal.

---

### 5. Review process: why three launcher rounds kept finding defects, and how to end the cycle

#### Diagnosis
Inspecting [standalone/guards.sh](standalone/guards.sh), [standalone/run_train.sh](standalone/run_train.sh), [experiments/nc1/fetch.sh](experiments/nc1/fetch.sh), and [RECONCILIATION_THIRD.md](reviews/20261213_code_review/RECONCILIATION_THIRD.md) shows the exact pattern:
1. **Duplicate CLI parsing across two languages:** `run_train.sh` and `guards.sh` re-parse `acquire3.py`'s options in bash loops/globs, while Python `argparse` accepts abbreviations (`--step`), repeated flags, `--`, and arbitrary-precision integers. That caused both the option-override bypass and the 64-bit bash signed-overflow bypass (`922372036854775808 <= 10`).
2. **Bash portability and `errexit` traps:** `fetch.sh`'s first fix used `awk` (6-digit float truncation on `mawk`/POSIX awk) and unguarded pipes under `set -e`, aborting before quarantine.
3. **Inline Python heredocs glued by environment variables:** `guards.sh` (lines 26–64, 73–99), `run.sh` (lines 78–82), `analyze.sh` (lines 46–52), and `preserve_score.sh` (lines 27–64) embed Python inside bash functions. That prevents direct `pytest` unit/mutation testing of guard ordering and edge cases—precisely why round 3 found surviving mutations when deleting the donor guard, budget guard, or `--steps=` parsing (`RECONCILIATION_THIRD.md` #8).
4. **Side effects before validation:** `run_train.sh` wrote guard logs into `$RUN/guards` before verifying the donor receipt and finished-run status.

#### Structural change to end the cycle
Move **all** validation, argument inspection, provenance writing, and remote file transfer into pure, directly testable Python entry points, keeping 3-line `.sh` wrappers only for backward compatibility with existing queue commands:

1. **`standalone/config.py`** (replaces `env.sh` logic for Python tools): parses `config/local.env` + `config/pins.json`, validates all required paths (including `UPB_STIT_CANONICAL`), checks free disk via `os.statvfs`, and eliminates hardcoded `$HOME/fable-upb-staging` / `$HOME/upb-remote-evacuation-20261129` paths in [experiments/nc1/analyze.sh](experiments/nc1/analyze.sh#L9) and [experiments/nc1/preserve_score.sh](experiments/nc1/preserve_score.sh#L10-L11).
2. **`standalone/launch_train.py`** (replaces `standalone/guards.sh` + `standalone/run_train.sh`; `run_train.sh` becomes `. env.sh && exec "$UPB_PY" "$UPB_REPO/standalone/launch_train.py" "$@"`):
   - Shares **one** `ArgumentParser(allow_abbrev=False)` with `upbn/acquire3.py` (extracted into `upbn/acquire3_cli.py`), making launcher/trainer CLI drift structurally impossible.
   - Executes pure validation functions in strict order with zero filesystem writes until all pure checks pass: `validate_args()` → `validate_not_finished()` → `validate_donor_receipt()` → `validate_ledger_gate()` (checking `.py`/`.pyc`/`.so`/`.pyd` + symlinked dirs under `upbn/` with `followlinks=True`) → `check_disk_and_pool()` → `run_budget_guard()` → atomic record/provenance write (UUID/counter suffix, no same-second collisions) → `os.execv()`.
3. **`standalone/launch_generate.py`** (replaces `standalone/run_generate.sh` body): builds the pinned evaluator bundle into a temp directory and atomically renames into place (closing the concurrent-extraction race in `run_generate.sh` lines 19–24), checks SHA-256s, runs budget guard, writes JSON provenance.
4. **`standalone/fetch.py`** (replaces `experiments/nc1/fetch.sh` completely): Python `subprocess.run` with SSH keepalive/timeout, exact `hashlib.sha256` manifest verification on both ends, atomic staging and quarantine in `try/finally`—zero `awk`, zero `set -e`/`PIPESTATUS` hazards.
5. **`experiments/nc1/runner.py`** (replaces the 15-branch `case` + inline JSON writer in `experiments/nc1/run.sh`): typed step dispatch, `finally`-guaranteed `results.json`, default gate stage read from `config/pins.json` instead of stale `NC1`.

**Process gate in `docs/REVIEW_POLICY.md`:** prohibit inline `python3 - <<'PY'` blocks (> 5 lines) and bash CLI/integer parsing in any `HIGH`-risk file, and require a fast (< 5 s) `pytest` + mutation test script (`tests/test_launcher_mutations.py`) to pass *before* dispatching to Neon.

---

### 6. Provider independence

#### Steps that still assume a specific agent, CLI, or machine
1. **Independent review assumes `agy` on the Mac** ([docs/REVIEW_POLICY.md](docs/REVIEW_POLICY.md#L16), [docs/agent-workflow.md](docs/agent-workflow.md#L16)): hard-codes `agy -p "$(cat PROMPT.md)" --effort high` with the 150 KB inline-bundle workaround; `agy` is not installed on either worker.
2. **Write-mode turns assume Codex on the Mac with zero fallback** ([tools/coordinator/run_agent.sh](tools/coordinator/run_agent.sh#L55-L65)): only `codex` and `agy` have adapters, `agy` is skipped in `--mode write`, Codex is not logged in on worker 1, and Codex's `bwrap` sandbox fails on worker 2 (`kernel.apparmor_restrict_unprivileged_userns = 1`). Worse, `run_agent.sh` line 67 marks a turn `COMPLETE` whenever `rc == 0 && -s "$OUT/answer.md"` — even when the agent wrote "I was blocked by the sandbox" (`docs/coordinator.md` line 55).
3. **Hard-coded SSH aliases (`dgx`, `dgx2`) and user home layout** (`STATE.md`, `PROMPT_PHASE2.md`, `analyze.sh`, `preserve_score.sh`): assumes the Mac's `~/.ssh/config` and `~/fable-upb-staging` / `~/upb-remote-evacuation-20261129` paths.
4. **Owner-Mac-only git push and credentials** + Mac-local listening lab browser access.

#### What a second provider must be given
1. Clean git checkout at a reviewed commit + `config/pins.json` + one start-of-session command (`standalone/preflight_check.py`) that prints verified live queues, budget, disk, ledger hash, and STIT hash without requiring manual `env.sh` sourcing.
2. Logical worker SSH targets via environment (`UPB_W1_SSH`, `UPB_W2_SSH`) instead of hard-coded `dgx`/`dgx2`, **or** direct execution on worker 1 under an unprivileged agent Unix user that can read `~/upb` and call only `tools/coordinator/broker.py` (fixing both the `bwrap` failure and true access control).
3. A second tool-capable write adapter in `tools/coordinator/run_agent.sh` (e.g. a second CLI provider or API tool-runner) plus a structured exit check (require a machine-checkable footer like `OUTCOME: OK | BLOCKED | FAILED` so blocked turns never log `COMPLETE`).
4. Separate provider credentials stored outside the repo and outside task files, plus the owner-signed `approvals` file for `broker.py`.

#### Is Cold-Start Phase 2 (`PROMPT_PHASE2.md`) enough as an acceptance test?
**No.** [PROMPT_PHASE2.md](reviews/20261213_cold_start/PROMPT_PHASE2.md) only validates single-worker queueing (`smoke → train(12) → read → retain`) while forbidding tracked-file edits, commits, cross-worker scoring, and scientific decision-making—and Phase 1 was run on Codex (the incumbent provider).

**Sufficient acceptance test (3 bounded phases, ≤ 0.35 GPU-h total, run by a *second* provider, not Codex):**
- **Phase 1 (0 GPU-h):** Read-only cold start (`PROMPT_PHASE1.md`) executed by Provider B.
- **Phase 2 (0.30 GPU-h):** `PROMPT_PHASE2.md` executed by Provider B, *plus* one mandatory negative test: confirm that submitting a 12-step run with stale stage `NC1` is refused cleanly before queueing `R6P`.
- **Phase 3 (0 GPU-h, CPU + scratch git branch):** On Provider B, run `standalone/preflight_check.py`, execute cross-worker `fetch.py` + scoring/verdicts on one existing finished arm (plus a synthetic failed-control table confirming fail-closed `UNSUPPORTED`), rebuild `AUDIT_LEDGER.json` (`build_ledger.py` prints `ledger consistent`), update `STATE.md` on a scratch branch, and produce a sanitised review bundle for the independent reviewer.

---

### 7. Five highest-value changes for the next three months

| # | change (file-level) | cost (days) | risk & mitigation |
|---|---|---:|---|
| 1 | **Replace shell guards, launchers, and fetch with tested Python entry points** (`standalone/config.py`, `launch_train.py` sharing `upbn/acquire3_cli.py`, `launch_generate.py`, `fetch.py`, `tests/test_launcher_mutations.py`; thin `.sh` shims; remove dead `UPB_SMOKE_MAX_STEPS`) | 2–3 d | **Medium:** breaking existing queue entry invocations. Mitigate via backward-compatible `.sh` shims, pure+mutation pytest suite, independent review, and one 12-step smoke on each worker before switching live chains. |
| 2 | **Deploy `standalone/keeper.py` + `standalone/heartbeat_alert.py` + dedicated CPU readout queue (`queues/cpu.json`)** (reconcile keeper review #2, fix `--min-free-gb` default, fix `budget.py` line 49 fail-open `echo '[]'`, convert `wait_c*.sh` into `cpu.json` entries that mirror tables to peer) | 1.5–2 d | **Low–Medium:** keeper racing a starting worker or restarting into an orphan. Mitigate by running keeper in `--dry-run` cron for 24 h on both workers first and relying on its `/proc/locks` + `qlive` + `MAX_STARTS=3` circuit breaker. |
| 3 | **Single pin & provenance contract + doc deduplication** (`config/pins.json`, `standalone/preflight_check.py`, hash-verified `standalone/install_stit.sh` without runtime `current` dereference, `upb-eval-provenance/1` in `build_dose.py`/`run_score.sh`/`analyze.sh`, trim `STATE.md` to volatile state, fix stale `docs/coordinator.md`, `ECOSYSTEM.md`, `PLAN.md`, `SUPERVISED_TRACK.md` §11.3 ordering) | 1–1.5 d | **Low:** stricter pin checks could block a job if `pins.json` is not bumped alongside an STIT/ledger update. That failure is loud and fail-closed; fixed by a one-line commit. |
| 4 | **Worker-side deterministic conditional branching** (`standalone/decide_branch.py`, `upb-branch-rule/1` JSON rules, structured `upb-preserve-summary/1` output in `preserve_score.sh`, adversarial + mutation tests, independent review) | 2.5–3.5 d | **High if rushed:** false branch release spends GPU budget on invalid controls or missing data. Mitigate with mandatory `HIGH`-risk review, pre-registered rule hash approvals, fail-closed control/coverage/budget checks, and `--dry-run` replay on completed `c5`/`c6` tables before live release. |
| 5 | **Migrate active UPB readouts to pinned STIT + enable true multi-provider execution** (replace UPB `identity_calib.py`/`joint_table.py` calls in `analyze.sh` and legacy `$UPB_STAGE` `score_recognition.py` in `preserve_score.sh` with pinned `stit.identity`/`stit.recognition`/`stit.paired`; add second write-mode adapter + blocked-turn detection in `tools/coordinator/run_agent.sh`; set up unprivileged Unix user + `broker.py` on worker 1; run Cold-Start Phases 1–3 on Provider B) | 4–6 d | **Medium:** metric shift when migrating off legacy `score_recognition.py` (mitigate by side-by-side parity check on one kept generation and appending versioned verdicts per `ECOSYSTEM.md`, never overwriting old tables); Unix user/broker permissions on worker 1 require owner setup and read-only burn-in first. |

---

### Not verified
- Live state on worker 1 and worker 2 (queues, disk, running processes, installed STIT trees, `config/local.env` contents, or `~/upb-keeper-validation/`): no SSH commands were run in this review.
- `mynah-stit` and `mynah-s2s` repositories directly (only UPB's files and `docs/STIT_CAPABILITY_MATRIX.md` / `docs/ECOSYSTEM.md` were read).
- `tests/` execution and `reviews/20261210_neon_r3_audit/build_ledger.py` consistency check (this was a read-only architectural review).
