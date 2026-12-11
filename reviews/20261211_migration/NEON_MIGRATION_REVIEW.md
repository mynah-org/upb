END OF INPUT marker seen; file count verified: 20.

---

## 1. `AGENTS.md` (currently 70 lines; target ≤ 72 lines with explicit cuts)

### Finding 1 — HIGH — `AGENTS.md` (`Session start` #3 & `Session end`)
- **Problem:** `Session start` #3 commands every agent to run `build_ledger.py` (which writes `AUDIT_LEDGER.json|md`), and `Session end` #1–4 command updating `STATE.md` and committing, with no exception for read-only turns. Under `run_agent.sh --mode read-only` or `codex -s read-only`, step 3 fails on write permission or dirties the tree. In addition, `Safety` forbids `person names anywhere` while `Session end` #4 requires `the owner's git identity` — an apparent contradiction for an agent deciding how to author commits.
- **Exact replacement** (replaces `Session start` #3 and `Session end` #1–5; net +0 lines):
  - `Session start` #3:
    `3. Read the ledger summary (AUDIT_LEDGER.md); in write sessions, rebuild it via python3 reviews/20261210_neon_r3_audit/build_ledger.py (must print "ledger consistent").`
  - `Session end`:
    `Write sessions only (read-only turns end at step 5): 1. Update STATE.md (compact: changed, running, blockers, next); put detail in reviews/<date>_.../. 2. Update FINDINGS.md only with evidence-backed pointers. 3. Rebuild the ledger if findings changed. 4. Commit (English, imperative, what & why; keep existing git user config; no Co-Authored-By, agent or vendor lines; verify git diff --cached holds no secrets, paths or binaries). 5. Always end with what was NOT verified.`

### Finding 2 — HIGH — `AGENTS.md` (`Safety and authorisation`)
- **Problem:** Four critical protections for a **public** repo and **unified-memory ARM64 workers** are missing from the only file guaranteed to be read:
  1. `AGENTS.md` never states that the repository is **public**, nor forbids machine-local paths/hostnames/IPs or untracked binaries in commits/review bundles.
  2. It omits the **unified-memory freeze hazard** (`$STAGE/cpu.sh` on workers) and the **bare `pytest` trap** on the development machine (`importorskip("torch")` does not skip when torch is installed).
  3. It does not explicitly forbid modifying `budget_ceiling.json`, bypassing the ledger gate, or bulk-releasing unvalidated wrappers without a single-entry canary.
  4. It does not state that exit code 0 is not success (outputs must be read).
- **What to cut to pay for these lines** (frees 5 lines):
  - Under `Where things are`: drop the dated status clause `code written 2026-12-11 and NOT yet run on a worker (next/validation/ = how to validate it)` (belongs in `STATE.md`, will rot); merge the `tests/` + `reviews/` + `docs/` lines into 2 lines instead of 4; drop the parenthetical `pinned revisions on the workers` (already in `Safety`).
- **Exact replacement lines** (net +0 lines overall):
  - Replace `Where things are` bullets with (5 lines instead of 8):
    ```markdown
    - `STATE.md` live state/blockers/next · `PLAN.md` priorities · `FINDINGS.md` established claims · `docs/INDEX.md` guide.
    - `upbn/` encoder, schema, trainers (`acquire3.py` = current acquisition trainer).
    - `experiments/r9/` queue tools (`q*.py`), `acq/` readouts, `v3/` gates, `night/` generators, `next/` staging candidates.
    - `tests/` pure + torch tests · `reviews/` dated reviews & prompts · `reviews/20261210_neon_r3_audit/` ledger (`build_ledger.py`).
    - `docs/history/` append-only historical logs (never rewrite).
    ```
  - Replace `Safety and authorisation` bullets 1, 3, 4 with:
    ```markdown
    - This repo is PUBLIC. No push, tag, release or publication without the owner's explicit GO each time. No credentials,
      tokens, host addresses, local home paths, weights/audio, client material, or client/company/person names in commits or bundles.
    - Datasets, audio, weights and every model run (GPU or CPU) stay on the DGX workers; never run bare `pytest` on the
      dev machine (name pure test files explicitly). On workers, run every CPU Python job via `$STAGE/cpu.sh` (unified-memory freeze hazard).
    - GPU work goes only through the queues, `budget_guard.py` and the ledger gate: one GPU job/machine; never alter
      `budget_ceiling.json`, bypass a gate, or bulk-release an unvalidated wrapper (verify ONE canary entry's output files first; exit 0 is not pass).
    ```

### Finding 3 — MEDIUM — `AGENTS.md` (`Rules that decide whether work counts` #2 & #7)
- **Problem:**
  1. Rule 7 mandates an independent review by `another model`, with no fallback when only one provider is available (likely after the subscription ends and since `agy` has no tool use and a 150 KB cap): an unattended agent will either deadlock or silently self-review.
  2. Rule 2 does not warn that a probe only establishes what it is calibrated for (modifier detection ≠ segment identity).
- **Exact replacement** (net +0 lines):
  - Rule 2:
    `2. Every transferred or acquired contrast reports target recall AND twin false alarm, alignment coverage, paired common-sample deltas and missing-sample bounds. High recall is not capability; report only what the probe is calibrated to measure (e.g. modifier detection ≠ segment identity).`
  - Rule 7:
    `7. Substantive changes to trainer, objective, evaluation contract or recovery code need independent review by another model reading actual source and tests (not a summary). Agreement is not verification; if no second model is available, leave the change HELD/unverified.`

---

## 2. Scientific fidelity (`README.md`, `FINDINGS.md`, `PLAN.md`, `docs/objectives.md`)

### Finding 4 — BLOCKER — `docs/objectives.md` (Hypotheses table, rows 1, 2, 5)
- **Exact overstating / contradictory sentences:**
  1. Row 2: `The factorised encoder lets the backbone COMPOSE base + modifier for a held-out segment | MEASURED once (zˤ); replication and controls pending`
     - **Problem:** Calling the composition hypothesis `MEASURED once` contradicts `FINDINGS.md` ("Not shown: consonant identity, mechanism, absence of exposure in the base model, necessity of true features") and `TONIGHT_PLAN.md` ("Minimal necessity does not license 'composition'"). Only a 1-seed markedness-probe rate was measured.
     - **Fix:** Replace status with `HYPOTHESIS (1-seed held-out zˤ markedness rate MEASURED; consonant identity, causal mechanism, replication and valid controls pending)`.
  2. Row 5: `An acquired capability is accessible from other voices | partial access MEASURED; mechanism open`
     - **Problem:** `FINDINGS.md` and `PLAN.md` state probe validity under voice shift is **not bounded on real speech** (`access_gate.py` refuses a verdict). By `AGENTS.md` Rule 5, an uncalibrated cell is `INCONCLUSIVE`, not `MEASURED`.
     - **Fix:** Replace status with `INCONCLUSIVE (apparent partial access on q under host voices, 0.26–0.47 vs 0.61–0.79 donor voices, but probe validity under voice shift and speaker similarity are unvalidated)`.
  3. Row 1: `A capability is acquired in a short continuation without losing the parents' languages | acquisition MEASURED and replicated; preservation: no difference shown, underpowered`
     - **Problem:** Omits the **MEASURED stopping (EOS) regression** on parent languages after continuation (up to 114/551 frame caps), and fails to scope `acquisition MEASURED and replicated` to *seen* contrasts (`q` and `zˤ` markedness).
     - **Fix:** Replace status with `seen acquisition MEASURED (q replicated across seeds; zˤ markedness only); phone preservation: INCONCLUSIVE (underpowered); stopping (EOS) on parent languages: MEASURED regression`.

### Finding 5 — HIGH — `README.md` (lines 4–6, 14–19)
- **Exact overstating sentences:**
  1. `one compact model that acquires phonetic capabilities from real speech, keeps them, composes them into combinations it was never trained on, and reuses them across languages and voices`
     - **Problem:** Present indicative asserts all four goals as accomplished facts; retention is underpowered (with an EOS regression), composition is unestablished, and cross-voice reuse is unvalidated/partial.
     - **Fix:** `one compact model intended to acquire phonetic capabilities from real speech, retain them, compose them into unseen combinations, and reuse them across languages and voices`.
  2. `has four arms that are each other's controls: ... and hybrid_v3_shuffled (features assigned to the wrong segments).`
     - **Problem:** Contradicts `FINDINGS.md` / `docs/architecture.md` (NDR-01): the historical shuffled arm left 28/67 Kabyle types (12.1% of tokens, **every emphatic**) with their **true** vectors, so it was not a valid control for emphatics.
     - **Fix:** `and hybrid_v3_shuffled (intended to map features to wrong segments; historical map was defective on Kabyle emphatics, see FINDINGS.md)`.
  3. `read with calibrated phonetic probes.`
     - **Problem:** Only selected contrast pairs are validated; the pair probe detects markedness, not base-consonant identity, and is uncalibrated under voice shift.
     - **Fix:** `read with pair-specific phonetic probes (markedness detection on validated cells only; see docs/evaluation.md)`.

### Finding 6 — HIGH — `PLAN.md` (P1, P2, P3)
- **Exact overstating / inconsistent sentences:**
  1. P1: `with zˤ held out of acquisition the hybrid arm realises it (recall 0.73, twin false alarm 0.04); flat 0.20, shuffled 0.22, atomic with an analogical row 0.27.`
     - **Problem:** (a) `"realises it"` claims zˤ phonetic identity, directly violating `TONIGHT_PLAN.md` ("identity not calibrated"). (b) Violates `AGENTS.md` Rule 2 by omitting twin false alarms (and coverage) for `flat`, `shuffled`, and `atomic`. (c) Lists `shuffled 0.22` with no note that its map was defective (NDR-01).
     - **Fix:** `with zˤ held out of acquisition, the hybrid arm scores 0.73 recall / 0.04 twin FA on the zˤ markedness probe (flat 0.20, defective-map shuffled 0.22, analogical atomic 0.27; twin FAs and coverage in FINDINGS.md; consonant identity uncalibrated).`
  2. P1 items 2–4, 6 & P2: `(prepared, ...)` / `(prepared: dumps, adapter, derivation with proof)`
     - **Problem:** Omits that all code and shell wrappers under `experiments/r9/next/` have **never run on a worker/GPU**.
     - **Fix:** Add one line at top of `PLAN.md`: `All "prepared" items under experiments/r9/next/ are CPU-tested only and unverified on a worker/GPU (see STATE.md).`
  3. P1 Stop rule: `if removing the feature at inference does not bring the marked rate to the false-alarm level, stop 3-6.`
     - **Problem:** Inconsistent with `TONIGHT_PLAN.md` 4a, which also requires that unread rate does not rise and random perturbation does not collapse the rate, gates 4a-bis (sufficiency, part of P1 item 2) on 4a, and stops training stages/new parents (not CPU identity calibration, P1 item 5).
     - **Fix:** `Stop rule: if 4a necessity fails (marked rate stays above FA level after feature removal, or drops only via unread/perturbation fragility), stop sufficiency and all composition training stages (3, 4, 6); full rules in reviews/20261211_afternoon/TONIGHT_PLAN.md.`
  4. P2: `Frame caps rise after every continuation, also replay-only.`
     - **Fix:** `Frame caps rise after every tested continuation, including replay-only.`
  5. P3: `Partial today (q: 0.61-0.79 with donor-language voices, 0.26-0.47 with host voices).`
     - **Problem:** Unnamed metric, no twin false alarm, and omits that probe validity under voice shift is uncalibrated.
     - **Fix:** `Apparent partial access on q (marked recall 0.61–0.79 donor voices vs 0.26–0.47 host voices; twin FAs and coverage in report; INCONCLUSIVE until probe validity under voice shift is bounded).`

### Finding 7 — HIGH — `FINDINGS.md` (Demonstrated table, Measured once, Limits, Negative)
- **Exact overstating / incomplete sentences:**
  1. Demonstrated row 1: `Acquisition of Kabyle q and zˤ in a 1,000-step continuation against matched replay-only controls (q +0.53 [0.41, 0.65] and +0.57 [0.43, 0.71]; zˤ +0.42, +0.58; twin false alarms fall) | corrected trainer, three flat seeds, hybrid, shuffled`
     - **Problem:** Lists `zˤ` as demonstrated acquisition without scoping to *markedness detection*; omits CIs for `zˤ`, raw recall/FA/coverage, and lumps the defective `shuffled` arm into `zˤ` scope.
     - **Fix:** Scope left column to `Seen acquisition of Kabyle q and zˤ markedness ... (delta recall vs replay-only: q +0.53 [0.41, 0.65], +0.57 [0.43, 0.71]; zˤ +0.42 [CI], +0.58 [CI]; twin FAs and coverage in report)` and right column to `corrected trainer; three flat seeds, hybrid, and shuffled (shuffled valid for q only: NDR-01)`.
  2. Demonstrated row 2: `Shuffled-feature encoders acquire SEEN segments too | ... holds as written for q|k only (ledger NDR-01)`
     - **Problem:** Left column generalizes (`SEEN segments`) what the right column restricts to `q|k only`.
     - **Fix:** Left column: `Shuffled-feature encoder acquires seen q (q|k) too`.
  3. Demonstrated row 3: `Encoders tie on seen-language phone error (.250-.254) | any injective code suffices on seen languages`
     - **Problem:** Violates `AGENTS.md` Rule 1 (`tie` claims equivalence without an equivalence interval) and overgeneralizes 4 tested arms (one defective) to `any injective code`.
     - **Fix:** `Tested encoder arms achieve similar seen-language phone error (.250–.254; no advantage detected on seen languages; equivalence not formally bounded)`.
  4. Measured once: `**Held-out composition**: with zˤ held out, hybrid recall 0.73 [0.66, 0.80], false alarm 0.04 (150 tokens, 122 speakers); flat 0.20, shuffled 0.22, atomic with analogical row 0.27.`
     - **Problem:** Heading presupposes `composition`; omits twin FAs/CIs/coverage for flat/shuffled/atomic and flags `shuffled` defect only later.
     - **Fix:** Rename heading to `**Held-out zˤ markedness rate (candidate composition; 1 seed)**`, add twin FAs and coverage for all four arms, and tag `shuffled 0.22 (defective map: NDR-01)`.
  5. Limits (Cross-voice & Stopping) and Negative (`Symmetric twin margin`):
     - `q 0.61-0.79 ... 0.26-0.47` and `q −0.33 [−0.47, −0.22]` omit which metric is reported (and twin FAs for cross-voice).
     - `Stopping regresses after any continuation` → `after every tested continuation`.
     - Section headings (`Demonstrated`, `Measured once`, `No difference shown`) do not match the defined evidence classes on line 3 (`MEASURED`, `INCONCLUSIVE`, `HYPOTHESIS`); align headings with the four canonical classes.

### Finding 8 — LOW — `docs/objectives.md` vs `AGENTS.md` & `README.md`
- **Problem:** `AGENTS.md` and `README.md` state `no per-language models`, whereas `docs/objectives.md` softens item 5 to `depend as little as possible on language-specific models` (while `docs/architecture.md` uses a low-rank language FiLM inside the single shared model).
- **Fix:** In `docs/objectives.md` item 5: `5. use one shared model (no per-language models) with minimal dependence on language conditioning and the voice prompt;`.

---

## 3. Handover risks (first session of a new CLI agent)

### Finding 9 — BLOCKER — `STATE.md` (self-contradictory commit-ID history)
- **Risk:** Line 7 claims `same commit ids up to 4a88d03`, while line 9 says commit IDs differ from the first filtered commit onward and cites `4a88d03` as an *original* ID (`reproducibility.md` agrees: `grep ^4a88d03 docs/provenance/COMMIT_MAP_20261211.tsv`). A new agent will run `git show 4a88d03`, fail, and assume broken history.
- **One sentence & file (`STATE.md`, replacing lines 6–10):**
  `This repository is the canonical home of UPB from 2026-12-11 (public at https://github.com/mynah-org/upb); because generated audio, small checkpoints, snapshot archives and one local log were filtered from published history, commit ids from the first filtered commit onward (including 4a88d03) differ from the former nested checkout and must be resolved via docs/provenance/COMMIT_MAP_20261211.tsv.`

### Finding 10 — HIGH — `docs/dgx.md` (confusing repo `queues/` & `scripts/` with live worker trees)
- **Risk:** The repo contains top-level `queues/` (4 files), `scripts/eval_upb_native.py` (which differs from worker `v2/eval_upb_native.py`), `experiments/r9/`, `EVIDENCE.json`, and `working/`. A new agent cloned into `~/upb` on a worker will edit repo files thinking the running queue executes them, or edit `$R9` directly and break hash-pinning, or add jobs to repo `queues/`.
- **One sentence & file (`docs/dgx.md`, directly above the path table):**
  `The git repository (and its top-level queues/, scripts/ and EVIDENCE.json) is never executed in place by the workers: live queues are under ~/upb-remote-evacuation-20261129/..., live code is hash-pinned under $R9 (never edit in place), and unvalidated code must be staged to $STAGE/gap_cycle_20261211 via stage.sh.`
  *(Also add to `docs/INDEX.md`: `Top-level queues/, overnight/, working/, legacy_vast_audits/, artifacts/, EXPERIMENTS.* and EVIDENCE.json are historical records, not live worker queues or the active audit ledger.`)*

### Finding 11 — HIGH — `docs/dgx.md` (`PEER_QUEUE_SNAPSHOT` undefined; cross-machine budget race)
- **Risk:** `budget_guard.py` requires `PEER_QUEUE_SNAPSHOT`, but no file states its path, how to refresh it from the peer DGX, or a staleness limit. A new agent will pass a stale snapshot (or omit the peer's running/pending hours) and overshoot the 60 GPU-h ceiling.
- **One sentence & file (`docs/dgx.md`, under `Budget`):**
  `Before running budget_guard.py or releasing entries on either worker, copy the peer worker's live queue JSON to a fresh local snapshot path (recording its UTC mtime) and fail closed if the peer is unreachable or the snapshot is older than 5 minutes.`

### Finding 12 — HIGH — `docs/dgx.md` (worker ledger reinstall & evidence-root mismatch)
- **Risk:** Workers hold the 260-finding ledger while the repo holds 346 findings (`STATE.md`). No document gives the install procedure; a new agent will either run gated stages against the stale 260-finding ledger (bypassing 86 findings) or blindly overwrite `$R9/audit/AUDIT_LEDGER.json` without matching `$R9/runs/AUDIT-EVIDENCE/` files (locking all gates).
- **One sentence & file (`docs/dgx.md`, under `Ledger gate`):**
  `Update $R9/audit/AUDIT_LEDGER.json on both workers only together with the matching worker-side test evidence under $R9/runs/AUDIT-EVIDENCE/, never edit the deployed JSON in place, and verify audit_ledger.py gate passes before releasing any gated stage.`

### Finding 13 — HIGH — `docs/dgx.md` (worker 1 vs worker 2 scorer asymmetry — OWN-41 & STIT skew)
- **Risk:** `docs/dgx.md` opens with `Two DGX machines of equal standing`, while the warning that panel readouts must run on worker 1 only (OWN-41, differing probe scorers and STIT revisions) is buried at the bottom of `docs/evaluation.md`. A new agent scheduling readouts from `dgx.md` will split readouts across `dgx` and `dgx2`, contaminating cross-arm comparisons.
- **One sentence & file (`docs/dgx.md`, immediately after line 3):**
  `Until OWN-41 and STIT revision parity are verified on both hosts, schedule all panel readouts on worker 1 (dgx) only and record the STIT and scorer hashes in each job's provenance.`

### Finding 14 — MEDIUM — `STATE.md` (frozen nested checkout warning buried in `docs/coordinator.md`)
- **Risk:** The rule `do not commit to mynah-s2s/research/upb` exists only in `docs/coordinator.md` stage 7. An agent running on the dev laptop for a non-coordinator task will never read `coordinator.md` and may commit to the old checkout or misresolve historical `research/upb/` paths.
- **One sentence & file (`STATE.md`, under `Repository`):**
  `The former nested checkout (mynah-s2s/research/upb, frozen at original commit 4a88d03) is read-only until owner-confirmed retirement: never edit or commit there, and resolve historical research/upb/... paths from this repository's root.`

### Finding 15 — MEDIUM — `docs/testing.md` (bulk-releasing unvalidated wrappers & bare `pytest`)
- **Risk:** `TONIGHT_PLAN.md` warns that `run_iv_panel.sh` and `run_eos_dump.sh` have never run on GPU and must be canary-tested one entry at a time, and `pitfalls.md` warns against bare `pytest` on the dev machine. Neither guard is enforced at the top of `docs/testing.md` or `STATE.md`.
- **One sentence & file (`docs/testing.md`, top of file):**
  `Never run bare pytest on the development machine (name pure test files explicitly; importorskip does not skip if torch is installed), and on a worker never bulk-release entries using an unvalidated wrapper until ONE canary entry's output files have been inspected.`

---

## 4. `docs/coordinator.md` and `tools/coordinator/run_agent.sh`

### Architectural assessment
- **Is the deterministic vs. agent separation sound?**
  - **In principle, yes:** keeping training, evaluation, budget enforcement, ledger gating, and recovery deterministic while limiting the LLM to reading/deciding/invoking tools is the right design.
  - **In current implementation, no — two fundamental contradictions break it:**
    1. **Split-brain two-machine plan (`docs/coordinator.md` Unverified assumptions, row 5):** `"a second worker's agent uses its own checkout and its own lane"`. Two independent writing agents with two separate checkouts will (a) diverge `STATE.md`, `FINDINGS.md`, and `AUDIT_LEDGER` with no sync/merge path, (b) race on the shared 60 GPU-h ceiling using stale `PEER_QUEUE_SNAPSHOT`s, and (c) queue duplicate experiments.
    2. **Sandbox deadlock (`run_agent.sh` lines 48–49):** `codex -s workspace-write` restricts writes to `$ROOT` and blocks network/external paths — meaning a write-mode agent **cannot** invoke `qadd`/`qrelease` (writing `~/upb-remote-evacuation-20261129/...`), `stage.sh` (writing `$STAGE`), `budget_guard.py` (writing `$R9`), or `ssh dgx2`! Conversely, disabling `-s workspace-write` gives the agent full shell access to push, delete runs, and edit `budget_ceiling.json`.

### Smallest sound design for two unattended lab machines
1. **Single coordinator on worker 1 (`dgx`), worker 2 (`dgx2`) queue-only:** Only `dgx` runs the coordinator agent against one canonical checkout (`~/upb`). `dgx2` runs only the deterministic queue daemon (`start_worker.sh` / `night_keeper.sh`). All planning, `STATE.md` commits, budget checks, and `qadd`/`qrelease` for *both* lanes are serialized through `dgx` (reaching `dgx2`'s queue via SSH). Failover to `dgx2` is manual (owner-flipped) so split-brain is impossible.
2. **Deterministic broker for external mutations (see Section 5):** The agent runs inside a restricted workspace/user and triggers queue/staging/CPU-prep operations only through a tiny `upb-broker` command owned by the lab-owner user that enforces: live peer-queue fetch (fail-closed if `dgx2` unreachable), `budget_guard.py`, `audit_ledger.py gate`, and owner-signed plan approval (`L3-18`).
3. **Deterministic tick wrapper (`run_loop_tick.sh`, ~40 lines) around `run_agent.sh`:**
   - **Event-driven wake:** hash both live queues + `STATE.md` + `HEAD`; if unchanged since the last completed turn (and no new owner task file exists), exit 0 without calling any LLM.
   - **Pre-turn gate:** verify `disk >= 100 GB`, clean `git status --porcelain`, no `PAUSE_*` sentinel, and `< MAX_TURNS_PER_DAY` (e.g. 6).
   - **Post-turn gate:** if `git status --porcelain` is dirty or turn failed, dump `git diff` to `$OUT/uncommitted.patch`, increment consecutive-failure counter; at `>= 2` failures (or on any `AUTH_EXPIRED` classification), touch `PAUSE_COORDINATOR` and stop the loop.
   - **Auth/provider health:** separate lightweight auth check; recognize that in write mode `agy` is skipped so there is **no write-mode fallback** unless a second tool-using CLI is configured (document this honestly instead of claiming partial fallback works for autonomous loops).

### Script & plan defects (exact line and fix)

### Finding 16 — BLOCKER — `docs/coordinator.md` (Unverified assumptions table, rows 5–6)
- **Problem:** Claims `"a second worker's agent uses its own checkout and its own lane"` prevents conflicting writes and duplicate GPU jobs, and `"an agent has no other path to the GPU"`. Both are false: two checkouts split-brain state/budget/jobs, and an unsandboxed agent on the worker has direct CUDA/SSH/filesystem access.
- **Fix:** Replace rows 5–6 with the single-coordinator design (coordinator runs on `dgx` only; `dgx2` runs queue worker only; live peer-queue fetch + `upb-broker` + OS-level GPU/file permissions enforce budget, gates, and no direct GPU path).

### Finding 17 — BLOCKER — `tools/coordinator/run_agent.sh` (lines 48–50, 29)
- **Problem:** (a) `-s workspace-write` blocks writes outside `$ROOT` (`qadd`, `qrelease`, `stage.sh`, `$OUT/answer.md` if `$OUT` is outside `$ROOT`) and blocks SSH to `dgx2`, while placing `$OUT` inside `$ROOT` pollutes the git working tree that a write agent commits. (b) `timeout "$TIMEOUT"` sends `SIGTERM` without `-k`, so a hung child ignoring `SIGTERM` never terminates.
- **Fix:**
  - Require `$OUT` outside `$ROOT` in write mode (so run artifacts are never committed).
  - Pass task prompt over stdin (or `--add-dir` / explicit broker socket for worker mode) instead of assuming `$OUT/task.md` is readable inside the sandbox; verify `--mode write` end-to-end on ARM64 with the broker before enabling any loop.
  - Replace `timeout "$TIMEOUT"` (lines 49, 54) with `timeout -k 30 "$TIMEOUT"` (and check `command -v timeout` upfront).

### Finding 18 — HIGH — `tools/coordinator/run_agent.sh` (lines 30–38)
- **Problem:** (a) `LOCK="$ROOT/.git/upb-agent.lock"` fails in git worktrees where `.git` is a file. (b) Lines 32–36 have a classic TOCTOU race: two agents both see a dead PID, A deletes the lock and creates a new one, then B executes `rm -f "$LOCK"` (deleting A's live lock!) and acquires a second simultaneous write lock. (c) `kill -0` is vulnerable to PID reuse and empty/corrupt lock files.
- **Fix:** Replace lines 30–39 with kernel-managed `flock`:
  ```bash
  GIT_DIR=$(git -C "$ROOT" rev-parse --git-dir)
  LOCK="$GIT_DIR/upb-agent.lock"
  if [[ "$MODE" == write ]]; then
    exec 9>"$LOCK"
    if ! flock -n 9; then
      echo "another agent holds the write lock: $(cat "$LOCK" 2>/dev/null || true)" >&2; exit 6
    fi
    printf '%s %s %s\n' "$$" "$(date -u +%FT%TZ)" "$OUT" >&9
  fi
  ```
  (Kernel releases the lock automatically on exit, `SIGTERM`, or `SIGKILL`; no stale-lock race possible.)

### Finding 19 — HIGH — `tools/coordinator/run_agent.sh` (lines 51–54)
- **Problem:** (a) Line 53 allows `$TASK` up to `150000` bytes, then line 54 passes `"$(cat "$TASK")"` as a single `argv` argument. On standard 4 KB-page Linux (ARM64 Ubuntu), `MAX_ARG_STRLEN` is `32 * 4096 = 131,072` bytes — tasks between 128 KiB and 150 KB crash with `E2BIG (Argument list too long)`. (b) `agy` never receives `$PREFIX` (missing `Mode: read-only` and `NOT VERIFIED` requirement, contradicting line 7).
- **Fix:** Lower the byte guard to `120000` (leaving headroom for `$PREFIX` and environment under 128 KiB) or pass via stdin if `agy` supports it, and prepend a read-only prefix:
  ```bash
  [[ $(wc -c < "$OUT/task.md") -lt 120000 ]] || { echo "agy: task over 120 KB (Linux MAX_ARG_STRLEN / truncation risk); skipped" >> "$OUT/log.txt"; rc=1; continue; }
  AGY_PREFIX="Mode: read-only. End your answer with a section 'NOT VERIFIED' listing what you could not check."
  ( cd "$ROOT" && timeout -k 30 "$TIMEOUT" agy -p "$AGY_PREFIX"$'\n\n'"$(cat "$OUT/task.md")" --effort "$EFFORT" > "$OUT/answer.md" 2>> "$OUT/log.txt" < /dev/null ) || rc=$? ;;
  ```

### Finding 20 — HIGH — `tools/coordinator/run_agent.sh` (lines 41–59)
- **Problem:** (a) No pre-turn / post-turn clean-worktree check in `write` mode: if provider 1 partially edits the repo and fails (or exits without committing), a subsequent provider or next cron tick runs on corrupted dirty state. (b) `$OUT/answer.md` is not cleared at the start of each provider iteration, risking stale output carryover. (c) No classification of auth expiry vs quota vs timeout, so a cron loop keeps hammering an expired session. (d) Line 42 `for p in $PROVIDERS` relies on unquoted word-splitting and line 49 `${UPB_CODEX_MODEL:+-m "$UPB_CODEX_MODEL"}` is fragile if a model string has spaces.
- **Fix:**
  - Before the loop in write mode: `[[ -z "$(git -C "$ROOT" status --porcelain)" ]] || { echo "refusing write turn on dirty working tree" >&2; exit 7; }`
  - At top of loop: `rm -f "$OUT/answer.md"` and use `read -r -a PROV_ARR <<< "$PROVIDERS"` plus an explicit `cmd=(codex exec ...)` array.
  - In write mode, refuse falling through to a second provider if `git -C "$ROOT" status --porcelain` became non-empty after a failed attempt (exit 8 instead).
  - After the loop, grep `$OUT/log.txt` for auth/401/login-expired patterns and record `failure_class` (`OK|AUTH_EXPIRED|QUOTA|TIMEOUT|DIRTY_TREE|FAILED`) in `run.json` (exit code 5 on `AUTH_EXPIRED` so the caller halts the cron loop).

### Finding 21 — MEDIUM — `tools/coordinator/run_agent.sh` (lines 14–27 & 60–65)
- **Problem:**
  1. Lines 14–21: `while [[ $# -gt 2 ]]; do` misparses missing positional args (`run_agent.sh --mode write` sets `TASK=--mode`, `OUT=write`) and misparses missing option values.
  2. Line 27: `test -s "$TASK"; test ! -e "$OUT"` exits 1 silently under `set -e` with no diagnostic.
  3. Lines 60–65: `run.json` omits `start_commit`, `dirty_after`, `started_utc`, `duration_s`, `hostname`, `failure_class`, and does a non-atomic write without `with open(...)`.
- **Fix:**
  - Replace lines 14–22 with standard flag parsing (`while [[ $# -gt 0 ]]; do case "$1" in --mode) MODE=${2:?}; shift 2 ;; ... --) shift; break ;; -*) echo "unknown option $1" >&2; exit 2 ;; *) break ;; esac; done; [[ $# -eq 2 ]] || { echo "usage: ..." >&2; exit 2; }; TASK=$1; OUT=$2`).
  - Replace line 27 with explicit stderr checks (`[[ -s "$TASK" ]] || { echo "missing/empty task: $TASK" >&2; exit 2; }`, `[[ ! -e "$OUT" ]] || { echo "OUT_DIR exists: $OUT" >&2; exit 2; }`).
  - Capture `START_HEAD=$(git -C "$ROOT" rev-parse HEAD)` and `START_UTC`, check `DIRTY=$(git -C "$ROOT" status --porcelain | wc -l)`, and write `run.json.tmp` then `os.replace` to `run.json`.

---

## 5. Authorisation boundary (`docs/coordinator.md`, final paragraph)

### Finding 22 — BLOCKER — `docs/coordinator.md` (Unenforceable boundary; both too wide and ambiguous)
- **Assessment:**
  - **Unenforceable as written:** Every prohibition (`may not push`, `change the ceiling`, `delete`, `touch provenance`, `release only entries of a plan the owner approved`) is currently pure prompt text. There is no machine-verifiable definition of an "owner-approved plan" (since `TONIGHT_PLAN.md` is an ordinary repo file the agent can edit; `STATE.md` flags `signed authorisation file (L3-18)` as an unresolved blocker, yet `coordinator.md` does not wire it into the boundary).
  - **Too wide:**
    - `"may read everything"` exposes SSH private keys, provider tokens, and non-UPB directories on the host. Restrict to the UPB repo, `$R9` readouts/queues/logs, and `$STAGE`.
    - `"add HELD entries"` without schema/template validation and a queue cap lets a runaway agent flood queues or inject arbitrary shell commands into a HELD entry.
  - **Too narrow / ambiguous:**
    - Silent on **code edits** (`upbn/`, `experiments/r9/next/`), **ledger updates** (`build_ledger.py`), **`FINDINGS.md`**, **local `git commit`**, and **staging (`stage.sh`)**. An unattended agent should explicitly be restricted to **campaign operator** scope (readouts, local commits to `STATE.md` and `reviews/<date>_.../`, and releasing owner-approved entries); any code or ledger-rule changes belong on a separate `agent/*` branch that cannot be deployed to `$R9` without owner review.
- **What MUST be enforced by code / OS permissions (not instruction):**
  1. **OS user separation (`upb-agent` vs `upb-owner`):** `$R9/audit/budget_ceiling.json`, `$R9/audit/AUDIT_LEDGER.json`, `$R9/v2/`, `$R9/v3/`, `$R9/runs/` (existing checkpoints/provenance), and live queue JSONs are owned by `upb-owner` and **read-only** to `upb-agent`.
  2. **No direct GPU access:** `upb-agent` has no CUDA device permissions (not in `video`/`render`, plus device cgroup / `CUDA_VISIBLE_DEVICES=""`), so the queue daemon is physically the only path to the GPU.
  3. **No push credentials:** `upb-agent` has no GitHub push token or writable SSH deploy key (HTTPS pull-only remote; local `pre-push` hook only as secondary defense).
  4. **Narrow deterministic broker (`sudo -u upb-owner /usr/local/bin/upb-broker`):** The only way `upb-agent` can mutate queues or stage code:
     - `release <entry_id>`: verifies `<entry_id>` and its exact command SHA256 against an **owner-signed plan manifest** (`L3-18`, verified against a `upb-owner`-owned public key), fetches `dgx2`'s live queue (fail-closed), runs `budget_guard.py` against `upb-owner`'s `budget_ceiling.json`, and runs `audit_ledger.py gate`.
     - `add-held <json>`: validates schema, enforces `status=HELD` and max queued count.
  5. **Protected repo paths & loop circuit breaker:** Wrapper rejects unattended commits touching `AGENTS.md`, `docs/provenance/`, `docs/history/`, `tools/coordinator/`, or `experiments/r9/v3/`, and halts on dirty tree, `AUTH_EXPIRED`, `>= 2` consecutive failures, `< 100 GB` disk, or daily turn cap.
  6. **Credential isolation:** Provider CLI credentials live in `~upb-agent/.config` (`0600`), outside the repo and `$OUT`, never passed into git or task files.

---

## Five changes to make first

1. **Fix `STATE.md`'s commit-ID contradiction and add the frozen-checkout rule (Findings 9, 14)** — takes 2 minutes and prevents the very first fresh agent from failing on `4a88d03` or committing into `mynah-s2s/research/upb`.
2. **Correct the scientific overstatements in `docs/objectives.md`, `PLAN.md`, `FINDINGS.md`, and `README.md` (Findings 4–7)** — specifically: demote held-out composition from `MEASURED once` to `HYPOTHESIS`, demote cross-voice access to `INCONCLUSIVE`, record the parent-language EOS regression alongside phone preservation, qualify `zˤ` as markedness detection (not identity), flag the defective shuffled control inline, and stop claiming present-tense capabilities in `README.md`.
3. **Patch `AGENTS.md` with zero net line growth (Findings 1–3)** — make `Session start`/`Session end` read-only safe, state that the repo is PUBLIC, add `$STAGE/cpu.sh` (unified-memory freeze) + no bare `pytest` + single-canary release + Rule 7 single-model fallback, and resolve the git-identity vs person-name tension.
4. **Update `docs/dgx.md` and `docs/INDEX.md` with the operational handover guards (Findings 10–13)** — separate repo `queues/`/`scripts/`/`EVIDENCE.json` from live `$R9` and `~/upb-remote-evacuation-20261129/...`, document `PEER_QUEUE_SNAPSHOT` refresh/staleness, document safe worker ledger+evidence installation, and put the `dgx`-only panel-readout rule (OWN-41) at the top of `dgx.md`.
5. **Redesign `docs/coordinator.md` to single-coordinator (`dgx` only) + OS-enforced `upb-broker`, and fix `tools/coordinator/run_agent.sh` (Findings 16–22)** — replace the racy lock with `flock`, cap `agy` under 120 KB (`MAX_ARG_STRLEN`) with prefix, add `timeout -k 30`, clean-tree/auth-expiry/circuit-breaker checks, and resolve the `workspace-write` vs worker-tools deadlock before testing anything unattended on ARM64.
