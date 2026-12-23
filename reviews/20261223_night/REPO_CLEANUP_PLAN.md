# Public repo cleanup plan — 2026-12-23 (local audit, uncommitted)

Scope: tracked files at HEAD on `main` (`374251c9`), local Mac only. No push, no
commit, no history rewrite in this pass. Removals are staged deletions
(`git rm -r`, uncommitted) for the coordinator to review and commit.

Protected tonight and untouched by removals: `reviews/20261223_night/`
(except this new plan file), `reviews/20261223_a2acoustic/`,
`reviews/20261223_mac_research/`, `reviews/20261222_neon_h1/`.
No code under `docs/`, `upbn/`, `experiments/`, `tests/`, `standalone/`,
`scripts/`, `runtime/` was modified.

This file contains no literal LAN addresses and no secret values: sensitive
hits are reported as patterns, file paths and redacted counts only
(first octet only).

## 1. Inventory (tracked files only, `git ls-files`)

Total tracked: **16,392 files**. Working-tree sizes of tracked files.

| Top-level dir | Tracked files | Size |
|---|---:|---:|
| `reviews/` | 15,272 | 1.6 GiB |
| `artifacts/` | 59 | 7.1 MiB |
| `experiments/` | 385 | 3.8 MiB |
| `docs/` | 75 | 1.9 MiB |
| `tests/` | 135 | 1.7 MiB |
| `integration/` | 157 | 982 KiB |
| `scripts/` | 143 | 918 KiB |
| (root files) | 12 | 772 KiB |
| `tools/` | 31 | 328 KiB |
| `overnight/` | 19 | 299 KiB |
| `upbn/` | 14 | 281 KiB |
| `queues/` (top-level) | 4 | 166 KiB |
| `releases/` | 22 | 157 KiB |
| `runtime/` | 9 | 119 KiB |
| `standalone/` | 23 | 114 KiB |
| `data/` | 2 | 111 KiB |
| `working/` | 12 | 51 KiB |
| `output/` | 3 | 37 KiB |
| `inference/` | 2 | 25 KiB |
| `legacy_vast_audits/` | 7 | 14 KiB |
| `runs/` | 1 | 9 KiB |
| `config/` | 4 | 8 KiB |
| `.github/` | 1 | 4 KiB |

Root files: `.gitignore`, `AGENTS.md` (27 KiB), `EVIDENCE.json` (2 KiB),
`EXPERIMENTS.jsonl` (324 KiB), `EXPERIMENTS.md` (39 KiB), `FINDINGS.md`
(61 KiB), `LICENSE`, `PLAN.md` (166 KiB), `README.md`, `STATE.md` (151 KiB),
`THIRD_PARTY.md`, `prosody_sources_20261214.sha256`.

### Reviews breakdown

- 248 dated subdirs under `reviews/` (plus `reviews/templates/`).
- Protected tonight: 115 files, 6.6 MiB
  (`20261223_night` 9/94 KiB before this plan, `20261223_a2acoustic` 20/194 KiB,
  `20261223_mac_research` 20/362 KiB, `20261222_neon_h1` 66/6.0 MiB).
- All other reviews content: **15,157 files, 1.6 GiB**.
- Bulk is audit evidence mirrors: any `*/evidence/` path under `reviews/`
  accounts for **11,638 files, 1.4 GiB**. Largest single dated dirs:
  `20261205_overnight` 4,570 files / 633 MiB,
  `20261204_audit` 5,008 files / 599 MiB,
  `20261204_independent` 1,704 files / 162 MiB,
  `20261206_upb_morning` 56 files / 62 MiB,
  `20261218_storageaudit` 41 files / 50 MiB.
- The ledger dir `reviews/20261210_neon_r3_audit/` is small
  (27 files, 1.5 MiB) and is live (see section 3).

### Extensions and large files

By tracked size: `.jsonl` 811 files / 825 MiB, `.json` 7,153 / 686 MiB,
`.txt` 1,003 / 63 MiB, `.md` 1,575 / 23 MiB, `.py` 2,521 / 21 MiB,
`.log` 1,791 / 15 MiB, `.csv` 790 / 8.5 MiB, `.pdf` 6 / 2.1 MiB.
There are **no tracked `.wav/.pt/.pth/.ckpt/.npz/.safetensors/.zip`
artifacts** (the existing `.gitignore` binary rules work). The bulk is
generated JSON/JSONL/log evidence output, much of it duplicated across
the `20261204_audit`, `20261204_independent` and `20261205_overnight`
mirrors (identical evidence trees copied two to three times).
1,057 tracked files exceed 200 KiB (1.5 GiB together), almost all of
them evidence `.json/.jsonl/.txt` outputs under `reviews/`.
Track count of stray outputs: 1,791 tracked `.log` files and most of
the 811 tracked `.jsonl` files are evidence outputs, not source.

All tracked PDFs (6):

- `output/pdf/upb_technical_report_20261214.pdf` (15 KiB)
- `output/pdf/upb_g1_research_preview_20261214.pdf` (12 KiB)
- `output/pdf/upb_vision_progress_20261214.pdf` (10 KiB)
- `reviews/20261221_overview_v3/UPB_project_overview_v3.pdf` (1.0 MiB)
- `reviews/20261211_morning/report/UPB_REPORT_20261209_11.pdf` (496 KiB)
- `reviews/20261211_morning/report/UPB_REPORT_20261209_12.pdf` (642 KiB)

### No-tracked checks

- `__pycache__` tracked: **0 files** (correctly ignored already).
- `config/local.env` tracked: **no**. `git check-ignore` confirms
  `.gitignore` line 3 (`config/local.env`) covers it, and the tracked
  files are only `config/local.env.example`,
  `config/standalone.env.example`, `config/storage_policy.json`,
  `config/storage_milestones.json`.
- `.env` tracked: only the two `.example` files above.

## 2. Sensitive / internal content scan (tracked files, redacted)

Method: private-IPv4 regex (`10.x.x.x`, `192.168.x.x.x`, `172.16–31.x.x`),
home-path regex (`/Users/<name>/`), keyword scan
(`api_key|access_token|secret|password|passwd|hf_token`), and a
live-credential-shaped scan (`hf_…`, `ghp_…`, `sk-…`, `AKIA…` long tokens).
Binary-extension files were skipped in the first pass; files over 5 MiB
(47 files, 463 MiB) were then checked separately for private IPs
(0 hits). Values are never reproduced here.

### Private IPv4 patterns — class (a), actual LAN detail

5 files, 17 occurrences, **all under `reviews/`** (first octets:
`192.x.x.x` 9 hits, `10.x.x.x` 8 hits, `172.16–31.x.x` 0 hits):

- `reviews/20261213_prepublish/NEON.md` — 12 hits
- `reviews/20261205_consolidation/evidence/disk_retention/dgx_disk_retention_audit_20261205.md` — 2 hits
- `reviews/20261204_audit/evidence/workerA/regression/kab_realign/copy_from_b.sh` — 1 hit
- `reviews/20261204_independent/evidence/workerA/regression/kab_realign/copy_from_b.sh` — 1 hit
- `reviews/20261205_overnight/evidence/workerA/code/kab_realign/copy_from_b.sh` — 1 hit

Classification: **(a)** real LAN addressing detail (host-copy script and
disk-retention audit). All five files are in the removal set below.
**Kept core is clean**: `upbn/`, `tests/`, `standalone/`, `docs/`,
`inference/`, `config/` have 0 private-IP hits and 0 home-path hits.

### Home paths (`/Users/<name>/`) — class (b) internal detail

78 files, 1,693 occurrences:

- `reviews/`: 72 files, 1,680 hits (mostly `out/codex_run.log` agent
  transcripts and migration/storage logs that embed absolute local paths).
- `integration/`: 3 files, 7 hits
  (`agentA_neon_fable/neon_exp1/READY_HANDOFF.md`,
  `.../neon_exp1/tests/test_exp1_cpu.py`,
  `.../neon_exp2/tests/test_exp2_cpu.py`).
- Kept files with hits: `AGENTS.md` 1 file / 4 hits (reviewer invocation
  paths), `EXPERIMENTS.jsonl` 1 / 1, `tools/release/prepublish_check.py`
  1 / 1 (the checker pattern itself — generic).
- All other kept code areas: 0 hits.

Classification: **(b)** internal-detail leakage, concentrated exactly in
the evidence/agent-log material proposed for removal. The three kept
residuals (`AGENTS.md`, `EXPERIMENTS.jsonl`, the checker itself) need an
owner call; they are not removed in this pass (see section 4).

### Token / credential-like strings — no live credential found

- Keyword scan: 47 files / 200 hits. 40 files are under `reviews/`
  (prose plus two pasted HTML pages with 49 hits each); kept-code hits
  are the prepublish checker and its tests themselves
  (`tools/release/prepublish_check.py`, `tests/test_prepublish_check.py`,
  `tests/test_listening_gallery.py`) — those are detectors/fixtures that
  discuss token-like strings generically. Class **(b)**.
- Live-credential-shaped scan: 7 files / 18 pattern hits, all under
  `reviews/`, all classified **false positives** after redacted
  inspection: substrings (`sk-`/`hf_`) inside very large base64/JSONL
  review dumps (match lengths from thousands to hundreds of thousands
  of characters — not tokens), and two short example tokens (length
  32–35) quoted inside the prepublish review discussion itself.
  Files: `reviews/20261220_s61prep/REVIEW_gradprobe_opencode.jsonl`,
  `reviews/20261218_neon6c/REVIEW_6CCONFIRM_20261218.jsonl`,
  `reviews/20261218_neon6c/REVIEW_6DCONFIRM_20261218.jsonl`,
  `reviews/20261220_trackc/REVIEW_opencode.jsonl`,
  `reviews/20261213_adversarial/NEON_ADVERSARIAL_REVIEW.md`,
  `reviews/20261213_prepublish/NEON.md`,
  `reviews/20261222_tfrev3/opencode_review.jsonl`.
- **Stop-condition check: no file looks like a live credential/token
  value.** Nothing needed emergency escalation. All seven files are in
  the removal set anyway.

### LAN hostnames / SSH aliases

Generic machine names (`dgx`, `dgx1`, `dgx2`) appear throughout kept
docs and scripts as machine labels — acceptable per the brief, no
address attached in kept core (0 private-IP hits there). Kept scripts
reference worker paths/aliases without addresses
(e.g. `scripts/sync_ledger.py` ssh host aliases, `scripts/morning.sh`).
`STATE.md` (kept) has 0 private-IP and 0 home-path hits in this scan;
1 generic token-keyword hit (prose about tokens, class b).

## 3. Classification proposal

Legend: **KEEP** = needed to use/study UPB at HEAD. **REMOVE-FROM-HEAD** =
internal process, historical evidence, generated output or scratch; no live
code/test/CI reference (checked before classifying). **REVIEW** = owner call
needed; not removed in this pass.

Inbound-reference rule applied throughout: any candidate read, executed or
imported by kept code, tests or CI is **REVIEW/KEEP with the referencing
files named**, even when the bulk around it is removable. Comments,
docstrings and prose mentions in kept files do not block removal; they are
listed as dangling-reference follow-ups instead.

### Live references that constrain `reviews/` (checked file by file)

Kept even inside removal dirs, because kept code/tests/CI read them at HEAD:

- `reviews/20261210_neon_r3_audit/` (whole dir, 27 files) — **KEEP**.
  `.github/workflows/ci.yml` (Ledger consistency step) runs
  `reviews/20261210_neon_r3_audit/build_ledger.py` and greps for
  "ledger consistent"; `tests/test_audit_ledger.py` reads
  `AUDIT_LEDGER.json` from the same dir (and walks its git history);
  `experiments/r9/v3/audit_ledger.py` documents it as the finding ledger.
- `reviews/20261204_audit/evidence/workerA/regression/kab_acq/kab_probe.py`
  and `.../kab_probe_score.py` (2 files only) — **KEEP**.
  `tools/pinned.json` registers both as hash-pinned campaign tools and
  `tests/test_pinned_tools.py` reads those exact repo paths and verifies
  their digests. Everything else in `20261204_audit` is removable.
- `reviews/20261222_a3impl/readout_a3.py` (1 file) — **KEEP**.
  `tests/test_a3_decide.py` imports it by path
  (`_load_readout`) and reads its source. The rest of that dir goes.
- `reviews/20261220_s60/build_b3eos.py` and `build_r1.py` (2 files) —
  **KEEP**. `tests/test_s60_seed_glob.py` pins both builders by path.
  The rest of that dir (probe-work JSONL outputs) goes.
- `reviews/20261214_prosody/AUDIT_LEDGER.json` (1 file) — **KEEP**.
  `experiments/prosody/run_train.sh` defaults `UPB_LEDGER` to that path
  (env-overridable). The other 52 files in that dir are review prose/raw
  prompts and go; `build_milestone_pdfs.py` mentions two of them in
  generated-PDF text only (dangling prose, listed below).
- `reviews/20261213_ema/specs/` (8 files) — **KEEP**.
  `experiments/nc1/readout_ema.sh` reads `spec_w1_ema.json` /
  `spec_w2_ema.json` from there at runtime. The rest of that dir
  (tables/, review prose) goes.
- `reviews/templates/IMPL_REVIEW_PROMPT.md` (1 file) — **KEEP** as the
  slim template remnant of `reviews/` (no code reference; kept so the
  directory still has a documented purpose). Owner may drop it too.
- Protected tonight (untouched regardless):
  `reviews/20261223_night/`, `reviews/20261223_a2acoustic/`,
  `reviews/20261223_mac_research/`, `reviews/20261222_neon_h1/`.
- Also left untouched this pass: the remaining `reviews/20261223_*` dirs
  (`20261223_neon3`, `20261223_neon4`, `20261223_neon5`,
  `20261223_neon_arch`, `20261223_neon_night`) — they are tonight's working
  dirs (one already has another agent's untracked output), so they are
  **REVIEW** for the coordinator after tonight, even though only the four
  dirs above were formally protected.

Everything else under `reviews/` (all other dated dirs up to and including
2026-12-22, plus the non-kept files inside the five partial-keep dirs
above) is **REMOVE-FROM-HEAD**: dated review bundles, raw agent prompts
and answers, `out/`/`raw/` logs, and duplicated `evidence/` mirrors
(1.4 GiB). Prose-only references from kept files to removed review paths
exist in docstrings/comments of several `experiments/prosody/*.py`
modules, `upbn/*.py` headers and a few tests (e.g. `tests/test_keeper.py`,
`tests/test_tf_eos_v3.py` docstrings). Those are citations, not reads;
they will dangle after removal and are a docs/debt follow-up for the
coordinator (fixing them would mean editing `experiments/`, `upbn/`,
`tests/`, which this pass must not do). Two data-file pointers also go
dangling as prose: `experiments/UPB_NATIVE_B_QUEUE.json` /
`UPB_NATIVE_C_QUEUE.json` (`prereg:` field) and
`experiments/UPB_NATIVE_ENGLISH24L_LOCAL.yaml` comment, both citing
`reviews/20261205_sol_g2p_foundation/REPORT.md`.

### Top-level classification

| Path | Verdict | Reason |
|---|---|---|
| `upbn/`, `tests/`, `standalone/`, `scripts/`, `runtime/`, `experiments/`, `inference/`, `tools/`, `.github/` | KEEP | Code, tests, CI. Not modified. (`experiments/` prose citations to removed reviews dangle — follow-up.) |
| `docs/` core (excl. `docs/history/`) | KEEP | User/study documentation and registries. Not modified. |
| `config/` (examples + storage policy JSON) | KEEP | `local.env` already untracked and gitignored (verified). |
| `data/datasets/*.json` | KEEP | Dataset registries (owner: keep). |
| `releases/` (22 files) | KEEP | Model/release registries and cards; small; user-facing. |
| `reviews/` older dated dirs | REMOVE-FROM-HEAD (bulk) | 1.6 GiB internal review/evidence process; see partial keeps above. Protected tonight untouched. |
| `artifacts/` (59 files, 7.1 MiB) | REMOVE-FROM-HEAD | Campaign probe outputs (`campaign_20261130`), worker result JSONs, blind-listening pack incl. its private mapping. 0 live-code references to the tracked paths (scripts use `artifacts/` only as a worker-side output destination). |
| `integration/` (157 files, 982 KiB) | REMOVE-FROM-HEAD | Agent-integration experiment bundles (agentA/agentB/deepseek/fable/neon handoffs + self-contained experiment copies). 0 imports of it from kept code (kept-code hits for "integration/" are the unrelated `stit-integration` worker path). |
| `legacy_vast_audits/` (7 files) | REMOVE-FROM-HEAD | Legacy audit result JSONs. 0 references in kept code. |
| `working/` (12 files) | REMOVE-FROM-HEAD | `working/a20h_codex/` scratch experiment copy. 0 references from kept code/tests. |
| `overnight/` (19 files) | REMOVE-FROM-HEAD | Historical overnight handoff notes. Only kept-code mention is `scripts/morning.sh` listing a different repo's `overnight/` dir; it does not read this one. |
| `queues/` top-level (4 files) | REMOVE-FROM-HEAD | Historical queue snapshots. Live queues live on workers (`standalone.json`, `experiments/r9/`); kept scripts read worker queue paths, not these files. Docs mention the format historically. |
| `output/` (3 PDFs) | REMOVE-FROM-HEAD | Generated milestone PDFs. `experiments/prosody/build_milestone_pdfs.py` writes to `output/pdf` (dir is recreated by the tool; tracked PDFs are outputs). |
| `runs/` (1 file) | REMOVE-FROM-HEAD | Single `runs/AUDIT-EVIDENCE/tests_repo.json`. Kept-code `runs/AUDIT-EVIDENCE` references all target the worker-side `experiments/r9/runs/AUDIT-EVIDENCE`, not this top-level file. |
| `EVIDENCE.json` (root, 2 KiB) | REVIEW | Historical evidence pointer file. No kept code reads it. Small; owner call (propose remove with the reviews bulk). |
| `EXPERIMENTS.jsonl` + `EXPERIMENTS.md` (root) | REVIEW | `scripts/sync_ledger.py` reads/appends `EXPERIMENTS.jsonl` at HEAD (would need a code change first, out of scope); `docs/reproducibility.md` cites `EXPERIMENTS.md`. Internal run ledger with 1 home-path hit. Not removed this pass. |
| `docs/history/` (32 files, 928 KiB) | REVIEW — propose REMOVE | Handoff/log passages (`CODEX_HANDOFF`, session handoffs, logs, memory notes). 0 references from tests/CI/scripts. **Not executed here**: this pass must not modify `docs/`, and kept root docs (`AGENTS.md`, `FINDINGS.md`, `PLAN.md`, `STATE.md`, `docs/RELEASE_REGISTRY.md`) cite it in prose. Coordinator decision; if removed, replace with a one-line tombstone pointer. |
| `docs/provenance/` (3 files) | KEEP | Provenance receipts (HEAD exclusions/local artifacts lists) — study/reproducibility value, small. |
| Root `PLAN.md`, `STATE.md`, `FINDINGS.md`, `AGENTS.md` | KEEP (REVIEW content) | Repo memory/orchestration docs. Internal in tone; `STATE.md` scan-clean for IPs/home paths. Removing them is an owner-structure decision, not a cleanup deletion. `AGENTS.md` carries 4 home-path hits (residual, see section 2). |
| `*.pdf` anywhere | REMOVE-FROM-HEAD | All 6 tracked PDFs are generated outputs (3 in `output/`, 3 in reviews dirs). `.gitignore` gains `*.pdf`. |
| `*.log` / `*.out` / evidence `*.jsonl` tracked outputs | REMOVE-FROM-HEAD (via dirs above) | 1,791 `.log` files almost all inside reviews evidence/out dirs. Kept registries (`EXPERIMENTS.jsonl`, queue entries under `experiments/`) are exceptions already handled. |
| `__pycache__`, `.env` locals | already clean | 0 tracked `__pycache__`; `config/local.env` ignored. `.gitignore` extended below so removed categories cannot return. |
| Audit evidence dirs anywhere | REMOVE-FROM-HEAD | `reviews/*/evidence/` (11,638 files, 1.4 GiB) minus the 2 pinned probe files; `legacy_vast_audits/`; top-level `runs/AUDIT-EVIDENCE/`. Worker-side `experiments/r9/runs/AUDIT-EVIDENCE` is runtime output on workers, untracked here, unaffected. |

## 4. Execution (staged, uncommitted) and deliberate non-removals

Executed with `git rm -r` / batched `git rm -q` (staged deletions,
uncommitted; no commit, no push, no history rewrite):

- Top-level dirs removed whole: `artifacts/` (59), `integration/` (157),
  `legacy_vast_audits/` (7), `working/` (12), `overnight/` (19),
  `queues/` (4), `output/` (3 PDFs), `runs/` (1) — 262 files.
- `reviews/` bulk removed: 15,089 files (all dated dirs up to 2026-12-22
  except the keeps in section 3; this includes the 3 reviews-tree PDFs
  (the other 3 went with `output/` above), all `evidence/` mirrors
  except the 2 pinned probes,
  and the class-(a) LAN-detail files). Kept in the index under
  `reviews/`: 183 files = 14 individually kept files (section 3) +
  `20261210_neon_r3_audit/` (27) + `templates/` (1) + protected tonight
  (115) + remaining `20261223_*` tonight dirs (26) — counts at execution
  time, before this plan file itself is added.
- Total staged deletions: **15,351 files**. Index tracked count after:
  1,041 (16,392 at HEAD minus 15,351). Kept core counts unchanged in the
  index: `experiments/` 385, `scripts/` 143, `tests/` 135, `docs/` 75,
  `tools/` 31, `standalone/` 23, `releases/` 22, `upbn/` 14,
  `runtime/` 9, `config/` 4, `data/` 2, `inference/` 2, `.github/` 1,
  plus the 12 root files.
- `.gitignore`: appended the public-cleanup block (section 4 above);
  all pre-existing entries preserved. Staged together with this plan.
- Verification after execution:
  - `git status --short -- reviews/20261223_night
    reviews/20261223_a2acoustic reviews/20261223_mac_research
    reviews/20261222_neon_h1` shows no staged deletion or modification
    of pre-existing files in protected dirs (only this plan file, staged
    as an addition by design, plus pre-existing other-agent untracked
    scratch that was already untracked before this pass).
  - Note: HEAD moved during this pass (`374251c9` → `10c14c8f`, another
    agent's commit touching only `reviews/20261223_night/D1_RECEIPT.md`).
    No interaction with the staged deletions, which sit uncommitted on
    top. Recommendation for the committing coordinator: regenerate
    `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.json` (the builder
    rewrites `repo_tree_digest`) in the cleanup commit so the committed
    ledger matches the post-cleanup tree; the verification run here
    produced exactly that one-line digest change, which was restored
    rather than staged.
  - Pure tests that read kept review files pass on this Mac:
    `python3 -m pytest -q tests/test_pinned_tools.py
    tests/test_s60_seed_glob.py tests/test_a3_decide.py
    tests/test_audit_ledger.py` → **40 passed**. These cover the pinned
    probes, the s60 builders, `readout_a3.py` and the audit ledger.
  - CI ledger step simulated: `python3
    reviews/20261210_neon_r3_audit/build_ledger.py` →
    `ledger consistent: 449 findings`.
  - Not verified: full test suite, torch/GPU paths, worker behaviour
    (Mac-only pass; coordinator gate).

Deliberately NOT removed in this pass, with reasons:

- Protected tonight: `reviews/20261223_night/` (other files),
  `reviews/20261223_a2acoustic/`, `reviews/20261223_mac_research/`,
  `reviews/20261222_neon_h1/` — hard exclusion from the brief.
- Other `reviews/20261223_*` dirs — tonight's working dirs; REVIEW above.
- `reviews/20261210_neon_r3_audit/` — live CI + test (section 3).
- The 14 individually kept files inside removal dirs (section 3:
  2 pinned probes + `readout_a3.py` + 2 s60 builders +
  `20261214_prosody/AUDIT_LEDGER.json` + 8 ema specs) —
  live test/CI/runtime references. Plus the whole kept ledger dir
  `reviews/20261210_neon_r3_audit/` and `reviews/templates/`.
- `docs/history/` — REVIEW (must-not-modify-`docs/` constraint this pass;
  prose citations from kept root docs). Proposed removal recorded above.
- `EXPERIMENTS.jsonl/.md`, `EVIDENCE.json` — REVIEW (live script reference
  for the JSONL; owner call for the rest).
- Root `PLAN.md`/`STATE.md`/`FINDINGS.md`/`AGENTS.md` — repo memory files,
  referenced across kept docs; owner structure decision.
- Everything under `upbn/ tests/ standalone/ scripts/ runtime/
  experiments/ inference/ tools/ config/ data/ releases/ docs/` core —
  KEEP, and not modified.
- Untracked files (e.g. other agents' scratch in tonight dirs) — untouched.

`.gitignore` additions (existing entries preserved): top-level-only
patterns for the removed dirs so they cannot return, `*.pdf`, and
review-output patterns (`reviews/*/evidence/`, `reviews/*/out/`,
`reviews/*/raw/`). The evidence pattern does not untrack the two kept
pinned probe files (already tracked; ignore rules never untrack).

## 5. Remote branch inventory (read-only, after `git fetch origin`)

`git ls-remote --heads origin` and `git rev-list --count
origin/main..<branch>` on fetched refs. No branch was deleted.

| Branch | HEAD | Unique vs `origin/main` | Main ahead | Class |
|---|---|---:|---:|---|
| `main` | `374251c9` (2026-12-23) "Add D4 head-scan design note" | 0 | 0 | current |
| `archive/upb-dual-dgx-research-20261129` | `f467db6a` (2026-11-30) "Reconcile handoff commit provenance" | 0 | 1,369 | 0-unique, ancestor of main — safe to delete |
| `r6-objective` | `0dd8312f` (2026-12-12) "Keep two pinned mutation sites of the main pass unique" | 0 | 813 | 0-unique, ancestor of main — safe to delete |
| `readouts-20261214` | `3c5ce0a6` (2026-12-13) "Record handover readouts" | 1 | 566 | unique-but-merged-content: `git cherry` marks the 1 commit equivalent (`-`) to a main commit — safe to delete after a spot-check |
| `measures-20261213` | `cb96f0e0` (2026-12-14) "Harden M2b stop forensics contract" | 4 | 591 | unique-real-work (3 patch-unique + 1 merge) — needs owner decision |
| `trainer-rev7` | `475543f1` (2026-12-13) "Trainer revision 7 (branch): define the exclusion by the encoders' own feature vectors" | 6 | 736 | unique-real-work (6 patch-unique) — needs owner decision |
| `trainer-rev8a` | `d0fb7983` (2026-12-13) "Harden trainer checkpoint recovery" | 14 | 596 | unique-real-work (11 patch-unique + merges) — needs owner decision |

Local worktrees exist for `measures-20261213`, `readouts-20261214` and
`trainer-rev8a` (sibling checkouts) — deleting those remote branches
later also needs the local worktree/branch handled by the owner; this
pass deleted nothing.

## 6. Residual risks

- **History still contains the removed blobs.** This pass only adds staged
  deletions at HEAD. The 1.6 GiB of review evidence remains reachable in
  git history (and in the 0-unique/ancestor branches) until the owner
  authorises a history rewrite, which was explicitly out of scope. The
  class-(a) LAN-detail files therefore remain in past commits even after
  this cleanup lands; a public-history rewrite (or accepting that
  exposure) is an owner decision, ideally before wider announcement.
- **Worker checkouts are unaffected.** DGX deployed trees are pinned by
  hash and were not contacted (no SSH this pass). If workers sync from
  `main` later, the kept-files list in section 3 is what their
  CI/test/runtime paths depend on; worker-side runtime dirs
  (`runs/AUDIT-EVIDENCE` under `experiments/r9/`, live queues) are
  untracked outputs and unchanged.
- **Dangling prose citations.** Kept docs/code cite removed review paths
  and `docs/history/` remains. Tests were spot-checked for path reads
  (section 3 keeps), but a full test run is the coordinator's gate after
  review — this pass ran no test suite (Mac-only, no worker).
- **Kept residuals with internal detail**: `AGENTS.md` (4 home-path hits),
  `EXPERIMENTS.jsonl` (1 home-path hit, run ledger), `docs/history/`
  (proposed removal, not executed), root `STATE.md`/`PLAN.md` internal
  tone. All REVIEW items above.
- **Branches**: `measures-20261213`, `trainer-rev7`, `trainer-rev8a`
  carry patch-unique work not in `main`; do not delete without owner
  review of that work.
- `.gitignore` `*.pdf` means a future intentional PDF needs a deliberate
  force-add or a scoped exception — intended friction for outputs.


