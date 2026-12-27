# Pipeline audit — hardening from the 2026-12-26 night defects (PLAN §13.36)

Mac-only change, zero SSH/GPU/downloads. Owned files: fix in
`experiments/r9/qdryrun.py`, new `standalone/cmdrender.py`, new
`experiments/r9/next/panel_validate.py`, new `tests/test_qdryrun_render.py`,
this audit. No queue entry, builder in `reviews/`, deployed ledger or worker
code beyond the `qdryrun.py` fix was touched.

## 1. Defect table

| # | Night defect | Root cause (file:line) | Prevention implemented | Remaining risk |
|---|---|---|---|---|
| D1 | `qdryrun.py` crashes on worker: `AttributeError` at the `module_from_spec` call | `experiments/r9/qdryrun.py` `main()` (pre-fix lines 139-141): `spec_from_file_location` infers the loader from the suffix, so an extensionless worker copy returns `spec=None` and `module_from_spec(None)` dies with `'NoneType' object has no attribute 'loader'`. Reproduced locally: suffixless path -> `spec=None` -> same AttributeError; `.py` paths (all existing tests) never hit it | Explicit `SourceFileLoader` fallback when the inferred spec/loader is `None`; usage error and missing-source guard return exit 2 with a message instead of a traceback; regression tests (synthetic queue+entries dry run, extensionless source, usage) in `tests/test_qdryrun_render.py` | Deployed worker copies stay pre-fix until the next sync; a candidate source missing the `simulate()` API (`WAITING`, `DEFAULT_ALLOW`, `admission`, `apply_reconciliation`) still fails loud — intended |
| D2 | Tamil SCORE entries die at launch: worker `KeyError` / `WORKER_EXCEPTION`, empty run dirs (brace escaping) | Worker formats every string field once: `standalone/queue_worker.py:156-158` (`interpolate` -> `value.format(**ctx)`), ctx at `:283`. A literal `{"status": ...}` in the inline results writer is parsed as a format field; the builder's own `.format` ate one more escaping level (fixed form: `reviews/20261226_night/ta_prep/ta_screen_entries.py:136-139`) | New `standalone/cmdrender.py`: `render_command` (validate-then-format, `ValueError` never bare `KeyError`), `validate_command` (problems list vs the full worker ctx), `escape_literal` (shell-literal -> stored form). Exact Tamil case tested end-to-end: single-brace flagged, doubled form renders to a working `python3 -c` writer. Existing gate unchanged: `experiments/nc1/entry_preflight.py:395-415` (`format_braces`) | Builders not yet migrated to `escape_literal` (hand quadruple-bracing remains error-prone); `entry_preflight` checks `command`/`result_file` only, while the worker also formats `env` (`queue_worker.py:286`), `preflight` (`:318`), `source_identity` (`:297`) and `expect` (`:338`) |
| D3 | Tamil panel self-prompt: `prompt == target` on every row -> 0 admissible rows | Panel rows carried the target recording as their own prompt; pinned eval rejects it: `scripts/eval_upb_native.py:105-106` (`select_prompt` -> `prompt_is_target_recording`, realpath comparison) | New `experiments/r9/next/panel_validate.py` (fail-closed, exit 2): `realpath(prompt_audio) != realpath(audio)`, `prompt_ipa != ipa` when present, `prompt_source_filename != filename` when present, unique `filename`, audio+prompt existence, required fields + prompt admissibility mirroring `select_prompt` (`scripts/eval_upb_native.py:99-116`), incl. `self_prompt`/`split` overlap. Synthetic self-prompt panel fails; fixed panel passes (tests) | Paths are checked as written on the validating machine: a panel carrying worker `$HOME` paths must be validated on a worker (or path-rebased) — on the Mac it correctly fails closed with "audio not found", in the wrong venue |
| D4 | Stale GEN dirs / failed-attempt `results.json` residue blocks retries and misleads readouts | The worker's stale guard (`standalone/queue_worker.py:334`, result mtime < start-1s -> `STALE_RESULT`) only fires at read time, after the run; residue sitting in a gen dir before launch is invisible to it | `panel_validate.py --gen-dir DIR`: pre-existing `DIR/results.json` is a violation by default (`--gen-dir-warn-only` downgrades to a warning); tested both modes | Only `results.json` is checked; other residue (partial wavs, stale `eval_manifest.jsonl`) is still caught only by the GEN entry's `expect` counts after the fact |
| D5 | PLAST run-name collision: L1/L3/L4 (both seeds) shared run names -> same exp dirs | Queue entries cloned with identical run names/paths | No code change in scope; existing prevention stands: `experiments/nc1/entry_preflight.py:442-447` (`output_unique`) | Output paths are derivable only for known templates; raw-shell entries degrade to warnings |
| D6 | PLAST GEN contract violation: eval rev `e58f996` bundle vs current training sources -> `CONTRACT_VIOLATION` rc2, 0 audio | GEN entries pinned a stale eval revision (trainer sources had moved) | No code change in scope; night-of fix was procedural (GEN rev retargeted to the training checkout; same alignment rule adopted by the Tamil builder) | No preflight compares GEN rev against the TRAIN entry's revision — proposed follow-up check in `entry_preflight` |
| D7 | Stale worker copy of `ta_probe_multiclass.py` (`KeyError codec` on small cells); repo itself carries two worker lineages | Deployed trees drift from the Mac checkout with no mechanised comparison. `scripts/queue_worker.py` is safeguards v3 ("not deployed until reviewed"); `standalone/queue_worker.py` is safeguards v2 and is what `standalone/start_worker.sh` runs — tests load the `scripts/` copy, production runs the other | None implemented (no-SSH scope); detector design in §3 | High until the detector is deployed; testing one copy while deploying the other remains possible |
| D8 | Trainer pins r7/r8 photograph `e58f996`-era sources; current checkout refused fail-closed (finding S72-12) | Gate stage pins stale file hashes; registration lagged the checkout | Night-of fix stands (revision r9 + stage PLAST9 registered; deployed ledgers patched surgically). Reconciliation procedure for the resulting ledger divergence: §4 | Deployed finding count (428) trails the repo (464) until §4 is executed on a worker |

## 2. Canonical chain contract: train -> gen -> score

One interpolation contract governs every entry, before any stage semantics:
the worker applies `str.format(**ctx)` **once** to every string field
(`command`, `env`, `preflight`, `source_identity`, `expect`, `result_file`),
with ctx = root/evac/coord/runtime/run_dir/python/pocket/training/metadata/
host (`standalone/queue_worker.py:283,286,297-338`). Stored literals must
therefore double their braces; builder templates that format need one level
more. `standalone/cmdrender.py` is the reference implementation of this pass.

- **TRAIN** (`run_train.sh` / `acquire3.py`): the gate stage pins the trainer
  revision's file hashes fail-closed — a checkout newer than the pin refuses
  (D8). The entry writes a *fresh* `{run_dir}/results.json` (mtime >= start,
  else `STALE_RESULT`, `queue_worker.py:334`); `expect` verification decides
  `artifact_state=READY`; PASS requires rc 0 + fresh result + verified
  artifacts + a `pass_statuses` match.
- **GEN** (`run.sh gen` / `run_generate.sh`): `depends` on TRAIN; the eval
  revision must equal the training-time sources (D6); the panel must satisfy
  the prompt contract — every row admissible under
  `scripts/eval_upb_native.py` `select_prompt` (independent prompt recording
  and text), enforced pre-launch by `panel_validate.py` (D3); output dir
  unique per arm/save (D5); distinct `--seed` values (the evaluator appends,
  a duplicate silently doubles records).
- **SCORE** (`preserve_score.sh` / probe tools): `depends` on GEN; the
  `ARM@GENPATH` argument must equal the GEN entry's actual output directory;
  the scoring condition must equal the GEN cfg's condition (default
  `upb_true_cfg2`); the inline results writer is the brace-escaping hotspot
  (D2). `requires` pins (`artifact_state`, `run_id`, `result_sha256`) are
  checked at admission; a missing dependency or producer BLOCKs the entry at
  admission — never a silent hang — and reconciliation propagates the block
  with its kind (RETRYABLE / DEFINITIVE / TRANSITIVE).

## 3. Mac/worker divergence detector (design only — not deployed here)

AGENTS rule 10 already requires recording the SHA-256 of every deployed
script per worker before queueing; D7 shows manual recording drifts. The
detector mechanises it as a hash manifest over the whole deployed tree:

- **Manifest** (generated on the Mac from the tested tree, committed):
  `{"repo_commit": "<sha>", "files": {"<repo-relative path>": "<sha256>"}}`
  covering at minimum `standalone/queue_worker.py`, `standalone/cmdrender.py`,
  `standalone/run_train.sh`, `standalone/run_generate.sh`,
  `standalone/run_score.sh`, `scripts/eval_upb_native.py` (+ its bundle rev),
  `experiments/r9/qdryrun.py`, every path named by any queued entry's
  `source_identity`, and `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.json`.
  Generation is one stdlib `hashlib` pass over the listed paths — trivial,
  deliberately not a new tool file in this change.
- **Check** (on each worker, before any queueing): `sha256sum` each manifest
  path in the deployed tree and diff; any mismatch or missing file = deploy
  nothing, name the divergent paths. Per-entry `source_identity` checks
  (`check_source_identity.py`) remain the runtime backstop for single entries.
- **Repair**: redeploy from the manifest's recorded commit, only into an idle
  worker (no RUNNING entry from that tree), then re-check. Two lineages in-repo
  (`scripts/` v3 vs `standalone/` v2, D7) must be resolved — one canonical
  worker source — before the manifest can name "the" worker file honestly.

## 4. Ledger divergence: deployed 428 vs repo 464 — reconciliation procedure

Counted on the Mac for this audit: repo `AUDIT_LEDGER.json` holds **464**
findings. At the night snapshot it was 461 vs 427 deployed (dgx1), with the
dgx2 mirror at 428 after the surgical r9 registration; repo `tree_digest`
`79cc46fa...` vs deployed `64cbbf6e...` (NIGHT_NOTES 2026-12-26). Wholesale
deploy of the rebuilt ledger is forbidden: recomputing `tree_digest` breaks
the TESTS-REPO evidence pointers. **The deployed ledger was not edited by
this change.** Procedure, executed later on a worker by the coordinator:

1. Diff finding-id sets and per-id fields between repo and deployed ledgers
   (read-only); classify each difference: repo-only / deployed-only /
   same-id-divergent.
2. Repo-only findings: register on the worker by surgical patch preserving
   `final_revision` (precedent: `r9_register_deployed.py`, night of 12-26).
3. Deployed-only findings: upstream them into
   `reviews/20261210_neon_r3_audit/build_ledger.py` **first**, rebuild, then
   surgical-apply. Never edit the deployed ledger alone — it would be
   overwritten by the next rebuild and the finding lost.
4. Same-id divergences: resolve in `build_ledger.py` (the source), never in
   either generated file.
5. Re-run the worker tests that TESTS-REPO points at to regenerate evidence
   on the final revision; rebuild; require "ledger consistent".
6. Record both counts and digests in `STATE.md` at each step.

## 5. Verification (Mac, this change)

`python3 -m pytest tests/test_qdryrun_render.py -q` — observed:

```
...............                                                          [100%]
15 passed in 0.26s
```

Neighbouring regressions: `tests/test_queue_safeguards_v3.py -k dry_run` ->
`2 passed, 26 deselected`; `tests/test_nc1_entry_preflight.py -k brace` ->
`2 passed, 20 deselected`; `py_compile` clean on all three files.

NOT verified: worker-side behaviour of the `qdryrun.py` fix (no SSH in
scope — the extensionless-source path is proven on the Mac against a local
copy only); `panel_validate.py` against a real worker-path panel (needs a
worker venue, D3); migration of existing builders to `cmdrender` (separate
change, needs review); divergence detector and ledger reconciliation
(design/procedure only, §3-§4); GPU paths untouched.
