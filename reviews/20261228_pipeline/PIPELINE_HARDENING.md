# Pipeline hardening — structural fixes for the 2026-12-27 LAN-night defect classes

Mac-only. No worker tree, deployed queue, or historical record was modified.
Evidence base: `reviews/20261227_night2/NIGHT2_RECEIPT.md` (addendum),
ledger S74-06 / S74-03 in `reviews/20261210_neon_r3_audit/build_ledger.py`,
and the source files cited inline below.

Deliverables of this change:

- `experiments/nc1/clone_guard.py` — fail-closed helpers (below).
- `experiments/nc1/entry_preflight.py` — one additive check wired in
  (`bundle_rev_conflict`, via the sibling `clone_guard.py`); all existing
  checks and semantics unchanged.
- `tests/test_clone_guard.py` — 16 pure-CPU tests, one regression set per
  defect class. Observed: `16 passed` (with
  `tests/test_nc1_entry_preflight.py`: `38 passed`).

| Defect | Night evidence | Structural fix (`clone_guard.py`) |
|---|---|---|
| D1 silent checkpoint substitution | first "Gate1" measurement was the parent side: clone searched one path form, command carried the other (receipt addendum ii) | `assert_substitution` refuses a missing anchor and names the `$HOME`-vs-absolute near miss; `clone_entry` applies it to command/result_file/preflight/env; `verify_entry_before_queue` proves the entry command names the checkpoint it claims to measure |
| D2 eval-bundle mismatch | R1: positional rev `b43db463` overrode env `UPB_EVAL_UPBN_REV=e58f996…`; parent trained with `e01aa348` (bundle e58f996…), donor with `0c97d8cf` (b43db463…) | `resolve_bundle` makes positional-wins explicit and raises on conflict; `bundle_revs_from_entry` parses both slots from a stored command; `verify_entry_before_queue` compares training `config.sources` encoder hash vs selected bundle `upbn/encoder.py` hash pre-queue; `entry_preflight` now refuses conflicting slots at enqueue |
| D3 `{run_dir}` + `{{ }}` manual execution | scoring recovered by stage-retry needed correct substitution (receipt: operational incidents; addendum R4) | `substitute_queue_template` reproduces the worker's single `.format` pass for manual runs and refuses unknown fields; `substitute_entry_for_manual_run` renders a whole entry |
| D4 scoring-filter bug | `endswith SCORE` missed `-R4DONOR` ids (task brief; see §3 caveat) | `score_entry_selector`/`score_entry_ids` select by structural shape (`preserve_score.sh` / `run.sh score`) + exact prefix/exact ids, never suffix |
| D5 wrapper INCONCLUSIVE on COMPLETE artifacts | interp GENs rc 0 with 100 wavs marked INCONCLUSIVE, blocking SCORE (receipt; S74-06 update) | `producer_allows_dependent`: verified COMPLETE artifacts (raw COMPLETE + rc 0 + READY/verified) satisfy a dependent despite the wrapper label; anything less fails closed |

## 1. Helper contracts (copy/paste surface)

```python
import clone_guard as cg   # experiments/nc1/clone_guard.py, pure stdlib

cmd2 = cg.assert_substitution(cmd, old_ckpt_path, new_ckpt_path)     # D1
entry2 = cg.clone_entry(entry, {old: new}, new_id="SA-...")         # D1, all fields
rev = cg.resolve_bundle(env_rev, positional_rev)                    # D2, raises on conflict
info = cg.bundle_revs_from_entry(entry)                             # {env_rev, positional_rev, checkpoint, step, ...}
rendered = cg.substitute_queue_template(entry["command"], run_dir)  # D3
manual = cg.substitute_entry_for_manual_run(entry, run_dir)         # D3
ids = cg.score_entry_ids(queue, "SA-GATE1-R4DONOR")                 # D4 exact/structural
report = cg.verify_entry_before_queue(entry, ckpt, bundle_dir=b)    # D1+D2 gate; raises on any error
ok, why = cg.producer_allows_dependent(producer_entry, result)      # D5 predicate
```

`verify_entry_before_queue(entry, checkpoint_path, ...)` bundle-hash
resolution order: `expected_encoder_sha256=` → `bundle_encoder_path=` →
`<bundle_dir>/upbn/encoder.py` → `git show <rev>:upbn/encoder.py`
(`repo_dir=`, else derived from the entry's `run.sh` path). Training-hash
resolution order: checkpoint sidecar `checkpoint_NNNNNN.json`, then
`config.json` beside the checkpoint, then parent-dir `config.json`
(each carrying `sources`/`config.sources` as `upbn/acquire3.py:686`
records inside the checkpoint), else a guarded lazy `torch.load`.
Missing on either side is an error, never a skip.

Scope restraint, deliberately: `standalone/queue_worker.py` (the D5
taxonomy mismatch itself) and `experiments/nc1/run.sh` (the D2
positional-wins behaviour) are worker-deployed files outside this
change's ownership and were **not edited**. Their fixes still need a
reviewed redeploy: `run.sh` should warn or refuse when env and
positional revs disagree, and the worker should classify verified
COMPLETE artifacts as satisfying dependents. Until then
`clone_guard` is the pre-queue/pre-scoring gate; `entry_preflight`
enforces the D2 half of it at enqueue time on the Mac.

## 2. Audit of sibling helpers (same defect classes)

Verdicts: **verified** = no silent-failure clone pattern found;
**vulnerable-lite** = bare `str.replace`/shallow-clone pattern whose
failure direction or blast radius is bounded (stated per row);
**vulnerable** = can silently produce a wrong measurement. Method:
every `.replace(` in `experiments/nc1/*.py` and `experiments/r9/**/*.py`
was inspected and classified; `os.replace` (atomic file rename) is not
string cloning and is excluded throughout.

### `experiments/nc1/`

| File | Pattern | Verdict |
|---|---|---|
| `entries.py:20-28` | expands `$HOME/` in spec args/env at generation, then refuses any remaining `$` (fail-closed) | **verified**. Residual interface risk is D1 itself: stored commands therefore carry absolute paths, so hand clones authored against the `$HOME` spec form miss — now guarded by `assert_substitution` |
| `entry_preflight.py` | status/id/seed/cardinality/output/arm-weights/score-correspondence/format-braces checks | **verified** for its classes; **now also** refuses env≠positional bundle revs (`bundle_rev_conflict`). Still no checkpoint-existence/encoder-hash check (needs worker paths/bundles) — that is `verify_entry_before_queue`'s job, called by the builder before enqueue |
| `add_entries.py` | duplicate-id refusal, preflight gate, atomic append; `--skip-preflight` prints a recorded warning | **verified** |
| `queue_final.py` | builds exact ids `SA-{tag}-{id}` and dict-lookups statuses | **verified** — the D4 antidote already existed here |
| `run.sh:53-55,70-72,81-82` | `REV=${N:-…}` positional, then `UPB_EVAL_UPBN_REV=$REV` overwrites env | **vulnerable (D2, by design, not edited)** — silent positional-wins; mitigated pre-queue by `resolve_bundle` + preflight, runtime refusal still owed |
| `audit_entries.py:392` | `e["command"].replace("{run_dir}", rd)` to compare dispatched vs stored command | **vulnerable-lite (D3-shaped, read-only)**: stored `{{ }}` literals compare unequal to the worker-rendered dispatched command, flipping `dispatched_command_equals_queue_command` to false → audit class FAILED via `gate_dispatch` (fail-closed direction, no wrong measurement). Migration: compare against `substitute_queue_template(cmd, rd)`. Not edited (audit-only tool; minimal-edit restraint) |
| `preserve_score.sh`, `readout_arms.sh`, `readout_ema.sh`, `readout_f2.sh`, `collect.sh` | explicit `ARM@GENPATH` args, hash/lock/condition checks inside `preserve_score.sh`; no string cloning found | **verified** (grep-audited) |
| `paired_weights.py:61`, `audit_pending_outputs.py:14` | display/phoneme-string replaces, no entry cloning | **verified** (not clone helpers) |

### `experiments/r9/` queue generators and `q*.py`

| File | Pattern | Verdict |
|---|---|---|
| `night/make_overnight3_entries.py:24-30` (`to_v4`), `night/make_overnight4_entries.py:25-31` (`to_rev`) | `assert a in text` before every `text.replace`, `assert PIN not in text` after | **verified** — the correct fail-closed clone idiom; `assert_substitution` formalizes exactly this |
| `night/make_overnight_entries.py` (`Lane.stage`, `opt` at :33 raises via `toks.index` when an option vanishes) | fresh construction per entry, no replace-cloning of commands | **verified** |
| `night/make_overnight2_entries.py:79-81` | `reuse(...)` result cloned, then `command` **and** `preflight` both overridden together | **verified** — paired-field override (no half-cloned entry) |
| `night/make_day_entries.py` (`panel`, `pend`), `night/make_morning_entries.py` (`{**BASE, …}` spreads), `next/make_night5_entries.py`, `next/make_night6_entries.py`, `next/make_relational_entries.py` | fresh construction via `Lane`/`panel`; `run.replace("R10-","")` only derives a label | **verified**, one residual: `{**e, …}`/`pend` shallow copies share `depends`/status-list objects with the source entry — safe unless a caller mutates the shared list in place (none found) |
| `acq/queue_acq.py:46,51`, `v2/queue_wave1.py:22` | `SEL.replace("selective", …)` / `OLD.replace("--flow-batch-multiplier 1", …)` on literals defined lines above | **verified (low risk)**: anchor is a same-file literal, not a stored/worker path form, so the D1 form-mismatch cannot arise; unasserted but co-located |
| `acq/queue_acq_recipe.py`, `queue_acq_ext.py`, `queue_acq_dose.py`, `queue_acq_sentinels.py`, `queue_recovery.py:19` (`{{run_dir}}` in f-string → stored `{run_dir}`) | fresh construction, correct single-level escaping | **verified** |
| `eos/queue_factorial.py:40` | `base["command"].replace(seeds, …)` for S1/S2/S3 stages, **no assert the anchor occurs** | **vulnerable-lite (D1 class, seed axis)**: if the `seeds` literal ever diverges from `base`, all stages silently carry identical seed sets. Descriptive experiment; migrate to `assert_substitution`. Not edited (historical generator) |
| `next/make_tonight_entries.py:121,125` | `preflight.replace("set -e; ", "", 1)` without assert | **vulnerable-lite**: anchor miss keeps `set -e` (stricter preflight, fail direction), cannot silently loosen. The `READY + …` prefix grep is the real gate |
| `r3/switch_recovery.py:17-19` | replace guarded by `in` check; original kept in `command_before_r3` | **verified** — conditional rewrite is the intent |
| `ops/rewire_smoke_hybrid2_20261210.py:27` | chained bare replaces rewriting a live queue in place | **vulnerable-lite, historical**: one-shot 2026-12-10 ops script, already executed; cited as the pattern `clone_entry` replaces |
| `qadd.py`, `qenv.py`, `qhold.py`, `qretry.py`, `qredepend.py`, `qrelease.py`, `qstale.py`, `qtimeout.py`, `qlive.py` | exact-id matching (`e["id"] in ids` / equality), flock + atomic write | **verified** — no suffix filters, no string cloning (`qstale.py:51` exact-membership test) |
| `qrecover.py:112-114`, `qstale.py:51` | `{run_dir}` presence tested to *exclude* plain-path handling | **verified** (conservative direction; D3-aware) |
| `v3/run_audit_evidence.sh` (`src.replace(a,b)` mutation anchors) | intentional source mutation for evidence | out of clone scope (mutation harness, not entry cloning); anchor-miss risk belongs to that harness's own checks |

No other clone helper in `experiments/nc1` or `experiments/r9` builds
entry commands by bare `str.replace` on stored path forms. The two
`vulnerable-lite` generator sites (`queue_factorial.py:40`,
`make_tonight_entries.py:121,125`) and `audit_entries.py:392` are the
complete migration list; each is a one-line `assert_substitution` /
`substitute_queue_template` adoption when those files next change.

## 3. Retrospective risk note (evidence only — nothing declared invalid)

**Confirmed instances (2026-12-27 night, already corrected in the
receipt):** D1 measured the parent checkpoint once and was caught the
same night via checkpoint-identity fields, then re-queued as R4; D2
failed closed (CONTRACT_VIOLATION, 0 wavs) before any measurement; D5
blocked scoring until stage-retry, after which R4 COMPLETED all
contract checks; D4 is attested by the task brief, but the filtering
script itself is **not in this repository** (it was a coordinator-side
selection step), so its full blast radius cannot be enumerated from
repo files alone — the scored artifacts that survive in
`reviews/20261227_night2/exp/nc1/` (`TAMIL1G1AR4DONOR-EMA`,
`TAMIL1G1AR4FS0-EMA`, `TAMIL1G1AR2-EMA` preserve `recognition.json`)
prove scoring eventually ran for the Gate1 arms.

**Same-class patterns in historical generators, and what would settle
them:** the only other unattended bare-`replace` clone sites found are
`queue_factorial.py:40` (seed stages) and
`make_tonight_entries.py:121,125` (preflight prefix), plus the executed
`rewire_smoke_hybrid2_20261210.py`. For any result produced through
them, the check that settles exposure is mechanical and artifact-based:
the worker's `provenance.json` dispatched command (already compared by
`audit_entries.py`) must contain the intended seed set / preflight
form. Results from the fresh-construction generators (`Lane.stage`/
`panel` family, `queue_acq*`, `queue_wave1`, `entries.py` specs) do not
route checkpoint paths through `str.replace` at all, and their entries
carry `test -s {ckpt}` preflights plus eval-contract identity checks —
D1 cannot apply to them structurally.

**D2 retrospective immunity:** any generation whose `results.json`
records contract checks PASS including training-source identity is
retrospectively immune to D2 (the evaluator compared bundle sources
against `config.sources` and passed). Arms without such a record would
need the `verify_entry_before_queue` comparison run against archived
checkpoint + bundle rev — a check, not a presumption of invalidity.

**D5 retrospective shape:** this class delays or blocks scoring; it
cannot fabricate numbers. Its footprint is a COMPLETE generation
`results.json` with no sibling scoring output — enumerable on worker
artifacts, and for the 2026-12-27 night already recovered. No result
is declared invalid by this note; the items above are the exact checks
that would be needed, per class, to promote any of them further.

## 4. Verification and NOT verified

Verified on the Mac:
`python3 -m pytest -q tests/test_clone_guard.py` → **16 passed**;
jointly with the touched neighbour,
`python3 -m pytest -q tests/test_clone_guard.py tests/test_nc1_entry_preflight.py`
→ **38 passed** (preflight behaviour preserved; new
`bundle_rev_conflict` check covered in `test_clone_guard.py`).

NOT verified:

- Worker behaviour of anything here (no SSH in scope): `run.sh` still
  lets the positional rev win silently on deployed workers;
  `queue_worker.py` still emits the D5 taxonomy mismatch. Both need a
  reviewed redeploy + one-entry smoke per AGENTS rule 10.
- `verify_entry_before_queue`'s git-show bundle path against a real
  pinned worker bundle (tests exercise `bundle_dir=` + sidecar
  `config.json` and the guarded-failure path; the torch-load success
  path needs a real checkpoint on a worker).
- Historical queue snapshots/provenance on the workers (§3 checks are
  specified, not executed).
- `audit_entries.py:392`, `queue_factorial.py:40`,
  `make_tonight_entries.py:121,125` migrations (listed, not applied —
  historical/read-only files, minimal-edit restraint).
