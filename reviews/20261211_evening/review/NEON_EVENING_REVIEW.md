I can see the `END OF INPUT` marker and all 13 inlined files.

---

### PART A — Code Review

#### 1. `experiments/r9/next/run_parent_map.sh` vs `experiments/r9/v2/run_wave2_train.sh` + `experiments/r9/v2/run_train.sh`

**What is clean:**
- **Trainer arguments match**: `--arm hybrid_v3_shuffled`, `--model-dir`, `--pocket-root`, `--train-manifest` (`r9pool7s/train.jsonl`), `--dev-manifest` (`mls23clean/dev.jsonl`), `--host-manifest` (`mls23clean/test.jsonl`), `--host-languages rw`, `--languages en,it,hi,xh,yo,sw,cs` (exact same list and order), `$RECIPE` from `W1_SELECTION.json`, `--steps`, `--save-every`, `--eval-every 500`, `--seed 20261209`, and `HF_HOME` are identical to the matched parents' wrappers.
- **Directory confinement of `NAME`**: `[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ && "$NAME" != .* ]]` blocks `/`, `.`, `..`, and dotfiles; `test ! -e "$RUN"` fails closed against overwrites.
- **Disk check**: checks `$G` (the actual target filesystem), using the same formula as `run_wave2_train.sh`.
- **Pool admission and provenance hashing**: checks `POOL_ADMISSION.json == ADMITTED` and hashes trainer sources, model, manifests, map, map report, and both launcher scripts.

**Findings:**
- **MEDIUM — `run_parent_map.sh` (top-level `"$@"` passthrough): caller options can override `--out` (writing outside `$G/runs/PARENT/$NAME`), `--steps`, `--seed`, or pass unfiltered `--holdout-segments`.**
  - *Failing scenario*: Passing `--out /tmp/elsewhere` in `"$@"` overrides `--out "$RUN/train"` in both `train_parent_map.py:trainer_args()` and `train.py`'s `argparse` (last option wins), writing checkpoints and `PARENT_MAP.json` outside `$G/runs/PARENT/$NAME`. Passing `--holdout-segments` skips `run_wave2_train.sh`'s strict `filter_holdout.py` path and forwards it raw to `train.py`.
  - *Minimal fix*: Reject `--out`, `--arm`, `--seed`, `--languages`, `--train-manifest`, `--holdout-segments` (and their prefixes) in `"$@"` inside `run_parent_map.sh` (or whitelist only `--stop-at` for non-standard runs), and verify `os.path.realpath(out)` starts with `$G/runs/PARENT/` in `train_parent_map.py`.
- **MEDIUM — `run_parent_map.sh` + `train_parent_map.py:main`: `sys.path[0]` differs from `run_train.sh`, and corpus coverage is only checked inside `build_feature_derangement`.**
  - *Failing scenario*: `run_train.sh` executes `python "$V2/upbn/train.py"` (`sys.path[0] == "$V2/upbn"`), whereas `train_parent_map.py` inserts `$V2` and calls `runpy.run_path(trainer)`. If `train.py` does any sibling import (`import phonetics_v2`), it fails or loads an unpatched module; if `upbn/__init__.py` eagerly binds `build_feature_derangement`, the monkey-patch is bypassed. Also, if `train.py` somehow skipped calling `build_feature_derangement`, the full run would execute before `FAILED_MAP_NOT_USED` triggers (it fails closed at the end, but does not prevent starting). Coverage of `dev`/`host`/Kabyle is trusted to the map report rather than re-checked against manifests.
  - *Minimal fix*: Add `PYTHONDONTWRITEBYTECODE=1` (also avoids writing `__pycache__` under `$V2/upbn/` outside `$G/runs/PARENT/$NAME`), and let the 20-step canary verify `log["calls"] == 1` and checkpoint map equality on the real `upbn/train.py`.
- **LOW — `run_parent_map.sh:23` (`ROLL` check) and `run_parent_map.sh:17` (`read < <(python3 ...)`):**
  - `grep -q ... && ROLL=(--rolling-every 250)` is safe under bash `set -e` (LHS of `&&`), though `if grep -q ...; then ROLL=(--rolling-every 250); fi` is clearer. However, `ROLL` depends on `$R9/runs/ROLLING-SMOKE/results.json` on **worker 2** (which may differ from worker 1's state, though the prompt notes the trainer diff is save-path only).
  - `read -r BATCH RECIPE < <(python3 ...)` swallows the exit status of `python3` under `set -e` if anything is printed before error; assign via `SEL_OUT=$(python3 ...)` first, then `read -r BATCH RECIPE <<< "$SEL_OUT"`.
  - Disk check `need` omits +5 GB for the rolling checkpoint file (same as `run_wave2_train.sh`; non-blocking with 414 GB free on w2).
  - External writes: `HF_HOME` cache (same as `run_train.sh`) and `$V2/upbn/__pycache__` unless `PYTHONDONTWRITEBYTECODE=1` is set.

---

#### 2. `experiments/r9/next/train_parent_map.py`

**What is clean:**
- `load_map()` verifies schema (`upb-shuffle-map/3`), `COMPLETE`, non-empty `str -> str` dict, `map_sha256`, and entry count.
- `declared_derangement()` returns the full `dict(mapping)` (preserving Kabyle keys instead of restricting to pretraining segments) and raises `SystemExit` before step 1 if any segment passed by `train.py` is uncovered.
- `check_checkpoint()` checks exact dictionary equality (`got != mapping`) on `cpe_config["shuffle_map"]` and `arm == "hybrid_v3_shuffled"`, so a trainer that stripped Kabyle keys or silently fell back to its own derangement cannot pass.

**Findings:**
- **BLOCKER (for trusting `COMPLETE` on `--stop-at 20`) — `train_parent_map.py:main` (lines 133–155): a 20-step run can be recorded `"status": "COMPLETE"` because `--stop-at` and step count are never checked.**
  - *Failing scenario*: `train_parent_map.py` blindly trusts `res.get("status")` from `results.json`. If `train.py` exits its training loop at `--stop-at 20` and writes `"status": "COMPLETE"` (we do not have `train.py` inlined to verify that `--stop-at` writes `"STOPPED"`), OR if `--steps 20` is passed in `"$@"`, `PARENT_MAP.json` records `"status": "COMPLETE"` for a 20-step run! Similarly, if a full 8,000-step run exits early with a stale/unexpected `"COMPLETE"` status before step 8,000, it is recorded `"COMPLETE"`.
  - *Minimal fix*: Parse `--steps` and `--stop-at` (including prefix abbreviations `--step`, `--stop`) from `targs`. Require: (a) if `--stop-at` is present and `< steps`, `marker["status"]` can **never** be `"COMPLETE"` (it must be `"STOPPED_EARLY"` if `res.get("status") == "STOPPED"`, else `"FAILED_UNEXPECTED_STATUS"`); (b) for `"COMPLETE"`, explicitly assert `int(res.get("step", -1)) == int(targs["--steps"])` (and that the checked checkpoint's step equals `--steps`).
- **HIGH — `train_parent_map.py:main` (line 133): dynamic status `"TRAINER_EXIT_%d"` breaks fixed `fail_statuses` lists in the queue.**
  - *Failing scenario*: If `declared_derangement` refuses an uncovered corpus key (`raise SystemExit("declared map does not cover ...")`) or `argparse` fails, `rc` is `1` or `2` and `PARENT_MAP.json` writes `"status": "TRAINER_EXIT_1"` or `"TRAINER_EXIT_2"`, which is not in `make_relational_entries.py`'s `fail_statuses`.
  - *Minimal fix*: Write `"status": "TRAINER_FAILED"` and `"trainer_rc": rc` (a closed status vocabulary).
- **MEDIUM — `train_parent_map.py:main` (lines 147–154): checkpoint verification on `--stop-at 20` may only check `checkpoint_0.pt`, falls back silently if `last_checkpoint` has a non-matching name, and leaves `"STARTED"` if `torch.load` raises.**
  - *Failing scenario*: (a) With `--save-every 2000,4000,6000,8000 --stop-at 20`, if `train.py` saves `checkpoint_0.pt` at init and does not save `checkpoint_20.pt`, the canary passes by checking `checkpoint_0.pt` (which verifies init-time map storage, not a post-step save — inspect `checkpoint_checked` in the canary output!). If `train.py` does not save `checkpoint_0.pt` either, the canary fails `FAILED_NO_CHECKPOINT`. (b) If `res["last_checkpoint"]` is named e.g. `checkpoint_rolling.pt` (not matching `checkpoint_\d+\.pt`), line 147 silently ignores it and checks an earlier checkpoint. (c) Lines 134–155 are outside the `try/except BaseException`, so a corrupt checkpoint or missing `cpe_config` key crashes with `PARENT_MAP.json` still at `"STARTED"`.
  - *Minimal fix*: Wrap post-trainer verification in `try/except BaseException` to write `"FAILED_CHECKPOINT_READ"` on error; if `res.get("last_checkpoint")` is non-empty, require that exact file to exist and check it directly rather than silently falling back.
- **LOW — `train_parent_map.py:refusals` (lines 57–66):** checks prefix abbreviations for `--resume`/`--init-from` (`--res`, `--init`), but exact strings for `--arm` and `--out`; an abbreviated `--ar` or `--ou` in `"$@"` would slip past `refusals` (caught downstream by missing checkpoints, not a silent `COMPLETE`).

*Can a full run be recorded `COMPLETE` without the declared map?* Only if `train.py` calls `build_feature_derangement` once, saves the returned dict untouched into `cpe_config["shuffle_map"]`, and yet ignores it during forward passes (we did not inspect `train.py`, so we rely on the prompt's statement that it is the matched parents' trainer). Otherwise, `log["calls"] != 1` + exact dict equality in `check_checkpoint` close the bypasses.

---

#### 3. `experiments/r9/next/make_relational_entries.py`

**What is clean:**
- Both entries are generated `"status": "HELD"` with an explicit `held_reason`, written to `sys.argv[1]` (not the live queue), and `R10u-RELP-TRAIN` depends on `R10u-RELP-CANARY` with `"allow_dependency_status": ["PASS"]`. Neither can run without manual release.

**Findings:**
- **HIGH — `make_relational_entries.py:entries` (line 37): `fail_statuses` omits `TRAINER_EXIT_*`, `STOPPED_EARLY` (on `TRAIN`), and `COMPLETE` (on `CANARY`).**
  - *Failing scenario*: (a) Any non-zero trainer exit (including `declared_derangement` refusing an uncovered map -> `TRAINER_EXIT_1`) writes a status outside both `pass_statuses` and `fail_statuses`. (b) If `TRAIN` stops early (`STOPPED_EARLY`), or `CANARY` mistakenly records `COMPLETE`, the status is neither in `pass_statuses` nor in `fail_statuses`.
  - *Minimal fix*: With `train_parent_map.py` emitting `"TRAINER_FAILED"` (and `"FAILED_CHECKPOINT_READ"` / `"FAILED_UNEXPECTED_STATUS"`), include those in `fail_statuses` for both entries, add `"COMPLETE"` to `CANARY`'s `fail_statuses`, and add `"STOPPED_EARLY"` to `TRAIN`'s `fail_statuses`.
- **LOW / UNVERIFIED — `make_relational_entries.py:entries` (lines 31, 39–40):**
  - `make_day_entries.py` (`day.guard`, `n1.Lane`) and `q*.py` are not inlined, so `day.guard`'s ceiling, prefix (`R10`), shell separator (`&&`), and freshness of `$R9/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx1r9x.json` on worker 2 **could not be verified** from this text.
  - `preflight` checks `MAP`, `MAP.report.json`, `! -e {o}`, and `run_parent_map.sh`, but not `train_parent_map.py`, `W1_SELECTION.json`, or `r9pool7s/POOL_ADMISSION.json` (fail-closed inside `run_parent_map.sh`, just caught slightly later).

---

#### 4. `experiments/r9/next/iv_table.py` (with `xz2_contrasts.py`, `tests/test_iv_table.py`)

**What is clean:**
- Exact token-level pairing on `(filename, j)` including geminates (`sym + "ː"`), NaN rejection, duplicate system-record rejection, refusal to overwrite `out_p`.
- Cluster bootstrap by speaker (`X.resamples`) sorts speaker IDs, seeds deterministically by member tag, and shares the same 4,000 draws across every system and paired difference within each member. Multiplicity of resampled speakers is preserved in `d(ks)`.
- Standalone system rows report `scored`, `unread`, and `[rate_if_unread_not_marked, rate_if_unread_marked]`.

**Findings:**
- **HIGH — `iv_table.py:table` (lines 69–76): `vs_reference` has no missing-token bounds on the paired difference, and `unread_change` hides asymmetric unreadness when the reference system has unread tokens.**
  - *Failing scenario*: Reference has 10 unread tokens (set A) and intervened has 10 unread tokens (set B, disjoint) out of 100. `unread_change` reports `+0` even though 20 tokens are excluded from `common_tokens`. Worse, if an intervention selectively destroys 50 previously-marked tokens (making them `unread`), `vs_reference.diff` and its CI reflect only the surviving `common` tokens — with no two-sided `diff_bounds` (`[rate(keys, got, False) - rate(keys, ref, True), rate(keys, got, True) - rate(keys, ref, False)]`, unlike `xz2_contrasts.py:97`), a reader looking at `vs_reference` alone can miss destroyed tokens or overstate/understate the true drop.
  - *Minimal fix*: Add `unread_system`, `unread_reference`, `unread_only_in_system`, `unread_only_in_reference`, and `diff_bounds` (two-sided worst-case bounds on `got - ref`) to `vs_reference`, and print `diff_bounds` whenever `common_tokens < inventory`.
- **MEDIUM — `iv_table.py:main` (lines 89–95) & `table` (line 56): silent inventory intersection and silent exit 0 on empty inventory.**
  - *Failing scenario*: Passing one export from a different panel (e.g., an 8-row smoke or plain-only panel), an export missing `role == "reference"` records, or a mismatched `PANEL.jsonl` silently shrinks `inv` (down to 8 or 0 tokens) with no stderr warning, no `reference_inventory_differences` JSON record (unlike `xz2_contrasts.py:148–151`), and exit code `0`.
  - *Minimal fix*: Record `reference_inventory_differences` and `panel_unmatched_tokens` in the output JSON, print a warning to stderr on any mismatch, and return non-zero if total inventory across both members is `0`.
- **MEDIUM — `iv_table.py:table` (lines 66, 74): `undefined_draws` are silently dropped by `X.ci()`.**
  - *Failing scenario*: Under a destructive intervention where only a few speakers retain scored/common tokens, most speaker-cluster draws return `None` and are silently discarded by `X.ci()`, leaving a CI computed on far fewer than 4,000 draws with no warning.
  - *Minimal fix*: Record `undefined_draws` alongside `ci95` in both `row` and `vs_reference` (matching `xz2_contrasts.py`), and set `ci95 = None` (or warn) when `undefined_draws` is large.
- **LOW — `tests/test_iv_table.py`:** missing pure tests for (a) a reference system with unread tokens (disjoint from the intervened system's unread tokens), (b) a 100%-unread system, and (c) mismatched reference inventories across exports. Also `X.fmt` prints standalone `rate` with a leading `+` sign (cosmetic).

---

#### 5. `experiments/r9/next/identity_extract.py` (`--model`)

**What is clean:**
- When `--model NAME` matches zero `file` records in `tokens_p`, it exits `4` without writing `out_p`. Refuses to overwrite existing `out_p` (exit `6`).

**Findings:**
- **HIGH — `identity_extract.py:main` (lines 117–119): publishes a partial/empty `out_p` via `os.replace` BEFORE returning exit code `4` when audio files are missing.**
  - *Failing scenario*: User passes the wrong `AUDIO_ROOT` or forgets `--model` on a combined reference+system export. Half or all of the audio files are missing, yet `os.replace(out_p + ".tmp", out_p)` atomically creates `out_p` containing partial/all-`None` records before returning `4`. Any downstream script checking `test -s out_p` treats it as complete, and a corrected re-run refuses with exit `6` (`out_p exists`).
  - *Minimal fix*: Check `if missing:` **before** `os.replace`; delete `out_p + ".tmp"` (or keep it only as `.partial`) and return `4` without publishing `out_p`.
- **HIGH — `identity_extract.py:main` (lines 87–119): multiple silent empty/partial extraction paths that return exit code `0`.**
  - *Failing scenarios*:
    1. Every `file` record matching `--model` has `status != "ok"` -> `files` is non-empty, `missing` is `[]`, zero files are processed, `out_p` has zero tokens or all-`None` features, exits `0`.
    2. `key not in spans` for an `ok` file (e.g., corrupted export or mismatched `(model, role, filename, file)` key between `file` and `spans` records) -> silently skipped, not counted in `missing`, all tokens of that file get `None` features, exits `0`.
    3. `toks` has no records matching `files` keys -> writes a **0-byte** `out_p` (`n_out == 0`) and exits `0`.
    4. `idn.window()` returns `None` or `j not in first` -> leaves `max_post`/`decode_op` as `None` with no count in the summary JSON.
  - *Minimal fix*: Track and print `ok_files`, `ok_files_missing_spans`, `tokens_total`, `tokens_with_post`, `tokens_with_decode`, and `orphan_token_records`. Fail (exit `4`, without publishing `out_p`) if `n_out == 0`, `ok_files_missing_spans > 0`, `orphan_token_records > 0`, or (`ok_files > 0` and `tokens_with_post == 0`).
- **MEDIUM — `identity_extract.py:main` (lines 62, 74, 86):**
  - If `r["file"]` is an absolute path, `root / key[3]` silently ignores `AUDIO_ROOT` (`Path("/a") / "/b" == Path("/b")`). Reject absolute `key[3]` (or `..` traversal).
  - Missing `if not line.strip(): continue` in the JSONL reader (crashes on blank lines).
  - `Wav2Vec2ForCTC.from_pretrained(ctc)` is loaded *before* checking `if not files:` (wastes worker CPU/RAM on a `--model` typo).

---

### PART B — Scientific Review

#### 6. Is the relational parent (`map_relational_free`) an informative control of the held-out `zˤ` result?

**Yes — it is the right control, provided you are strict about WHICH hypothesis it tests and do not over-interpret either outcome.**

In `map_relational_free`, `z` and `zˤ` share a core (`ʋ` vs `ʋˤ`), every modifier and tone stays true in pretraining (`token_share_modifier_lane_true = 1.0`), and the pharyngeal modifier row starts untrained exactly like `W2-HYBRID` — while 100% of core phonetic features and core-to-core neighbourhood geometry are destroyed (`z→ʋ, s→j, t→θ, ð→q, r→ʝ`; pairwise core distance stretched +17.6%). Note that because `z` is in the 7 pretraining languages, the relational parent still learns for 8,000 steps to pronounce `z` from `core(ʋ)`: what is removed is **phonetic feature truth / core geometry**, NOT `z`'s learned acoustic identity and NOT modifier-lane algebra.

Because `VALIDATION.md` already measured the hybrid modifier lane norm (`5.28`) to be ~110× larger than the interaction term (`0.05`), **a strong prior expectation is that `W2-REL1` could perform near `W2-HYBRID`** — which would NOT invalidate the hybrid encoder's composition, but *would* refute any claim that phonetically true core features are required for held-out `zˤ` marking.

**Pre-registered reading rules (fix BEFORE running):**
- **Arms**: `REL1` parent (8,000 steps), `REL1-SEEN` (1,000 steps with `zˤ`), `REL1-XZ` (1,000 steps without `zˤ`), matched on acquisition seed (ideally seeds 1–3, at least seed 1 first) against `HYBRID` (parent, seen, held-out) and `FLAT` (parent, seen, held-out). Do **not** compare against the tainted NDR-01 `shuffled` arm.
- **Panels & metrics**: Primary = `zˤ|z` held-out panel (150 marked, 24 plain twins): recall, plain-twin FA, `recall − FA`, AUC, coverage/unread rate, missing-token bounds, paired common-token differences with speaker-cluster 95% CIs. Sanity panels = seen Kabyle emphatics (`sˤ, tˤ, ðˤ, rˤ`), `q|k`, `ħ|h`, and parent-language dev/host preservation.
- **Validity gates (must pass before reading the held-out comparison)**:
  1. `REL1` parent shows no spurious `zˤ|z` separation (`recall − FA` near 0) and no catastrophic unread rate or parent-language collapse.
  2. `REL1-SEEN` acquires `zˤ|z` cleanly (e.g., `recall − FA ≥ 0.50`) AND `REL1-XZ` acquires the other seen emphatics (`sˤ, tˤ, ðˤ, rˤ`). If these fail, the parent failed to learn the contrast at all → **INCONCLUSIVE** for composition (not evidence that true cores are needed).
  3. Coverage complete (or missing-token bounds do not cross the decision boundary).
- **Decision rules**:
  - **Relational ≈ Hybrid** (`REL1-XZ` `recall − FA` clearly above `REL1` parent and `FLAT-XZ` with paired CIs excluding 0, and `HYBRID − REL1` small/CI spanning 0):
    - *Licenses*: Algebraic modifier-lane factorisation (`same base core + shared modifier lane`) suffices for zero-shot `zˤ` modifier marking; true phonetic core features are **not necessary** for this effect.
    - *Does NOT license*: Equivalence (CI containing 0 is not equivalence); that modifier-lane structure itself is unnecessary (requires `map_full` to test that); or anything about consonant identity or core-only composition.
  - **Relational ≪ Hybrid (collapses toward Flat/Parent)** (`HYBRID − REL1` paired `recall − FA` CI strictly `> 0`, e.g., gap `≥ 0.20`, while validity gates pass):
    - *Licenses*: Modifier-lane algebra alone is **not sufficient**; true phonetic core features/geometry contribute causally to zero-shot transfer onto `zˤ`. **Provisional on 1 map** until replicated on a second relational map (`REL2`), because one random core permutation can create an unlucky stretch/collision.
    - *Does NOT license*: Generalising beyond `zˤ` or claiming consonant identity.
  - **Intermediate (`FLAT < REL1 < HYBRID`, both CIs excluding 0) or wide/noisy CIs**:
    - If cleanly separated on ≥2 seeds/maps: **both** mechanisms contribute (additive modifier algebra + phonetic core geometry). On 1 seed with wide CIs (recall NDR-01 swung 0.28 across seeds!): **INCONCLUSIVE**.

---

#### 7. The `sˤ` asymmetry, `{zˤ, sˤ}` vs `{zˤ, ðˤ}`, and best use of ~10 GPU-hours

**Adversarial critique of the "nearest emphatic token-count" hypothesis and `{zˤ, sˤ}`:**
1. **The nearest-neighbour interpolation hypothesis has a glaring hole**: When `zˤ` is held out, `ðˤ` (voiced dental fricative — **distance 1** from `zˤ` in place, identical voicing and manner, and present in **~2,600 training rows**, >20× `zˤ`'s 131 tokens!) is STILL in training, yet `flat` still collapsed to `0.09–0.20` on `zˤ`. Moreover, `flat` is a linear projection `W_core @ core + W_mod @ mod`, so algebraically it *already* has a shared additive `W_mod[:, pharyngeal]` column! Why did `flat` recover ~90% of its seen gain on held-out `sˤ` (0.456 vs 0.491 seen) and `< 0%` on held-out `zˤ`? Before burning GPU hours on `{zˤ, sˤ}`, check two cheaper explanations first:
   - **CPU check (0 GPU-h)**: Compare `||W_mod[:, pharyngeal]||` and core-vs-modifier gradient norms in `FLAT-XS` vs `FLAT-XZ` (maybe `zˤ` pushed `W_mod[:, pharyngeal]` harder, or `core(z)` overwhelms `W_mod` while `core(s)` does not), AND run one cheap inference-only removal intervention on `FLAT-XS` (~0.15 h) to verify whether `flat`'s `0.456` on `sˤ` is even carried by `mod_pharyngeal`.
   - **Statistical power**: `sˤ` has only **57 tokens and 1 seed** (`hybrid 0.509 [0.370, 0.648]` vs `flat 0.456 [0.333, 0.593]`). Testing `{zˤ, sˤ}` in `hybrid` + `flat` (~1.8 h) only gives new flat-vs-hybrid discrimination on that same noisy 57-token `sˤ` panel (we already know flat fails on `zˤ`).
2. **`{zˤ, ðˤ}` (XJH, already running for hybrid) is the stronger holdout**: Removing `ðˤ` eliminates all voiced obstruent emphatics (>2,600 rows) and is evaluated on the high-power 150-token `zˤ` panel — **except it currently lacks a matched `flat` arm!**
3. **What to run instead with ~10 GPU-hours** (assuming tonight's in-flight necessity/sufficiency & `Hybrid-XJH` complete):
   - **~4.1 h**: Relational parent #1 (`W2-REL1` canary 0.1 + parent 2.2 + seen 0.9 + held-out `zˤ` 0.9). Closes NDR-01.
   - **~4.0 h**: Branching second parent + seen + held-out `zˤ`:
     - If `REL1 ≈ HYBRID` → **`map_full` parent** (breaks modifier relations too; without it you still have no working negative shuffled control).
     - If `REL1 ≪ HYBRID` → **2nd relational map (`W2-REL2`)** (rules out a single-permutation artifact).
   - **~0.9 h**: **Matched `FLAT` arm on `XJH {zˤ, ðˤ}`** (gives the in-flight `Hybrid-XJH` its required matched control on the 150-token `zˤ` panel).
   - **~1.0–1.8 h** (remaining ~1 h, or ~1.8 h if one seen arm is deferred / budget allows): Instead of `{zˤ, sˤ}` on the 57-token panel, run a **cross-manner emphatic holdout (`tˤ` voiceless stop or `rˤ` sonorant trill)** in hybrid + flat (or, if specifically resolving `sˤ`, first run the 0-cost CPU `W_mod` norm check + 0.15 h `FLAT-XS` removal cell, and only run `{zˤ, sˤ}` if `FLAT-XS` actually proves `mod_pharyngeal`-driven).

---

#### 8. The atomic arm (`<unk>` row): is "not a floor" right, and what gives a floor?

**Yes — "not a floor" is unambiguously the right reading**, and `VALIDATION.md` nails the mechanism:
- All 26 new Kabyle rows started at cosine `0.996–0.999` with `<unk>` and are **still at cosine `0.991–0.997`** after 1,000 steps (while `<unk>` itself moved 0.41, 3× the median shared row). Because emphatics (especially `ðˤ`) account for a huge share of those 26 new rows, the **backbone** adapted to map that single `<unk>` direction toward pharyngealised/new-Kabyle acoustics.
- Thus, held-out `zˤ` read through `<unk>` (`0.420`, FA `0.042`) is effectively reading the **trained emphatic prototype** — which explains why held-out (`0.420`) ≥ seen (`0.403`) and why the analogical row (`0.273`, pulled away from `<unk>` toward `z`) scored *lower*. Meanwhile, plain `z` is a shared pretraining row far from `<unk>`, keeping twin FA at `0.042` and producing a spurious `R − FA = 0.378` without any segment-specific learning.

**Controls that WOULD give a genuine floor:**
1. **Context/plain-identity floor (0 GPU training cost, immediate)**: On the existing `hybrid` and `atomic` held-out checkpoints, replace `zˤ`'s embedding at inference with **plain `z`'s embedding** on the exact same 150 sentences. That measures the exact probe rate from sentence coarticulation/context when zero emphatic information is supplied at the target position.
2. **Uncontaminated OOV/random-row floor (0 GPU training cost, immediate)**: Replace `zˤ`'s embedding at inference with a norm-matched random vector **orthogonal to the `<unk>` / new-Kabyle subspace** (or an unused pretraining segment absent from Kabyle), read **with unread rate** (to separate "unmarked" from "garbled").
3. **Clean trained atomic control (only if you want a trained atomic baseline)**: Re-initialise the 26 new Kabyle rows with **independent** random vectors (norm-matched to the parent table, NOT copies of `<unk>`), freeze `<unk>`, and evaluate held-out `zˤ` with a fresh independent random vector (verifying that `atomic-seen` actually separates its rows in 1,000 steps!).

---

#### 9. Overclaims in `READOUT.md` and limits of the single necessity cell

**Overclaims / loose phrasing in `READOUT.md`:**
1. **Header (`"Coverage was complete unless stated"`)**: §3 (cross-voice reuse) reports token counts (`38:17`, `11:16`) and rising frame caps (`5 → 17/100`) without reporting inventory denominators or coverage, and §4 (threshold `-3`) reports `19` and `9` tokens on common sentences without coverage/unread counts. Qualify the blanket header to §§1–2.
2. **§1 (`"The decision rule written before the results ('3 of 3 hybrid held-out seeds above flat and atomic') is met."`)**: `TONIGHT_PLAN.md` defined `"above"` as *"the paired interval against the **same seed's** control excludes zero"*. Atomic only ran **seed 1**, so seeds 2–3 of hybrid were paired against seed 1 of atomic — not same-seed paired. State plainly: strictly met for 3/3 vs same-seed flat; 3/3 vs seed-1 atomic only (and atomic `<unk>` is not a clean floor).
3. **§1 (`"recall − FA not different from zero in any parent"`)**: Violates Rule 1 (*"an interval containing zero is not equivalence"*). `atomic parent` has `0.320 / 0.167` (`+0.153`) on only 24 plain tokens. Change to *"95% CIs of recall − FA include zero in all four parents (24 plain tokens; low power)"*.
4. **§1 (`"flat negative on all three seeds (held-out below the flat parent's recall)"`)**: True of the recall-only recovery ratio, but potentially misleading because `flat` parent's twin FA was `0.292` and dropped to `0.00–0.04` in held-out, so `flat`'s **`recall − FA` actually rose** from `+0.055` (parent) to `+0.087..+0.158` (held-out). Note both.
5. **§1 (`"an arm whose emphatics keep true vectors on a deranged parent reaches an intermediate rate"`)**: Omits that under NDR-01 the plain twin `z` was also deranged (`z → ʁ`, `VALIDATION.md`), breaking the minimal-pair structure rather than merely testing true emphatics on a deranged parent.
6. **§2 (`"The joint holdout ... and the uvular holdout separate..."`)**: Superseded by `VALIDATION.md` HW-08 (`q` occurs in 13 parent-corpus rows, disqualifying `XQH`); annotate so nobody cites `XQH` as a valid holdout.

**What the single necessity cell (`0.727 → 0.073 [0.033, 0.119]`, 150/150 scored, FA `0.042 → 0.000`) DOES NOT support without the remaining cells:**
- It **does** rule out pure sentence-context/coarticulation (context is intact and 150/150 tokens remain cleanly aligned/scored, so the drop is not destroyed/unreadable audio).
- It **does NOT** yet establish:
  1. **Specificity vs perturbation fragility**: The modifier lane norm is `5.28` (larger than the core `3.51`). Without the **norm-matched random vector added** cell, the drop could be generic fragility to any large perturbation at that token rather than specific necessity of `mod_pharyngeal`.
  2. **Pathway attribution**: Removing the input feature disables both the gated modifier lane and the interaction term; **lane-off** and **interaction-off** are required to establish which path carries the effect (norm ratio 110× is not causal proof).
  3. **Token locality vs neighbour co-necessity**: Without **target output replaced** and **neighbours' outputs replaced**, we cannot rule out that the modifier acts via co-necessary contextual propagation to adjacent tokens.
  4. **Sufficiency / composition**: Necessity (turning off `mod_pharyngeal` removes marking on `zˤ`) does not show that injecting `mod_pharyngeal` onto plain `z` creates marking (**4a-bis** is required).
  5. **Consonant identity**: Even after all intervention cells finish, the probe only detects pharyngealisation — not that the output segment is `[zˤ]` rather than `[ðˤ]` or another pharyngealised obstruent.

---

### Verdict

- **(i) May the 20-step canary run?** **No — apply two small code fixes first (~5 min, pure tests), then YES:**
  1. In `train_parent_map.py`, never record `"COMPLETE"` when `--stop-at` (< `--steps`) is present or when the trainer's final step / checked checkpoint step `< --steps`, and replace dynamic `"TRAINER_EXIT_%d"` with a closed `"TRAINER_FAILED"` (+ `"trainer_rc"`).
  2. In `make_relational_entries.py`, add `"TRAINER_FAILED"` to `fail_statuses`, add `"COMPLETE"` to `CANARY`'s `fail_statuses`, and add `"STOPPED_EARLY"` to `TRAIN`'s `fail_statuses`.
- **(ii) May the 2.2-hour parent run after it?** **Only after all four gates pass:**
  1. `R10u-RELP-CANARY` ends `PASS` (`STOPPED_EARLY`) AND you manually read `PARENT_MAP.json` + `train/config.json` to confirm `derangement.calls == 1`, `checkpoint_checked` passed with `checkpoint_problems == []`, and every non-map config field matches `W2-HYBRID` / `W2-SHUFFLED`.
  2. The remaining **necessity cells** (especially norm-matched random vector) and **sufficiency (4a-bis)** do not refute the modifier-lane mechanism.
  3. `day.guard` (not inlined here) is verified on worker 2 to use a fresh worker-1 snapshot within the 60 GPU-h ceiling.
  4. *(Non-blocking for the parent, but fix before final reporting)*: patch `iv_table.py` (`diff_bounds`, asymmetric unread counts, `undefined_draws`, non-silent inventory checks) and `identity_extract.py` (do not `os.replace` on `missing`; fail on empty/all-null extraction).
- **(iii) Three most valuable next experiments in order (~10 GPU-h):**
  1. **Relational shuffled control (`W2-REL1`: canary + parent + seen + held-out `zˤ`, ~4.1 GPU-h)** — replaces the invalid NDR-01 shuffled arm and separates modifier-lane algebra from phonetic core geometry.
  2. **Branching second parent control (~4.0 GPU-h)** — **`map_full`** (parent + seen + held-out `zˤ`) if `REL1 ≈ HYBRID` (to establish a working negative control where modifier relations are broken), OR **second relational map `W2-REL2`** if `REL1 ≪ HYBRID` (to rule out a single-permutation artifact).
  3. **Matched `FLAT` arm on `XJH {zˤ, ðˤ}` (0.9 GPU-h)** — paired with a **0-GPU-h CPU `W_mod` norm audit of `FLAT-XS`/`FLAT-XZ`** (+ ~0.15 h `FLAT-XS` removal cell) — followed, if budget permits (~1.8 h), by a **cross-manner holdout (`tˤ` or `rˤ`, hybrid + flat)** rather than `{zˤ, sˤ}` on the underpowered 57-token `sˤ` panel.
