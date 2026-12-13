Second adversarial pass — recomputing every AUDIT.md claim from JSON and tracing each negative control to its intended check.

Counts at 08:34 (22+23) and 08:41 (24+24) reconcile. Now extracting wall/evaluator/estimate series to rebuild the §4 table.

Smoke correction pins recorded caps to 200/70 rather than accepting any — now verifying trainer arg precedence and the training gate logic.

§3 pairs: 15+22 verified, 3 NOTEs match. Checking the “seven revisions” correction and §8 pair count (39).

# Second adversarial review — `reviews/20261213_audit/AUDIT.md`, strengthened tools, regenerated evidence, `tests/test_nc1_audit_entries.py`

Scope note: below, `AUDIT.md` = `reviews/20261213_audit/AUDIT.md`. I recomputed from the stored JSON fields in `entries_worker*_0834.json`, `entries_worker*_0841.json`, `pairs_worker*_0832.json`, `pending_worker*_0832.txt`. Where a value is not stored in the JSON (e.g. evaluator manifest hash, gate mtime), I say so — those claims rest on `problems: []` from the tool run, not on recomputable fields.

## 1. Recomputation of second-pass claims

### What recomputes exactly

- **Counts at 08:34** (`AUDIT.md:12-17`): worker1 22 VERIFIED + 37 INCOMPLETE = 59; worker2 23 + 46 = 69; total 128 = 45 completed + 83 incomplete. Step split: 31 `gen` + 8 `preserve` + 4 `read` + 2 `smoke` = 45; reads are worker1-only. No FAILED/REUSED/UNVERIFIED in either 0834 file.
- **Eight checkpoints** (`AUDIT.md:29`): worker1 `0eedf70c…` (W2-HYBRID), `5173baca…` (K0Lb), `c4e7e494…` (K0); worker2 `e0c7a8b1…` (K0L), `37e20b8e…` (K0b), `e131c021…` (AB6n), `1dfc2e0d…` (K0s), `32d4be8e…` (B6d). In every entry `checkpoint_sha256_now == checkpoint_sha256_recorded` and recorded path == given path.
- **Kabyle panels**: every `gen`/`read` entry has `panel_sentences == records ∈ {146, 58, 100, 407}`, `records_missing_from_panel == 0`, `records_not_in_panel == 0`. **Preserve**: all 8 entries `sentences: 94`, `records: 188`, `records_not_in_panel: 0`, `evaluator_rows.chosen: 94` (in_manifest 202, rw 10, others 12 — e.g. `entries_worker1_0834.json:530-562`).
- **Audio windows**: every generation entry stores `"N of N present as WAV"` with N == records, `audio_missing_or_empty: 0`, including reads.
- **Per-kind time table** (`AUDIT.md:78-84`), recomputed from `wall_s` / `evaluator_elapsed_s` / `estimate_h`:

  | kind | entries | wall (recomputed) | eval/trainer | estimate | est/wall |
  |---|---|---|---|---|---|
  | gen | 31 (13+18) | 5243.2 s | 4873.6 s | 18936 s | 3.44 (W1) / 3.75 (W2) |
  | preserve | 8 (4+4) | 1885.7 s | 1792.7 s | 4320 s | 2.29 |
  | read | 4 | 2249.4 s | 707.3 s | 2412 s | 1.07 |
  | smoke | 2 | 100.2 s | 52.1 s | 360 s | 3.59 |

  Matches `AUDIT.md:80-83` within rounding (see NOTE below).
- **Pairs at 08:32** (`AUDIT.md:54-64`): `pairs_worker1_0832.json` 15 pairs, `pairs_worker2_0832.json` 22 pairs, all VERIFIED; exactly 3 with notes, all worker1 K0 (`gen_zx`, `gen_sx`, `gen_hx`), each note listing exactly `['acquire3.py', 'objective3.py']`.
- **Pending snapshot** (`AUDIT.md:46`): `pending_worker*_0832.txt` 31 + 40 = 71, 0 present.
- **Training §8 core numbers** (`AUDIT.md:144-151`) recompute from `entries_worker2_0841.json:2580-2662`: `SA-n2-K0X-TRAIN`, 07:58:20–08:40:02, wall 2502.1 s, trainer 2358.57 s, estimate 0.8 h = 2880 s; COMPLETE 4000/4000; progress 17 lines last_step 4000, telemetry 90 lines last_step 4000, 0 non-finite; losses 0.2887 → 0.2403; checkpoints 002000/003000/004000 all `index_sha256_equal: true`, `written_inside_window: true`; one gate file, stage `R6P`, COMPLETE. Entries at 0841: 24 + 24 = 48 VERIFIED ✓ (`AUDIT.md:150`).

### Findings, most severe first

**CONFIRMED DEFECT (claim vs code; dataset unaffected). Dispatched command is not gated into VERIFIED.**
`AUDIT.md:19-20` lists "the command the worker DISPATCHED equals the queue's command" as a condition for VERIFIED, and `AUDIT.md:134` (§7) claims it is now asserted. Code: `experiments/nc1/audit_entries.py:375` only *stores* `dispatched_command_equals_queue_command`; class at `:388` comes unchanged from `audit_generation`/`audit_training`. A queue edited after dispatch, or a missing `provenance.json` (`disp=None` → field `None`), still VERIFYs if artefacts pass. For the *current* evidence the stored field is `true` for all 45 completed entries (no `false`/`null` in any entries file), so the 43-generation conclusion survives manual recomputation — but "VERIFIED" alone no longer implies it, contrary to `AUDIT.md:10` ("VERIFIED never means more than the checks named beside it" — this check is named but not enforced).

**GAP (unsupported in pack). §8 pairs and GPU claims have no artefact.**
`AUDIT.md:150-151`: "39 raw / EMA pairs VERIFIED" at 0841 and GPU means (W1 70%, 1/43 under 10%; W2 90.5%, 0/44) — there is no `pairs_*_0841.json` and no `gpu_util.csv` in the pack (only `pairs_*_0832.json`: 37 pairs). The +2 pairs are plausibly the two new worker1 `gen-lang` entries (`entries_worker1_0841.json:2385-2619`), but that is inference, not evidence. Sample counts also tension with `AUDIT.md:98-99` ("a line every 30 s" since 08:21 → at 08:41:38 at most ~42 samples; 43/44 implies start before 08:21 or interval <30 s). The evidence list at `AUDIT.md:4-6` does not even name the `*_0841.json` files that §8 rests on.

**GAP (unsupported in pack). Scoring-path rescore claim.**
`AUDIT.md:67-71`: K0 sˤ panel "copied aside and scored again… 856 of 856 token records identical… VERIFIED for that panel; the other raw panels use the same scorer bytes (hash-checked on every call)." No rescore output exists in the pack (grep finds 856 only in AUDIT.md itself). This also sits against `AUDIT.md:124` (§6: scoring outputs "audited when they exist"). As written it is ASSERTED, not evidenced, but labelled VERIFIED — the same defect class §5 (`AUDIT.md:107-109`) correctly discloses for rev7.

**CONFIRMED DEFECT (text). "Seven revisions" does not recompute.**
`AUDIT.md:73-74`: "the raw partners recorded seven revisions and ONE of them (`9a2c9a4`…) differs in the two trainer files." The 0832 pairs JSON contains **9** distinct raw-side revision strings: `16ceef2`, `9a2c9a4…`, `f04e60f…`, `c89b99e`, `b3bf580…` (worker1), `9943e80…`, `99d797b…`, `fe85e378…`, `4b074ec…` (worker2). Only the `9a2c9a4` group shows bundle-file differences (the 3 notes) — that part is right. If "seven" meant a subset (e.g. excluding `16ceef2`/`c89b99e` where raw revision string equals the EMA-side string), AUDIT does not say so. Related wording slip at `AUDIT.md:64`: "two files … (`acquire3.py`, `objective3.py`, trainer files)" — pairs notes list exactly two files.

**GAP (overstated check). Generation audit never reads a training index.**
`AUDIT.md:31-33` says checkpoint identity is compared "for the arms with the training's own index". `audit_generation` compares only now-vs-evaluator-recorded (`audit_entries.py:108-111`) and launcher-vs-evaluator (`:134-135`); it never opens the producing training's checkpoint `.json` index. Index comparison exists only inside `audit_training` (`:289-292`) for trainings in the same pass. For the Dec-12 arms (K0, K0Lb, AB6n…) no index check is evidenced.

**NOTE (scope/temporal blur). §1 is an 08:34 snapshot; §8 silently supersedes parts of it.**
`AUDIT.md:12` (45 entries), `:29` (eight checkpoints), `:38` ("Trainings: none had completed"), `:63` (37 pairs), §4 table (training row "0 completed", `:84`), and §6 (`:125`, "any training" not verified) all describe 08:34. §8 (08:41) updates counts to 48 VERIFIED / 39 pairs but does not update the §1 table, §4 table, or §6 sentence; at 0841 there are also 2 new generation checkpoints (FR3 `19f3906c…`, `c6ee058b…`, `entries_worker1_0841.json:2422,2540`), i.e. 10 distinct generation checkpoints in that pass, and total queue entries grew 128 → 145. Each section is internally scoped ("at 08:34"), but a reader applying §1/§6 after §8 will be misled. Title `AUDIT.md:1` ("two passes, 08:19 and 08:34") also omits the 08:41 pass entirely.

**NOTE (minor numbers).**
- Gen evaluator total: recomputed 4873.6 s vs `AUDIT.md:80` "4,873 s" (truncation), while preserve wall 1885.7 → "1,886" (`:81`) rounds up. Immaterial (±1 s), inconsistent convention.
- `AUDIT.md:34` "(earlier smokes: 20-29 s)" — no earlier-smoke evidence in pack (since-filter is 06:50, `entries_worker*_0834.json:4`).
- `AUDIT.md:84` K0X "at about half after 21 minutes" is a first-pass (08:19) progress statement with no timestamp in the 0834 JSON (incomplete entries store no progress); by 08:34 it was ~36 min into a ~42 min window. Stale, labelled forecast-adjacent, but not recomputable.
- `AUDIT.md:146` "recorded options equal the command's" for K0X training overstates the checked key set: `audit_training` compares 9 keys (`audit_entries.py:251-253`); the dispatched command (`entries_worker2_0841.json:2592`) also contains `--flow-batch-multiplier 4` and `--no-initial-save`, which are never compared to the recorded config.
- `AUDIT.md:100-101` run-id clock claim and `:94-96` gap/per-record ratios do recompute from timestamps/elapsed fields; `AUDIT.md:102-104` `artifact_state: UNVERIFIED` is a queue-file field not stored in the JSON.

## 2. Smoke correction (`audit_entries.py:254-255`, `run.sh:46-48`)

**Verdict: right for the current smokes; narrower than a blanket waiver. NOTE/GAP, not a hidden mismatch for this evidence.**

- `experiments/nc1/run.sh:47` appends `--steps 6 --eval-every 3 --warmup 2 --max-donor-rows 200 --max-replay-rows 70` *after* `"$@"`, so a PASSing smoke's recorded config must show 200/70 regardless of queue intent. `audit_entries.py:254-255` (`asked.update(max_donor_rows=200, max_replay_rows=70)`) therefore does **not** accept any recorded caps: recorded must equal exactly 200/70 (`:256-259`). What it accepts is any *queue-command* caps (999, 0, or absent — current dispatched commands have neither, `entries_worker*_0834.json:22`) and silently executes the runner's. `AUDIT.md:35` ("with the smoke's own row bounds") discloses exactly this. Acceptable for a diagnostic smoke whose weights are removed; it would matter only if queue caps were release intent.
- **Steps are still asserted, but from the queue, not the runner** (`audit_entries.py:243`): `want` = queue `--steps` if present else 6. A queue smoke asking `--steps 500` would be *failed* (recorded 6 ≠ 500) — false-fail direction, not a vacuous pass. Asymmetric with caps, harmless here (no `--steps` in either dispatched smoke; both JSON entries `steps_completed: 6, steps_expected: 6`).
- **Still asserted**: seed (`:251`, default 20261209), twin weight (`:251`), exclusion, parent weights, both LR rates, scope (`:252-253`), via exact dict equality `:258-259`; parent path/hash (`:260-265`, conditional on file existing — see §5). Both smokes: seed 20261209, twin 0.0, parent hash `0eedf70c…` == file-now on each worker, losses bit-identical (0.29363560676574707 → 0.3238021731376648), weights removed.
- **Not pinned**: runner-appended `--eval-every 3 --warmup 2` are in neither `asked` nor any check — a smoke recorded with different eval/warmup still VERIFYs. And the correction itself has **no test** (see §3): no smoke/training fixture exists in `tests/test_nc1_audit_entries.py`.

## 3. Negative controls (`tests/test_nc1_audit_entries.py`)

Positive control (`:59-62`) covers `gen` + `preserve` only — no `read`, `gen-lang`, `smoke`, `train`, `modscale`, or `cleanup` fixture anywhere in the file. Per required rejection:

**Incorrect checkpoint identity (`:65-80`) — intended check, well isolated.**
(a) Overwrite checkpoint bytes (`:67`) → `audit_entries.py:110-111` (now ≠ recorded), substring asserted `:69`. (b) Args point at `checkpoint_001000.pt` with identical bytes (`:71-72`) → `:106-107` path mismatch, substring asserted `:74` (step check `:184` also fires, but the asserted substring proves the path check). (c) Recorded `step=1000` (`:76`) → `:184-185`; assertion is generic FAILED (`:77`) but `step` is used nowhere else, so causation is still specific. (d) Raw recorded vs EMA asked (`:78`) → `:101-104`, substring asserted `:80`.

**Incomplete preservation panel (`:83-102`) — intended for preserve; the gen analogue is explicitly NOT rejected.**
(a) Drop one seed (`:85`) → `:178` per-sentence seed count, substring `:87`. (b) Drop a whole sentence (`:89`) → `:178` chosen-count clause; generic assert `:90`, but only that clause can fire. (c) Foreign filename (`:92`) → `:169/176-177`, substring `:94`. (e) Missing wav (`:100`) → `:199-202`, substring `:102`. **(d) is the tell**: Kabyle `gen` with a record popped (`:95-98`) asserts only `records_missing_from_panel == 1` — class stays VERIFIED, because `audit_entries.py:150-151` records missing panel sentences as `note_missing`, never a problem. So "incomplete panel rejected" holds for `preserve`/`gen-lang` (against the evaluator's *own* chosen count, `:178`) but not for `gen`/`read` completeness against the panel. Dataset at 0834 has missing == 0 everywhere (stored fields), so the AUDIT claim survives; the tool guarantee does not.

**Stale generation output (`:105-114`) — half intended, half masked by precedence. CONFIRMED DEFECT of tool+test.**
(b) Wavs backdated, results fresh (`:110-114`) → `:188-191` audio-window check, substring asserted — clean. (a) Whole entry shifted after completion (`:107`) asserts only `cls in ("REUSED", "FAILED")` (`:108`): in this fixture *every* wav is outside the shifted window, so `problems` is non-empty and `audit_entries.py:221-222` returns **FAILED before the REUSED return at `:223-224` can execute**. For any normal non-empty generation, runner reuse (old results + old wavs) will therefore be classified FAILED, never REUSED — the REUSED class (`audit_entries.py:10`, `AUDIT.md:134`) is effectively dead code except for contrived cases (empty records, or wav mtimes inside but results outside). Both labels block reliance, but the test name ("reported as REUSED", `:105`) claims a distinction the code+fixture do not deliver.

**Mismatched manifests (`:117-141`) — intended checks fire; assertions often imprecise.**
(a) Panel appended after generation (`:119`) fires *both* launcher hash (`:131-133`) and evaluator hash (`:163-164`); assert is any `"panel" in p` (`:121`) — proves at least one manifest check, not both. (b) Evaluator `manifest_sha256` zeroed (`:123`) → only `:163-164` can fire (launcher line untouched), but assert is generic FAILED (`:124`). (c) Record text changed (`:126`) → `:153-154`, generic assert. (d) Contract check FAIL (`:129`) → `:99-100`, generic. (e) Config tamper (`:132`) → `:194-196`, substring asserted `:134` — clean. (f) Duplicate record (`:136`) → `:159-160`, generic assert; only that clause fires (panel sets unchanged). (g) Evaluator provenance hash replaced (`:139`) → `:180-181` pinned prefix, substring asserted `:141` — clean. No fixture *accident* found (hash cache cleared per world `:26`; same-size checkpoint overwrite in (a) of identity test is caught because `ae.sha256` had not cached that path before tampering — `world()` uses the test's own `sha()`, `:20-21`).

**Checks with NO negative control** (all of `audit_training` and `audit_derive` have zero tests; tests call `audit_generation` directly, bypassing `main`):

- `main`: dispatched-command equality (`audit_entries.py:375`, not even asserted — §1 above), runner rc/commit (`:372`), unknown-step → UNVERIFIED (`:385`), exception → UNVERIFIED (`:386-387`), since/status handling (`:362-368`).
- Generation: bundle revision (`:124-125`), launcher checkpoint hash (`:134-135`), evaluator panel *path* (`:165-166`), `gen` foreign records (`:148-149`; only preserve foreign tested), `gen` missing-as-failure (`:150-151`, encodes non-rejection), effective-config seeds (`:197-198`), `read` probe window (`:207-211`; `read` step never fixtured), chimera derived record (`:212-220`), encoder-file hashes recorded-not-asserted (`:126`), declared sources recorded-not-asserted in entries (`:182`), evaluator-sha-absent skip (`:180`), panel/provenance-missing paths (`:128,139,141,163`).
- Training (entire `audit_training`, `:228-315`): status/steps (`:248`), all options incl. seed/twin/exclusion/caps/rates/scope (`:251-259`) and the smoke-cap override itself (`:254-255`), parent hash (`:262-265`), result window (`:268`), log finiteness/last-step (`:270-279`), checkpoint index/window/saves (`:285-300`), gate stage/status/window (`:301-310`), smoke weights removed (`:312-314`).
- Derive (entire `audit_derive`, `:318-345`): modscale source/row/scale/hash/window (`:330-335`), cleanup leftovers/window (`:341-344`).
- `audit_pairs.py` (entire file, no test): `need()` missing-field logic (`:25-41`), weights tuple (`:30`), duplicate/empty records (`:34`), bundle notes (`:42-44`), fetched flag (`:45`, stored not gated). `audit_pending_outputs.py`: no test.

**Five further controls, in order of value:**

1. **Training + smoke tamper suite** (`audit_training`): recorded seed/twin/steps wrong → FAILED; smoke with queue caps 999 but recorded 200/70 → VERIFIED, recorded 999 → FAILED (locks §2 semantics); parent file deleted → must not VERIFY (exposes `:315`, §5). This is now the highest value because §8's release-relevant K0X verdict rests entirely on this untested path.
2. **Main-level missing/mismatched dispatch**: `provenance.json` command ≠ queue command, and missing `provenance.json`/panel file → not VERIFIED (exposes `:375` non-gating and panel-missing vacuity `:141,163`).
3. **Pairs missing-field suite**: `parent_model` missing on both sides → FAILED (exposes `audit_pairs.py:41`); manifest hash missing one side, sources differing, weights swapped, duplicate record → FAILED (locks `need()` `:25-41` against regression to the first-pass defect).
4. **Read + REUSED isolation**: positive `read` fixture (probe inside → VERIFIED); probe outside → FAILED (`:210-211`); results outside but wavs inside → REUSED (exercises `:223-224` and forces a decision on `:221` precedence).
5. **Derive/chimera**: modscale record with tampered source hash/row/scale → FAILED (`:330-332`); `gen` from `chimera.pt` whose derived record hash ≠ evaluator hash → FAILED (`:217-218`). Covers the hand-derived mix inputs `AUDIT.md:103-104` relies on.

## 4. What is established, level by level (current evidence)

**(a) ARTIFACT INTEGRITY — established for Dec-13 outputs; recorded-equality only for Dec-12 raw sides.**
Established: results + every wav present, non-empty, and mtime-inside-window for all 43 generations; checkpoint and panel files hash-now == hash-recorded-at-generation; evaluator bytes match the pinned prefix; K0X training result/checkpoints/logs/gate inside window with index hashes equal; logs finite. Not established: audio content hashes (no generation journal — `AUDIT.md:141` admits), that mtimes prove *generation* rather than copy/touch inside the window, and anything about Dec-12 raw-side *files now* (pairs loads only `results.json` + provenance text, `audit_pairs.py:3-12` — no re-hash of raw checkpoint/panel/audio). `AUDIT.md:63` correctly scopes pairs as "recorded equality".

**(b) GENERATION PROVENANCE — established as recorded identity; not as intent.**
Established (from stored fields + problems[]): evaluator-recorded checkpoint path == given path, weights == asked, panel path/hash (launcher stored; evaluator hash checked at runtime but **not stored** in JSON — `audit_entries.py:162` drops `manifest_sha256`), config == STD+seeds, bundle revision == given, checkpoint step == filename, dispatched == queue (field true, §1). Not established: that the file at the checkpoint path was the *intended* checkpoint before the evaluator loaded it (a swapped-in file self-records its own hash; only K0X's own products get an index comparison, in the training audit), that the evaluator's self-reported `weights`/contract fields are true, or that Dec-12 raw sides were generated locally (windows not re-audited, `AUDIT.md:65-66`; fetched flag is a filename glob, `audit_pairs.py:45`, and does not gate class).

**(c) EVALUATION COMPLETENESS — established for this dataset by stored fields; not guaranteed by the tool for `gen`.**
Dataset: Kabyle missing/foreign == 0; preserve/gen-lang every record a panel row with matching text, both seeds per chosen sentence, distinct count == evaluator chosen (94/188; FR 100/200 at 0841). Not guaranteed: `gen` missing sentences are only noted (`audit_entries.py:150-151`) — an incomplete Kabyle generation VERIFYs; preserve completeness is against the evaluator's *chosen* count (`:178`), and `chosen == admissible` is never asserted (dataset: both 94, stored). Pairs set-equality (`audit_pairs.py:32-35`) cannot detect *both* sides missing the same records. Scoring completeness is window-only (`:209`); probe content, readout outputs, and the §3 rescore are unchecked/unevidenced (`AUDIT.md:124-126` partially admits).

**(d) SCIENTIFIC VALIDITY — not established by any of the three tools.**
Audio content, recogniser/listening, evaluator contract truth (self-reported PASS trusted, `AUDIT.md:33`), panel *correctness* (hash proves same-as-at-generation, not intended panel), exclusion correctness (audit checks recorded == asked, `audit_entries.py:258`, never that asked is right), training quality (finite logs + last step; K0X loss 0.289→0.240 is recorded, not asserted), and all readout numbers (§6). Nothing in the strengthened tools touches (d); passing (a)–(c) says nothing here.

**Where AUDIT.md still blurs levels:** `:19-20`/`:134` dispatched-as-asserted (b claimed, code stores only); `:45` "No reuse occurred. VERIFIED" (occurrence from window+identity); `:49-50` "no reuse can come from the queue as it stands" one sentence after listing retry/manual holes (`:48-49`); `:70-71` rescore VERIFIED-for-panel → other panels by hash equality (b→d leap, no artefact); `:104` derived file checked "against the source's hash" (gen branch `:217` checks derived-file sha vs evaluator, never source-now); `:144-149` training "VERIFIED" with loss quoted and blanket options claim (`:146`) implying more than execution integrity; `:52` "nothing… ambiguous… nothing quarantined" release-usability judgement beyond (a). Mitigations already present and correct: `:10` scope disclaimer, `:30-33` not-proven paragraph, `:65-66`, §6 list.

## 5. Crash-to-UNVERIFIED and vacuous-pass paths after the changes

**CONFIRMED DEFECT. Training path can VERIFY with unverified items.**
`audit_training` returns `("FAILED" if problems else "VERIFIED")` (`audit_entries.py:315`) — the `unverified` list is ignored, unlike generation (`:225`). Consequences: parent file missing (`:267`) → VERIFIED on trainer-recorded hash alone; multiple gate files (`:306-307`) → VERIFIED (newest-by-mtime gate `:301` is used, earlier gates ignored). K0X at 0841 is unaffected (parent present, one gate, `unverified: []`), but §1's training assertion list (`AUDIT.md:38-41`) is conditional in code where it reads absolute.

**GAP. Exceptions → UNVERIFIED (not FAILED), losing the checks.** `main` catches all audit exceptions → `UNVERIFIED, checks={}` (`audit_entries.py:386-387`). Reachable via: missing `train_telemetry.jsonl` — tolerated at `:270-279`, then unconditionally reloaded at `:280` → crash; missing/corrupt `config.json` (`:242`); panel rows lacking `filename`/`ipa` KeyError (`:144,152,168-169`); corrupt results/index JSON (`:94,289`); `float(None)` scale in derive (`:330`); gate file vanishing (`:303`). A corrupt artefact that should be FAILED surfaces as UNVERIFIED — still non-VERIFIED, but `AUDIT.md:16` lumps the classes and a reader can mistake "couldn't check" for "no evidence of failure".

**GAP. Whole-run crashes (no JSON written).** `parse()` is called outside the try (`:356`; `next()` on missing `/run.sh` `:73`, index errors `:74`); `t0 < since` with `t0=None, t1` present (`:365`); results/provenance JSON loads (`:371,374`); `os.makedirs(os.path.dirname(out))` on a bare filename (`:390`). In `audit_pairs.py` there is no per-pair try at all: missing `contract`/`checkpoint`/`records` keys (`:23,32`) or a bare `upbn_rev` line (`:10`) aborts the whole pairs run. `audit_pending_outputs.py:6-7` similarly crashes on malformed entries. One bad entry/pair kills the pass — fail-visible, but no partial evidence.

**GAP. Vacuous VERIFIED paths (generation).** Panel file missing at audit → content and hash-now checks skipped (`:128,141,163` guards; only the manifest *path string* `:165` remains). Provenance present but evaluator line absent → pinned check skipped (`:180` requires non-None) with no unverified note. Launcher checkpoint line absent → `:134` skipped silently. Bundle revision unchecked when queue omits REV (`:124` requires truthy `rev`). Checkpoint step unchecked unless filename matches `checkpoint_(\d+).pt` (`:183-185`) — `chimera.pt` exempt. Empty records: `gen` VERIFYs with zero records if evaluator says COMPLETE (missing only noted `:150`); preserve with `chosen` missing passes `:178`'s guarded second clause. Post-`retain` FLAC: window check counts WAVs only (`:186-189`, "0 of 0 present" passes) and the FLAC fallback (`:199`) checks existence/non-empty without any window check on the `.flac` mtime. Contract `sources` absent → stored `{}` (`:182`), never required in entries (pairs `need()` does require it). Pinned evaluator check is a 16-hex-char prefix (`:180`), not the full 64.

**GAP. Vacuous paths (pairs/pending/derive).** Pairs: `parent_model` both-missing passes (`audit_pairs.py:41`, no `need()` — directly contradicting `AUDIT.md:59-60` blanket claim and §7 `:133`); contract status never checked; checkpoint *step* never compared (hash only, `:29`); bundle-directory diffs are notes only (`:44`); `a_side_is_a_fetched_copy` stored, not gated (`:45-47`); EMA dirs without `results.json` silently skipped (`:15`) so missing pairs are invisible. Derive: modscale source-hash check skipped if source file gone (`audit_entries.py:332` only `if os.path.isfile`); cleanup `removed` list trusted (`:342`). Pending: RUNNING entries excluded (`audit_pending_outputs.py:6`) and unhandled steps skipped uncounted (`:12`) — the "71" is handled-step PENDING/BLOCKED only, a fact `AUDIT.md:46` does not state.

## Close

**Must fix before this audit is relied on for a model release**

1. Gate `dispatched_command_equals_queue_command` (and missing dispatch provenance) into the entry class — `audit_entries.py:375,388` — or permanently downgrade `AUDIT.md:19,134`. (Current 45 entries: field is `true` throughout, so re-issuing with a manual field check unblocks the *current* data.)
2. Make `audit_training` fail closed: honour `unverified` at `:315` (parent `:267`, gates `:307`) and fix the telemetry reload `:280`; add the training/smoke tamper controls (§3.1). K0X §8 itself recomputes clean and is not in doubt.
3. Either assert `gen` completeness in-tool (missing panel sentences → FAILED, replacing `:150-151` note-only) or rename the class so VERIFIED never implies it; for the current 43 the stored `records_missing_from_panel: 0` fields already prove the dataset fact.
4. Fix `audit_pairs.py:41` (`need()` on `parent_model`, plus a contract-status check) or downgrade `AUDIT.md:59-60,133`; store `parent_model` values in pairs JSON so the claim is recomputable.
5. Preserve the missing §8/§3 artefacts (`pairs_*_0841.json`, GPU CSV, rescore output) or downgrade `AUDIT.md:67-71,150-151` to ASSERTED (as §5 already does honestly). Name the 0841 files in `AUDIT.md:4-6`.

**Can wait**

- REUSED vs FAILED precedence (`audit_entries.py:221` before `:223`) and its test (`tests/…:108`) — both labels block; add the isolating fixture when next touching the classifier.
- Smoke asymmetry: pin `--steps 6 --eval-every 3 --warmup 2` from the runner (`:243` + asked keys) instead of queue/default derivation.
- Latent vacuity guards: panel-missing (`:141,163`), evaluator-line-absent (`:180`, and compare full 64-char hash), launcher-ck-absent (`:134`), FLAC window (`:186-199`), derive source-gone (`:332`), pairs fetched/status gating, pending-tool scope wording.
- Crash classification: convert known artefact errors (missing config/telemetry/panel keys) to FAILED with checks preserved, and wrap `parse`/per-pair loads so one bad entry cannot void a whole pass.
- Text: "seven revisions" (`AUDIT.md:73`), "trainer files" (`:64`), training-index phrase (`:32`), stale 21-minute line (`:84`), §6 "any training" (`:125`) vs §8, ±1 s rounding (`:80-81`), earlier-smokes 20–29 s (`:34`).

Bottom line: every recomputable number for the 43 generations, 2 smokes, and the K0X training checks out, and no dataset conclusion changes. What does not yet hold is the *tool-level* guarantee AUDIT.md §1/§7 advertise — dispatched gating, gen completeness, and training fail-closed behaviour are claimed but not enforced, and three §3/§8 claims (rescore, 39 pairs, GPU) have no artefact in the pack.