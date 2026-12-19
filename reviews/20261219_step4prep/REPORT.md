# Step-4 trimmed assets — BUILD A (PV+DE+ES+PT replay union) + BUILD B (trimmed ar written donor) — preparation report

**Status: BUILT on dgx only, verified two-build byte-identical (both builds),
audits PASS. NOT QUEUED, no training. PROVISIONAL** (new builders authored by
this subagent; independent review owed per `AGENTS.md` rule 7 before either
asset is authoritative for a run). CPU-only on dgx (worker 1, `spark-950f`,
2026-12-19 ~04:23–05:27 UTC), every worker Python job through
`~/fable-upb-staging/cpu.sh`; all worker writes confined to
`~/upb-runtime/staging-step4/`. No GPU job run or queued; `add_entries` not
run; nothing committed. Context read first: `reviews/20261219_arprep/REPORT.md`
§2–3, `reviews/20261218_trim17prep/REPORT.md` (builder usage),
`docs/SUPERVISED_TRACK.md` §55 addendum (SEQSTEP3TRIM2 / PROP25L0 / PROP10P
queued there).

Evidence classes: **MEASURED** = computed/read this session with the artefact
named; **SIMULATED** = computed by the simulation validated in §1.1, not yet
by a trainer run; **DESCRIPTIVE** = exact group counts with no trainer-rule
claim; **HYPOTHESIS** = labelled untested premise; **NOT VERIFIED** = §4.

**Verdict (read this first).**

> **BUILD A DONE.** Full trimmed replay union `replay_pvdeespt_trim.jsonl`
> (3021 rows: cs340 de484 en327 es241 hi284 it374 pt196 sw360 xh70 yo345),
> sha256 `1b421863…`. Simulation validated fail-closed against STEP3TRIM2
> (effective 2824 reproduced exactly). Predicted trainer counts:
> **3018 effective / 3 prompt-dropped uncapped; 2997 / 3 under the
> STEP3TRIM2 entry's `--max-replay-rows 3000`, which truncates 21 rows**
> (pool > cap — the §56 prereg must declare the step-4 cap and must list
> `pt` in `--replay-languages`). Cache stage predicted to drop 0 (actual
> durations all ≤20.0 s, AUDIT_PASS).
> **BUILD B DONE.** Written-subset filter **recomputed**: 10,074 / 193 rows
> (conjunct mismatches 0). Trimmed donor `ar_donor/R1.jsonl` (10,074 rows,
> 9,110 trimmed, sha256 `f06103f3…`) + trimmed dev `ar_donor/dev.jsonl`
> (193 rows, sha256 `ecbbe119…`), sec44 rule, two-build byte-identical
> over 9,112 / 179 files, audits PASS, residual trail exactly 0.15 s on
> all 9,110 trimmed outputs. **Licence in both receipts is
> `CLAIMED_TEXT_OPEN`, not RECORDED** (arprep §1.4 owner capture still
> owed; the donor guard must not pass this as authoritative yet).

---

## 1. BUILD A — full trimmed replay pool PV+DE+ES+PT

Manifest **union of already-trimmed rows — no re-trimming**: dees-first
filename dedup of the two sources below. Trainer chain replicated from
`build_trim17p.py` / `build_prop10p.py` (read_manifest dedup →
language filter → sha-sorted cap → `assign_independent_prompts`, replay
seed = train seed + 2).

### 1.1 Simulation validation vs STEP3TRIM2 (MEASURED; builder fails closed)

Before writing anything, `build_step4_replay.py` asserts: dees source
sha256 == `b745ae4e…cbd2a`; reads `SEQSTEP3TRIM2-S11/train/config.json`
(sha256 `e8b6b766…`) and asserts seed 11 / cap 3000 / not stratified /
config-recorded manifest sha == source sha; replays the chain on the
deduped dees source (3065 raw → 2825 deduped, 240 duplicate de rows
dropped) and requires equality with the config: `replay_rows` **2824**,
`dropped_prompt[2]` **1**, per-language
`cs340 de484 en327 es241 hi284 it373 sw360 xh70 yo345`, cap a no-op.
Output: `validation STEP3TRIM2 reproduced: effective 2824 dropped 1 …`
(`buildA1_stdout.txt`). Any mismatch exits non-zero before any pool write.

### 1.2 Union pool (MEASURED construction; SIMULATED effectiveness)

Invocation (dgx, via `~/fable-upb-staging/cpu.sh`, run twice — §1.4):

```
build_step4_replay.py --dees ~/upb-runtime/staging-trim3/replay_dees_trim.jsonl \
  --pt ~/upb-runtime/staging-trim4/pt_dose/R1.jsonl \
  --validate-config ~/upb-runtime/exp/nc1/SEQSTEP3TRIM2-S11/train/config.json \
  --out ~/upb-runtime/staging-step4/replay_pvdeespt_trim.jsonl \
  --receipt ~/upb-runtime/staging-step4/replay_pvdeespt_trim.receipt.json
```

Sources: dees `b745ae4e…` (3065 raw rows) + PT trimmed donor `42e17ef4…`
(196 rows, all `pt`). Union: 3261 raw → **3021 deduped** (240 duplicates
dropped, all within-dees; 0 cross-source collisions, 0 within-PT).
Required languages de/es/pt present; language set exactly
PV7+de+es+pt. Audio: 3021/3021 `audio` files exist, 0 missing
`prompt_audio` (2014 self-prompt-exempt rows' prompt files exist and
differ from the target recording, audit §1.4).

| lang | pool rows | speakers | self-exempt | uncapped prompt-dropped | uncapped effective | **cap-3000 effective** | max manifest dur. (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| cs | 340 | 340 | 340 | 0 | 340 | **337** | 17.88 |
| de | 484 | 48 | 0 | 0 | 484 | **482** | 20.0 |
| en | 327 | 327 | 327 | 0 | 327 | **325** | 18.656 |
| es | 241 | 24 | 0 | 0 | 241 | **239** | 19.53 |
| hi | 284 | 284 | 284 | 0 | 284 | **280** | 19.19 |
| it | 374 | 188 | 288 | 1 | 373 | **371** | 16.73 |
| pt | 196 | 28 | 0 | 2 | 194 | **192** | 20.0 |
| sw | 360 | 360 | 360 | 0 | 360 | **358** | 19.62 |
| xh | 70 | 70 | 70 | 0 | 70 | **70** | 9.29 |
| yo | 345 | 345 | 345 | 0 | 345 | **343** | 19.41 |
| **total** | **3021** | | 2014 | **3** (it1 pt2) | **3018** | **2997** | |

Uncapped dropped filenames: `it__4018_9630_000002`, `pt__10670_10668_000000`,
`pt__3427_2564_000000` (the 2 PT singletons are exactly why STEP3TRIM2
recorded `donor_rows` 194 from the 196-row PT manifest).

**Cap flag for the §56 prereg (load-bearing).** The pool (3021) exceeds
the STEP3TRIM2 entry's `--max-replay-rows 3000`. If the step-4 entry
keeps cap 3000, the trainer truncates the 21 sha256-last rows before
prompt assignment (per-language cap losses in the table; no extra
prompt drops result). Predicted trainer config then: `replay_rows` 2997,
`dropped_prompt[2]` 3. If the prereg wants the full pool, declare
`--max-replay-rows ≥3021` (predicted 3018 / 3). Either way the entry's
`--replay-languages` must include `pt` (10 languages): the STEP3TRIM2
9-language list would filter all 196 PT rows out. Kept/dropped counts
are seed-invariant (seed picks the mate, not survival — demonstrated:
seed 25 recount identical, receipt `seed_sensitivity`).

| artefact | where | sha256 |
|---|---|---|
| `replay_pvdeespt_trim.jsonl` (3021 rows) | dgx `~/upb-runtime/staging-step4/` | `1b4218632021abc3c2e45e8cd6fdde747567b70ca48ef582021b1f1254b247fa` |
| `replay_pvdeespt_trim.receipt.json` | same dir (copy here) | `da4100148f6fff9e1c105cbdb55bde49ec2b34aad9175b53329fc47153dc88b3` |
| builder `build_step4_replay.py` | same dir (copy here) | `aa603e2fb4ac20f51fc8183c49e8dd0dd068066c964aeebc57698b4cc3f2fa28` |

Output rows are the original source JSON objects re-dumped with
`json.dumps(ensure_ascii=False)`, sorted globally by `sha256(filename)`,
trailing newline (prior builders' convention). No row has manifest
duration >20.0 s.

### 1.3 Two-build (MEASURED)

Second build into `staging-step4/build2/` with identical arguments
(basename-only output record → deterministic receipt): pool and receipt
`cmp`-identical (`POOL_CMP_OK`, `RECEIPT_CMP_OK`).

### 1.4 Independent audit (MEASURED; `audit_step4_replay.py`, separate group-arithmetic path)

`AUDIT_PASS`, exit 0 (`auditA_stdout.txt`): union rebuilt dees-first,
output filename set / sha order / per-row object equality vs sources all
exact; group arithmetic (kept = self-exempt + non-self in groups ≥2)
reproduces both receipt simulations incl. dropped-filename lists;
**actual `sf.info` durations of all 3021 pool audios ≤20.0 s (max exactly
20.0), 0 undecodable → cache stage predicted to drop 0 rows**, final
predicted effective = 3018 uncapped / 2997 capped.

## 2. BUILD B — trimmed Arabic written-subset donor (+ trimmed dev)

### 2.1 Written-subset filter, recomputed (MEASURED)

`filter_ar_written.py` applies arprep's tier definitions exactly
(primary = `vowels=="written"` ∧ `n_vowel_guess==0` ∧ no
`vowel_guess`/`mater_guess` flags) and **fails closed if the conjuncts
disagree on any row**. Recomputed on dgx `manifests_g2p_v2/`:

| manifest | rows | vowels guessed / written | primary strict | kept speakers | kept duration-field sum |
|---|---:|---|---:|---:|---:|
| `ar_train_full.jsonl` (sha `8cabebb0…`) | 45,693 | 35,619 / **10,074** | 10,074 | 159 | 46,287.780 s (12.858 h) |
| `ar_heldout_all.jsonl` (sha `ba5f614f…`) | 2,900 | 2,707 / **193** | 193 | 34 | 1,079.532 s |

Tier-conjunct mismatches **0** on both (field == strict on every row);
all kept rows' audio exists; 0 duplicate filenames. The tasked
10,074 / 193 figures are thus independently reproduced, not trusted.
Filtered inputs (original order/objects):
`ar_donor/ar_train_full_written.jsonl` sha256 `7fcb2c26…`,
`ar_donor/ar_heldout_written.jsonl` sha256 `63b5bba2…`; filter receipt
`ar_donor/filter_receipt.json` sha256 `d0b33777…` (copy here).
Filter two-build into `ar_donor/filter_build2/`: both manifests and the
receipt `cmp`-identical. Top speaker in the written train subset: 752
rows (7.5 % — matches arprep's recount).

### 2.2 Trim (MEASURED; sec44 rule, frtrim receipt form)

Builder `experiments/r9/build_trim_manifests.py` reused exactly, copied
to `staging-step4/builders/build_trim_manifests.py`, sha verified
identical local == worker == trim4 copy:
`6d9e459d6bbe8e2e9a2c10e199d29f6550fcb4503935f3431d71c64bc739bf7a`.
STIT pinned `8b9631f` (`~/upb-runtime/stit/current`). Rule:
`stit.audio.analyze` speech-end estimate, cut at end + 0.15 s, trim iff
saving beyond the pad > 0.10 s strict (effective trail threshold
> 0.25 s), PCM_16 FLAC sample slice, `prompt_audio` never touched.

Exact invocations (dgx, `staging-step4`, via cpu.sh):

```
# dev first (its sha is recorded in the R1 receipt)
build_trim_manifests.py --input-manifest ~/upb-runtime/staging-step4/ar_donor/ar_heldout_written.jsonl \
  --output-manifest ~/upb-runtime/staging-step4/ar_donor/dev.jsonl \
  --audio-dir ~/upb-runtime/staging-step4/ar_donor/dev_audio \
  --receipt ~/upb-runtime/staging-step4/ar_donor/dev.receipt.json \
  --pad-s 0.15 --min-saving-s 0.10 --language ar \
  --source "Common Voice 17.0 Arabic (fixie-ai/common_voice_17_0 mirror rev 34f78a43893414e7b6e271ba94c1d5e05f18b239; ar_heldout_all v2 written-vowels primary subset, 193 rows) with trailing silence trimmed at stit.audio speech_end_est +0.15s" \
  --licence "CC0-1.0 claimed - licence text capture OPEN (reviews/20261219_arprep/REPORT.md sec.1.4)" \
  --licence-status "CLAIMED_TEXT_OPEN" \
  --note "Step-4 ar donor dev, trimmed in the same sec44 form as ar_donor/R1 (staging-step4); source rows = ar_heldout_all.jsonl (manifests_g2p_v2) filtered vowels==written (see ar_donor/filter_receipt.json); all non-audio/duration fields preserved verbatim; eval panels for step-4 generations are the ar_eval written tiers per the coordinator prereg (SUPERVISED_TRACK sec.56), not this dev"

# R1 donor (same flags, plus dev naming)
build_trim_manifests.py --input-manifest ~/upb-runtime/staging-step4/ar_donor/ar_train_full_written.jsonl \
  --output-manifest ~/upb-runtime/staging-step4/ar_donor/R1.jsonl \
  --audio-dir ~/upb-runtime/staging-step4/ar_donor/audio \
  --receipt ~/upb-runtime/staging-step4/ar_donor/R1.receipt.json \
  --pad-s 0.15 --min-saving-s 0.10 --language ar \
  --source "Common Voice 17.0 Arabic (fixie-ai/common_voice_17_0 mirror rev 34f78a43893414e7b6e271ba94c1d5e05f18b239; ar_train_full v2 written-vowels primary subset, 10074 rows) with trailing silence trimmed at stit.audio speech_end_est +0.15s" \
  --licence "CC0-1.0 claimed - licence text capture OPEN (reviews/20261219_arprep/REPORT.md sec.1.4)" \
  --licence-status "CLAIMED_TEXT_OPEN" \
  --dev-manifest ~/upb-runtime/staging-step4/ar_donor/dev.jsonl \
  --dev-handling "trimmed with the same sec44 rule (staging-step4/ar_donor/dev.jsonl + dev.receipt.json, manifest sha ecbbe11978b7d47a31f2c28eca22fad42cfdc359f66d00807a7fa2ef29854421); built from ar_heldout_all v2 written-primary subset (193 rows); eval panels for step-4 generations are the ar_eval written tiers per the coordinator prereg (SUPERVISED_TRACK sec.56), not this dev" \
  --note "Step-4 ar donor R1 (written-subset donor, vowel policy option (a) per reviews/20261219_arprep/REPORT.md sec.3.3); source rows = ar_train_full.jsonl (manifests_g2p_v2, 45693 rows) filtered vowels==written (see ar_donor/filter_receipt.json); all non-audio/duration fields preserved verbatim; prompt_audio never touched"
```

| output | rows | trimmed | verbatim | no-speech | exact duration before → after | manifest sha256 | receipt sha256 |
|---|---:|---:|---:|---:|---|---|---|
| `ar_donor/R1.jsonl` (+ `audio/`, 9110 FLACs) | 10,074 | 9,110 | 964 | 0 | 46,287.780 → 41,895.108 s (−4,392.672 s, −9.49 %) | `f06103f3616748f1312e67444b9d1e372ff11769f0cfa26d640a3067972fac45` | `49aaf0a55b10c838f29598b507e790a074a8acd932c855904b3d0d9ad34028d1` |
| `ar_donor/dev.jsonl` (+ `dev_audio/`, 177 FLACs) | 193 | 177 | 16 | 0 | 1,079.532 → 947.830 s (−131.702 s) | `ecbbe11978b7d47a31f2c28eca22fad42cfdc359f66d00807a7fa2ef29854421` | `c3561a7470fec8972e3e996e289edf0d4b4e058ce318e16af0197e31f810b599` |

Trail stats (exact trail = file s − builder-estimator end): R1 trimmed
median 0.588 s (min 0.252, p90 0.940, max 5.696), verbatim max 0.248 s;
dev trimmed median 0.836 s (min 0.336, max 3.092). Wall times MEASURED:
R1 66 s / 64 s, dev ~1.5 s (page-cache warm). Receipts in frtrim form:
source manifest sha256 (of the filtered inputs above, themselves
receipted to the v2 sources in §2.1), rule params, licence fields,
trail stats, per-row source/target sha256 for every row.

**Dev choice (documented deviation, per tasking).** Unlike trim4's PT
precedent (dev reused untrimmed in place), the step-4 dev here is the
193-row heldout written subset **trimmed with the same rule**, named by
sha in the R1 receipt (`dev_manifest_sha256 ecbbe119…`). The eval panels
for step-4 generations are the `ar_eval` written tiers, handled
separately by the coordinator prereg (§56) — this dev is the donor-dev
small panel only.

**Licence (honest receipt).** Both receipts carry
`licence = "CC0-1.0 claimed - licence text capture OPEN …"` and
`licence_status = CLAIMED_TEXT_OPEN` — **not** `RECORDED`. The CC0 text
capture (arprep §1.4, owner-side) is still owed; until it lands the
donor is `DIAGNOSTIC_NON_AUTHORITATIVE` in spirit and any donor-guard
expecting RECORDED will (correctly) refuse authoritative use. No licence
claim is upgraded by this build.

**Descriptive donor stats (no trainer-rule claim).** R1: 159 speakers,
top speaker 752/10,074 rows (7.5 %); all rows carry
`prompt_audio`+`prompt_filename`, none is self-prompt-exempt; **51 rows
are singleton-speaker rows** (their speaker occurs once in R1). If donor
admission applies the same mate rule as replay (PT precedent:
196 → `donor_rows` 194 = 2 singletons dropped), R1 donor-effective
would be 10,023 — labelled **HYPOTHESIS** here: donor admission
semantics were not read or simulated in this task; the coordinator
confirms in §56. Dev: 34 speakers, 10 singleton rows (descriptive).
Max R1 manifest duration 10.44 s; 0 rows >20 s.

### 2.3 Two-build (MEASURED)

Trim4 method: outputs deleted inside `staging-step4/ar_donor/` only and
rebuilt with the identical command to the **same paths** (the trim
receipt embeds absolute paths, so same-path rebuild is the byte-identity
test). sha256 lists over manifest + receipt + every FLAC compare equal
(`cmp` clean; lists here):
R1 9,112 files, list sha `b69c4a86…` (`build1.sha256` == `build2.sha256`),
build stdouts identical; dev 179 files, list sha `e3d98466…`
(`dev_build1.sha256` == `dev_build2.sha256`), stdouts identical.

### 2.4 Audits (MEASURED; `audit_ar_donor.py`)

Both `AUDIT_PASS`, exit 0 (`audit_R1_stdout.txt`, `audit_dev_stdout.txt`):
receipt manifest/source/builder shas match recomputation; row count and
filename order identical input→output; every field except
`audio`/`duration` identical on all rows; verbatim rows keep path +
duration exactly; trimmed rows' duration field ==
`round(sf.info s, 2)`, target/source sha256 recomputed == receipt,
trail >0.25, cut == end+0.15; every output row written-primary; audio
dirs contain exactly the referenced trimmed files (9,110 / 177);
duration sums match receipts. Residual trail re-measured with the
builder estimator: audit sampled 4,555/9,110 R1 trimmed outputs
(stride 2) all exactly 0.15 s, and a follow-up full pass
(`residual_full_stdout.txt`) confirms **9,110/9,110 exactly 0.15 s, 0
bad**; dev 177/177 exactly 0.15 s. Source v2 manifests re-hashed after
all builds: unchanged (`8cabebb0…`, `ba5f614f…`).

## 3. Evidence classification

- **MEASURED:** source identities/shas; written counts recomputed
  (10,074 / 193, mismatches 0); union construction, counts, audio
  existence (3,021 files + prompts), actual durations (max 20.0 s);
  trim decisions, FLAC outputs, trail statistics, residual trails
  (9,110/9,110 + 177/177 at exactly 0.15 s); two-build byte-identity for
  all four builders (pool+receipt, filter×2+receipt, R1 manifest+receipt
  +9,110 FLACs, dev manifest+receipt+177 FLACs); independent audits
  (group arithmetic path for BUILD A; full field/hash recompute for
  BUILD B) PASS.
- **SIMULATED (validated model, not a trainer run):** BUILD A effective
  counts 3018 uncapped / 2997 capped and `dropped_prompt[2]` 3 — the
  simulation reproduced STEP3TRIM2's real trainer config exactly
  (2824 / 1, per-language) fail-closed before use, and the cache stage
  was separately audited to 0 predicted drops on actual durations.
- **DESCRIPTIVE (exact counts, no rule claim):** R1/dev speaker counts,
  top-speaker share, singleton-speaker rows (51 / 10).
- **HYPOTHESIS:** R1 donor-effective ≈10,023 if donor admission mirrors
  the replay mate rule (donor semantics not verified here); that the
  written-subset donor teaches Arabic at step 4 (the unrun screen's
  question; vowel policy (a) was the coordinator/owner call recorded in
  arprep §3.3).
- **PROVISIONAL:** `build_step4_replay.py`, `filter_ar_written.py`,
  `audit_step4_replay.py`, `audit_ar_donor.py` pending independent
  review (rule 7). `build_trim_manifests.py` is the previously reviewed
  sha (trim2/3/4 precedent); STIT pin `8b9631f` as in trim4.

## 4. NOT verified (explicit)

1. **No trainer/GPU execution** — smoke, training, generation, the
   cache stage and prompt assignment at runtime, and donor admission
   were not exercised; BUILD A counts are SIMULATED, BUILD B donor
   counts are DESCRIPTIVE only.
2. **Step-4 entry parameters undecided here:** the `--max-replay-rows`
   cap (3000 truncates 21 rows — §1.2 flag) and `--replay-languages`
   (must add `pt`) are the coordinator §56 prereg's declarations; this
   prep makes no choice.
3. **Licence text for CV17-ar** still open (arprep §1.4); both BUILD B
   receipts say `CLAIMED_TEXT_OPEN`. Authoritative donor status NOT
   established.
4. **No listening / acoustic-correctness check** of cuts beyond the
   builder estimator (residual exactly 0.15 s *by that estimator*;
   `speech_bounds` disagreement is documented precedent, trim4 §2);
   audio decodability checked only via `sf.info` headers (both audits),
   IPA↔audio correctness not re-judged.
5. **dgx2 symmetry not done:** assets exist on dgx only, per tasking
   (BUILD A and B are dgx builds). Before any dgx2 use, copy
   `staging-step4` and verify hashes there (AGENTS.md §11) — including
   the ar donor audio scope (arprep §2 quantified the sync; the trimmed
   R1 audio is a new file set of 9,110 FLACs whose dgx2 presence is
   **not** verified).
6. **Eval panels for step-4 generations** (`ar_eval` written tiers,
   `--unknown-language null` zero-shot forms per arprep §5) are the
   coordinator prereg's, not built here; only the trimmed donor dev
   (193 heldout-written) was built, per tasking.
7. FLAC byte-determinism is demonstrated **same worker, same builder,
   same STIT pin, page-cache-warm rebuilds**; cross-worker byte equality
   of re-encoded FLACs was not tested (hashes must be re-verified after
   any copy, per §11 rule).

## 5. Files in this directory

`REPORT.md` (this file) · `build_step4_replay.py` · `filter_ar_written.py` ·
`audit_step4_replay.py` + `auditA_stdout.txt` · `audit_ar_donor.py` +
`audit_R1_stdout.txt` + `audit_dev_stdout.txt` + `residual_full_stdout.txt` ·
`build_trim_manifests.py` (worker copy, sha `6d9e459d…` == repo) ·
`replay_pvdeespt_trim.receipt.json` · `filter_receipt.json` ·
`R1.receipt.json` · `dev.receipt.json` · `buildA1_stdout.txt` ·
`buildA2_stdout.txt` · `filter_stdout.txt` · `filter2_stdout.txt` ·
`R1_build{1,2}_stdout.txt` · `dev_build{1,2}_stdout.txt` ·
`build{1,2}.sha256` · `dev_build{1,2}.sha256` (two-build lists).

Worker-only (not copied to the dev machine): the pool and filtered/R1/dev
manifests, all trimmed FLACs (9,110 + 177), `build2/` and
`filter_build2/` second-build copies, build/audit stderr logs, in
`dgx:~/upb-runtime/staging-step4/` (875 MB total; dgx free 643 GB at
final check). Nothing was committed; no edits outside this directory and
that staging dir. Sources untouched (v2 manifests, trim3 pool, PT donor
re-hashed / read-only throughout).
