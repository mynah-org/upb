# Arabic recogniser floor screen, full written pool (0 GPU-h) — 2026-12-18 (CPU-only subagent report)

**Question.** Strengthen the arflr floor screen (`reviews/20261218_arflr/REPORT.md`:
PASS on n=60, 4.9 % coverage) to the full written subset of the same held-out
pool — `ar_heldout_all` holds 193 written rows / 34 speakers — reusing the
arflr scoring path exactly, adding speaker-cluster bootstrap CIs (arflr's were
utterance-only), and giving a verdict against the **floor ≤ 0.30** gate on the
expanded subset. Plus the zero-shot readiness addendum (code reading only).

**Method and evidence classes.** **MEASURED** = computed/read this session on dgx
(worker 1) via `$STAGE/cpu.sh` (`~/fable-upb-staging/cpu.sh`), read-only except
`/tmp/arflr2_screen/` scratch. **DOCUMENTED** = cited repo/worker record.
**NOT VERIFIED** = §6. No GPU job queued, no generation run, no edits outside
this directory (`reviews/20261218_arflr2/`), nothing committed.

---

## Verdict (read this first)

> **PASS on the gate (primary) tier, both forms, including speaker-clustered
> CIs — on 6.7 % of held-out rows.** Primary subset (g2p-v2 `vowels=="written"`,
> §1): **pooled PER 0.252, mean-utterance PER 0.261** (n=193 utts, 34 speakers),
> margins 0.048 / 0.039 under the 0.30 gate (arflr n=60 margins were
> 0.035 / 0.028). Speaker-cluster CI95 upper bounds also pass on this tier:
> mean-utt **[0.235, 0.295]**, pooled **[0.229, 0.287]**.
>
> **One sensitivity caveat:** on the strict tier (160 rows) and the expanded
> tier (198), the *mean-utterance* cluster-CI upper bound is **0.301** —
> it straddles the gate (exceeds by 0.001; seed/B sensitivity measured this
> session: 0.300–0.301). Pooled cluster CIs pass on every tier
> (upper bounds 0.287–0.291). The gate form is the primary vowels-written
> subset, which passes outright; strict/expanded mean-form clustering cannot
> exclude 0.30 at 95 %.
>
> **Subset bias remains the headline caveat.** Coverage is **193/2,900 held-out
> rows (6.66 %)** and **34/200 speakers (17 %)**; 166 speakers contribute zero
> written rows. It is a row-level property of the source text (fully voweled /
> tashkeel prompts), concentrated in few speakers: the two most prolific
> written-row speakers supply 52/193 rows (27 %) with low PERs (0.205, 0.221),
> pulling the utterance-weighted estimate down — excluding them, pooled/mean
> rise to 0.271 / 0.278 (still ≤ 0.30, thinner margin), and a speaker-equal
> descriptive mean is ≈0.28. This floor does not transfer to the guessed-vowel
> majority (93.3 % of held-out rows) nor to dialectal Arabic.

---

## 1. Subset selection (MEASURED on dgx today)

Manifest: `~/disk/ft-audio/ar_donor_20261204/manifests_g2p_v2/ar_heldout_all.jsonl`
(sha256 `ba5f614f…8029`, 2,900 rows, 200 speakers, all `split=="heldout"`,
`language=="ar"`). Script: `select_subset2.py` (stdlib only, run via `cpu.sh`;
tier definitions copied exactly from arflr's `select_subset.py`). Superset
check re-measured today: **all 1,227 `ar_eval` rows are present** in
`ar_heldout_all` by filename.

**Completeness definitions** (identical to arflr §1, from
`ar_donor/ar_g2p_v2.py:333-336`: `vowels=="written"` iff no `vowel_guess` and
no `mater_guess` flag; `article_guess` is *not* counted there):

| tier | rule | n | speakers | coverage of heldout_all |
|---|---|---|---|---|
| **primary** (`vowels=="written"`) | `n_vowel_guess==0`, no `vowel_guess`/`mater_guess` flag | **193** | 34 | 6.66 % |
| strict (sensitivity) | primary **and** no flag containing `guess` (excl. 33 `article_guess` rows) | 160 | 34 | 5.52 % |
| expanded (sensitivity) | no `vowel_guess` flag (adds 5 `mater_guess`-only rows) | 198 | 36 | 6.83 % |

Equivalence of the written criteria verified row-by-row (0 mismatches over
2,900 rows, both field checks). **n=193 primary confirmed exactly as tasked.**

**Hard filters** (all counted in `selection_summary.json`; zero drops):
`language=="ar"`, split in {`heldout`, `eval`} (heldout_all carries
`split=="heldout"` throughout — the one declared adaptation vs arflr);
duration inside the evaluator's default window [1.5, 14] s (all 198 union
rows pass; primary range 2.63–10.44 s, median 5.33 s); audio file exists
(198/198); **speaker-disjoint from training, re-verified today**: 0 overlap
with `ar_train_full` speakers (657) and `ar_train_k1match` speakers (657) —
at pool level (all 200 held-out speakers disjoint) and per tier. **No cap**
(arflr's cap-100 removed — the point of the expansion; declared in the
script docstring). Manifest order. Scored union = expanded 198
(strict ⊂ primary ⊂ expanded), so one hypothesis set serves all tiers.
`selected_union.csv` lists every scored row with tier and ar_eval membership.

**Overlap with arflr (MEASURED):** the 193 primary rows contain all 60 arflr
primary rows (+133 new); the 198 expanded contain all 62 arflr expanded
rows (+136 new). `subset_membership.csv` carries the per-row flags used for
the incremental sensitivities in §3.

**Who the written subset represents (MEASURED).** 34 of 200 held-out speakers
(17 %) have ≥1 written row; 166 (83 %) have none. Those 34 speakers account
for 938/2,900 held-out rows (32.3 %), of which only 193 (20.6 %) are written:
written-ness is mostly a property of the assigned source text, not a stable
"reader type" — the median written-speaker has just 25.7 % of their rows
written (range 0.02–1.00; only 1 speaker all-written), runs 1–28 written rows
(median 4). Prompt readiness (counted, not executed): all 198 union rows have
`prompt_relation == independent_same_speaker` with an existing prompt file.

## 2. Scoring path — arflr/PT precedent reused exactly

Same pinned scripts and recogniser snapshot as arflr, hashes re-verified
today on dgx:

- `prepare_recognition_input.py` sha256 `96287c1b…a539`
  (`~/fable-upb-staging/regression/upb_native/`)
- `score_recognition.py` sha256 `8fdce3ab…44f84f`
  (`~/fable-upb-staging/fable-experiments/bin/`)
- CTC snapshot `…/snapshots/2c733782da5604684829819a5eb744c193fe9398`
  (facebook wav2vec2-xlsr-53-espeak-cv-ft)

Run performed (floor-only, as arflr): scratch dir `/tmp/arflr2_screen/official/`
holding `results.json` with `records: []` plus `eval_manifest.jsonl` = the 198
selected rows verbatim; then exactly the `preserve_score.sh` commands via
`cpu.sh`: `prepare_recognition_input.py` → `recognition_input.json`
(198 references, 0 records), then `score_recognition.py --device cpu
--max-real-per 0.40 --reference-condition upb_true_cfg2` with the same CTC
snapshot. **Declared deviation (same as arflr):** no generation records exist
(floor-only screen), so `by_condition_language` is empty and the deliverable
numbers are the scorer's own `real_speech_floor.ar`, unmodified. Wall time
103 s (official) + 114 s (auxiliary per-item pass), MEASURED. Output:
`recognition_official_expanded198.json`.

Per-item hypotheses from `score_real_items.py` (**byte-identical copy of
arflr's**, sha256 `08fc4f18…68921c9` both copies), importing
`score_recognition.py`'s own `load_recogniser`. **Cross-checks passed:**
auxiliary pooled PER on the 198 = official exactly
(0.25375453133091663 = 2,450/9,655), and mean-utt / utterance-CI also match
to all printed digits (the selected rows' manifest order is filename-sorted,
so the seeded utterance bootstrap draws align — arflr had a small order
effect here). **Reproduction check:** restricting the new items to the 60
arflr primary rows reproduces arflr's primary pooled/mean exactly
(792/2,991 = 0.26479438314944836; mean 0.27169511884997377) — the greedy
decode is deterministic on the overlap. Items: `items.jsonl` / `items.csv`.

Reference and hypothesis are both reduced by `phone_string` (base characters
only, diacritics/modifiers dropped, `ː` kept; arflr §2): `sˤ/tˤ/ðˤ/zˤ`
collapse to their bases — **this PER measures base phones only**;
pharyngealisation marking stays probe territory.

**Cluster CIs (new this screen).** `aggregate_items2.py`: speakers resampled
with replacement (all of a drawn speaker's utterances enter together, with
multiplicity), statistic recomputed per replicate; B=10,000, seed 0,
percentile interval with the `metrics.bootstrap_ci` index convention.
Utterance CIs remain the scorer's own `bootstrap_ci` (B=2,000, seed 0) for
comparability with arflr/official. Monte-Carlo sensitivity of the cluster
bounds was measured this session (seeds 0/1/42 at B=10,000; B=2,000/20,000
at seed 0, recomputed from `items.jsonl`): primary mean-upper stays
0.294–0.296, strict/expanded mean-upper stays 0.300–0.302 — the strict
straddle is not a seed artefact, and its magnitude (≈0.001) is within MC
noise of the gate line.

## 3. Results

| tier | n utts | speakers | edits / ref symbols | **pooled PER** | **mean-utt PER** | CI95 utt (mean) | CI95 cluster (mean) | CI95 cluster (pooled) |
|---|---:|---:|---:|---:|---:|---|---|---|
| strict (no guess flag) | 160 | 34 | 1,872 / 7,380 | 0.254 | 0.264 | [0.246, 0.283] | [0.235, **0.301**] | [0.226, 0.291] |
| **primary (vowels written)** | **193** | **34** | **2,407 / 9,538** | **0.252** | **0.261** | [0.247, 0.278] | [0.235, 0.295] | [0.229, 0.287] |
| expanded (no vowel_guess) | 198 | 36 | 2,450 / 9,655 | 0.254 | 0.266 | [0.249, 0.284] (official) | [0.239, **0.301**] | [0.230, 0.288] |
| primary, arflr-60 subset (reproduction) | 60 | 30 | 792 / 2,991 | 0.265 | 0.272 | [0.247, 0.297] | [0.246, 0.301] | [0.239, 0.292] |
| primary, incremental 133 rows | 133 | 24 | 1,615 / 6,547 | 0.247 | 0.256 | [0.236, 0.276] | [0.227, 0.299] | [0.221, 0.290] |

Coverage of scoring: 198/198 selected rows transcribed, 0 empty hypotheses,
primary ref lengths 13–123 base symbols (median 43).
**Caps-equivalent (`hit_max_frames`): not applicable** — real speech has no
generation frames; stated, not zero-filled (as arflr).

Per-speaker (primary tier, `per_speaker_primary.csv`): 34 speakers — counts
per speaker: 1×10, 2×4, 3×2, 4×2, 5×4, 6×1, 7×1, 8×3, 10×3, 11×2, 24×1, 28×1.
The two prolific speakers (`ar-cf7fb1dae049` 28 utts pooled 0.205;
`ar-4877815ea4b6` 24 utts pooled 0.221) supply 27 % of primary rows with
below-average PER;
among multi-utt speakers pooled PER ranges 0.171–0.382. Worst utterance
0.82; 56/193 primary utterances (29 %) individually exceed 0.30 — the
≤0.30 verdict is a corpus statement, not per-row.

## 4. Verdict vs the ≤0.30 gate (expanded subset)

- **Primary (gate tier) pooled:** 0.252 ≤ 0.30 → **PASS**, margin 0.048;
  cluster CI95 [0.229, 0.287] → upper bound also ≤ 0.30.
- **Primary mean-utterance:** 0.261 ≤ 0.30 → **PASS**, margin 0.039;
  utterance CI95 [0.247, 0.278], cluster CI95 [0.235, 0.295] → both upper
  bounds ≤ 0.30.
- **Strict sensitivity:** pooled 0.254 / mean 0.264 point-PASS; pooled
  cluster upper 0.291 PASS; **mean cluster upper 0.301 — does not exclude
  0.30** (straddle; measured seed/B range 0.300–0.301).
- **Expanded sensitivity:** pooled 0.254 / mean 0.266 (official scorer)
  point-PASS; pooled cluster upper 0.288 PASS; mean cluster upper 0.301 —
  same straddle.
- **Validity under the scorer's own hard gate:** floor 0.254 ≤ 0.40 →
  `COMPLETE`/`valid`.

**Classification: PASS on the gate tier in both forms, including
speaker-clustered uncertainty — conditional / subset-bound (MEASURED numbers,
interpretation labelled).** Versus arflr (n=60, unclustered), the expanded
pool improves both margins and survives clustering on the primary tier; the
incremental 133 rows are slightly *easier* (pooled 0.247), so the n=60
estimate was not flattered by selection within the written pool. Remaining
honesty bounds: (i) coverage 6.66 % of held-out rows / 17 % of speakers,
fully-voweled-text register only — no transfer to guessed-vowel or dialectal
Arabic; (ii) utterance weighting leans on two prolific low-PER speakers
(excl. top-2: 0.271/0.278; speaker-equal descriptive ≈0.28 — post-hoc
descriptives, not the gate estimands); (iii) strict/expanded mean-form
cluster bounds straddle 0.30 by ≈0.001. If a future panel uses guessed-vowel
rows, this number must not be reused as its floor (carried from arflr §4).

## 5. Zero-shot readiness addendum (code reading only, no generation run)

The pinned evaluator on dgx
(`~/upb-runtime/pinned/eval_e1108354_upbn_16ceef2/eval_upb_native.py`,
sha256 `e1108354…ed52f`, re-verified unchanged today) keeps
`--unknown-language {error,null}` with default **`error`** (L73) and true
mode by default (L294): if any panel language is outside the checkpoint's
language mapping and policy is `error`, it fails closed with a
CONTRACT_VIOLATION **before** the generation loop (L444–450) — so a step-4
zero-shot `ar` control would need the flag passed **explicitly**
(`--unknown-language null`, or `--lang-mode null`); the rows then generate
under the null language, are counted in `true_mode_null_fallback_rows`
(L527, L537), and carry `requested_lang`, i.e. a declared null-language
control rather than an "ar mode" generation — exactly as documented in
arflr §5, unchanged. Prompt-side readiness of this expanded subset is
counted (not executed): all 198 union rows have an existing
same-speaker independent `prompt_audio` (§1); `select_prompt` admissibility
itself was not run (no GPU run, by design).

## 6. NOT verified (explicit)

- The step-3 parent checkpoint's actual `languages` list (not read; §5 rests
  on DOCUMENTED lineage + pinned code re-read today, as in arflr).
- `select_prompt` admissibility execution and any encoder atomic-vocab
  coverage of `ħ ʕ χ ʁ` (generation-side; no run performed, by design).
- Whether the CV-finetuned recogniser's floor transfers to non-CV Arabic
  (dialects, FLEURS ar_eg) — no such measurement this session (carried from
  arflr §7).
- Cluster-bootstrap estimand: percentile speaker-resampling around the
  utterance-weighted statistics (B=10,000, seed 0 declared; MC sensitivity
  measured §2). Speaker-equal and excl.-top-2 figures in §4 are post-hoc
  descriptives from the same items, not preregistered gate forms.
- `ar_g2p_v2`'s own correctness beyond its flag semantics (carried from
  arflr §7; not re-reviewed here).
- dgx2 has no copy of this screen's inputs verified (ar donor asymmetry
  DOCUMENTED in arflr; untouched here — dgx only, read-only).

## Appendix — files in this directory

| file | what |
|---|---|
| `REPORT.md` | this report |
| `select_subset2.py` | subset selection on `ar_heldout_all` (run on dgx via `cpu.sh`); tier definitions = arflr's, adaptations declared in docstring |
| `selection_summary.json` | counts, tiers, disjointness overlap = 0, manifest hashes, written-speaker concentration |
| `selected_union.csv` / `selected_union.jsonl` | the 198 scored rows (manifest order) with tier + ar_eval membership |
| `subset_membership.csv` | filename → in-ar_eval primary/expanded flags (incremental sensitivities) |
| `score_real_items.py` | per-item hypotheses reusing scorer's `load_recogniser` (byte-identical to arflr's) |
| `items.jsonl` / `items.csv` | per-utt ref/hyp (base-phone), edits, ref_len, per-utt PER |
| `aggregate_items2.py`, `aggregate.json`, `tiers.csv` | tier aggregates: utterance CI (scorer's) + speaker-cluster CIs (B=10,000, seed 0) |
| `per_speaker_primary.csv` / `per_speaker_strict.csv` | per-speaker pooled/mean PER |
| `recognition_official_expanded198.json` | unmodified scorer output (floor-only input) |
| `prepare.log`, `recognition.log` | scorer/prep logs as run |

Commands (dgx, all Python via `~/fable-upb-staging/cpu.sh`, scratch
`/tmp/arflr2_screen/`): `select_subset2.py` → scratch `results.json{records:[]}`
+ `eval_manifest.jsonl` → `prepare_recognition_input.py` (hash `96287c1b…`) →
`score_recognition.py … --max-real-per 0.40 --reference-condition upb_true_cfg2`
(hash `8fdce3ab…`, CTC snapshot `2c733782…`, device cpu, 103 s) →
`score_real_items.py` (cross-check exact, §2; 114 s) → `aggregate_items2.py`.
Local reads: arflr REPORT + scripts + `aggregate.json` (reproduction check);
worker `preserve_score.sh`, PTZS receipt hashes, pinned evaluator
(hash + unknown-language lines re-verified today).
