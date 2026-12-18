# Arabic recogniser floor screen (0 GPU-h) — 2026-12-18 (CPU-only subagent report)

**Question.** Measure the pinned recogniser's real-speech floor for Arabic on
speaker-disjoint held-out CV17-ar speech with complete vowel-written g2p-v2 IPA,
against the fourthprep gate **floor ≤ 0.30** (`reviews/20261218_fourthprep/REPORT.md`
§3.2, prereg skeleton P2), reusing the PT floor scoring path exactly. Plus a
code-reading check of zero-shot language handling in the pinned evaluator.

**Method and evidence classes.** **MEASURED** = computed/read this session on dgx
(worker 1) via `$STAGE/cpu.sh` (`~/fable-upb-staging/cpu.sh`), read-only except
`/tmp/arflr_screen/` scratch. **DOCUMENTED** = cited repo/worker record.
**NOT VERIFIED** = §7. No GPU job queued, no generation run, no edits outside
this directory, nothing committed.

---

## Verdict (read this first)

> **PASS on point estimates, both forms — on 4.9 % of the eval rows only.**
> Primary subset (g2p-v2 `vowels=="written"`, §1): **pooled PER 0.265,
> mean-utterance PER 0.272** (n=60 utts, 30 speakers), both ≤ 0.30.
> The official unmodified scorer on the scored union (n=62) gives pooled
> **0.2649** / mean-utt **0.2716**, CI95(mean-utt) **[0.249, 0.297]**.
>
> **Subset bias is the headline caveat, not a footnote.** Coverage is
> **60/1,227 eval rows (4.89 %)** and **30/200 speakers (15 %)**. The floor is
> measured on the self-selected subpopulation of readers whose source text
> carries full tashkeel (voweled) text — formal/MSA, often Qur'anic register
> (see `items.csv`). It does **not** transfer to the guessed-vowel majority
> (95 %) nor to dialectal Arabic. The margin is also thin: the strictest tier
> (51 rows, §1) has mean-utt CI95 upper bound **0.302**, and all CIs ignore
> speaker clustering (15 of 30 speakers contribute a single utterance).
> A panel built from the larger held-out written pool (§6: 193 rows exist)
> should be scored before this floor gates anything beyond a screen.

---

## 1. Subset selection (MEASURED on dgx today)

Manifest: `~/disk/ft-audio/ar_donor_20261204/manifests_g2p_v2/ar_eval.jsonl`
(sha256 `c3d61a50…a32a4c0`, 1,227 rows, 200 speakers, all `split=="eval"`,
`language=="ar"`). Script: `select_subset.py` (stdlib only, run via `cpu.sh`).

**Completeness definitions** (from `ar_donor/ar_g2p_v2.py:333-336`, read today:
`guessed` counts `vowel_guess`+`mater_guess` flags; `vowels=="written"` iff
`guessed==0`; `article_guess` is *not* counted there — it flags the vowel/`l`
of an unvocalised definite article read as `al-`, `ar_g2p_v2.py:12-14,40`):

| tier | rule | n | speakers | coverage |
|---|---|---|---|---|
| **primary** (`vowels=="written"`) | `n_vowel_guess==0`, no `vowel_guess`/`mater_guess` flag | **60** | 30 | 4.89 % |
| strict (sensitivity) | primary **and** no flag containing `guess` (excl. 9 `article_guess` rows) | 51 | 29 | 4.16 % |
| expanded (sensitivity) | no `vowel_guess` flag (adds 2 `mater_guess`-only rows) | 62 | 31 | 5.05 % |

Equivalence of the three written criteria verified row-by-row (0 mismatches
over 1,227 rows).

**The "62" discrepancy, resolved (MEASURED).** Fourthprep §2.2 quotes 62
written rows. That is the **v1** manifest count (`manifests/ar_eval.jsonl`:
62 written, sha256 `8d88ae91…486698`). In **g2p-v2** the written count is
**60**: two rows v1 called written now carry `mater_guess` flags
(`common_voice_ar_24032639`, `common_voice_ar_28026311`) and are excluded from
primary, entering only the expanded sensitivity tier. No vowels were invented
or repaired by this screen; guessed rows are excluded from the gate subset.

**Hard filters** (all counted in `selection_summary.json`; zero drops):
`split==eval`, `language==ar`; duration inside the evaluator's default window
[1.5, 14] s (all 62 rows pass; primary range 2.63–10.44 s, median 5.47 s);
audio file exists (62/62); **speaker-disjoint from training**: 0 overlap with
`ar_train_full` speakers (657) and with `ar_train_k1match` speakers (657)
(MEASURED set intersection). Cap 100 in manifest order — not binding (max
tier 62). Scored union = expanded 62 (superset of strict ⊂ primary), so one
hypothesis set serves all tiers. `selected_union.csv` lists every scored row
with its tier.

Context counts (MEASURED today): `ar_heldout_all` (2,900 rows, same 200
held-out speakers, superset of `ar_eval`) holds **193 written / 160 strict**
rows from 34 speakers (133 written rows beyond `ar_eval`).

## 2. Scoring path — PT precedent reused exactly

Precedent located on dgx: `PTZS-W2-EMA/PTZS-W2-EMA_preserve/` (`recognition.complete`
+ `source_hashes.sha256`): condition `upb_true_cfg2`, `--max-real-per 0.40`,
CTC snapshot `…/snapshots/2c733782da5604684829819a5eb744c193fe9398`, its pt
floor pooled 0.2231 / mean 0.2248, n=100 (re-read today). Its recorded hashes
equal today's worker files, verified today:

- `prepare_recognition_input.py` sha256 `96287c1b…a539`
- `score_recognition.py` sha256 `8fdce3ab…44f84f`

Run performed (floor-only): a scratch dir holding `results.json` with
`records: []` plus `eval_manifest.jsonl` = the 62 selected rows verbatim;
then exactly the `preserve_score.sh:116-120` commands via `cpu.sh`:
`prepare_recognition_input.py` → `recognition_input.json` (62 references,
0 records), then `score_recognition.py --device cpu --max-real-per 0.40
--reference-condition upb_true_cfg2` with the same CTC snapshot.
**Declared deviation from the PT run:** no generation records exist to score
(this is a floor-only screen), so `by_condition_language` is empty and the
deliverable numbers are the scorer's own `real_speech_floor.ar`, unmodified.
Wall time 38 s (MEASURED). Output: `recognition_official_expanded62.json`.

Per-item hypotheses (needed for tiers/per-speaker; the scorer does not emit
per-reference items) were produced by `score_real_items.py`, which imports
`score_recognition.py`'s own `load_recogniser` (identical greedy CTC decode +
`phone_string`) and `upb_iface.metrics.edit_distance`. **Cross-check passed
exactly:** auxiliary pooled PER on the 62 = 0.2648701938876109 = official
scorer value (and mean-utt identical); small CI difference is list-order
effect in the seeded bootstrap (official references are filename-sorted by
the prep script, auxiliary rows manifest-ordered) — the official CI is
authoritative for n=62. `aggregate_items.py` computes tiers with the same
`metrics.bootstrap_ci` (seed 0). Items: `items.jsonl` / `items.csv`.

Reference and hypothesis are both reduced by `phone_string`
(`fable-experiments/upb_iface/ipa.py:336-347`, read today): base characters
only, diacritics/modifiers dropped, `ː` kept. Consequences for ar (DOCUMENTED
fourthprep §3.1, vocab spot-checked today: `ʕ`=109, `q`=101, `χ`=182, `ʁ`=28,
only ˤ-compound token `dˤ`): `sˤ/tˤ/ðˤ/zˤ` collapse to their bases (`s`, `t`,
`ð`, `z`) in both ref and hyp — **this PER measures base phones only**;
pharyngealisation marking itself is invisible here and stays probe territory.

## 3. Results

| tier | n utts | speakers | edits / ref symbols | **pooled PER** | **mean-utt PER** | CI95 (mean-utt) |
|---|---:|---:|---:|---:|---:|---|
| strict (no guess flag) | 51 | 29 | 617 / 2,316 | 0.266 | 0.274 | [0.247, 0.302] |
| **primary (vowels written)** | **60** | **30** | **792 / 2,991** | **0.265** | **0.272** | [0.247, 0.298] |
| expanded (no vowel_guess) | 62 | 31 | 806 / 3,043 | 0.265 | 0.272 | [0.249, 0.297] (official) |

Coverage of scoring: 62/62 selected rows transcribed, 0 empty hypotheses,
ref lengths 15–99 base symbols (MEASURED from `items.jsonl`).
**Caps-equivalent (`hit_max_frames`): not applicable** — real speech has no
generation frames; the scorer's floor path does not produce it. Stated, not
zero-filled.

Per-speaker (primary tier, `per_speaker_primary.csv`): 30 speakers —
15 with 1 utt, 5 with 2, 7 with 3, 1 with 4, 2 with 5. Among multi-utt
speakers pooled PER ranges 0.177–0.379. Worst utterances 0.54/0.52/0.50
(3 rows >0.50; 19/60 primary utts individually >0.30) — the pooled ≤0.30
verdict is a corpus statement, not per-row.

## 4. Verdict vs the ≤0.30 gate

- **Form pooled:** 0.265 (primary) ≤ 0.30 → **PASS**, margin 0.035.
- **Form mean-utterance:** 0.272 (primary) ≤ 0.30 → **PASS**, margin 0.028;
  CI95 [0.247, 0.298] (auxiliary) / official n=62 [0.249, 0.297].
- **Sensitivity:** strict tier mean-utt CI95 reaches 0.302 — the gate is met
  on point estimates in every tier, but the strict tier cannot exclude 0.30
  at 95 % (utterance bootstrap; speaker-clustered uncertainty would be wider
  still, and n=60 < the protocol's usual 100 rows).
- **Validity under the scorer's own hard gate:** floor 0.265 ≤ 0.40 →
  `COMPLETE`/`valid` (the 0.40 INVALID_EVALUATOR line is not approached).

**Classification: PASS, conditional / subset-bound (MEASURED numbers,
interpretation labelled).** This satisfies fourthprep P2's letter
("floor ≤0.30 on the vowels-written held-out subset, CI reported") for a
vowels-written eval panel. It does **not** establish a floor for Arabic
generally: coverage 4.89 % of rows / 15 % of speakers (see Verdict box).
Two further optimism caveats (DOCUMENTED fourthprep §4.2): the recogniser
was fine-tuned on Common Voice, so a CV17 test floor may flatter it vs
non-CV Arabic (e.g. FLEURS ar_eg); and the written subset skews to formal
voweled-text reading. If a future panel instead uses guessed-vowel rows,
this number must not be reused as its floor.

## 5. Zero-shot readiness (code reading only, no generation run)

Pinned evaluator on dgx: `~/upb-runtime/pinned/eval_e1108354_upbn_16ceef2/eval_upb_native.py`,
sha256 `e110835478202977f4…ed52f` (verified today; this is the `0e369e6`
pin, **not** repo HEAD `scripts/eval_upb_native.py`):

- L73: `--unknown-language {error,null}`, default **`error`**; L72 `--lang-mode {true,null}`.
- L294: `lang_modes = args.lang_mode or ["true"]` (true mode by default).
- L444–450: `known = set(cpe_cfg.languages)`; if any panel language ∉ known
  and `"true" in lang_modes` and policy is `error` → `fail()` CONTRACT_VIOLATION
  (rc 2) — *before* the generation loop. (Docstring L19 states the same.)
- L521–527 (generation loop): in true mode, unknown language →
  `lang=None`, `null_fallback += 1`; L537 records `true_mode_null_fallback_rows`.
  Records carry `requested_lang` (L534) so a null-forced row is visible.

**Consequence for an ar zero-shot control:** `ar` is not in the step-3 parent's
checkpoint language mapping (DOCUMENTED cumulative DE→ES→PT over the parent
pool; the checkpoint itself was not read this session — §7), so a default
invocation **fails closed with no generation**. The admissible zero-shot path
is `--unknown-language null` (or `--lang-mode null`): ar rows then generate
under the **null language**, counted in the contract — that is a declared
null-language control, not an "ar mode" generation, and step-4 design must
pass the flag explicitly and report the fallback count. Prompt readiness of
this subset is good (MEASURED): all 62 rows have an existing same-speaker
independent `prompt_audio` (`prompt_relation == independent_same_speaker`,
prompt recording ≠ target, prompt text ≠ target text for 62/62) and durations
inside the evaluator window — but `select_prompt` admissibility itself was
not executed (no GPU run), §7.

## 6. What would strengthen / fix (only the cheap, measured part)

Verdict is PASS, so no fix is required for the screen itself. To make the
floor robust enough to gate a step-4 panel, the cheapest measured option is
to rescore the full held-out written pool: `ar_heldout_all` contains
**193 written rows / 34 speakers** (MEASURED §1), still speaker-disjoint from
training, needing no new G2P. Same command shape as §2; cost extrapolation
from today's 38 s / 62 rows ⇒ ≈2 min CPU for +131 rows (HYPOTHESIS
extrapolation, not re-measured). Even then coverage is 193/2,900 = 6.7 % of
held-out rows, 34/200 speakers — the register bias remains. Removing the
bias itself needs a full-vowel (diacritised) G2P pass over unvoweled text:
fourthprep §2.2 option (c), a permissively-licensed diacritiser —
**unevaluated, no measured cost exists**; not estimated here beyond flagging
that no receipt in this repo bounds it.

## 7. NOT verified (explicit)

- The step-3 parent checkpoint's actual `languages` list (not read; §5
  zero-shot conclusion rests on DOCUMENTED lineage + pinned code path).
- `select_prompt` admissibility execution and any encoder atomic-vocab
  coverage of `ħ ʕ χ ʁ` (generation-side; no run performed, by design).
- Speaker-clustered CI for the floor (utterance bootstrap only, as in the
  scorer); pooled-PER sampling uncertainty beyond the mean-utt CI.
- Recogniser behaviour of the lone `dˤ` vocab token (present; no calibration;
  `phone_string` strips `ˤ` regardless — DOCUMENTED fourthprep §3.1).
- Whether the CV-finetuned recogniser's floor transfers to non-CV Arabic
  (dialects, FLEURS ar_eg) — no such measurement this session.
- `ar_g2p_v2`'s own correctness beyond its flag semantics (fourthprep §7:
  its independent-review artifact was not re-read here either).
- dgx2 has no copy of this screen's inputs verified (ar donor asymmetry
  DOCUMENTED fourthprep §1.2; untouched here — dgx only, read-only).

## Appendix — files in this directory

| file | what |
|---|---|
| `REPORT.md` | this report |
| `select_subset.py` | subset selection (run on dgx via `cpu.sh`); definitions in its docstring |
| `selection_summary.json` | counts, tiers, disjointness overlap = 0, manifest hashes |
| `selected_union.csv` / `selected_union.jsonl` | the 62 scored rows (manifest order) with tier per row |
| `score_real_items.py` | per-item hypotheses reusing scorer's `load_recogniser` |
| `items.jsonl` / `items.csv` | per-utt ref/hyp (base-phone), edits, ref_len, per-utt PER |
| `aggregate_items.py`, `aggregate.json` | tier + per-speaker aggregates (scorer's metrics) |
| `per_speaker_primary.csv` | per-speaker pooled/mean PER (primary tier) |
| `recognition_official_expanded62.json` | unmodified scorer output (floor-only input) |

Commands (dgx, all Python via `~/fable-upb-staging/cpu.sh`, scratch `/tmp/arflr_screen/`):
`select_subset.py` → `prepare_recognition_input.py` (PTZS hash `96287c1b…`) on
scratch `results.json{records:[]}`+`eval_manifest.jsonl` →
`score_recognition.py … --max-real-per 0.40 --reference-condition upb_true_cfg2`
(hash `8fdce3ab…`, CTC snapshot `2c733782…`, device cpu, 38 s) →
`score_real_items.py` (cross-check exact, §2) → `aggregate_items.py`.
Local reads: fourthprep REPORT (ar §§1–3, prereg P0–P4); worker
`preserve_score.sh`, PTZS receipt, pinned evaluator, `ar_g2p_v2.py` flag code,
`upb_iface.ipa.phone_string:336-347`; repo `scripts/eval_upb_native.py` was
read only to confirm it is *not* the pinned file.
