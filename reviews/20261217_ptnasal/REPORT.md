# PT nasal-vowel contrast cells — calibration on real speech (ɐ̃|ɐ, ũ|u), application to PTACQ/PTFS0/PTZS generations

Date: 2026-12-17. Task: calibrate a Portuguese nasal-vowel contrast cell (nasalized vs oral
vowel posterior, one-vs-rest like the DE ç|x cell in `reviews/20261217_contrasts/`) on REAL PT
speech, then apply to PTACQ generations. CPU only: no GPU job queued, no TTS model trained.
Local writes only under this directory; worker writes only under
`~/upb-runtime/readout-input-r0r5/night2/ptnasal/` on dgx2; every worker Python run went through
`cd ~/upb && . standalone/env.sh && $UPB_STAGE/cpu.sh …` (STIT pin
`~/upb-runtime/stit/8b9631f/src`). All scripts are in this directory; every number below was
executed (commands in the appendix). No listening was performed.

**Status: PROVISIONAL.** `pt_nasal_export.py`, `diag_strata.py` and the `bootstrap_ci.py`
`--pos-syms` addition are new/adapted measurement code that has not had the independent review
`docs/REVIEW_POLICY.md` requires before results are authoritative (the same provisional status
as the DE/ES exporter). Their pure cores are unit-tested (7 tests, §1.3) and the output schema
was smoke-verified against the deployed `identity_calib.py` (byte-identical copy on dgx2,
SHA-256 `4a9628a7…b2eb2`, re-verified this session).

## Headline

- **Both PT nasal cells are REJECTED on real speech — verdict INCONCLUSIVE** (task
  vocabulary; tool status `rejected` for both). Gates AUC ≥ 0.90 / BA ≥ 0.85:
  - **ɐ̃|ɐ:** AUC 0.8365 [speaker-bootstrap 95% CI 0.772, 0.889], BA 0.797, recall 0.696,
    twin FA 0.102 (fit 300/1064, report 273/1207).
  - **ũ|u:** AUC 0.8379 [0.786, 0.878], BA 0.772, recall 0.821, twin FA 0.277
    (fit 60/434, report 56/462).
  Both AUC CIs lie entirely below 0.90; the rejection is not a borderline threshold call.
- **No generation audio was scored.** Application to PTACQ-S11/S23@500, PTFS0 and PTZS is
  conditional on a Real→Real pass (the DE/ES precedent's rule); no cell passed, so the
  generation panels (§2, built and matched 100/100 per arm) were not exported or applied.
  PT nasal judged-positive rates per arm therefore do not exist in this report — any such
  number from these cells would be uncalibrated.
- **Failing instrument property: nasal posterior confusability** (§3.2), measured three ways:
  (i) real nasal tokens frequently carry no nasal-symbol mass in the window at all
  (51/83 missed ɐ̃ and 8/10 missed ũ report-half tokens are NO_EVIDENCE, positive below the
  0.001 floor); (ii) the recogniser's combined diphthong symbol ɐ̃ʊ̃ beats the single ɐ̃
  symbol on 81/132 (61%) diphthong-context ɐ̃ tokens, counting as a rival under
  one-vs-rest; (iii) oral vowels before a nasal consonant carry nasal posterior mass
  (oral u judged ũ-positive on 49% of next-is-nasal-cons tokens; in-stratum AUC 0.751).
  Add the symbol gap from §1.2: the second most frequent nasal vowel ʊ̃ (273 tokens) has
  no recogniser symbol at all. This is a valid negative for the posterior instrument at
  these gates — not evidence that PT generations do or do not nasalize.
- Codec tier: **not required tonight, not run** — and moot here, since no cell reaches
  Real→Real. Nothing in this report is QUOTABLE at any tier.

## 1. Method

### 1.1 Precedent chain

Neutral-alignment token exporter (pair members share one recogniser token for Viterbi timing,
true segment kept per token) → window max-posterior per recogniser symbol (centre ±6 frames,
midpoint-clamped; the DE/ES exporter computes timing and posteriors in one recogniser pass) →
`identity_calib.py calibrate --one-vs-rest` (feature = log max-posterior of the positive
symbol − log max-posterior of the best other symbol; threshold fitted on speaker half 0,
AUC/balanced-accuracy read on half 1; speaker halves by `sha256("identity-calib:"+speaker) % 2`;
gates AUC ≥ 0.90, BA ≥ 0.85, ≥ 20 tokens/class/half) → speaker-cluster bootstrap CIs
(`bootstrap_ci.py`, 2,000 replicates, seed 12345, threshold held fixed). Codec tier: **not run
and not required tonight** — stated explicitly wherever a verdict is given.

### 1.2 PT symbols: counted first, then chosen (`count_pt.py`, `counts_r1.json`)

Segmentation is STIT-pin `stit.ctc_tail.expected_phones` (0 mismatches vs
`stit.phonetics.segment` on the first 2,000 words). The pool's nasal vowels are NOT the
orthographic ã/ẽ/ĩ/õ/ũ set one-to-one: in R1 (196 rows, 28 speakers) the measured nasal
segments are:

| nasal segment | total | half0/half1 | plain twin | twin total half0/half1 | in recogniser vocab? |
|---|---|---|---|---|---|
| ɐ̃ (U+0250+U+0303) | 573 | 300/273 | ɐ | 2,271 (1064/1207) | yes (id 165) |
| ʊ̃ (U+028A+U+0303) | 273 | 141/132 | ʊ | 1,720 (875/845) | **no single symbol** |
| ũ (U+0169) | 116 | 60/56 | u | 896 (434/462) | yes (ids 374 NFC + 191 NFD) |
| õ (U+00F5) | 16 | 8/8 | o | 687 (302/385) | no (NFC); o+U+0303 id 292 exists |

Vocab measured in the pinned xlsr-53 snapshot `2c733782…` (`vocab.json` SHA-256 `d732ab24…7508d7d0`;
`probe_pt.py`). Consequences, decided from counts+vocab before any calibration number existed:

- **Cells built: ɐ̃|ɐ and ũ|u** — the two most frequent nasal vowels that (a) have a
  recogniser symbol and (b) clear ≥20 tokens/class/half. For ũ both vocab encodings of the
  same symbol (NFC U+0169, NFD u+U+0303) count as positive evidence (`--pos-syms`); the
  class token is the NFC segment the frontend writes.
- **ʊ̃|ʊ excluded as a calibrated cell**: 273 tokens but no recogniser symbol exists for ʊ̃
  alone (the vocab carries the combined diphthong symbol ɐ̃ʊ̃, id 183, but no ʊ̃). A
  one-vs-rest posterior for a symbol the recogniser cannot emit is NO_EVIDENCE by
  construction; building the cell would manufacture a rejection. This is an instrument
  property, reported as such (§3.2 diagnostic: how often the combined ɐ̃ʊ̃ symbol beats ɐ̃
  on ɐ̃ tokens).
- **õ|o excluded**: 16 tokens total (8/half) — below the ≥20/half gate by construction
  (`not_tested` if attempted); its NFC segment also has no vocab symbol.

Eval-inclusive counts (`counts_r1eval.json`) track R1 (ɐ̃ 814, ʊ̃ 374, ũ 170, õ 23);
eval is held out of calibration (`eval.jsonl`/`eval_manifest.jsonl` are the generation
texts), as in the precedents.

### 1.3 Exporter adaptation (`pt_nasal_export.py`)

DE/ES `contrast_export.py` logic with one PT deviation, recorded in the docstring and tested:
**any** segment carrying combining tilde U+0303 (including the unselected ʊ̃/õ) times by its
plain base vowel in the neutral Viterbi alignment (`nasal_tilde_neutral_base`). Without this,
measured 143/196 R1 files contain a tilde segment with no NFC vocab symbol and would abstain
whole, losing their ɐ̃/ũ tokens. True segment (vowel+U+0303, or NFC ũ) is kept per emitted
token. Rows additionally carry prev/next segment strings and nasal-adjacency flags
(`identity_calib` ignores them) for the §3.2 diagnostic. Fail-closed otherwise unchanged:
genuinely unmappable phones abstain the file whole; unlocated tokens are emitted unread
(`max_post=None`), never scored from ground truth. Pure tests (local, no audio):
`python3 -m pytest -q reviews/20261217_ptnasal/test_pt_nasal.py` — 7 passed (codepoints,
label-independent neutral ids including the tilde rule, fail-closed unmapped, nasal-adjacency
plans, duplicate-ũ feature port agreement).

### 1.4 Stratum: all tokens (primary), context strata diagnostic only

Primary calibration uses **all tokens**, as for DE ç|x. Measured reason: in this frontend
the nasal vowels are context-bound — ɐ̃ is nasal-adjacent within the word on 570/573 tokens
(next segment a nasal consonant on 293, the nasal offglide ʊ̃ on 273; word-final alone on
just 5) and ũ on 116/116 (always before a nasal consonant). There is no context-matched
non-nasal-adjacent stratum to calibrate (ɐ̃ non-adjacent = 3 tokens). The cell therefore
measures realised nasal-vowel identity in its licensing contexts; §3.2 reports the
fixed-threshold diagnostic within context subgroups (both classes in-subgroup) and §5 lists
context transport as NOT verified. No stratum was chosen after seeing calibration results.

## 2. Application (conditional on a cell passing Real→Real): NOT APPLIED

Generation panels were built for all four arms against `pt_dose/eval_manifest.jsonl`
(100 rows) with `make_panels.py gen` — matched 100/100, 0 wav-without-row,
0 row-without-wav per arm:

| arm | wav source |
|---|---|
| PTACQ-S11 @500 | dgx2 `exp/nc1/PTACQ-S11E500-EMA/gen_pt500/wav` |
| PTACQ-S23 @500 | dgx2 `exp/nc1/PTACQ-S23E500-EMA/gen_pt500/wav` |
| PTFS0-S11 @500 (control) | dgx2 `exp/nc1/PTFS0-S11E500-EMA/gen_pt500/wav` |
| zero-shot PTZS-W2 | dgx `exp/nc1/PTZS-W2-EMA/gen_pt_w2zs/wav`, tar-piped to dgx2 scratch `gens_pt/zs_w2/` (no audio on the development machine) |

Because neither cell passed Real→Real (§3), **no recogniser pass was run on generation
audio and no judged-positive rate is reported for any arm** — the conditional-application
rule (§1.1, DE/ES precedent §4: ES generations likewise unscored when its cells failed).
The panels above are the frozen inputs a future calibrated cell would consume unchanged.

## 3. Calibration results (real speech, R1 panel)

Exporter coverage: 196/196 files ok, **3,856/3,856 selected tokens read (100%)**, 0 tokens
without a speaker, 0 segmentation mismatches (first 2,000 words). Panel counts reproduce
`counts_r1.json` exactly in both halves. Calibration JSONs, bootstrap JSONs, diagnostics
and rival analyses are in `calib/` here; summaries in `summaries/`.

### 3.1 Primary cells (all tokens, gates AUC ≥ 0.90, BA ≥ 0.85, ≥20/class/half)

| cell | fit pos/neg | report pos/neg | thr | AUC [95% CI] | BA | recall [CI] | twin FA [CI] | tool status | verdict |
|---|---|---|---|---|---|---|---|---|---|
| ɐ̃\|ɐ | 300/1064 | 273/1207 | −4.685 | 0.8365 [0.772, 0.889] | 0.797 | 0.696 [0.578, 0.801] | 0.102 [0.045, 0.163] | rejected | INCONCLUSIVE |
| ũ\|u | 60/434 | 56/462 | −5.861 | 0.8379 [0.786, 0.878] | 0.772 | 0.821 [0.700, 0.905] | 0.277 [0.204, 0.348] | rejected | INCONCLUSIVE |

Report-half speakers: 14 per cell. Bootstrap point estimates reproduce the deployed
`identity_calib.py` exactly on both cells (including the two-form ũ positive set), which
validates the `--pos-syms` port. Reading: both thresholds are already very lenient
(log-ratio −4.7 / −5.9, i.e. the nasal symbol may be ~100–350× weaker than the best rival
and still pass), yet recall reaches only 0.70/0.82 — the feature's class ranking itself
(AUC) does not clear the gate on either cell, on either half (fit-half AUCs 0.873 / 0.898
from the same extracts, diagnostic §3.2). This is not a threshold-placement failure.

### 3.2 Which instrument property fails: nasal posterior confusability

Fixed-threshold diagnostics on the report half (`diag_strata.py`, `rival_diag.py`;
descriptive, not re-calibrated):

- **Missing mass on real nasal tokens.** Of the 83 judged-negative ɐ̃ report tokens,
  51 (61%) have ɐ̃ posterior below the 0.001 floor (NO_EVIDENCE); the winning rivals are
  plain oral vowels (a 23, o 11, ɛ 9, e 7). For ũ, 8 of the 10 misses are NO_EVIDENCE.
  The recogniser often puts no nasal mass in the ±6-frame window of a frontend-labelled
  nasal vowel — in this frontend nasalization is realised with a following nasal coda
  (ŋ) or offglide, so the window's nasal evidence sits in neighbouring symbols (ŋ, ʊ̃)
  that one-vs-rest counts as rivals, when it is present at all.
- **Diphthong-symbol theft (ɐ̃).** On ɐ̃ tokens followed by ʊ̃ (132 report-half tokens,
  the -ão/-ãe class), the combined vocab symbol ɐ̃ʊ̃ is present in the window on 102 and
  **beats the single ɐ̃ symbol on 81 (61%)**; on all other ɐ̃ tokens it beats ɐ̃ on only
  3/141 (2%). Under one-vs-rest ɐ̃ʊ̃ is a rival, compressing the feature exactly on the
  diphthong stratum. (Recall in that subgroup is nevertheless 0.705 at the lenient
  threshold; the theft hurts the AUC ranking, not only the operating point.)
- **Oral tokens before nasal consonants read as nasal.** ũ cell, next-is-nasal-cons
  subgroup (both classes in-subgroup): oral u FA = 0.49 (49/100), in-stratum AUC 0.751;
  nasal-adjacent stratum FA 0.415 / AUC 0.775. All 56 report-half ũ positives live in
  that stratum, so the context-matched reading is the worst one. ɐ̃ cell:
  nasal-adjacent AUC 0.805, FA 0.149 vs 0.095 non-adjacent.
- **Duplicate-symbol handling was necessary and still insufficient (ũ).** The recogniser
  expresses nasal-u almost exclusively with the decomposed vocab id (u+U+0303): on
  report-half ũ positives it wins 48/56, the NFC form (U+0169) wins 0/56, and every
  judged-positive token (pos 46/46, neg false alarms 128/128) fires on the decomposed
  form. A single-form (NFC) cell would have collapsed spuriously; the two-form feature
  used here is the honest one — and it still rejects, with oral-u false alarms driven by
  genuine decomposed-ũ mass on oral tokens (rivals u/o).
- **Context subgroups cannot rescue a cell:** non-nasal-adjacent positives are 2 (ɐ̃) and
  0 (ũ) report-half tokens; word-final ɐ̃ positives are 2. There is no stratum in this
  pool where the posterior separates the classes at gate level (best subgroup AUCs:
  ɐ̃ next-is-nasal-cons 0.865 on 25 oral tokens; ũ fit-half overall 0.898).

**Missing instrument for a quotable PT nasal cell** (future, pre-registered work — none of
it attempted or fitted post-hoc here): a diphthong-aware posterior feature (positive set
{ɐ̃, ɐ̃ʊ̃} for diphthong-context tokens) is a *different* feature definition needing its
own preregistration and review; alternatively a hidden-state probe with label-blind timing
or an acoustic nasalization scalar, each with its own speaker-disjoint calibration.
Until one exists, PT nasal-vowel claims for PTACQ stay INCONCLUSIVE at cell level
(PER-level acquisition only, as for ES in the precedent).

### 3.3 Symbol-level exclusions (from §1.2, before calibration)

ʊ̃|ʊ (273 tokens, 141/132 per half) cannot form a posterior cell: no ʊ̃ symbol in the
recogniser vocab (only the combined ɐ̃ʊ̃). õ|o (16 tokens) is below the ≥20/half gate.
Both are reported here so the "2–3 most frequent" instruction is answered completely:
most frequent = ɐ̃, then ʊ̃ (instrument-blocked), then ũ (built, rejected), then õ
(count-blocked).

## 4. Limits and what was NOT verified

- **Codec tier: NOT required tonight and NOT run** (task instruction; also moot — no cell
  passed Real→Real). The verdict vocabulary tops out at QUOTABLE(Real→Real) for a pass;
  neither cell reaches it, so nothing here is quotable at any tier. Generated speech is
  codec output plus a generation domain gap that a Real→Real calibration would not
  measure even if it had passed.
- **Context strata NOT verified:** §1.4 — the cells are context-bound (nasal-adjacent
  contexts dominate: ɐ̃ 570/573, ũ 116/116 in R1); the §3.2 diagnostic subgroups are
  descriptive at a fixed threshold, not separately calibrated cells, and the
  non-nasal-adjacent context has essentially no positive tokens (ɐ̃ 3, ũ 0 in R1).
  One diagnostic defect was found and corrected in-session: the first `diag_strata.py`
  run grouped word-final by a boolean the exporter does not emit (all-zero groups);
  it was fixed to derive word-final from `position`/`next_word_seg` and re-run pure
  (the `calib/diag_*.json` here are the corrected run; the superseded first-run stdout
  remains in the worker scratch). No calibration number used that grouping.
- **Cross-speaker transport beyond the hash halves NOT verified:** threshold fitted on
  speaker half 0 (14 speakers), read on half 1 (14 speakers) — one direction only, as in
  the precedents; the swapped direction was not run. Bootstrap CIs are speaker-cluster
  over the report half with the threshold held fixed (no threshold uncertainty).
- **Cross-gender/speaker transport NOT verified:** the pool carries speaker ids only
  (`pt-<reader>`), no gender field; no claim is made across speaker groups beyond the
  hash-half split above, and none across unseen speakers beyond those 28 readers.
- **Generation application NOT verified / not performed:** no PTACQ/PTFS0/PTZS audio was
  scored (§2). PT nasal acquisition in those arms remains unmeasured at cell level.
- Independent review owed for the new exporter/diag/rival code before any cell (even a
  future pass with a different feature) is authoritative; agreement with the deployed
  `identity_calib.py` was verified by exact point-estimate reproduction, not reviewed.
- Judged-positive is one-vs-rest posterior preference, not a listening judgement.
  No listening was performed.
- No checkpoint is promoted by this report.

## Appendix — commands executed

Local (dev machine, pure code only):
```
python3 -m pytest -q reviews/20261217_ptnasal/test_pt_nasal.py   # 7 passed
python3 -m py_compile reviews/20261217_ptnasal/*.py
sha256sum experiments/r9/next/identity_calib.py   # 4a9628a7…b2eb2, identical to the dgx2 deployed copy
```

Worker (dgx2; `N=~/upb-runtime/readout-input-r0r5/night2/ptnasal`, `C=$UPB_STAGE/cpu.sh`
after `cd ~/upb && . standalone/env.sh`; scripts deployed by scp, SHA-256 verified
identical to this checkout: pt_nasal_export `c4d5bf1b…`, count_pt `bb316185…`,
run_pt `98f6186d…`, bootstrap_ci `ba3a3351…`, make_panels `d34fd0b2…`,
filter_extract `67950a2b…`, diag_strata `a585089d…`, rival_diag `b999705b…`;
identity_calib deployed `4a9628a7…b2eb2` = local):
```
$C $N/probe_pt.py                                            # vocab + segmentation probe (§1.2)
$C $N/run_pt.py count $N/counts_r1.json ~/upb-runtime/exp/s1/pt_dose/R1.jsonl
$C $N/run_pt.py count $N/counts_r1eval.json ~/upb-runtime/exp/s1/pt_dose/R1.jsonl ~/upb-runtime/exp/s1/pt_dose/eval.jsonl
$C $N/make_panels.py panel $N/panel_pt_r1.jsonl ~/upb-runtime/exp/s1/pt_dose/R1.jsonl
$C $N/run_pt.py export $N/panel_pt_r1.jsonl $N/smoke_pt.jsonl --max-items 3 --summary-out $N/smoke_pt_summary.json
$C $N/run_pt.py export $N/panel_pt_r1.jsonl $N/real_pt_all.jsonl --summary-out $N/real_pt_all_summary.json
$C $N/run_pt.py calibrate $N/calib_pt_atilde.json pt_atilde atilde $N/panel_pt_r1.jsonl $N/real_pt_all.jsonl
$C $N/run_pt.py calibrate $N/calib_pt_utilde.json pt_utilde utilde $N/panel_pt_r1.jsonl $N/real_pt_all.jsonl
$C $N/run_pt.py bootstrap $N/real_pt_all.jsonl $N/panel_pt_r1.jsonl $N/boot_pt_<cell>.json <cell> --cal $N/calib_pt_<cell>.json
$C $N/diag_strata.py $N/real_pt_all.jsonl $N/panel_pt_r1.jsonl $N/calib_pt_<cell>.json $N/diag_pt_<cell>.json <cell>
$C $N/rival_diag.py  $N/real_pt_all.jsonl $N/panel_pt_r1.jsonl $N/calib_pt_<cell>.json $N/rival_pt_<cell>.json <cell>
$C $N/make_panels.py gen ~/upb-runtime/exp/s1/pt_dose/eval_manifest.jsonl <arm wav dir> $N/genpanel_pt_<arm>.jsonl   # 4 arms, §2
ssh dgx 'tar cf - -C ~/upb-runtime/exp/nc1/PTZS-W2-EMA/gen_pt_w2zs wav' | ssh dgx2 'tar xf - -C $N/gens_pt/zs_w2'
```
No `apply` command was run (no validated calibration exists to apply with).
Artifacts: `calib/` (2 calibrations, 2 bootstraps, 2 diagnostics, 2 rival analyses),
`summaries/` (smoke + full export summaries), `counts_r1.json`, `counts_r1eval.json`.
Full token-level extracts and generation panels remain in the worker scratch dir named
above. All quantities above are from those JSONs; token-level rows were not copied local.
