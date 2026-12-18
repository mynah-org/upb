# Independent review of the DE ç|x contrast measurement chain — sensitivity audit and promotion-grade reformulation (2026-12-18)

CPU-only independent review. I did not build this chain. No GPU job, no queue entry, no
commit. Worker writes were scratch only (`/tmp/cxreview20261218/` on dgx and dgx2, removed
after readout and verified absent); every worker Python run went through
`$UPB_STAGE/cpu.sh` after `cd ~/upb && . standalone/env.sh`. All numbers below were executed
in this audit (commands in the Appendix); published numbers were treated as unverified
comparators and re-derived. Deliverables: this report, `sens_cx.py` (the audit script),
`sensitivity.csv` (259 rows: `sweep`/`diag`/`paired`/`thrboot`/`pdist`/`poolcount`/
`pool_overlap`/`poolsubset` sections).

**Status before this review: PROVISIONAL** (`reviews/20261217_contrasts/REPORT.md` §1:
exporter unreviewed; `docs/REVIEW_STATUS.md:15` lists `identity_calib.py` AUTHORITATIVE
for q/z cells only — the ç|x cell is not in that list). This report is the independent
reading of the actual code + re-execution on existing artifacts. It does not by itself
promote the chain: the coordinator must reconcile the findings below (F1–F10).

## Verdict summary

§37 (`docs/SUPERVISED_TRACK.md:1993-1995`) requires ç recall ≥0.95 and x FA ≤0.05
(≤3/70 on this panel), conjunctively, under the primary real-speech rule
(`calib_de_cx.json`, threshold −3.8497). Measured in this audit (all counts re-derived):

| arm | ç recall (real / codec rule) | x FA real (primary) | x FA codec | absolute cell (real) | absolute cell (codec) |
|---|---|---|---|---|---|
| DEACQ parent s11 | 225/226 / 225/226 | **5/70 FAIL** | 3/70 PASS | FAIL | PASS |
| DEACQ parent s23 | 224/226 / 224/226 | **4/70 FAIL** | 2/70 PASS | FAIL | PASS |
| DEREPLAY λ1 s11 | 224/226 / 224/226 | 2/70 PASS | 1/70 PASS | PASS | PASS |
| DEREPLAY λ1 s23 | 225/226 / 225/226 | **5/70 FAIL** | 3/70 PASS | FAIL | PASS |
| DEREPLAY λ2 s11 | 225/226 / 225/226 | **6/70 FAIL** | 5/70 FAIL | FAIL | FAIL |

- **(a) Recall: QUOTABLE** (MEASURED, under the stated rule; see §7). Every arm is
  0.991–0.996 under both rules, stable across the whole ±0.3 sweep and at the
  swapped-half thresholds, with 100% token coverage and strong posteriors
  (p(ç)>0.5 for 208–216 of 226 ç tokens per arm).
- **(b) FA absolute: NOT QUOTABLE as a promotion gate at n=70.** The counts are
  MEASURED, but the verdict is operating-point-relative: 4 of the 5 arms (both
  *parents* included) flip their absolute verdict inside the ±0.3 neighbourhood of a
  fitted threshold, the parent itself fails the primary rule at both seeds, and the
  fitted threshold is weakly identified (half-swap thresholds differ by +1.21/+1.53
  log units; §3). A gate that the reference checkpoint fails at one seed-identical
  operating point and passes at another equally-calibrated one is not measuring
  retention.
- **(c) FA paired-vs-parent: QUOTABLE as a paired delta with CI; as a retention
  criterion it is mostly INCONCLUSIVE at n=70.** No arm shows a measurable FA change
  vs its own matched-seed parent (McNemar exact p ≥ 0.375 everywhere; §4). Only
  λ1-s11 certifies ΔFA ≤ +0.05 (file-cluster CI upper +0.015 real rule); λ1-s23 and
  λ2-s11 CIs extend to +0.08…+0.11, so "no worsening" is not established there —
  INCONCLUSIVE, not PASS, not FAIL.
- **Single fix that unlocks promotion use (§6):** an expanded, preregistered x-token
  panel (≥200 x tokens from texts/speakers already held out, counted in §5:
  274 files / 210 x tokens exist) with generations for arm *and* matched parent on
  the same texts, a locked primary rule chosen before those generations are scored,
  and dual reporting (absolute §37 as written + paired ΔFA with CI). The absolute
  gate is **not** retroactively weakened anywhere in this proposal.

## 1. Chain reconstruction (what the code actually does)

### 1.1 Posterior export — `reviews/20261217_contrasts/contrast_export.py`

(Worker copies used in the readouts were scratch copies of this file;
SHA-256 `8c029a0b…35b1ff`, identical to the copy I deployed to scratch.)

- **Token selection is text-side, hence arm-invariant.** For each panel row, words are
  segmented with STIT `expected_phones` (`contrast_export.py:301`); every token whose
  segment is exactly `ç` or `x` (`:185-189`, member dict from `parse_pairs :104-116`)
  becomes a plan with true segment kept in `sym/seg` (`:194-206`). Selection cannot
  depend on the audio or the arm. Measured consequence (§2): selected counts are
  226 ç / 70 x in **every** arm.
- **Timing is label-blind (neutral alignment).** Both pair members map to the plain
  recogniser token (ç→x) for CTC Viterbi timing (`:11-14`, `neutral_phones :119-124`,
  `to_ids_neutral :127-154`), so token position cannot leak the label. This is
  unit-tested upstream (`test_neutral_ids_label_independent`).
- **Posterior reading.** One recogniser pass (pinned xlsr-53 snapshot `2c733782…`,
  vocab SHA recorded per summary, `:268-272`, floor 0.001 `:282`): softmax posteriors
  (`:369`), per-symbol **maximum posterior inside an inter-spike window** (centre
  ±6 frames, clamped at midpoints to neighbouring located centres; port of
  `identity.py:window` at `:165-175`), symbols ≥0.001 kept in `max_post` (`:382-390`).
  The "posterior" of a token is therefore a **window-max**, not a frame posterior at
  the segment centre — neighbouring-segment leakage within ±6 frames (~120 ms at
  50 fps hop) is possible by construction; the midpoint clamp bounds it.
- **Fail-closed paths.** Unmappable phone → whole file abstains, tokens emitted unread
  (`:328-335`); missing/error/short audio likewise (`:336-356`); no Viterbi path →
  abstain (`:362-367`); token assigned no frame → emitted `max_post=None`, counted as
  `unlocated` (`:376-379`). Summaries record selected/read per pair-seg (`:407-408`).
  Latent defect (F8, §3.5): if `window()` returned `None` for a located centre, the row
  would be emitted with `max_post=None` yet counted `tokens_read` (`:380-393`). The
  branch is unreachable as argued there and did not fire (all rows `status=ok`).

### 1.2 Calibrated rule — `experiments/r9/next/identity_calib.py` (deployed copy SHA `4a9628a7…b2eb2`, identical local/worker)

- **Feature (one-vs-rest):** `log max_post(ç) − log max_post(best other symbol)`,
  `feature()` `:45-60` (`ONE_VS_REST` branch `:56-57`). Two consequences that matter
  for §3: (i) the fitted thresholds are **negative** (−3.85/−3.72), so
  "judged positive" means "ç not strongly contradicted by any rival", not "ç is the
  most likely symbol"; (ii) there is no absolute posterior floor beyond
  p(ç) ≥ 0.001 (`:53-55`: below floor → `NO_EVIDENCE=-1e9`, never positive — the
  2026-12-12 deletion fix, `:39-40`).
- **Threshold derivation.** Speakers split by `sha256("identity-calib:"+speaker)%2`
  (`:63-64`). On fit half 0, `best_threshold` (`:82-88`) picks the candidate t (over
  observed feature values) maximising sensitivity+specificity, **lowest t on ties**
  (strict `>`). Gates on report half 1: AUC ≥0.90, BA ≥0.85, ≥20 tokens/class/half
  (`:32`, `:131-150`). One direction only (fit 0 → read 1); the builders did not run
  the swap (contrasts REPORT §5). I ran the swap in this audit (§3.2).
- **Apply and its denominator.** `apply()` (`:156-186`): for each expected segment,
  `toks` = rows with that `sym`; rows with `feature is None` (max_post missing/`None`)
  are **dropped from the share denominator** (`:177`, `share = j/len(toks)` with
  `toks` already filtered, `:181`), while `NO_EVIDENCE` rows stay in. The apply JSON
  reports `tokens` (selected) and `read` separately, so the shrink is visible if
  looked for — but the headline `share` silently uses the read denominator (F3).
  In every arm measured here read = selected (296/296), so the defect does not fire
  on these artifacts; it is a latent hazard for future arms with unlocated tokens.

### 1.3 The two calibrations (local copies ≡ worker night2 originals, SHA-verified)

- `calib_de_cx.json` (SHA `4c1b232e…e842`, threshold −3.849728683351119):
  fit ç751/x261, report ç639/x240, AUC 0.9562, BA 0.9523, report recall 0.9421,
  report FA 0.0375 (`calib_de_cx.json:17-33`). Data: real-speech export
  `real_de_all.jsonl` over the R1+R2 unique panel (484 files, 48 speakers;
  contrasts REPORT §2), rows admitted by `:111` (`condition=="original"`).
  20/1911 selected tokens were unread and excluded by the tool.
- `calib_codec_de_cx.json` (SHA `ee3ab2b5…14bf20`, threshold −3.716781217791177):
  fit ç420/x123, report ç257/x89, AUC 0.9418, BA 0.9291. Data: codec roundtrip of a
  **210-file subset** of the same panel (24 speakers; 15/9 per half; contrasts
  REPORT §6), exported with `--condition codec --role reference` to pass the `:111`
  admission filter (recorded deviation, ibid.). The codec tier (QUOTABLE for
  roundtripped real speech: cross recall 0.9232, FA 0.0330, ΔFA −0.0045, coverage
  0.9944; `codec_compare_de_cx.json:70-84`) certifies the **real rule on codec
  audio**; it does not measure the generated-vs-roundtripped domain gap, and the
  codec-fitted threshold applied to generations is a sensitivity rule, not a
  certified operating point for generated speech.

### 1.4 Where 226 ç / 70 x come from (denominators, selection bias)

The generation-eval panel is the fixed 100-row `de_dose/eval_manifest.jsonl`
(16 eval readers). `make_panels.py gen` (`make_panels.py:94-109`) joins each arm's
100 wavs 100/100 to those texts; the exporter then selects by expected IPA segment.
I re-counted the manifest with STIT `expected_phones` under the exporter's exact-match
semantics (`sens_cx.py poolcount`): **226 ç / 70 x exactly**, 0 length-variant
segments (`çː`/`xː` etc.) in the pool — so the exact-match selection (F7) loses
nothing here. 89/100 files carry a token (11 texts have none); ç tokens come from
83 files / 16 speakers, x tokens from 50 files / 15 speakers, max 3 x per file,
top speaker 9/70 = 12.9% (diag rows, `sensitivity.csv`). **Selection bias verdict:
none arm-dependent** (denominators are text-fixed and identical in every arm,
exporter summaries included in `sensitivity.csv` diag rows). The statistical limit
is cluster size, not bias: 70 x tokens ≈ 15 speaker clusters.

Speaker disjointness (calibration vs eval) — MEASURED in this audit: eval100
speakers (16) ∩ R2 speakers (48, the calibration/training pool) = **0**; dev21
speakers (6) ⊆ eval readers, ∩ R2 = 0. Filenames ∩ = 0 (pool_overlap rows).

### 1.5 Interpretation bound (phonology, stated by the builders, confirmed)

ç occurs after front vowels, x after back vowels (x 574/574 post-back-vowel in the
pool; contrasts REPORT §1.3) — the cell measures **realised allophone identity in its
licensing contexts**, including coarticulation colouring inside the ±6-frame window.
It is not a context-free contrast test, and no context-matched stratum exists in
this frontend. Any promotion wording must keep that scope.

## 2. Reproduction (this audit re-derived every arm)

I re-exported the four arms whose token extracts had been in removed `/tmp` scratch
(dgx: parent_s11, dereplay λ1 s11, dereplay λ2 s11; dgx2: dereplay λ1 s23) from the
existing generation wavs with the identical chain (pinned snapshot `2c733782…`,
STIT `8b9631f`, `--pairs "ç:x" --condition generated --role generated`), and scored
the two parents from the surviving night2 extracts on dgx2 (`gen_de_s11_500.jsonl`,
`gen_de_s23_500.jsonl` — the artifacts behind contrasts §4, including the s23-parent
cell that the dereplay2 readout noted as not run *there*; it exists and is used here).

- All five arms: 296/296 tokens read, 89 files ok, 11 no-token files, 0 abstentions,
  0 unlocated, status `ok` on every row (exporter summaries; diag rows).
- Every published count reproduced **exactly**: parent_s11 225/5 (real), λ1-s11
  224/2, λ2-s11 225/6 + 225/5 (codec), λ1-s23 225/5 + 225/3. The dgx re-export of
  parent_s11 and the dgx2 night2 extract agree token-for-token in the p(ç)
  distributions (identical FA-token p(ç) lists, `pdist` rows) — the export is
  deterministic across workers/time at this precision. MEASURED.
- The independent feature port in `sens_cx.py` reproduces both fitted thresholds
  and all fit/report counts of both calib JSONs exactly (§3.2). MEASURED.

## 3. Sensitivity audit

### 3.1 Threshold sweep (±0.3 around each fitted threshold, step 0.05, plus swapped-half points)

`sensitivity.csv` `sweep` rows (28 thresholds × 5 arms, incl. the two swapped-half
thresholds −2.6355/−2.1868 as reference points). Cell verdict = recall ≥0.95
(≥215/226) AND FA ≤0.05 (≤3/70). First passing threshold in the grid and the count
range across the fitted neighbourhoods:

| arm | verdict at real t | at codec t | first cell-pass t in grid | x judged at real−0.3 → real+0.3 | cell passes in real±0.3 window | in codec±0.3 window |
|---|---|---|---|---|---|---|
| parent_s11 | FAIL (5/70) | PASS (3/70) | −3.7168 (= codec t) | 10 → 1 | 8/23 grid pts | 11/23 |
| dereplay1_s11 | PASS (2/70) | PASS (1/70) | −4.0497 | 8 → 0 | 21/23 | 23/23 |
| dereplay2_s11 | FAIL (6/70) | FAIL (5/70) | −3.5668 (codec+0.15) | 9 → 3 | 2/23 | 5/23 |
| parent_s23 | FAIL (4/70) | PASS (2/70) | −3.7997 (real+0.05) | 9 → 0 | 11/23 | 14/23 |
| dereplay1_s23 | FAIL (5/70) | PASS (3/70) | −3.7668 (codec−0.05) | 8 → 2 | 10/23 | 13/23 |

Recall is insensitive: ç judged stays within 221–225/226 across the entire grid
including both swapped thresholds (only dereplay1_s11 drops 224→223 there); the
recall clause never binds for these arms. **All verdict movement is the FA clause**,
and **4 of 5 arms flip inside a ±0.3 window** (only dereplay λ1 s11 is a stable PASS;
dereplay λ2 s11 is a stable FAIL only within ±0.1 of either fitted point and passes
at the swapped thresholds with 0/70). At both swapped-half thresholds **every arm
passes the cell**, parents included (x judged 0–1/70). Evidence: MEASURED (sweep is
exact arithmetic on the re-derived features).

### 3.2 How uncertain is the fitted threshold itself? (`thrboot` rows)

Speaker-cluster bootstrap (2000 reps) of `best_threshold` on the fit half, the
exact-plateau, ε-optimal intervals (t-range with sens+spec within ε of the fit max),
and the never-run swapped direction — all recomputed from
`night2/real_de_all.jsonl` + `panel_de.jsonl` and `night2/codec_de_cx.jsonl`
(SHA-256 in Appendix). My port reproduces both published thresholds exactly
(−3.849729, −3.716781) with identical fit/report token counts (751/261→639/240 real;
420/123→257/89 codec).

- **Speaker bootstrap (fit half 0):** real t 95% interval [−3.9932, −3.5938]
  (IQR degenerate at the point value — the maximiser is a single observed feature
  value); codec [−3.8610, −2.9358], strongly right-skewed. So ±0.3 roughly covers
  the *within-half* bootstrap for the real rule but not the codec rule's upper tail.
- **Swapped half (fit half 1 → read half 0):** real t = **−2.6355** (report recall
  0.9174, FA 0.0000), codec t = **−2.1868** (recall 0.9071, FA 0.0000). The other
  direction's operating point sits +1.21/+1.53 log units away — far outside ±0.3 —
  and still satisfies every calibration gate on its report half. The two speaker
  halves genuinely support different operating points; the shipped threshold is
  one direction's choice, not a property of the contrast.
- **ε-optimal plateau:** the exact maximiser is unique (plateau width 0.0), but the
  objective is flat: on real fit-half-0, every t in [−3.967, −3.256] is within
  Δ(sens+spec)=0.01 of the max (ΔBA 0.005), and [−4.132, −1.343] within 0.02.
  Codec fit-half-0: [−3.743, −2.682] @0.01, [−3.861, −0.602] @0.02. `best_threshold`'s
  left-endpoint tie-breaking picks the lowest maximiser of a near-flat objective —
  the threshold is **weakly identified** by the calibration data (F1). This is
  intrinsic to a well-separated cell: few boundary tokens determine t, and they
  differ by speaker half.

Consequence: plausible threshold uncertainty is **at least** ±0.3 (bootstrap) and
defensibly up to the swapped point. Inside that honest range, the absolute FA
verdict of §3.1 flips for the parents and for λ1-s23. The gate as written therefore
tests (arm acoustics × operating-point choice), with the second factor larger than
the arm differences being gated on (1–4 tokens).

### 3.3 What the FA tokens actually are (`pdist` rows) — F2

Per-arm p(ç) histograms for x tokens are nearly identical across arms
(44–50/70 below 0.01; 19–26 in [0.01,0.05); 0–1 above 0.05), and the judged-FA
tokens are weak-ratio tokens: at the real rule, p(ç) ∈ [0.019, 0.034] for 21 of
the 22 FA tokens across the five arms (the exception: one dereplay λ1-s23 token
at p(ç)=0.116, judged under both rules). At t=−3.85, a token with p(ç)=0.02 is judged ç unless some rival
symbol exceeds ≈0.94 in the window — i.e. these FA tokens are **ambiguous/low-
evidence x windows**, not strong ç realisations. Conversely 208–216/226 ç tokens
have p(ç)>0.5. The cell's recall leg is carried by strong tokens; its FA leg is
carried by borderline windows whose classification is threshold-dominated. An
absolute-posterior floor (e.g. p(ç) ≥ 0.05) in a *future* calibration version would
separate these populations cleanly on this data (judged ç tokens with
p(ç) ∈ [0.001,0.05): 1–5/arm would flip; FA tokens at the real rule: all but one) — but that is a new cell
definition requiring its own speaker-disjoint calibration and review, not a
retroactive edit (§6.4).

### 3.4 Judge-side confounders checked

- **Denominator shrinkage via unread/deleted tokens: does not occur here.**
  Selected = read = 226/70 in all arms (0 unread, 0 non-ok statuses). `NO_EVIDENCE`
  (p(ç)<0.001 in window) counts: ç tokens 0/226 every arm (no ç token is fully
  absent in-window); x tokens 1 (parent_s11), 2 (λ1-s11, parent_s23, λ1-s23),
  4 (λ2-s11). NO_EVIDENCE x tokens stay in the denominator and never count as FA,
  so x deletions can only *lower* measured FA; they cannot inflate it. They can,
  however, hide x-realisation failures (x realised as nothing/other is scored
  "correctly not-ç") — coverage of that failure mode lives in the PER decomposition
  (reports' §5), not in this cell. Worst-case bounds coincide with the read
  denominators here (unread=0), so no bounds adjustment is needed for these arms.
- **Frame-capped (truncated) items: no effect on verdicts.** Joining each arm's
  `recognition.json` cap flags (`hit_max_frames`): ç tokens inside cap items are
  *all* judged positive (17/17 parent_s11, 8/8 λ1-s11, 10/10 λ2-s11, 13/13
  parent_s23, 6/6 λ1-s23); x tokens in cap items: 1–3/arm, 0 judged. Cap-excluded
  recomputation leaves every verdict unchanged (FA shares rise slightly as
  denominators shrink: e.g. λ2-s11 6/68=0.088). MEASURED (`diag` rows).
- **Rule choice (real vs codec):** flips parent_s11, parent_s23, λ1-s23 (3 of 5);
  λ1-s11 passes both, λ2-s11 fails both. The two fitted thresholds differ by only
  0.133 — inside one token-spacing of the FA-token feature cluster — which is why
  a 0.133 shift moves 1–3 tokens per arm.
- **Context (allophony):** §1.5; applies equally to all arms (same texts), so it
  confounds the *interpretation* (allophone identity, not context-free contrast)
  but not the *comparisons*.

### 3.5 Code findings (for the coordinator's reconciliation)

- **F1 (HIGH, gate validity):** threshold weakly identified; left-endpoint
  maximiser of a near-flat objective (`identity_calib.py:82-88`); half-swap points
  differ by >1.2 log units. Absolute FA verdicts at n=70 are not portable across
  equally-valid operating points.
- **F2 (HIGH, construct):** no absolute-posterior floor; at negative thresholds the
  FA leg counts low-evidence windows as ç (§3.3). Known defect class from the
  2026-12-12 deep review for q/z; the ç cell inherited the feature unchanged.
- **F3 (MEDIUM, latent):** `apply` share denominator excludes unread tokens
  silently (`:177,181`). Not triggered here (unread=0 measured). Promotion form
  must report selected-denominator shares or worst-case bounds alongside.
- **F4 (MEDIUM):** one-directional calibration shipped; swap direction (never run
  by builders) supports a different operating point passing all gates (§3.2).
- **F5 (MEDIUM):** codec rule fitted on a 210-file/24-speaker subset (9 report-half
  speakers); generated-domain gap unmeasured (builders' stated limit, confirmed).
- **F6 (LOW):** exact-segment selection drops length-variant segments silently
  (`contrast_export.py:185-189`); measured 0 variants in eval/calibration pools.
- **F7 (LOW):** exporter counts a row `tokens_read` even if `window()` were `None`
  (`:380-393`); unreachable for located centres, never fired (all statuses ok).
- **F8 (LOW):** `apply` probe fields (`probe_scored` etc., `:179-182`) are always 0
  for this chain (no `scores` field); dead weight, harmless.
- **F9 (process):** STIT `stit.identity` exists but is not the consumer here
  (`docs/REVIEW_STATUS.md:20` PROVISIONAL; `docs/ECOSYSTEM.md` notes UPB script
  stays until pin raised). A promotion-grade chain should either migrate or record
  why not.
- Positive verifications (no finding): label-blind timing, fail-closed abstentions
  with counts, per-run recogniser/vocab/STIT provenance in summaries, hash-identical
  calib copies local≡worker, exact cross-worker reproduction (§2), speaker/filename
  disjointness calib↔eval (§1.4).

## 4. Paired vs parent (the retention question §37 actually asks)

Common-read tokens (all tokens are read in both sides, so paired n = 226 ç / 70 x),
exact McNemar, file- and speaker-cluster bootstrap CIs (20000 reps, seed 20261218;
`paired` rows). Parents are matched-seed (s23 arm vs DEACQ-S23 parent cell from the
surviving night2 extract — computed here under both rules for the first time:
224/226, x 4/70 real / 2/70 codec).

| pair (arm − parent) | rule | Δ recall (discord.) | Δ FA share (discord. arm-only/parent-only) | McNemar p | FA Δ 95% CI file-cluster [speaker] |
|---|---|---|---|---|---|
| λ1 s11 − parent_s11 | real | −1 tok (−0.0044; 0/1) | **−3 tok (−0.0429; 1/4)** | 0.375 | [−0.106, +0.015] [−0.108, +0.014] |
| λ1 s11 − parent_s11 | codec | −1 tok (0/1) | −2 tok (−0.0286; 0/2) | 0.5 | [−0.075, 0.000] [−0.074, 0.000] |
| λ2 s11 − parent_s11 | real | 0 tok (0/0) | +1 tok (+0.0143; 3/2) | 1.0 | [−0.046, +0.078] [−0.031, +0.068] |
| λ2 s11 − parent_s11 | codec | 0 tok (0/0) | +2 tok (+0.0286; 4/2) | 0.6875 | [−0.046, +0.111] [−0.046, +0.113] |
| λ1 s23 − parent_s23 | real | +1 tok (+0.0044; 2/1) | +1 tok (+0.0143; 4/3) | 1.0 | [−0.057, +0.090] [−0.058, +0.091] |
| λ1 s23 − parent_s23 | codec | +1 tok (2/1) | +1 tok (+0.0143; 2/1) | 1.0 | [−0.031, +0.064] [−0.030, +0.067] |

Reading (MEASURED deltas; equivalence INCONCLUSIVE where noted):

- **No arm differs measurably from its parent on either leg.** Recall deltas are
  ≤1 token net with CIs within ±0.016. FA: λ1-s11 is nominally *better* than parent
  (−3/−2 tokens) but not significant (p=0.375/0.5); λ2-s11 and λ1-s23 are nominally
  worse by 1–2 tokens, also not significant. Discordant counts (1–7) are the whole
  story at n=70.
- **Would paired reporting change any arm's retention verdict?** Descriptively:
  λ1-s11 — no (absolute already PASS; paired confirms retention, and is the only
  arm certifying ΔFA ≤+0.05 at 95%). λ1-s23 — the *absolute* verdict flips with
  rule choice, while the paired verdict is "no measurable change" (+1 token, p=1.0)
  but its CI upper (+0.090 real) exceeds +0.05, so a CI-gated paired clause would
  still **not** pass it at n=70. λ2-s11 — paired point deltas are small (+0.014/
  +0.029) but CI uppers (+0.078/+0.111) fail any +0.05 CI clause; paired reporting
  does not rescue λ2 either. In short: paired-with-CI at n=70 converts two
  rule-flips into honest INCONCLUSIVE retention statements, and changes no verdict
  to a clean PASS except confirming λ1-s11. That is the correct behaviour for a
  reformulation — it must not become a rubber stamp.
- The structural advantage of paired: it asks the retention question §37 intends
  ("did the continuation degrade the acquired contrast *relative to the parent you
  started from*"), and the parent's own absolute failure (5/70, 4/70 real rule)
  stops being verdict-determinative. Threshold choice still moves paired deltas
  (λ2: +1 token real vs +2 codec) but by less than it moves absolute counts,
  because parent and arm FA tokens are the same borderline population.

## 5. Expanded x-token panel: what exists (CPU counts only)

`poolcount`/`poolsubset` rows (STIT `expected_phones`, exact-seg semantics; all
manifests SHA-pinned worker paths in the CSV):

| pool | rows | speakers | ç | x | status |
|---|---|---|---|---|---|
| eval100 (`de_dose/eval_manifest`) | 100 | 16 | 226 | 70 | current §37 panel (locked) |
| dev21 (`de_dose/dev.jsonl`) | 21 | 6 ⊆ eval readers | 53 | 13 | held-out texts, same readers |
| train R2 (calibration panel source) | 484 | 48 | 1407 | 504 | **training + calibration — not an eval pool** |
| v3a valid DE (`valid_ipa.jsonl` mls_dev subset) | 100 | **3** | 291 | 128 | MLS-valid, filename-disjoint from all above; only 3 speakers |
| v3a train DE, eval-reader rows excl. eval100+dev21 | 757 | 16 (= eval readers) | 2098 | 767 | held-out **speakers**, unused texts |
| ↳ same, duration 2–14 s (eval protocol) | **274** | 16 | **615** | **210** | **proposed EXP panel (§6)** |

Notes: v3a DE rows carry the same historical IPA lineage as `de_dose` (its stated
source, `de_dose/REPORT.json` source_sha256) — no new frontend decision is needed
to build EXP texts. Filename overlaps measured: eval100∩R2=0, eval100∩validDE=0,
validDE∩trainDE=0, dev21∩eval100=0; eval100∪dev21 ⊂ trainDE (121 files).
The MLS `valid.jsonl` transcript-only manifest (100 rows) is the same utterances
as v3a valid DE **with** IPA — counts above use the IPA-bearing file; counting
transcript letters would not be an IPA token count and was not done.

Two candidate expansions reach ≥200 x: (i) the 274-file duration-matched
eval-reader remainder (**210 x**, FA resolution 1/210 ≈ 0.0048, gate ≤0.05 ⇔
≤10/210) — recommended: same readers/protocol as eval100, disjoint texts;
(ii) v3a valid DE (128 x, but 3 speakers — cluster-weak; keep as diversity
supplement, not primary). The 757-file unrestricted remainder (767 x) exceeds the
eval duration protocol (rows up to ~20 s) and generation cost; not recommended as
primary. All expansions need new generations (GPU queue — coordinator's call) and
a preregistered prompt policy mirroring eval100 (`explicit_independent`).

## 6. Promotion-grade reformulation (proposal; §37 as written is untouched)

Nothing below retroactively changes any §37 verdict in §3/§4 tables. It is a
preregistration template for the *next* gate version, to be locked before EXP
generations are scored.

**6.1 Dual reporting (both always printed).**
(a) *Absolute (legacy-comparable):* §37 cell exactly as written — recall ≥0.95,
FA ≤0.05 — under the locked primary rule, reported separately on eval100 (legacy)
and on EXP (≤10/210). (b) *Paired retention:* per-token paired Δ vs the
matched-seed parent generated on the **same panel texts**, with McNemar exact p and
file- + speaker-cluster bootstrap CIs. A promotion claim on the ç leg requires
(a) PASS on EXP **and** (b) below; eval100 absolute results are reported for
continuity but no longer gate alone (n=70 cannot resolve the bound it is asked
to enforce — parent at 4–5/70 vs bound 3/70).

**6.2 Paired clauses (proposed bounds).** FA: ΔFA point ≤ +0.01 **and** file-cluster
95% CI upper ≤ +0.05 **and** speaker-cluster 95% CI upper ≤ +0.05. Recall: Δrecall
point ≥ −0.02 and CI lower ≥ −0.05 (both clusters). Rationale: +0.01 ≈ 2 tokens at
n=210 is the smallest worsening worth branching on; the CI clauses prevent
certifying retention from noise (at current n=70 they correctly block λ1-s23/λ2 —
§4). Bounds are a coordinator decision; the structure (point + both CIs) is the
non-negotiable part.

**6.3 Operating-point discipline.** Lock ONE primary rule before scoring EXP
(current candidates: real −3.8497 for continuity, or codec −3.7168 given
generations are codec-domain — either is defensible; choosing after seeing EXP
results is not). Report the other rule + the ±0.3 sweep + swapped-half points as
sensitivity (as here). Preferably also report the threshold-free separation
(AUC on generated tokens is not defined vs ground truth — instead report the
feature-value distributions / p(ç)-bin table of §3.3, which behaves like a
threshold-free exhibit). If the absolute verdict flips inside the primary rule's
speaker-bootstrap interval on EXP, the cell verdict is INCONCLUSIVE by rule, not
PASS/FAIL by point choice.

**6.4 Denominator & coverage contract.** Report selected, read, unread,
NO_EVIDENCE and cap-item tokens per segment (as in `diag` rows); share denominators
are *selected* tokens for the primary numbers (read-denominator shares alongside);
require read ≥99% of selected or publish worst-case bounds
(judged/selected … (judged+unread)/selected) and gate on the unfavourable bound.
This closes F3 prospectively without touching past readouts (where read=selected).

**6.5 Future calibration version (optional, separate review).** Add an absolute
p(ç) floor and/or fit the threshold by a preregistered constrained criterion
(e.g. smallest t with fit-half FA ≤0.05 s.t. recall ≥0.90), calibrated in **both**
half directions, on real + codec panels, then re-baseline parents under the new
cell before any arm is gated by it. Do not apply to §37-family arms retroactively.

**6.6 Process.** Migrate the consumer to STIT `stit.identity` or record the
waiver (F9); independent review of the EXP exporter run (this report's chain
reading may serve as the review of `contrast_export`/calib *as used*, with F1–F9
reconciled by the coordinator).

Under 6.1–6.3 applied *hypothetically* to today's eval100 numbers (not a
re-verdict): λ1-s11 would pass the paired leg (ΔFA −0.043, CI≤+0.015) and keeps
its absolute PASS; λ1-s23 and λ2-s11 would be INCONCLUSIVE on the paired CI clause
— i.e. the reformulation changes the *quality* of the λ1-s23 statement
(rule-flip FAIL → uncertified retention) without promoting any additional arm.

## 7. Quotability verdicts (explicit)

- **(a) ç recall ≥0.95 verdicts for the five arms: QUOTABLE** as MEASURED shares
  under the stated rules (225/224/225/224/225 of 226 = 0.991–0.996, both rules,
  stable across the full sweep incl. swapped thresholds; coverage 100%;
  reproduced exactly across workers). Scope: realised-allophone identity in
  conditioning contexts (§1.5), recogniser-mediated, no listening. The chain-level
  caveat of §1/F1–F9 is discharged for the recall leg by the strength of the
  tokens (§3.3), not by chain perfection.
- **(b) x FA absolute verdicts: counts QUOTABLE, verdicts NOT QUOTABLE for
  promotion.** "Parent_s11 x FA = 5/70 at t=−3.8497, one-vs-rest" is MEASURED and
  reproduced. "Parent_s11 fails the §37 FA gate" is true as written under the
  primary rule — and flips at the codec threshold (−3.7168: 3/70), inside the
  calibrated bootstrap interval, and at both swapped-half operating points
  (0/70). Until the operating point is locked by preregistration on an adequately
  sized panel, absolute FA PASS/FAIL at n=70 must not branch a promotion decision
  (four of five arms flip within ±0.3; §3.1).
- **(c) FA paired-vs-parent: QUOTABLE as deltas with CIs; retention certification
  only for λ1-s11.** All deltas MEASURED; "no measurable FA change vs matched
  parent" holds for every arm (McNemar p≥0.375), but equivalence
  (ΔFA ≤+0.05) is certified only for λ1-s11; λ1-s23/λ2-s11 remain INCONCLUSIVE
  (CI uppers +0.064…+0.111). Recall paired deltas (±1 token, CIs ≤±0.016) are
  quotable as retention at this precision.

**Single unlocking fix:** generate arm + matched-parent audio on the EXP panel
(274 files, 210 x tokens, §5) under a preregistered gate in the §6 form (locked
primary rule; absolute-on-EXP + paired-with-CIs; coverage contract). That one
experiment converts both parents' borderline 4–5/70 into estimable shares
(resolution 0.0048/token), gives the paired test CIs narrow enough to certify or
refute retention (today's +0.05 certification is impossible for 2 of 3 arms), and
removes the operating-point coin-flip from the promotion path. No code change in
`identity_calib.py`/`contrast_export.py` is required for that step.

## 8. NOT verified / limits

- **No listening** was performed; all shares are recogniser-window-posterior
  constructs. Generated-vs-roundtripped-real domain gap remains unmeasured
  (builders' limit; the codec tier does not close it).
- EXP panel counts are **text-side** (IPA token counts). Whether EXP generations
  achieve the same exporter coverage (read=selected) is unverified until run;
  duration distribution of the 274 files was filtered only by the 2–14 s window
  (no prompt-policy or quality screen applied — those are build steps for the
  coordinator, with STIT QC per AGENTS).
- Threshold bootstrap resamples speakers **within** the fit half; it does not
  include calibration-panel sampling variability beyond the shipped halves. The
  swapped-half points are single realisations, reported as such.
- Paired CIs treat files/speakers as clusters; with 15–16 speakers the
  speaker-cluster intervals are themselves coarse (percentile bootstrap on
  ≤16 clusters). McNemar assumes token independence given discordance — exact
  p-values are the conservative companion, not a remedy for clustering.
- The s23 parent cell uses the surviving night2 extract (`gen_de_s23_500.jsonl`)
  rather than a fresh re-export (parent s23 wavs are on dgx; the extract's counts
  reproduce contrasts §4 exactly, and its p(ç) profile matches the dgx-re-exported
  s11 extract's reproducibility standard — but a fresh s23-parent re-export was
  not run in this audit).
- Checkpoint/generation provenance beyond config parentage and the 100/100 panel
  joins was not re-audited (taken as produced, as in the source readouts);
  `recognition.json` cap flags taken as produced.
- SEQDIST (non-DE-replay) arms were out of scope except where their published
  counts cross-check the chain (λ1-s11 SEQDIST 216/226, 3/70 was not re-derived);
  the sweep machinery would apply unchanged.
- This review did not re-run the codec roundtrip, the real-speech export, or any
  training/generation. The calib JSONs' internal provenance (panel construction)
  was verified by exact threshold/count reproduction from the surviving extracts,
  not by rebuilding the panels.

## Appendix — commands executed

Local (dev machine, pure code only):
```
python3 -m pytest -q reviews/20261217_contrasts/test_contrast_export.py  # 7 passed (this audit, pure) 
sha256sum experiments/r9/next/identity_calib.py reviews/20261217_contrasts/contrast_export.py \
          reviews/20261217_contrasts/calib/calib_de_cx.json reviews/20261217_contrasts/calib/calib_codec_de_cx.json
```

Worker (dgx/dgx2; `cd ~/upb && . standalone/env.sh`, `$UPB_STAGE/cpu.sh`, STIT pin
`~/upb-runtime/stit/8b9631f/src`; scripts copied to `/tmp/cxreview20261218/scripts/`,
hashes verified identical to local: `contrast_export.py 8c029a0b…`, `make_panels.py
d34fd0b2…`, `sens_cx.py 7bcf8c48…` at final version; scratch removed after readout):

```
# dgx (exports): parent_s11, dereplay1_s11 (SEQDEREPLAY-S11), dereplay2_s11 (SEQQDEREPLAY2-S11)
$C make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl ~/upb-runtime/exp/nc1/<ARM>DE…/gen_de500/wav genpanel_<arm>.jsonl
$C contrast_export.py genpanel_<arm>.jsonl gen_<arm>.jsonl --pairs "ç:x" --condition generated --role generated \
   --model-name de_gen_<arm>_cxreview --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out gen_<arm>.summary.json
# dgx2 (export): dereplay1_s23 (SEQQDEREPLAY-S23) — same commands
# dgx2 (existing extracts, read-only inputs): night2/gen_de_s11_500.jsonl, gen_de_s23_500.jsonl,
#   real_de_all.jsonl (sha256 5766062b…20f), codec_de_cx.jsonl (4747f279…94f), panel_de.jsonl,
#   calib_de_cx.json (4c1b232e…), calib_codec_de_cx.json (ee3ab2b5…)
$C sens_cx.py sweep    --out sens_<worker>.csv --arm <name>=gen_<arm>.jsonl[:recognition.json] …
$C sens_cx.py thrboot  --out sens_dgx2.csv --boot 2000 --real $N/real_de_all.jsonl --panel $N/panel_de.jsonl --codec $N/codec_de_cx.jsonl
$C sens_cx.py paired   --boot 20000 --out sens_<worker>.csv --pair <label>=arm.jsonl@parent.jsonl …
$C sens_cx.py pdist    --out sens_<worker>.csv --arm <name>=gen_<arm>.jsonl …
$C sens_cx.py poolcount --out pool_dgx.csv --manifest eval100=… --manifest dev21=… --manifest trainR2=… \
    --manifest trainR1=… --manifest v3a_validDE=~/frankenstein-lab/phon/v3_060/v3a/valid_ipa.jsonl \
    --manifest v3a_trainDE=~/frankenstein-lab/phon/v3_060/v3a/train_ipa.jsonl
$C sens_cx.py poolsubset --out pool_dgx.csv --report $D/REPORT.json --exclude $D/eval_manifest.jsonl \
    --exclude $D/dev.jsonl --pool v3a_trainDE=… --pool v3a_validDE=…
```
(parent_s23 `recognition.json` was piped dgx→dgx2 scratch for the cap join;
SHA-256 `676f0a0d…9d10f` verified identical both sides, matching the dereplay2
readout's quoted hash. Token-level extracts stayed in worker scratch and were
removed with it; reproducible from the commands above. No audio was written on
the development machine; only aggregate CSV rows were copied back and merged
into `sensitivity.csv` — parent_s11 rows are the dgx re-export copy (the dgx2
night2-extract copy reproduced identical counts/distributions and is not
duplicated in the merged file).)
