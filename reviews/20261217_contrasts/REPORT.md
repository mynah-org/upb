# §31 ES/DE contrast cells — calibration on real speech (DE ç|x, ES ɾ|r, lenition β|b ð|d ɣ|ɡ)

Date: 2026-12-17. Task: calibrate phonetic contrast cells for the §31 ES/DE acquisitions
(`reviews/20261216_night/RECEIPT.md` thread 3: PER-level acquisition measured, phoneme-level
claims INCONCLUSIVE because the ç|x and ɾ|r/lenition cells were uncalibrated), following the
nasalisation/gemination precedent (`reviews/20261216_measurers_panels/REPORT.md` §4–§5,
`docs/DONOR_ATLAS.md` §4). CPU only: no GPU job queued, no TTS model trained. Worker writes only
under `~/upb-runtime/readout-input-r0r5/night2/` on dgx2; every worker Python run went through
`cd ~/upb && . standalone/env.sh && $UPB_STAGE/cpu.sh …` (STIT pin `~/upb-runtime/stit/8b9631f/src`).
All scripts are in this directory; every number below was executed (commands in the appendix).
No listening was performed.

**Status: PROVISIONAL.** `contrast_export.py` and `acoustic_lenition.py` are new measurement code
that has not had the independent review `docs/REVIEW_POLICY.md` requires before results are
authoritative (the same provisional status as the nasal exporter in precedent §4). Their pure
cores are unit-tested (21 tests, §1.4) and the exporter output schema was verified against the
deployed `identity_calib.py` on a smoke file, but no review by a second model has happened here.

## Headline

- **DE ç|x: validated on real speech** (posterior route, nasalisation precedent):
  AUC 0.9562 [speaker-bootstrap 95% CI 0.939, 0.972], BA 0.9523, recall 0.942, twin FA 0.038 —
  verdict **CODEC_CALIBRATED-not-done** (quotable on real speech only, provisional; not F5).
  Applied to the §31 generations: ç judged-positive 0.996 (s11@500) / 0.991 (s23@500) vs
  0.314 zero-shot; x twin share 0.071 / 0.057 vs 0.157 zero-shot (§4).
- **ES ɾ|r (intervocalic): rejected** on the posterior route (AUC 0.845 [0.781, 0.920],
  BA 0.818, recall 0.653) — verdict **INCONCLUSIVE** for generation claims.
- **ES lenition β|b, ð|d, ɣ|ɡ: rejected on two instruments** — posterior AUC 0.57–0.63 and
  acoustic closure-share AUC 0.55–0.58 (postvocalic-utterance stratum) — verdict
  **INCONCLUSIVE**; the missing instrument is stated in §3.3.
- No ES generation audio was scored: application is conditional on a cell passing, and none did.

## 1. Method

### 1.1 Precedent chain (what nasalisation did, §4 of the precedent report)

Neutral-alignment token exporter (pair members share one recogniser token for Viterbi timing,
true segment kept per token) → `identity_extract.py` (inter-spike window max-posterior per
recogniser symbol) → `identity_calib.py calibrate --one-vs-rest` (feature = log max-posterior of
the positive symbol − log max-posterior of the best other symbol; threshold fitted on speaker
half 0, AUC/balanced-accuracy read on half 1; speaker halves by
`sha256("identity-calib:"+speaker) % 2`; gates AUC ≥ 0.90, BA ≥ 0.85, ≥ 20 tokens/class/half)
→ codec tier (F5) via a GPU roundtrip entry — **not run here** (a GPU queue entry is required
and this task forbids queueing; see §5).

The class-blind span alternative (gemination §5: acoustic interval + `contrast.validate`) was
considered for the primary route and not used: these five cells are segment-identity contrasts,
not duration contrasts, and every target symbol exists in the pinned recogniser vocabulary
(measured on dgx2 in `vocab.json` of snapshot `2c733782…`: ç, x, ɾ, r, β, b, ð, d, ɣ, ɡ all
present), so the posterior route — the nasalisation route, which validated on real speech — is
available unchanged in kind. An acoustic feature instrument was added as a secondary for
lenition only (§3.3), where the posterior route failed.

### 1.2 This exporter's adaptation (`contrast_export.py`)

- Pairs (marked:plain): DE `ç:x`; ES `ɾ:r,β:b,ð:d,ɣ:ɡ`. Neutral timing maps each marked member
  to its plain twin (ç→x, ɾ→r, β→b, ð→d, ɣ→ɡ); both members therefore align as one recogniser
  token and token position cannot depend on the label under test. Label-independence is
  unit-tested (`test_neutral_ids_label_independent`: swapping ç↔x / β↔b in the phone list
  leaves ids/owner unchanged).
- Segmentation: STIT pin `stit.ctc_tail.expected_phones` per IPA word. Measured agreement with
  `stit.phonetics.segment`: 0 mismatches on the first 2,000 words counted (`counts.json`).
- One deviation from the nasal chain, recorded: the exporter computes Viterbi timing **and**
  window posteriors in a single recogniser pass (the nasal chain ran the recogniser twice,
  exporter then `identity_extract`). The window is a verbatim port of
  `experiments/r9/next/identity.py:window` (centre ±6 frames, clamped at midpoints to
  neighbouring located centres); posterior floor 0.001, same rounding. Output rows carry
  `max_post/max_post_floor/sym/j/filename/condition/role` for `identity_calib`, plus pair and
  stratum/context fields it ignores.
- Fail-closed: files with an unmappable phone abstain whole (counted); tokens the neutral
  Viterbi path assigns no frame are emitted unread (`max_post=None`, counted in the summaries),
  never scored from ground-truth alignment.
- Recogniser: pinned xlsr-53 snapshot `2c733782da5604684829819a5eb744c193fe9398`
  (vocab SHA-256 `d732ab24…7508d7d0`, recorded per run in the export summaries).

### 1.3 Strata (fixed from the counts in §2, before any calibration number existed)

| cell | primary stratum | why |
|---|---|---|
| DE ç\|x | all tokens | x occurs 574/574 after a back vowel and ç 1464/1633 after a front vowel in the pool: the pair is allophonic (ich/ach-Laut), **no context-matched stratum exists**; the cell measures realised-allophone identity in its conditioning contexts |
| ES ɾ\|r | intervocalic within word | true phonemic contrast in Spanish (pero/perro); matched context exists (ɾ 1430 / r 190 in pool incl. eval) |
| ES β\|b, ð\|d, ɣ\|ɡ | postvocalic at utterance level (previous phone, incl. previous word's last phone, is a vowel) | lenition is allophonic: intervocalic within-word plain stops are **zero** in the pool (b 0, d 0, ɡ 0), so no context-matched lenition cell can be built from this frontend; postvocalic-utterance matches the preceding-segment class on both sides |

Secondary (all-token) cells are reported for reference where the primary stratum differs.

### 1.4 Calibration, gates, CIs, verdict vocabulary

- Calibration: deployed `identity_calib.py calibrate --one-vs-rest` per cell on its stratum
  subset (`filter_extract.py`). Threshold on speaker half 0, recall/FA/AUC on half 1.
- CIs: `bootstrap_ci.py` — speaker-cluster bootstrap (2,000 replicates, seed 12345) over
  report-half speakers for recall, twin FA and AUC (percentile 95% CIs); threshold fixed from
  the calibration. The script ports `identity_calib.feature`/`auc`/`best_threshold` verbatim
  (unit-tested, `test_filter_bootstrap.py`); its point estimates reproduce the deployed tool's
  exactly on every cell here.
- Verdicts (task vocabulary): a cell passing the real-speech gates is
  **CODEC_CALIBRATED-not-done** — validated Real→Real and quotable on real speech only,
  provisionally; it is **not** a full F5 QUOTABLE tier, because the codec roundtrip was not run.
  A cell failing gates is **INCONCLUSIVE** for generation claims, with the tool status
  (`rejected`) and exact reason quoted. Generation audio is scored only for cells passing the
  real gates, and then only as judged-positive shares on expected marked/plain tokens of the
  eval texts (alignment coverage reported).
- Pure tests: `python3 -m pytest -q reviews/20261217_contrasts/` — 21 passed (local, no audio).

## 2. Pool counts (measured; `count_cells.py`, `counts.json`, `counts_r1r2.json`)

Pools on dgx2: `~/upb-runtime/exp/s1/{de,es}_dose/{R1,R2,eval}.jsonl`. Unique rows (filename
dedup): R1+R2 = 966 (DE 484 rows / 48 speakers, ES 482 / 48); R1+R2+eval = 1,166
(eval adds 100/language, disjoint). R2 contains R1 (481 duplicate filenames across the six
files). Calibration panels are the R1+R2 unique rows (`make_panels.py panel`, hash-sorted),
**eval held out** following the nasal precedent (panel disjoint from the evaluation panel);
feasibility counts quote R1+R2, with eval-inclusive totals in `counts.json`.

Tokens per class in R1+R2 (fit/report halves in parentheses):

| pair | marked | plain |
|---|---|---|
| ç\|x | ç 1,407 (751/656) | x 504 (261/243) |
| ɾ\|r | ɾ 3,980 (2,310/1,670) | r 525 (336/189) |
| β\|b | β 1,131 (668/463) | b 804 (478/326) |
| ð\|d | ð 2,349 (1,397/952) | d 1,259 (722/537) |
| ɣ\|ɡ | ɣ 433 (276/157) | ɡ 230 (135/95) |

Primary-stratum tokens used (R1+R2, per half): ɾ|r intervocalic ɾ 707/525, r 114/55;
lenition postvocalic-utterance β 604/422 vs b 243/180, ð 1,030/724 vs d 311/241,
ɣ 215/123 vs ɡ 64/49. Intervocalic-within-word plain lenition stops: **b 0, d 0, ɡ 0** (the
frontend writes the lenited allophone intervocalically). DE conditioning (pool incl. eval):
x after back vowel 574/574; ç after front vowel 1,464, after consonant 152, after nasal 13,
word-initial 2, after other vowel 2.

**Feasibility verdict:** every primary cell clears the ≥20/class/half floor on R1+R2
(thinnest: ɡ postvocalic report half 49). No cell is token-blocked; the lenition and DE cells
are context-bound by phonology (§1.3), which the calibration reading must state.

Exporter coverage on the panels (summaries in `summaries/`): DE 456/484 files ok
(24 files contain no ç/x token; 4 abstained on an unmappable phone, 20/1,911 tokens unread);
ES 481/482 files ok, 10,711/10,711 tokens read.

## 3. Calibration results (real speech)

Gates: AUC ≥ 0.90, BA ≥ 0.85, ≥ 20 tokens/class/half (all cells clear counts). FA = twin false
alarm = 1 − negative_judged_negative (report half). CIs are speaker-cluster bootstrap (§1.4).

### 3.1 Primary cells

| cell | fit pos/neg | report pos/neg | thr | AUC [95% CI] | BA | recall [CI] | twin FA [CI] | tool status | verdict |
|---|---|---|---|---|---|---|---|---|---|
| DE ç\|x (all) | 751/261 | 639/240 | −3.850 | 0.9562 [0.939, 0.972] | 0.9523 | 0.9421 [0.920, 0.961] | 0.0375 [0.004, 0.077] | **validated** | **CODEC_CALIBRATED-not-done** |
| ES ɾ\|r (intervoc.) | 707/114 | 525/55 | 0.474 | 0.8447 [0.781, 0.920] | 0.8176 | 0.6533 [0.472, 0.816] | 0.0182 [0.000, 0.059] | rejected | INCONCLUSIVE |
| ES β\|b (pv-utt) | 604/243 | 422/180 | −0.224 | 0.5660 [0.506, 0.641] | 0.5320 | 0.5806 [0.404, 0.744] | 0.5167 [0.310, 0.700] | rejected | INCONCLUSIVE |
| ES ð\|d (pv-utt) | 1,030/311 | 724/241 | 3.002 | 0.6213 [0.573, 0.675] | 0.5901 | 0.6657 [0.505, 0.801] | 0.4855 [0.337, 0.617] | rejected | INCONCLUSIVE |
| ES ɣ\|ɡ (pv-utt) | 215/64 | 123/49 | 0.504 | 0.6261 [0.525, 0.726] | 0.6274 | 0.5610 [0.381, 0.721] | 0.3061 [0.167, 0.452] | rejected | INCONCLUSIVE |

Calibration JSONs and bootstrap JSONs are in `calib/` here. Report-half speakers per cell:
22 (DE), 19 (ES cells). Unread tokens excluded by the tool: 20 (DE ç|x), 0 (ES).

Reading:

- **ç|x validates with margin on every gate.** Recall 0.942 ≥ 0.80, FA 0.038 ≤ 0.15,
  AUC CI entirely above 0.90. As §1.3 states, this is realised-allophone identity in the
  conditioning contexts (front-vowel vs back-vowel colouring is part of the recognised
  signal); the eval texts carry the same conditioning, which is what §4 judges.
- **ɾ|r intervocalic fails both gates** (AUC 0.845 < 0.90, BA 0.818 < 0.85): the recogniser's
  max-posterior ratio judges only 65% of tap tokens as ɾ (one-vs-rest: a rival symbol —
  r among them — beats ɾ in the window), while trill FA is excellent (0.018). The AUC CI
  [0.781, 0.920] is wide because the report half holds just 55 intervocalic r tokens from
  19 speakers. This is a measurement rejection of the posterior instrument at this gate,
  not evidence about the tap/trill acoustics.
- **Lenition separates barely above chance** on the posterior route in its matched
  preceding-segment stratum (AUC 0.57–0.63, CIs overlapping 0.5–0.64). See §3.3.

### 3.2 Secondary strata (reference only — same gates)

| cell | AUC | BA | recall | twin FA | status |
|---|---|---|---|---|---|
| DE ç\|x postvocalic-within-word | 0.9579 | 0.9545 | 0.9465 | 0.0375 | validated |
| ES ɾ\|r all tokens | 0.7406 | 0.7333 | 0.5090 | 0.0423 | rejected |
| ES β\|b all tokens | 0.6498 | 0.6067 | 0.6091 | 0.3957 | rejected |
| ES ð\|d all tokens | 0.7452 | 0.6931 | 0.6786 | 0.2924 | rejected |
| ES ɣ\|ɡ all tokens | 0.7164 | 0.6847 | 0.6115 | 0.2421 | rejected |

The all-token lenition cells score higher than the postvocalic stratum — consistent with
context leakage (postnasal/pause-adjacent stops are easier for the recogniser to hear as
stops), which is exactly why the matched stratum is primary. None passes.

### 3.3 Acoustic secondary instrument for lenition (`acoustic_lenition.py`)

Primary scalar fixed before calibration: `neg_closure_share` (negative fraction of window
frames ≥13 dB below the window peak; stops should score lower). Same strata, same speaker
halves, `identity_calib --feature -closure_share`, speaker-bootstrap CIs
(`calib/calib_ac_es_*.json`, `calib/boot_ac_es_*.json`):

| cell | AUC [CI] | BA | recall | twin FA | status |
|---|---|---|---|---|---|
| β\|b | 0.5576 [0.524, 0.599] | 0.5486 | 0.9360 | 0.8389 | rejected |
| ð\|d | 0.5832 [0.542, 0.624] | 0.5755 | 0.8149 | 0.6639 | rejected |
| ɣ\|ɡ | 0.5543 [0.452, 0.659] | 0.6274 | 0.7480 | 0.6531 | rejected |

Fit-half diagnostics over all scalars (`feature_diag.py`, `calib/feature_diag.json`): no
scalar (posterior, closure share, dip depth, low-share, HF share, ZCR) exceeds AUC 0.67 on
the fit half for any lenition pair. Two readings, both stated as limits of this attempt:
(i) the frontend labels are context-rule allophones — in read MLS speech many labelled
stops may be surface-lenited, so no surface instrument can recover the label; (ii) the
features are window-level (±6 recogniser frames includes flanking vowels), not span-exact
closure timing in the gem_interval sense. **Missing instrument for a quotable lenition
cell:** either a surface-phonetic donor transcription (labels of realised closure vs
continuant, not rule-derived allophones), or a trained continuancy probe (hidden-state
probe route with its own speaker-disjoint calibration and review). Until one exists,
lenition claims for §31 ES stay INCONCLUSIVE — PER-level acquisition only.

## 4. Application to generated audio (§31 arms @500 vs zero-shot)

Only DE ç|x passed calibration, so only DE generations were scored. ES generations were
**not** exported or applied (conditional-application rule, §1.4); ES gen panels were built
(100/100 matched per arm) but no recogniser pass was run on ES audio.

DE arms (eval texts, 100 files/arm; wav dirs transferred dgx→dgx2 scratch by tar pipe —
no audio written on the development machine — then exported with the same neutral alignment,
`--condition generated`): 89/100 files contain ≥1 ç/x token (11 eval texts have none);
296 tokens/arm selected (ç 226, x 70), **296/296 read (alignment coverage 100%)**.
`identity_calib apply` with the validated calibration (`calib/apply_de_cx.json`):

| system | ç judged-positive | x twin share (judged ç) |
|---|---|---|
| DEACQ s11 @500 | 225/226 = 0.996 | 5/70 = 0.071 |
| DEACQ s23 @500 | 224/226 = 0.991 | 4/70 = 0.057 |
| zero-shot W2 (ZS2) | 71/226 = 0.314 | 11/70 = 0.157 |

Reading: at 500 steps both seeds produce the ich-Laut in ich contexts at ceiling under this
real-speech-calibrated rule, where the zero-shot parent does so on under a third of tokens;
ach-Laut tokens are rarely judged ç in any arm. Caveats that bound the claim: (1) the rule is
Real→Real calibrated — generated audio is codec output and the F5 codec tier was not run, so
transport of the threshold to generated audio is assumed, not measured (the same provisional
status the nasal cells had before their codec pass); (2) judged-positive is one-vs-rest
posterior preference, not a listening judgement; (3) this measures the allophone cell in its
conditioning contexts (§1.3), the use the cell was built for.

## 5. Limits and what was NOT verified

- **Codec tier not done.** F5 codec calibration needs a Mimi roundtrip queue entry on GPU
  (`codec_ceiling.py --device cuda`, precedent §4.3); this CPU-only task queues nothing.
  No cell here is F5-quotable; ç|x is Real→Real validated, provisional.
- **Independent review owed** for `contrast_export.py`/`acoustic_lenition.py` before any cell
  is authoritative (`docs/REVIEW_POLICY.md`); agreement with the deployed tools was
  smoke-verified, not reviewed.
- **Context confounds are phonological, not removed:** DE ç|x separates realised allophones
  in their licensing contexts. The ±6-frame midpoint-clamped window limits
  neighbouring-segment leakage, but coarticulation (preceding vowel/nasal colouring) is part
  of the signal the recogniser posterior reads. The cell does not show a context-free contrast.
- Threshold fitted on half 0 and read on half 1 (one direction only, as in the precedent);
  the swapped direction was not run. Bootstrap CIs hold the threshold fixed (they do not
  propagate fit-half threshold uncertainty).
- ɾ|r: the tap/trill contact-count cue on class-blind spans was **not** built; the posterior
  rejection stands as measured for that instrument. Lenition: span-exact acoustic closure
  timing (gem_interval-style) was not attempted (§3.3).
- DE generation shares (§4) assume Real→codec transport of the threshold; FS0 replay-only
  generations were not scored (not requested; the calibrated comparison is @500 vs zero-shot).
- No checkpoint is promoted by this report; §31 promotion gates remain the owner's/coordinator's
  decision using these cells as the contrast leg.

## Appendix — commands executed

Local (dev machine, pure code only):
```
python3 -m pytest -q reviews/20261217_contrasts/                      # 18 passed
python3 experiments/r9/next/identity_calib.py calibrate <smoke_out> de_cx ç x ç x smoke_panel.jsonl smoke_de.jsonl --one-vs-rest   # schema smoke (not_tested, 1 speaker)
cd reviews/20261217_contrasts && python3 feature_diag.py acoustic_es_rows.jsonl calib/feature_diag.json
```
Worker (dgx2; `N=~/upb-runtime/readout-input-r0r5/night2`, `C=$UPB_STAGE/cpu.sh` after
`cd ~/upb && . standalone/env.sh`), counts and panels:
```
$C $N/count_cells.py $N/counts.json      de_R1 de_R2 de_eval es_R1 es_R2 es_eval --stit-src ~/upb-runtime/stit/8b9631f/src
$C $N/count_cells.py $N/counts_r1r2.json de_R1 de_R2 es_R1 es_R2 --stit-src ~/upb-runtime/stit/8b9631f/src
$C $N/make_panels.py panel $N/panel_de.jsonl de_R1 de_R2
$C $N/make_panels.py panel $N/panel_es.jsonl es_R1 es_R2
split -l 121 -d panel_{de,es}.jsonl chunks/{de_,es_}               # 00..03 each
```
Real-speech export (8 chunks, sequential background loop; per-chunk summaries in `summaries/`):
```
$C $N/contrast_export.py $N/chunks/de_0K $N/real_de_0K.jsonl --pairs "ç:x" --summary-out $N/real_de_0K_summary.json --stit-src ~/upb-runtime/stit/8b9631f/src
$C $N/contrast_export.py $N/chunks/es_0K $N/real_es_0K.jsonl --pairs "ɾ:r,β:b,ð:d,ɣ:ɡ" --summary-out $N/real_es_0K_summary.json --stit-src ~/upb-runtime/stit/8b9631f/src
cat $N/real_de_0*.jsonl > $N/real_de_all.jsonl ; cat $N/real_es_0*.jsonl > $N/real_es_all.jsonl
```
Stratum subsets, calibration, bootstrap (primary + secondary as tabled):
```
$C $N/filter_extract.py $N/real_es_all.jsonl $N/real_es_rr_inter.jsonl --pair "ɾ|r" --stratum intervocalic_within_word
$C $N/filter_extract.py $N/real_es_all.jsonl $N/real_es_<bb|dd|gg>_pvutt.jsonl --pair "<pair>" --stratum postvocalic_utt
$C $N/filter_extract.py $N/real_es_all.jsonl $N/real_es_<_all>.jsonl --pair "<pair>"        # secondary
$C $N/filter_extract.py $N/real_de_all.jsonl $N/real_de_pvword.jsonl --stratum postvocalic_within_word
$C ~/upb/experiments/r9/next/identity_calib.py calibrate $N/calib_<cell>.json <name> <pos> <neg> <postok> <negtok> $N/panel_<lang>.jsonl $N/real_<subset>.jsonl --one-vs-rest
$C $N/bootstrap_ci.py $N/real_<subset>.jsonl $N/panel_<lang>.jsonl $N/boot_<cell>.json <postok> <negtok> --cal $N/calib_<cell>.json
```
Acoustic secondary (lenition):
```
$C $N/acoustic_lenition.py $N/real_es_all.jsonl $N/panel_es.jsonl $N/acoustic_es.jsonl --summary-out $N/acoustic_es_summary.json
$C $N/filter_extract.py $N/acoustic_es.jsonl $N/acoustic_es_<cell>.jsonl --pair "<pair>" --stratum postvocalic_utt
$C ~/upb/experiments/r9/next/identity_calib.py calibrate $N/calib_ac_es_<cell>.json ac_es_<cell> <pos> <neg> <postok> <negtok> $N/panel_es.jsonl $N/acoustic_es_<cell>.jsonl --feature -closure_share
$C $N/bootstrap_ci.py $N/acoustic_es_<cell>.jsonl $N/panel_es.jsonl $N/boot_ac_es_<cell>.json <postok> <negtok> --feature neg_closure_share --cal $N/calib_ac_es_<cell>.json
```
DE generations (transfer, panels, export, apply):
```
ssh dgx 'tar cf - -C ~/upb-runtime/exp/nc1/DEACQ-S11E500-EMA/gen_de500 wav' | ssh dgx2 'tar xf - -C $N/gens_de/s11_500'   # likewise s23_500, zs2 (DEZS2-W2-EMA/gen_de_w2zs2)
$C $N/make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl $N/gens_de/<arm>/wav $N/genpanel_de_<arm>.jsonl
$C $N/contrast_export.py $N/genpanel_de_<arm>.jsonl $N/gen_de_<arm>.jsonl --pairs "ç:x" --condition generated --role generated --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out $N/gen_de_<arm>.summary.json
$C ~/upb/experiments/r9/next/identity_calib.py apply $N/apply_de_cx.json $N/calib_de_cx.json "ç,x" s11_500=$N/gen_de_s11_500.jsonl s23_500=$N/gen_de_s23_500.jsonl zs2=$N/gen_de_zs2.jsonl --one-vs-rest
```
Artifacts: `calib/` (calibration, bootstrap, apply, feature-diagnostic JSONs), `summaries/`
(export/filter/gen-panel summaries), `counts.json`, `counts_r1r2.json`. Full token-level
extracts remain in the worker scratch dir named above.
