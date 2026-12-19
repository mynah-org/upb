# Prevention discriminators E-A + E-F + #319 simulation — target-end truth vs caps ordering

**Date:** 2026-12-17 · **Type:** CPU-only exploratory measurement (no GPU, no queue,
no training). **Ownership:** this directory locally; worker scratch
`~/upb-runtime/readout-input-r0r5/night5/prevention/` on dgx (spark-950f) and dgx2
(edgexpert-944a). All worker Python ran via `~/fable-upb-staging/cpu.sh`
(`CUDA_VISIBLE_DEVICES=""`, nice 15, memory-capped). STIT pin on both workers
verified live during the run: `git -C ~/upb-runtime/stit/current rev-parse HEAD`
= `8b9631f3df872982909d914f60b2b949442844ff`. Scripts deployed to workers hash-identical
to the copies here (`census_ea.py 91223fb3…`, `ef_detectors.py 77e89b31…`,
`pacing.py aa0f0ede…` at run time). Raw per-row results are in `results/`;
`tables.md` / `make_tables.py` regenerate every table below from them.

Context: `reviews/20261217_upstream/REPORT.md` flagged the target-end-truth lineage
(#244 trail trim → #394/#397 → #353) as absent in UPB-native whole-file targets, with
cheapest discriminators E-A (trailing-silence census), E-F (#351 detectors), E-C
(eos-trace replay). This report executes E-A and E-F plus the #319 min-frames
guard simulation on the same PV traces the coordinator's E-C used.

## Verdicts up front

1. **E-A — trailing-silence mass does NOT explain the FR/PT-vs-DE caps ordering.**
   Whole-file dose corpora all carry substantial terminal silence (energy trail
   median 0.35–0.44 s; word trail median 0.48–0.55 s; 61–73% of rows >0.3 s energy
   trail), but the between-corpus differences are small, their bootstrap CIs overlap
   almost completely, and the ordering contradicts caps twice over by internal
   control: FR R1 has *equal-or-more* trail than FR R3 (word 0.52 vs 0.50 s, >1 s
   16% vs 11%) yet caps 4/3 vs 10/13; DE R2 has word trail identical to FR R3
   (0.501 vs 0.501 s median, >1 s 12.5% vs 11.3%) yet caps 1/1 vs 10/13. PT is the
   one corpus with a genuinely heavier tail (word >1 s in 22.5% of rows, p90 1.43 s)
   and high caps — consistent for PT alone, not a general ordering law. Dose, not
   trail mass, separates R1 from R3.
2. **E-A — the upstream flag is nonetheless real as an absolute:** every whole-file
   corpus lacks target-end truth (median ~0.5 s of post-word audio before the +1
   terminal slot's predecessor frames), while the FR frag donor ends targets at
   last-word + 0.05 s in 76/80 sampled rows (energy trail median 0.014 s). Generated
   non-cap trail scales with training pad (target-panel gens: 0.54–0.59 s vs frag-trained
   T3C2 FR gens 0.11 s; PV gens ~1.0 s), so pad distribution plausibly owns *wasted
   trail / late-stop*; E-A does not show it owns *caps ordering*. The upstream E-D
   gate (full-strength trim continuation, after D1) is unchanged by this result.
3. **E-F — end-repeat is ≈0 in UPB generations at phone level** (strict detector 0 hits
   in 1,152 items; loose detector 3 hits, all the same Swahili item whose reference
   itself contains the near-repeat). Caps on PV are not babble/repeats: capped items'
   effective-speech ratio matches non-caps (0.79–0.94) while total ratio is 3.3–3.9× —
   speech completes, then ~15 s of near-silence runs to the 240-frame cap (spot-check
   §E-F.3). Short-text behaviour shows no empty/premature class (0 empty, 0 gens ≤6 kept
   frames in all sets; Q1 cap rates track the overall rate).
4. **#319 — a min-6 (or min-12) frame EOS guard addresses no measured failure class
   here.** Zero of 1,152 traces in the four PV sets + four target sets have a first
   crossing (eos ≥ −1.0) before frame 12; earliest first crossing anywhere is frame 22.
   Original caps remain caps under the guard by
   construction — the guard only suppresses early crossings, and these traces have
   none. Premature EOS and missing EOS are opposite classes; nothing in these panels
   is premature. (Guard may still matter for single-word texts / Tamil-style empties
   in other regimes — NOT measured here.)

---

## E-A — trailing-silence census of training targets

### Method (reproducible)

Sample: `random.Random(20261217).sample(rows, 80)` over file order per corpus
(200 for PV), same seed per corpus. Corpora (manifest SHA-256 verified identical on
both workers): FR R3 `c9a10496…` (722 rows), FR R1 `e21025a1…` (238), DE R1
`e3c65ef1…` (240), DE R2 `4e65aa57…` (484), ES R1 `849d1c47…` (241), PT R1
`e86516cf…` (196), FR frag donor `d3d7f9f2…` (704, run on dgx2 per brief; hash
identical on dgx), PV pool `r9pool7s/train.jsonl 44005561…` (11,412; the G1 pool).
Audio measured with `stit.speech_bounds.measure_file` at pin `8b9631f`.

Detector definition (quoted from `stit.speech_bounds/0`): 20 ms frames, frame RMS
`e` (dBFS); `peak` = p99, `noise` = p10 of `e`; a frame is a speech candidate when
`e > max(noise + 10 dB, peak − 45 dB)`; span = first..last run of ≥2 candidate
frames; `trail_s_est = total_s − speech_end_s_est`. *"They are energy ESTIMATES, not
voice activity detection."* No speech is reported when `peak < −90 dBFS` or
`peak − noise < 12 dB`; such rows are excluded from energy-trail statistics below
(found-restricted; raw rows in `results/`).

Word-end alignment: `word_trail_s = measured_total_s − words[-1].end` (last word
with non-None end; no punctuation-only skipping — that rule belongs to a future
trim). Words joined by audio path from data_N (`pilot_xhsn/data_N/train_ipa.jsonl`
on dgx2, subsets extracted to worker scratch): DE via `mls_dev`, ES via `mls_esv`,
PT via `data/pt/audio`; FR census used `pilot_4l_008/fr_train_aligned.jsonl`,
verified byte-equivalent in last-word ends to the data_N `mls_frv` subset
(median |Δ| = 0.0, max 0.0, on all 80 FR R3 sampled files). Join coverage
80/80 in every dose corpus; frag-donor rows carry their own `words`. Energy trail
runs systematically 0.07–0.09 s *shorter* than word trail in every corpus (median
of differences) — consistent aligner-vs-energy end offset, does not affect ordering.

### Results (energy trail, speech_found rows only; word trail over all sampled rows)

| corpus | n | found | dur med | trail med (boot 95% CI) | trail p90 | >0.3s | >1s | lead med | lead>0.3 | word_trail med (CI), >1s |
|---|---|---|---|---|---|---|---|---|---|---|
| FR R3 (mls_frv) | 80 | 80 | 14.545 | 0.415 (0.36, 0.45) | 0.893 | 0.725 | 0.050 | 0.48 | 0.787 | 0.501 (0.44, 0.58), 0.113 |
| FR R1 (mls_frv) | 80 | 80 | 14.855 | 0.440 (0.40, 0.51) | 0.872 | 0.700 | 0.050 | 0.49 | 0.800 | 0.520 (0.44, 0.62), 0.163 |
| DE R1 (mls_dev) | 80 | 75 | 14.47 | 0.370 (0.32, 0.45) | 0.746 | 0.640 | 0.040 | 0.46 | 0.827 | 0.480 (0.42, 0.53), 0.050 |
| DE R2 (mls_dev) | 80 | 78 | 14.805 | 0.390 (0.315, 0.45) | 0.953 | 0.615 | 0.090 | 0.48 | 0.872 | 0.501 (0.42, 0.56), 0.125 |
| ES R1 (mls_esv) | 80 | 80 | 14.225 | 0.350 (0.31, 0.45) | 0.761 | 0.613 | 0.025 | 0.42 | 0.713 | 0.480 (0.40, 0.56), 0.050 |
| PT R1 (recipe_eu pt) | 80 | 80 | 14.900 | 0.410 (0.355, 0.475) | 0.923 | 0.675 | 0.100 | 0.52 | 0.700 | 0.550 (0.47, 0.68), 0.225 |
| FR frag donor (dgx2) | 80 | 80 | 5.662 | 0.014 (0.011, 0.015) | 0.177 | 0.087 | 0.000 | 0.06 | 0.150 | 0.050 (0.05, 0.05), 0.000 |
| PV pool r9pool7s | 200 | 199 | 6.012 | 0.621 (0.572, 0.72) | 1.620 | 0.864 | 0.221 | 0.04 | 0.035 | — (no words) |

Bootstrap: percentile bootstrap of the median, 2,000 resamples within corpus, seed 7
(`make_tables.py`). DE abstentions (speech_found=False): DE R1 5/80, DE R2 2/80, PV
1/200 — all have `peak − noise < 12 dB` (e.g. −15.4 vs −23.0 dBFS): noisy recordings
where the detector abstains by design, **not** silent files. Including them as
`trail = total` would corrupt DE means (raw DE R1 mean 1.26 s); medians are unaffected.

Lead: dose corpora lead medians 0.42–0.52 s (61–87% >0.3 s) — the prompt side is
systematically padded too, but symmetrically across languages. PV-pool targets are
self-split second halves (lead median 0.04 s) ending at original file end
(trail median 0.62 s, 22% >1 s) — a different construction, not comparable as a
"language" effect.

### Does it explain caps ordering? No (two internal controls)

Prior PV500 caps (STATE.md night-2/3 summaries; ~94-item panel per seed):
FR R3 10/13, FR R1 4/3, DE R2 1/1, PT 12/11. Directly measured here for the E-F
checkpoints (seeds 11+29, 188 items): B3DONOR25 (FR-donor line) 24 caps (12.8%),
PTACQ 20 (10.6%), T3C2 17 (9.0%), DEACQ 8 (4.3%) — same ordering.

- **FR R1 vs R3:** same source recordings distribution (mls_frv), trail distributions
  indistinguishable (energy medians 0.440 vs 0.415 with overlapping CIs; word medians
  0.520 vs 0.501; R1 if anything *heavier*-tailed, >1 s word 16% vs 11%), yet caps
  differ ~3×. Whatever separates R1 from R3 (dose/exposure: 238 vs 722 rows) is not
  trail mass.
- **DE R2 vs FR R3:** word-trail medians identical (0.501 s), >1 s fractions
  12.5% vs 11.3%, energy p90 DE *higher* (0.953 vs 0.893) — yet caps 1/1 vs 10/13.
  A trail-mass law predicts similar caps; observed differ tenfold.
- **PT** is consistent with a trail contribution at the tail (heaviest >1 s mass:
  word p90 1.43 s vs 0.82–1.26 s for others; caps 12/11) but PT's median trail is
  mid-pack, and ES (lightest tail: p90 0.82 s, >1 s 5%) has no quoted PV-cap prior
  in the sources consulted here, so the ES leg of any correlation is untested.

Frag donor contrast (for §6b of the upstream report): fragment targets end at
last-word + 0.05 s in 76/80 rows (3 rows 0.0, 1 row 0.001 — builder cut, measured
not inferred), i.e. upstream's #244 rule in analogue, tighter (+0.05 vs +0.2 s).
This is consistent with T3's cap reduction but remains confounded with EOS-positive
density and prompt regime exactly as the upstream audit §6b states; E-A adds only
that the *whole-file* alternative corpora do not differ among themselves enough to
explain caps ordering by trail mass.

---

## E-F — #351-style detectors on existing generations (exploratory)

### Sets and provenance

| set | worker dir (exp/nc1/…) | items | caps |
|---|---|---|---|
| B3DONOR25_PV500 | dgx B3DONOR25PV500-EMA/gen_pv | 188 (94×2 seeds) | 24 |
| B3DONOR25_FR500 | dgx B3DONOR25-500-EMA/gen_fr500e | 100 | 1 |
| DEACQ_S11_PV500 | dgx DEACQ-S11PV500-EMA/gen_pv | 188 | 8 |
| DEACQ_S11_DE500 | dgx DEACQ-S11E500-EMA/gen_de500 | 100 | 3 |
| T3C2_S11_PV500 | dgx T3C2-S11PV500-EMA/gen_pv | 188 | 17 |
| T3C2_S11_FR500 | dgx T3C2-S11FULL-EMA/gen_fr500e | 100 | 0 |
| PTACQ_S11_PV500 | dgx2 PTACQ-S11PV500-EMA/gen_pv | 188 | 20 |
| PTACQ_S11_PT500 | dgx2 PTACQ-S11E500-EMA/gen_pt500 | 100 | 1 |

Recognition: `facebook/wav2vec2-xlsr-53-espeak-cv-ft @ 2c73378…` (per each
`recognition.json`), items carry ref/hyp **phone-token lists** (no word
boundaries), kept `frames`, and `hit_max_frames`. PV panel = 94 items × seeds
11/29 (cs/en/hi/it/sw/xh/yo/rw); target panels = 100 items × seed 11.

### Detector definitions (quoted; exploratory phone-level analogues of #351)

`clean_strict`: drop stress tokens `ˈ`,`ˌ`. `clean_loose`: also drop `ː`.
- **ENDREP_STRICT:** ∃k∈3..10: `hyp[-k:] == hyp[-2k:-k] == ref[-k:]` (clean_strict) —
  final phrase read again, exact phone equality.
- **ENDREP_LOOSE4:** ∃k∈{4,5,6}: lev(hyp[-k:], hyp[-2k:-k]) ≤1 **and**
  lev(hyp[-k:], ref[-k:]) ≤1 (clean_loose). A k=3/1-edit variant was tried in
  development and discarded after inspecting hits (recogniser/ref-internal
  near-repeats, e.g. a Yoruba item ending `…badʒade`).
- **EMPTY:** `len(clean_strict(hyp)) == 0`. **CAP:** `hit_max_frames`.
  **SHORT_GEN:** kept `frames ≤ 6` (≤0.48 s at 80 ms/frame).
- **Shortest quartile:** `ref_len ≤ Q1(ref_len)` within set (seeds counted separately).
- **Pacing:** `eff_ratio = gen.effective_speech_s_est / ref.effective_speech_s_est`
  and `total_ratio = gen.total_s / ref.total_s` (`speech_bounds` on gen wav and on
  the manifest reference wav; None if either not found). Stratified by ref_len
  quartile; caps always separated (their total includes the 19.2 s cap run).

### Results

**(i) End-repeat:** ENDREP_STRICT = **0 hits in all 8 sets (1,152 items)**.
ENDREP_LOOSE4 = 1 hit in each of three PV sets — all the *same* item
(`sw__common_voice_sw_30335436`, seeds 11/29/11, all non-caps), whose reference
itself ends `…buŋɡuauwawuŋɡu` (internal near-repeat); hyp `…abuŋɡuaːuŋɡu` is a
plausible recognition of the reference, not a duplicated final phrase. Median
hyp−ref phone-length difference is −3…0 phones per set: no systematic tail
insertion. *Limit:* phone-level recogniser output can merge/normalise a repeated
word; a word-level ASR check (upstream #351's instrument) was not available here.
Within this instrument, end-repeat share of PER is ≈0, so #296/#353-style remedies
have no measured target in these generations.

**(ii) Pacing (non-caps):** PV sets are uniform across checkpoints — eff_ratio
median 0.844 (B3), 0.856 (DE), 0.860 (T3C2), 0.848 (PT) — i.e. generated speech
spans run ~15% shorter than reference spans (fewer/shorter internal pauses or
faster rate; PER is the arbiter of whether that costs anything). No quartile
gradient on PV (Q1 0.86–0.88 → Q4 0.85–0.90). Target panels show a gradient:
short items compress more (B3 FR Q1 0.68 → Q4 0.84; DE Q1 0.72 → Q4 0.89;
T3C2 FR Q1 0.63 → Q4 0.78; PT Q1 0.77 → Q4 0.98). Generated trail (wasted-trail
proxy, energy-based): PV non-caps median **0.98–1.09 s** in all four checkpoints
vs panel-reference trail median 0.60 s; target-panel non-caps 0.54–0.59 s —
**except T3C2 FR500 at 0.11 s** (lead also 0.12 s vs 0.50–0.58 s for B3/DE/PT
target gens): fragment-trained timing (near-zero pad) transfers to FR-panel
generations, but T3C2's PV generations still trail ~1.04 s with 17 caps — the
PV prompt/target regime does not inherit the frag timing.

**(iii) Short-text behaviour:** EMPTY = 0 and SHORT_GEN (≤6 kept frames) = 0 in
every set, including shortest quartiles. Q1 cap rates vs overall: B3 PV 0.16 vs
0.128; DE PV 0.06 vs 0.043; T3C2 PV 0.08 vs 0.090; PT PV 0.06 vs 0.106; target
panels Q1 caps 0 everywhere. No short-text failure class in these panels (their
shortest items still legitimately run ≥24 frames — see #319).

### Caps are silent-tail non-termination (spot-check, n=3+2)

For B3 PV500 capped wavs, last-20% frame levels: two caps (same cs item, both
seeds) sit at −80.8 dBFS median / −80.5 max (digital-silence floor) with
`peak_p99 ≈ −15 dBFS`; caps' eff_ratio (0.79–0.94) matches non-caps while
total_ratio is 3.3–3.9× and gen trail median ≈15–16 s. So a PV cap is typically:
speech completes at normal pace, then the model emits ~15 s of (near-)silence
without EOS crossing `eos > −1` — not endless babble, not a repeated ending.
(`cap_tail_spotcheck.py`, B3 PV500 only, 3 caps + 2 non-caps — spot-check, not a
census; the eff/total/trail medians above cover all caps.)

---

## #319 simulation — min-frames EOS guard replay on eos_traces

### Method (quoted)

Traces are the evaluator's per-frame CFG EOS logits (`eos_traces.jsonl`).
Crossing defined per brief as `eos[i] ≥ −1.0`, `i` 0-based; first_cross = smallest
such `i` or None. The pinned evaluator stops on `eos > −1.0` with countdown 1, so
the crossing frame is the **last** trace element and is not kept — verified
empirically: in all 1,152 traces across the 8 sets, no crossing occurs before the
last index (`crossing_not_at_last = 0` everywhere). Guard replay (trace-only):
suppress crossings at `i < G` for G ∈ {6, 12}; a trace with first_cross ≥ G or
None is unchanged; a trace with first_cross < G has **no later crossing recorded**
(trace truncated at first crossing), so it becomes "no recorded crossing ≥ G" in
replay — a truncation artifact, NOT a prediction it would cap in a real guarded
run (generation would continue with new states past frame G).

### Results

| set | traces | no_crossing (=caps) | first<6 | first<12 | first_cross min | median |
|---|---|---|---|---|---|---|
| B3DONOR25_PV500 | 188 | 24 | 0 | 0 | 24 | 59.5 |
| B3DONOR25_FR500 | 100 | 1 | 0 | 0 | 31 | 124.0 |
| DEACQ_S11_PV500 | 188 | 8 | 0 | 0 | 24 | 62.5 |
| DEACQ_S11_DE500 | 100 | 3 | 0 | 0 | 22 | 123.0 |
| T3C2_S11_PV500 | 188 | 17 | 0 | 0 | 27 | 63.0 |
| T3C2_S11_FR500 | 100 | 0 | 0 | 0 | 25 | 109.5 |
| PTACQ_S11_PV500 | 188 | 20 | 0 | 0 | 26 | 62.5 |
| PTACQ_S11_PT500 | 100 | 1 | 0 | 0 | 82 | 133.0 |

**Verdict:** premature crossings <6 (and <12): **0/1,152**. Original caps remain
caps under either guard in replay (24/1/8/3/17/0/20/1 — unchanged counts, trivially:
their traces contain no crossing at any frame ≥ −1.0, and a guard that only
*delays* stopping cannot create one). The #319 guard therefore addresses **no
measured failure class in these generations** — premature EOS is absent here, and
caps are the opposite class. This agrees with the coordinator's E-C replay
referred to in the brief (that file was not re-read here; NOT VERIFIED against it —
numbers above are this run's own). Where #319 could still matter — single-word
texts (upstream's eval regime), Tamil-style 0–3-frame empties — is outside these
sentence panels: even their shortest legit completions stop at ≥22 frames
(≥1.76 s), so a 6-frame guard would not bind on any observed legitimate stop either.

---

## Cross-cutting reading (bounded by the upstream audit's gates)

- E-A falsifies the *ordering* version of the silent-tail hypothesis ("FR/PT pools
  carry ≫ DE/ES trail, hence caps") and leaves the *absolute* version open
  (~0.5 s word trail everywhere; frag targets at +0.05 s). Per the upstream audit,
  exp-X already bounds light-touch trims; the full-strength E-D continuation remains
  gated behind D1 (E-D1) — this report neither promotes nor demotes E-D1, and adds
  one measured fact for the E-D design if it ever runs: generated wasted trail in
  non-caps is ~0.5–1.0 s with whole-file training vs ~0.1 s frag-trained on FR, so
  a trim intervention has a large measurable wasted-trail effect available even if
  caps do not move.
- E-F removes end-repeat and short-text empties as measured classes in current
  PV/target panels (phone-level instrument), and characterises caps as
  silent-tail non-termination — consistent with the D1 locus (EOS calibration on
  free-running states), inconsistent with "caps = babble/repeat overflow".
- #319 guard: no-op on all 1,152 traces here. Adopting it as a serving guard would
  be a premature-EOS insurance for other regimes, not a caps remedy — and on this
  evidence it would change nothing in PV/target serving.

## NOT VERIFIED

- Coordinator's own E-C numbers (brief says done, night4 receipt): not re-read;
  §#319 is an independent replay with the brief's ≥ −1.0 definition (evaluator
  stops on > −1.0; exact-equality frames would differ — none observed consequential).
- `speech_bounds` calibration on these corpora: energy estimates are uncalibrated
  vs forced alignment/VAD (STIT labels the module Experimental). Word-trail joins
  cross-check the *ordering* (consistent +0.07–0.09 s offset) but alignment ends
  themselves are not human-verified here. DE/R1-scale abstentions (peak−noise <12 dB)
  excluded from energy stats; those files' true trails are word-measured only.
- Whether data_N word alignments for DE/ES/PT are the same aligner/version as FR
  (join coverage is 80/80 by audio path; times were not cross-compared across
  languages). FR pilot-vs-data_N identity was verified exactly.
- Whether R1/R3 dose manifests are strict subsets (sample overlap: FR 6/80 same
  files across seed samples; DE 14/80 — samples drawn independently per corpus).
- ES PV-cap prior: not quoted in STATE sources consulted; ES leg of the
  trail↔caps correlation is therefore untested here.
- Word-level end-repeat (upstream #351 instrument): unavailable; phone-level
  detector may miss repeats the recogniser normalises. Loose-detector hits were
  inspected manually (1 item); strict detector has no hits to inspect.
- Cap-tail spot-check covers 3 caps / 2 non-caps of one set; generalisation to all
  caps rests on the eff/total/trail medians, not listening.
- Pacing `eff_ratio` conflates rate and internal-pause differences; no perceptual
  or PER-weighted pacing claim is made. No CIs computed for E-F rates (counts are
  exact for these fixed panels; inference to other panels/seeds is NOT verified).
- Which `train_cpe_distill.py` copy served the dose runs (upstream audit §8) — not
  re-investigated; E-A measures the *manifest audio files*, which is the training
  target regardless of copy.
- STIT speech_bounds source at pin `8b9631f` was imported from
  `~/upb-runtime/stit/current/src` on each worker (rev-parse verified); the module
  was not diffed against the local mynah-stit checkout.

## Reproduction (exact commands run)

Worker scratch `~/upb-runtime/readout-input-r0r5/night5/prevention/` (dgx unless noted):

```
~/fable-upb-staging/cpu.sh census_ea.py --manifest ~/upb-runtime/exp/s1/fr_dose/R3.jsonl \
  --label FR_R3 --n 80 --seed 20261217 \
  --words-manifest ~/frankenstein-lab/phon/pilot_4l_008/fr_train_aligned.jsonl --out ea_FR_R3.json
# … same pattern: FR_R1; DE_R1/DE_R2 (--words-manifest words_de_dataN.jsonl, out ea_DE_R*_w.json);
#   ES_R1 (words_es_dataN.jsonl); PT_R1 (words_pt_dataN.jsonl); PV --n 200 (no words manifest)
# FR frag donor on dgx2: --manifest ~/upb-runtime/exp/s1/fr_fragdonor/train.jsonl --label FR_fragdonor
~/fable-upb-staging/cpu.sh ef_detectors.py --config config_ef_dgx.json --out ef_dgx.json     # dgx2: config_ef_dgx2.json
~/fable-upb-staging/cpu.sh pacing.py      --config config_ef_dgx.json --out pacing_dgx.json  # dgx2: config_ef_dgx2.json
~/fable-upb-staging/cpu.sh cap_tail_spotcheck.py   # dgx, B3 PV500 spot-check
python3 -m pytest -q reviews/20261217_prevention/test_detectors.py   # local, pure: 5 passed
python3 reviews/20261217_prevention/make_tables.py  # local, from results/*.json → tables.md
```

data_N subsets were extracted on dgx2 (`grep mls_frv|mls_dev|mls_esv|"data/pt/audio"
~/frankenstein-lab/phon/pilot_xhsn/data_N/train_ipa.jsonl`) into the same scratch dir
and copied to dgx via the development machine (direct dgx2→dgx scp refused).

## Files

- `census_ea.py` — E-A sampler/measurer. `ef_detectors.py` — E-F detectors + #319 replay
  (pure functions). `pacing.py` — E-F pacing via speech_bounds. `cap_tail_spotcheck.py` —
  cap-tail frame-level spot-check. `make_tables.py` + `tables.md` — table regeneration
  (incl. bootstrap CIs). `test_detectors.py` — 5 pure tests (all pass; mutation-relevant
  cases: strict repeat detection, loose4 k≥4 floor, clean definitions).
- `config_ef_dgx.json`, `config_ef_dgx2.json` — generation-set inventory.
- `results/` — per-row JSON outputs from both workers (ea_*.json, ef_*.json,
  pacing_*.json) including manifest SHA-256s, STIT path, and per-item rows.
