# M1 fixture + boundary_gaps calibration on real references — report

Date: 2026-12-17. Scope exercised: this directory (`reviews/20261217_m1/`) locally and
worker scratch `dgx:~/night5/m1/` only. No GPU job, no queue entry, no deployed worker
tree modified. All worker Python ran via `~/fable-upb-staging/cpu.sh`.
`boundary_gaps.py` used at the fixed Neon-#4 revision, sha256
`e2779e1f7a550da9ee85974f17abb21d795295a07c1bdc12009b09d3f81a3ec9` (local == worker copy
in `~/night5/m1/work/`, verified by checksum before use), STIT pin `8b9631f`, recogniser
snapshot `wav2vec2-xlsr-53-espeak-cv-ft 2c733782…`.

**No human labels were collected in this session and none are fabricated anywhere below.**
The fixture awaits the owner (`README.md` is the protocol). Machine-derived classes are
labelled `PROVISIONAL` throughout.

## Deliverable 1 — 24-item labelling fixture

Built by `build_fixture.py` from existing generation artifacts only (no new generation).
Selection strata are **provisional machine-metadata classes**, fixed in the script before
any listening, seed 11 throughout:

| stratum (provisional) | n | rule |
|---|---|---|
| `b3_cap` | 6 | B3@500 PV500 seed-11 `hit_max_frames` records (9 exist), PER-sorted positions [0,2,4,5,7,8] |
| `b3_late_stop_provisional` | 4 | B3 seed-11 non-cap, proxy trailing ≥ 3.0 s and PER ≤ 0.20 |
| `b3_normal_provisional` | 6 | B3 seed-11 non-cap, proxy trailing ≤ 1.0 s, PER ≤ 0.25, duration ratio ∈ [0.75, 1.25]; systematic duration-stratified picks |
| `fr_cap` | 2 | ANCHORXL2K FR500 seed-11 caps, PER-sorted positions [0,2] of 3 |
| `fr_late_stop` | 1 | FR non-cap, trailing ≥ 2.0 s, PER ≤ 0.15, maximum trailing |
| `fr_normal` | 1 | FR non-cap, trailing ≤ 0.5 s, PER ≤ 0.15, median duration |
| `synthetic_truncated_50` | 2 | Real FR reference (mls_frv + data_N words[]), first 50% of samples kept; cut inside speech, ≥3 words each side |
| `synthetic_wrong_final` | 2 | First 80% of FR reference A + last 20% of B, same speaker (eval-manifest speaker), splice points inside speech; written with soundfile, labelled synthetic in the manifest key |

IDs `M1-01…M1-24` were assigned after a seeded shuffle (seed 20261217), so the sheet order
carries no stratum information. Wavs (24 × ~13 MB total) live only on the worker,
`dgx:~/night5/m1/fixture_wav/M1-NN.wav` (copies of the generation wavs — sha256 recorded in
the manifest; synthetics newly written there). Audio is not committed to this public repo.

Durations span 2.56–19.20 s. The eight caps are all 19.2 s by construction (240-frame cap);
they are stratified instead by target duration (2.9–13.8 s) and recogniser PER (0.067–0.576).
Languages: fr 8, it 4, sw 3, cs 2, en 2, xh 2, yo 2, rw 1.

| ID | stratum (prov.) | lang | dur s | frames | cap | PER prov. | speech-bounds end prov. | forced last-word end prov. |
|---|---|---|---|---|---|---|---|---|
| M1-01 | synthetic_wrong_final | fr | 11.62 | — | no | — | 11.30 | not run (synthetic) |
| M1-02 | b3_late_stop_provisional | it | 10.56 | 132 | no | 0.112 | 6.64 | abstained (phone collapse) |
| M1-03 | synthetic_truncated_50 | fr | 6.48 | — | no | — | 6.42 | not run (synthetic) |
| M1-04 | b3_cap | cs | 19.20 | 240 | **yes** | 0.306 | 3.02 | 2.88 |
| M1-05 | fr_cap | fr | 19.20 | 240 | **yes** | 0.313 | 9.66 | 9.52 |
| M1-06 | b3_normal_provisional | sw | 3.92 | 49 | no | 0.167 | 3.00 | 2.92 |
| M1-07 | synthetic_wrong_final | fr | 12.58 | — | no | — | 12.40 | not run (synthetic) |
| M1-08 | b3_cap | yo | 19.20 | 240 | **yes** | 0.560 | 2.28 | abstained (phone collapse) |
| M1-09 | b3_late_stop_provisional | cs | 6.32 | 79 | no | 0.171 | 2.44 | 2.28 |
| M1-10 | b3_late_stop_provisional | en | 6.64 | 83 | no | 0.172 | 3.56 | 3.46 |
| M1-11 | b3_normal_provisional | it | 8.80 | 110 | no | 0.219 | 8.80 | abstained (phone collapse) |
| M1-12 | b3_normal_provisional | it | 10.64 | 133 | no | 0.156 | 10.28 | 10.22 |
| M1-13 | b3_cap | sw | 19.20 | 240 | **yes** | 0.067 | 4.66 | 4.52 |
| M1-14 | fr_cap | fr | 19.20 | 240 | **yes** | 0.067 | 9.94 | 9.90 |
| M1-15 | b3_normal_provisional | it | 9.68 | 121 | no | 0.188 | 9.00 | 8.90 |
| M1-16 | fr_normal | fr | 9.92 | 124 | no | 0.130 | 9.44 | 9.42 |
| M1-17 | b3_cap | yo | 19.20 | 240 | **yes** | 0.576 | 4.00 | abstained (phone collapse) |
| M1-18 | synthetic_truncated_50 | fr | 5.94 | — | no | — | 5.94 | not run (synthetic) |
| M1-19 | b3_late_stop_provisional | xh | 10.64 | 133 | no | 0.200 | 3.54 | abstained (unmapped phones) |
| M1-20 | b3_cap | rw | 19.20 | 240 | **yes** | 0.278 | 3.84 | 3.22 |
| M1-21 | b3_normal_provisional | xh | 4.96 | 62 | no | 0.106 | 3.98 | abstained (unmapped phones) |
| M1-22 | b3_normal_provisional | en | 2.56 | 32 | no | 0.071 | 1.78 | 1.80 |
| M1-23 | fr_late_stop | fr | 14.00 | 175 | no | 0.144 | 10.64 | 10.72 |
| M1-24 | b3_cap | sw | 19.20 | 240 | **yes** | 0.296 | 2.16 | 2.06 |

Machine facts that motivate the human pass (not human classes): every cap's proxy
speech span ends 9.3–17.0 s before the file ends, and the 4 provisional late-stops
3.1–7.1 s before. Whether those tails are silence, babble or repetition is exactly
what energy cannot tell — that is the fixture's purpose. Forced last-word ends, where
measured, sit within ~0.1–0.6 s of the proxy speech end. Forced alignment abstained
on 6/20 generations (phone mapping: `sː`/`kp`/`ɡb` collapses; xhosa click symbols
unmapped in this recogniser snapshot) — recogniser span is unavailable for those,
PER (greedy preserve recogniser, no times in that file) is recorded instead.
Synthetics were not force-aligned: the requested IPA does not describe their audio,
so a forced span would be meaningless. Synthetic detail (coordinator key only):
M1-03 = `fr__14_394_000017` cut at 6.48 s; M1-18 = `fr__12541_10527_000046` cut at
5.94 s; M1-01 = `fr__10827_11650_000002` (80% = 9.064 s) + tail of
`fr__10827_11650_000010`; M1-07 = `fr__10082_9061_000007` (80% = 10.208 s) + tail of
`fr__10082_9061_000061`; splice partners share the eval-manifest speaker.

`labelling_sheet.csv` (owner-facing) contains item, wav file, duration, language,
requested IPA, `PROVISIONAL_` machine columns, and **blank** `human_speech_end_s`,
`human_class` ∈ {complete, premature_cut, late_stop_silent_tail, babble_tail,
repetition}, `human_pause_positions_s`, `human_notes`. No stratum/synthetic
information is in the sheet. `fixture_manifest.csv` is the coordinator key with full
provenance, original worker paths (`~/…`), fixture sha256s and all provisional columns.

## Deliverable 2 — boundary_gaps calibration on human references

Design (`run_calibration.py`, fixed before the forced runs): 30 real references —
all 12 EN PV500 target references (source-joined to G1 data_N `words[]` exactly as in
the M2 smoke; join re-asserted word-for-word, 12/12) and 18 FR eval references
(mls_frv full recordings; data_N transcript+words == eval IPA for 100/100 rows,
eligibility duration ≥ 4 s and ≥ 5 words, duration-stratified systematic picks).
On the same 30 wavs: `reference` (words[] gaps), `generate --mode forced` (CTC
Viterbi), `generate --mode proxy` (energy). Analysis by `analyse_calibration.py`;
evidence in `calibration_summary.json`, `paired_gaps.csv` (608 paired gaps),
`calibration_tables.md`. Coverage: reference 30/30 measured; forced 30/30 measured,
coverage 1.0 on every item; proxy 29/30 (1 `speech_not_found`, see below).
Forced `verify` verdicts on real speech: 27 complete / 3 missing (recorded, not gated —
the gate is uncalibrated at the pin).

### Bias: forced CTC gap − data_N words gap (same gap index, word strings matched)

| set | n gaps | mean | median | sd | range |
|---|---|---|---|---|---|
| EN | 136 | **−0.009 s** | 0.000 s | 0.036 s | [−0.14, +0.08] |
| FR | 472 | **+0.017 s** | +0.020 s | 0.075 s | [−1.001, +0.640] |
| FR excl. 1 outlier item* | 465 | +0.018 s | +0.020 s | 0.044 s | — |

*`fr__13634_14327_000183` contributes 4 of the 5 FR gaps with |bias| > 0.20 s
(early words shifted ~1 s; coverage still 1.0 — coverage does not certify alignment).
Word-duration bias: EN mean +0.010 s (sd 0.041, n=148); FR mean −0.019 s (sd 0.126,
outlier-inflated). Margins within ±20 ms / ±50 ms: EN 76/136 and 118/136 gaps;
FR 257/472 and 354/472.

**The opposite-sign bias Neon #4 warned about does not appear in the mean gap bias on
real speech.** A large effect was the prior expectation (data_N aligner word-end bias
documented at +0.4…0.5 s on Common Voice vs CTC frame-span compression would make
forced − words large and positive). Measured means are −9 ms (EN) and +17 ms (FR).
Hypotheses (unverified here): the documented word-end bias may shift starts and ends
together (cancelling inside gaps), or may not hold for these MLS/CV words[] rows, or
CTC spans on real speech are far less compressed than on generations. What *is*
shared and unmeasured: any bias of *both* instruments against human-perceived pauses.

### B-class confusion (rows = words[] class, cols = forced class)

EN (n=136), raw agreement 99/136 = 72.8%:

| words\forced | B0 | B1 | B2 |
|---|---|---|---|
| B0 | 79 | 16 | 0 |
| B1 | 20 | 17 | 1 |
| B2 | 0 | 0 | 3 |

FR (n=472), raw agreement 340/472 = 72.0%; after per-language mean-offset correction
(−0.017 s on FR forced gaps) 352/472 = 74.6%; EN correction changes nothing (72.8%):

| words\forced | B0 | B1 | B2 |
|---|---|---|---|
| B0 | 138 | 87 | 2 |
| B1 | 34 | 139 | 7 |
| B2 | 1 | 1 | 63 |

Errors are overwhelmingly B0↔B1 edge flips. Excluding words-gaps within ±0.05 s of an
edge (0.10/0.30 s): EN agreement 37/39 = 94.9%, FR 122/137 = 89.1% (at ±0.02 s: EN
80.7%, FR 72.1% — FR gaps cluster near 0.10 s). B2 against words[]: EN recall 3/3,
precision 3/4; FR recall 63/65 (96.9%), precision 63/72 (87.5%).

### Proxy mode on the same wavs

Proxy internal-gap totals are systematically smaller than reference totals
(proxy/ref ratio: EN mean 0.594 / median 0.417; FR mean 0.509 / median 0.475) — the
energy threshold registers only deep silences, missing most B1-range gaps. Failures:
`en__5195154847000689073` abstained `speech_not_found`; `en__16971641335479052495`
(quiet clip, peak −35.8 dBFS, dynamic range 12.7 dB) yielded a collapsed 0.4 s speech
span against a 4.8 s reference span. Proxy remains a bound on internal silence, not
a gap measurer.

## Verdict

**Is forced-mode gap measurement usable with per-language offset correction?**
On real EN/FR speech: the continuous forced gap needs **no offset correction** against
data_N words[] (means −0.009/+0.017 s; correcting gains ≤ 2.6 points of B-class
agreement and cannot fix edge flips, which are variance, not bias). Forced gaps are
usable as a continuous measurement comparable to words[] gaps, and the B2 class
(≥ 0.30 s) is usable now (recall ≥ 97%, precision ≥ 87% vs words[] in both languages).
The B0/B1 edge at 0.10 s is **not** reliable (72% agreement; flips concentrated within
±50 ms of the edge) — report continuous gaps, treat B0/B1 as provisional. Two caveats
bound this verdict: (1) words[] is another machine aligner, not human ground truth —
agreement with it does not calibrate against perceived pauses; (2) one FR item in 18
misaligned early words despite coverage 1.0, so item-level sanity checks remain needed.

**What the M1 human labels need to set** (estimands, in `README.md` protocol terms):
1. B0/B1 edge *on the forced scale*: perceived-pause positions vs forced gaps →
   the smallest forced gap humans reliably hear as a pause (the current 0.10 s edge
   is the prime suspect; expect the human edge, if any, above it).
2. B2 edge validation: human-noticed major pauses vs forced gaps near 0.30 s.
3. End-of-speech offset per instrument/language: `human_speech_end_s` − forced
   last-word end and − speech-bounds end, separately for caps/late-stops/normals.
4. Tail threshold: `duration − human_speech_end_s` separating `complete` from
   `late_stop_silent_tail`; and the babble/repetition rows bound where any energy
   rule must fail by construction.
5. Synthetic controls: whether truncated/wrong-final items are caught by ears while
   machine spans look normal (wrong-final proxy spans cover the full file).

## NOT verified

- **No human labels yet** — the fixture awaits the owner; every class-like column in
  this package is a provisional selection stratum, not a finding. No listening was
  done by this session (splice/cut points were verified against data_N words[] and
  the written wavs re-read for duration/sha256, not auditioned for clicks/artefacts).
- Calibration is against data_N words[] only, on a small subset (EN 12 items/136 gaps,
  FR 18/472), two languages, one recogniser snapshot. words[] vs human perception is
  unmeasured; EN items are PV target fragments (gap comparison is clock-offset
  invariant, absolute times are not compared).
- Forced mode on generations of other languages abstains on phone mapping (6/20 in
  the fixture); per-language recogniser calibration for those cells is untouched.
- Proxy thresholds are the pin defaults, uncalibrated on labelled pauses.
- `boundary_gaps.py` remains Experimental pending independent review
  (`docs/REVIEW_POLICY.md`); nothing here is authoritative for promotion.

## Reproduction (worker dgx, CPU via cpu.sh; no tree modified)

```bash
# local repo -> worker scratch (sha256 e2779e1f… verified both sides)
scp experiments/prosody/boundary_gaps.py dgx:~/night5/m1/work/boundary_gaps.py
scp reviews/20261217_m1/{build_fixture,merge_fixture_labels,run_calibration,analyse_calibration}.py dgx:~/night5/m1/scripts/

ssh dgx
~/fable-upb-staging/cpu.sh ~/night5/m1/scripts/build_fixture.py          # fixture + synthetics (soundfile)
~/fable-upb-staging/cpu.sh ~/night5/m1/work/boundary_gaps.py generate ~/night5/m1/work/fixture_all_manifest.jsonl --out ~/night5/m1/work/fixture_proxy.json --mode proxy --stit-src ~/upb-runtime/stit/8b9631f/src
~/fable-upb-staging/cpu.sh ~/night5/m1/work/boundary_gaps.py generate ~/night5/m1/work/fixture_gen_manifest.jsonl --out ~/night5/m1/work/fixture_forced.json --mode forced --model-dir ~/upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398 --stit-src ~/upb-runtime/stit/8b9631f/src --threads 3
~/fable-upb-staging/cpu.sh ~/night5/m1/scripts/merge_fixture_labels.py --key ~/night5/m1/work/fixture_key.json --proxy ~/night5/m1/work/fixture_proxy.json --forced ~/night5/m1/work/fixture_forced.json --outdir ~/night5/m1/work
~/fable-upb-staging/cpu.sh ~/night5/m1/scripts/run_calibration.py        # reference + forced + proxy on 30 refs
~/fable-upb-staging/cpu.sh ~/night5/m1/scripts/analyse_calibration.py --en-ref ~/night5/m1/work/cal_en_reference.json --fr-ref ~/night5/m1/work/cal_fr_reference.json --forced ~/night5/m1/work/cal_forced.json --proxy ~/night5/m1/work/cal_proxy.json --outdir ~/night5/m1/work
```

Pool proxy JSONs (`b3_s11_proxy.json`, `fr_s11_proxy.json` in `~/night5/m1/work/`) are
recomputed by `build_fixture.py` if absent. Worker artefacts retained in
`dgx:~/night5/m1/{fixture_wav,work,scripts}/`; this directory holds the report, CSVs,
protocol, calibration evidence (`calibration_summary.json`, `calibration_tables.md`,
`paired_gaps.csv`) and the four scripts.
