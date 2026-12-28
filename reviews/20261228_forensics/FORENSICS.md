# EOS forensics — ending-failure taxonomy over the 2026-12-27 listening packs

Date: 2026-12-28 · Status: **PROVISIONAL** (single-author analysis, no
independent review yet, **no human listening by this analysis** — every
statement below rests on energy measurements and manifest recogniser
fields). · Companion data: `taxonomy.json` (per-row records, aggregates,
simulation tables). · Reproduce: `python3 reviews/20261228_forensics/analyze_forensics.py`
then `python3 -m pytest -q reviews/20261228_forensics/test_mitigation.py`.

## Headline findings

1. **The dominant ending defect in the 96-row pack is excess terminal
   silence, not early stopping.** 19/96 rows (19.8%) are
   `complete_excess_terminal_silence`; **zero** rows meet the stated
   evidence rules for `premature_stop_suspected` or
   `terminal_omission_suspected`, and **zero** hit the 375-frame cap.
2. One row is a non-termination/babble pattern
   (`fr__fr__4336_3731_000004`: 348 frames, 17.5 s internal silence, then a
   late speech burst ending the file) and one is near-silent/unmeasurable
   (`xh__xh__17187310523024845453_altB`, the pack's only `challenge` row).
   One French row is `internal_omission_suspected` on weak (uncalibrated)
   evidence.
3. Several of the worst trailing-silence rows are **invisible to a
   relative-to-loudest-frame VAD**: their tails carry low-level energy
   above the −35 dB-relative threshold right up to the file end, while a
   noise-adaptive bound places the speech end seconds earlier (e.g.
   `sw__sw__10465326598446755077`: trail 7.12 s noise-adaptive vs 0.12 s
   at −35 dB-relative). Any serving-side trim must be noise-adaptive.
4. Offline simulation on the same waveforms: an oracle stop at the
   noise-adaptive speech end would save 85.18 s over the 96 rows
   (54.0 s on the 19 excess rows). A causal gate with a 0.64 s hangover
   and no linguistic signal saves 44.27 s on the excess subset but
   false-cuts 6 rows; adding a (proxy) completion signal reduces false
   cuts to 2 at a proxy-limited saving. The analytic bound for a gate
   with true token-progress completion is 41.86 s on the excess subset
   at the same hangover. Details and caveats in §6.

## 1. Sources, dedup, integrity

| pack (~/Downloads) | manifest rows | role in this analysis |
|---|---|---|
| `UPB_listening_2026` | 96 | **primary** (`UPB_listening_20261227`) |
| `UPB_listening_20261227_preview2` | 78 | subset: 0 new ids, raw sha identical |
| `UPB_diagnostics_internal_20261227` | 12 | 10 duplicates + 2 unique rows |

Dedup (computed in `analyze_forensics.py`, recorded in `taxonomy.json`):
preview2 contributes **no new generated row** (78/78 ids already in the
main pack, raw-copy sha256 identical for all 78). The diagnostics pack
adds exactly two unique ids (`it__it__13092_11418_000025_pvHi`,
`..._pvLo`); headline counts use the 96-row main pack, union counts
(n=98) are reported alongside. The pv rows' wav files are distinct
(own raw sha256) but their manifest ASR transcript, recognised IPA,
PER and frame count are **identical to the main Italian row** —
inherited scores, verified by direct comparison; their taxonomy below
rests on their own waveforms.

Audio measured read-only: raw generated/reference copies (the `norm__`
copies are gain-only playback copies). Integrity check after the run:
all 108 generated raw files (96 main + 12 diagnostics manifest entries)
hash to their manifest sha256 (108 ok, 0 mismatch). No raw audio file
was modified.

Generation config for all rows (manifest identity): D3b@3000 checkpoint,
cfg 2.0, temperature 0.3, seed 11, `eos_threshold=-1.0`,
`eos_countdown=1`, `max_frames=375`, 1 step. Codec frame = 80 ms
(manifest `frames` × 0.08 s = wav duration).

## 2. Instruments and calibration limits

**Waveform (primary): STIT `speech_bounds`** (`measure`, 20 ms frames,
threshold `max(p10 noise + 10 dB, p99 peak − 45 dB)`, speech runs ≥2
frames). Trailing silence `trail_sb`, speech span and lead all come
from this noise-adaptive energy estimate. Provenance: the installed
`stit.audio` package file is sha256-identical to the mynah-stit
checkout; `speech_bounds.py` was loaded by file path from
`~/source/personal/mynah-stit/src/stit/` and is byte-identical to UPB
pin `8b9631f` (sha256 recorded in `taxonomy.json`). The installed
package lacks the `speech_bounds` module, hence the file-path load.

Cross-checks against the packs' own QC: preview2's QC trails (produced
with STIT speech_bounds) match the recomputed values **exactly**
(n=78, median/p90/max |Δ| = 0`). The main pack's fallback QC trails
(`internal_fallback_*_NOT_STIT`) agree to median 0.04 s / p90 0.16 s,
max 1.48 s (`en__14488108519968749412_altA`: fallback 0 s vs sb 1.48 s).
Exact agreement with preview2 proves reproducibility of the
instrument, **not** validity: STIT itself labels these energy
estimates unvalidated until checked against recogniser/alignment
bounds on the target audio, and no listening check was done here.

**Secondary waveform:** STIT `stit.audio` profiles at −35 dB and
−50 dB relative to the loudest 20 ms frame (pause threshold 0.3 s):
`trail35/trail50`, internal pause counts/maxima, last-60 ms level.

**Content (descriptive, validity respected):** manifest
`gallery27_scores` (CER/WER of ASR transcript vs target; PER of
recognised IPA vs used IPA) plus a fuzzy token alignment of
`asr_transcript` against the target text implemented in
`analyze_forensics.py` (normalisation strips Arabic diacritics and
unifies alef/ya/teh forms, strips Latin accents; exact matching then
greedy fuzzy rescue at ratio ≥0.72). Validity by language, as recorded
in the manifest:

| languages | PER floor | ASR validity | consequence |
|---|---|---|---|
| en, es, it, sw, xh | VALID ≤0.40 | uncalibrated / absent* | PER usable as weak evidence |
| ar | NOT_VALIDATED (no floor) | uncalibrated | descriptive only |
| cs, de, fr, hi, pt, yo | INVALID >0.40 | uncalibrated / absent* | descriptive only |

\* sw/xh/yo have **no ASR transcript at all** (null; CER/WER null);
only the IPA recogniser ran. Arabic CER is additionally inflated by
diacritised targets vs undiacritised ASR output, and one Hindi row's
ASR transcript is in Arabic script against a Devanagari target
(script mismatch → ASR-text channel abstains for that row). Because
the panel ASR is uncalibrated everywhere, no completeness claim below
is stronger than `completeness=medium`, and omission categories are
named `*_suspected` with their evidence printed per row.

## 3. Taxonomy rules (one primary category per row)

Precedence: `frame_cap` > `unmeasurable` > `repetition_babble_suspected`
> omission family > `complete_excess_terminal_silence` >
`complete_natural`. **Shorter-than-reference duration alone never
classifies as premature stop** — a unit test pins this
(short+complete-content rows stay `complete_natural`). Secondary flags
(moderate trail, abrupt loud ending, quiet-tail extent, long lead,
near-cap, ≥1 s internal pause, 1-token suffix missing, fast speech)
are recorded per row in `taxonomy.json` without changing the primary.

- **frame_cap** — manifest `hit_max_frames` true, or `frames ≥ 375`.
- **unmeasurable** — generated audio missing/undecodable, or
  speech_bounds finds no speech, or near-silent output
  (RMS ≤ −55 dBFS and p99 peak ≤ −55 dBFS). Reason always recorded.
  Uncalibrated ASR alone does **not** make a row unmeasurable; it
  lowers `completeness` confidence instead (otherwise 54 rows would
  vanish into abstention and hide waveform-decidable defects).
- **repetition_babble_suspected** — (R1) repetition evidence
  (recognised-IPA trigram-repeat share ≥0.35 or immediate-repeat
  fraction ≥0.35 over ≥30 phones, or ASR same-token run ≥4) **and**
  duration excess (span ratio ≥1.35); or (R2) non-termination burst:
  span ratio ≥1.8, an internal pause ≥5 s with speech resuming after
  it, no ASR transcript, ending in the resumed burst.
- **premature_stop_suspected** — usable ASR text with fuzzy recall
  ≤0.55, suffix missing ≥ max(2, 35% of target tokens), no excess
  trail; or (PER-only languages) valid-floor PER ≥0.60 with recognised
  IPA length ≤0.6× sibling median (same target), no excess trail.
- **terminal_omission_suspected** — usable ASR text, recall >0.55,
  suffix missing ≥2 tokens and ≥15% of target, last token unmatched;
  or the weak PER-only analogue (PER ≥0.45, length ≤0.75× sibling).
- **internal_omission_suspected** — usable ASR text, final token
  matched, recall ≥0.55, a strictly-internal missing run of ≥3 tokens
  (≥2 substantive, normalised length ≥4) covering ≥18% of target.
- **complete_excess_terminal_silence** — `trail_sb ≥ 1.0 s` **and**
  ≥0.75 s above the reference row's own `trail_sb` (references
  themselves trail: median 0.44 s, 15/96 ≥1.0 s), with no
  omission/babble evidence above. The `complete_` prefix is earned:
  this category requires the completeness channels not to contradict.
- **complete_natural** — none of the above. Confidence recorded:
  waveform = high when speech_bounds found speech; completeness =
  medium (usable descriptive signal consistent) / low (only weak or
  invalid-floor signal) / none (no usable content instrument, e.g.
  most Yoruba rows).

## 4. Results (primary 96 rows)

Overall: `complete_natural` 74 (77.1%) · `complete_excess_terminal_silence`
19 (19.8%) · `unmeasurable` 1 (1.0%) · `repetition_babble_suspected` 1
(1.0%) · `internal_omission_suspected` 1 (1.0%) · `frame_cap` 0 ·
`premature_stop_suspected` 0 · `terminal_omission_suspected` 0.
Union (n=98, +pvHi/pvLo both `complete_natural`): 76 natural (77.6%),
19 excess (19.4%), 1 each unmeasurable/babble/internal (1.0% each).

Per language (excess = complete_excess_terminal_silence):

| lang | n | excess | natural | other |
|---|---|---|---|---|
| ar | 10 | 0 | 10 | — |
| cs | 7 | 2 (29%) | 5 | — |
| de | 10 | 1 (10%) | 9 | — |
| en | 10 | 5 (50%) | 5 | — |
| es | 10 | 0 | 10 | — |
| fr | 7 | 0 | 5 | 1 babble, 1 internal-suspected |
| hi | 7 | 2 (29%) | 5 | — |
| it | 10 | 0 | 10 | — |
| pt | 7 | 0 | 7 | — |
| sw | 6 | 3 (50%) | 3 | — |
| xh | 6 | 3 (50%) | 2 | 1 unmeasurable |
| yo | 6 | 3 (50%) | 3 | — |

Completeness confidence over the 96: medium 71, low 17, none 8
(the 8 `none` are valid-floor-less/no-ASR rows, mostly Yoruba — their
waveform categories are still decidable, their completeness is not).
Of the 74 `complete_natural`: medium 56, low 14, none 4. Read
`complete_natural` as "no defect evidence on available instruments",
not as proven correctness — for 18 of those rows no calibrated
completeness instrument exists at all.

Trail sensitivity (primary 96, speech_found rows): `trail_sb ≥0.6 s`:
40 rows · `≥1.0 s`: 24 · `≥1.5 s`: 16 · `≥2.0 s`: 10. The taxonomy's
relative test (≥1.0 s and ≥0.75 s over the reference trail) keeps 19
of the 24; e.g. `en__16077908688652590034` (trail 1.32 s) is *not*
excess because its reference trails 1.41 s.

Worst excess rows (`trail_sb` / reference trail / −35 dB-relative trail):

- `yo__6252776663411204497` 7.36 / 1.60 / 7.36 s (124 frames, ratio 2.40)
- `sw__10465326598446755077` 7.12 / 1.76 / **0.12 s** (124 f, ratio 1.79)
- `yo__6899910777735889499` 6.10 / 1.66 / 6.10 s (124 f, ratio 1.53)
- `sw__12655470845427625896` 5.08 / 1.44 / 5.08 s (132 f, ratio 1.32)
- `en__14488108519968749412_altB` 3.06 / 0.47 / 3.10 s (83 f, ratio 1.71)

The bold pattern repeats: `xh__18219098576176019126` (2.62 vs 0.0),
`hi__17453553043152000948` (2.40 vs 0.02), `de__1724_2130_000018_altB`
(1.78 vs 0.08), `en__14488108519968749412_altA` (1.48 vs 0.0),
`hi__4858654602405687384` (1.36 vs 0.02). These are quiet files whose
tails sit above a loudest-relative threshold (which sinks with the
file's low peak) but below noise+10 dB. A relative-VAD trim leaves
them essentially untrimmed (see §6).

Notable non-excess rows:

- **`fr__fr__4336_3731_000004`** (babble R2): 348/375 frames, speech
  segments ≈0–8.5 s, then 17.52 s of internal silence, then a 1.78 s
  burst (26.06–27.84 s) ending loud (last-60 ms −25 dB rel.). ASR
  produced no transcript over the 27.84 s file; recognised IPA
  (80 phones, no repetition signature, trigram-repeat share 0.013)
  starts with the target's opening. Not a frame cap (348 < 375,
  `hit_max_frames=false`) — EOS fired, but only after the burst.
  Whether the burst is a repeated tail, continuation babble, or the
  target's ending spoken very late cannot be decided without
  time-aligned recognition or listening.
- **`xh__xh__17187310523024845453_altB`** (unmeasurable): RMS
  −67.13 dBFS, p99 peak −60.68 dBFS; pack QC FAIL
  `silent_or_near_silent`, the pack's sole `challenge` disposition.
  PER 0.85 on 11 recognised phones is uninterpretable at this level.
- **`fr__fr__4336_3731_000004_altB`** (internal-omission suspected,
  completeness=low): fuzzy ASR recall 0.72, strictly-internal missing
  run of 5 tokens (2 substantive) mid-sentence, final token matched,
  CER 0.13. The ASR text (`...au moins d'instant con rane par n
  elphant`) suggests garbled-vs-missing ambiguity on short words;
  treat as a listening-check candidate, not a finding.
- **Fast-but-complete counterexamples** (why duration alone was
  barred): `sw__10465326598446755077_altA` duration ratio 0.49 yet
  PER 0.069 (valid floor) over the full phone sequence;
  `de__1033_3957_000026` ratio 0.57 with CER 0.04 and 15/16 tokens
  fuzzy-matched. Both `complete_natural` (fast-speech flag only).
- **Arabic lead**: all 10 ar rows lead with 0.64–0.94 s of silence
  before speech (secondary flag on 10/10) — systematic, not an EOS
  defect, but it inflates total duration and depresses span ratios
  (0.36–1.14). No category covers leading silence; recorded here and
  per-row.

## 5. Internal pause profile

Pauses ≥0.3 s inside the speech span (speech_bounds mask): outside
the French outlier (max gap 17.52 s), the largest internal gap in the
pack is 0.92 s (`fr__5232_2432_000076_altB`), then 0.74 s; the median
row has no ≥0.3 s internal pause at all (per-row counts/totals in
`taxonomy.json`: `internal_pauses_sb`, `sb_internal_pause_total_s`).
This matters for §6: a serving hangover must exceed ordinary
inter-phrase pauses (observed maxima ≤0.92 s outside the outlier) to
avoid mid-utterance cuts — but a hangover above ~1 s also surrenders
much of the recoverable tail. The simulated hangovers
0.32 / 0.64 / 1.28 s bracket that trade-off.

## 6. Mitigation baseline: causal terminal-silence gate

Implemented and unit-tested in `mitigation.py` (stdlib only, operates
on 20 ms frame levels in dBFS — no audio IO, no model). Design:

- **Causal noise-adaptive activity.** A frame is speech-active when
  its level exceeds `max(noise_est + 10 dB, peak_est − 45 dB)`, where
  `noise_est` follows past frames only (fast-down / slow-up minima
  tracking) and `peak_est` is the loudest frame *so far*. This mirrors
  speech_bounds' noise-relative threshold without its global
  percentiles — the property §4 shows matters on quiet files.
- **Hangover.** STOP may fire only after `hangover_s` (default 0.64 s)
  without an active frame, and only once at least `min_speech_s`
  (0.3 s) of speech has been seen.
- **Linguistic completion evidence (required for the soft stop).**
  The caller supplies `completion ∈ [0,1]` per frame derived from
  decoder state (target tokens remaining and/or EOS-head evidence in
  a real stack). The soft stop fires only when
  `completion ≥ completion_min` (default 0.5). A hard backstop at
  `hard_hangover_s` (3.0 s) fires regardless, flagged `forced`, so a
  missing completion signal cannot hang serving.
- The gate **only terminates**; it never extends generation and never
  acts before speech activity ceases. Leading silence (ar rows) is
  out of its scope.

### Offline simulation on the measured rows

Same-waveform simulation (`analyze_forensics.py`, per-row stops in
`taxonomy.json`): gate variants at hangovers 0.32/0.64/1.28 s ×
completion ∈ {none (=1 always, pure energy), progress85 proxy
(completion=1 once the causal emitted speech span reaches 85% of the
reference span — a simulation-only stand-in for token progress; it
conflates speaking rate with progress and so *understates* a true
token-based signal)}. Baselines: `eos_head` = actual generated length
(saved 0 by construction; the excess tails above are what the EOS
head failed to prevent — no per-frame EOS traces exist in these packs,
so the EOS head as a *signal* could not be simulated); `naive_trim`
= offline last frame within −35/−50 dB of the global loudest frame
(non-causal); `oracle_sb` = speech_bounds speech end (offline,
global percentiles). A *false cut* = stop >0.1 s before `oracle_sb`
end. Seconds saved are codec-audio seconds (÷0.08 for frames).

| method | saved, 96 rows | saved, 19 excess | false cuts |
|---|---|---|---|
| eos_head (actual) | 0 s | 0 s | 0 |
| naive trim −50 dB-rel | 21.14 s | 9.22 s | 0 |
| naive trim −35 dB-rel | 59.34 s | 34.96 s | 3 |
| oracle_sb | 85.18 s | 54.02 s | 0 (def.) |
| gate h0.64, no completion | 95.45 s | 44.27 s | 6 |
| gate h0.64, progress85 proxy | 52.19 s | 28.17 s | 2 |
| gate h1.28, no completion | 49.78 s | 30.90 s | 1 |
| gate h0.32, no completion | 242.51 s | 58.42 s | 38 |
| ideal token-progress bound, h0.64* | 47.32 s | 41.86 s | ~0 by constr. |

\* Analytic bound, not simulated: stop at `sb_end + hangover`
(`saved = Σ max(0, trail_sb − hangover)`), i.e. perfect causal
activity detection plus completion true exactly at speech end. It is
the ceiling for *this* gate shape at that hangover, and the honest
target a token-progress signal should be judged against — not the
proxy numbers. (At h=0.32 the bound is 60.92 s overall / 47.94 s
excess; at h=1.28, 30.90 / 30.12 s.)

Reading the table:

- **Saved beyond oracle = speech lost, not efficiency.**
  `gate h0.64 none` "saves" 95.45 s overall because its 6 false cuts
  truncate real speech; on the excess subset it saves 44.27 s of the
  54.02 s oracle. `h0.32 none` (242.51 s, 38 false cuts) is unsafe at
  any hangover that short — ordinary internal pauses (up to 0.92 s)
  trip it constantly.
- **Completion evidence works, where the proxy reaches it.** At
  h=0.64 the proxy removes 4 of 6 false cuts
  (`de__2946_2086_000078_altB`, `fr__1127_1745_000010`,
  `it__8828_7877_000179_altA`, `xh__18219098576176019126`). The 2
  survivors: `fr__4336_3731_000004` (fires inside the 17.5 s pause —
  counted false vs the speech_bounds oracle because a burst follows,
  but if that burst is babble the cut is the *desired* serving
  behaviour; unresolved without listening) and
  `fr__5232_2432_000076_altB` (a ≥0.64 s pause after the proxy's
  completion point, speech resumes after — a genuine risk case: this
  row speaks 31% longer than its reference, so span-based completion
  saturates early).
- **Naive relative trims are the worst of both worlds on this pack.**
  −50 dB-rel never false-cuts but keeps almost every noisy tail
  (9.22 s of 54.02 s recoverable). −35 dB-rel saves more but loses
  quiet endings: 3 false cuts, each only 0.10–0.18 s before the
  speech_bounds end (`ar__25190608_altB`, `de__1033_3957_000026`,
  `es__675_567_000480`) — small, real, and exactly the quiet-final-
  consonant failure mode. Neither naive trim is causal.
- **Quiet-tail risk set** (energy above noise+3 dB extends ≥0.3 s
  beyond the speech_bounds end; a sub-threshold quiet consonant
  could hide there — the oracle itself may cut it): 19 rows,
  listed in `taxonomy.json` (`quiet_final_consonant_risk_ids`),
  overlapping the excess set (`sw__*`, `yo__*`, `en__14488*`,
  `hi__1745*`, `xh__1718*_altA`, `de__1724*_altB`, …). The gate's
  noise+10 dB activity rule has the same blind spot by construction;
  only listening or a recogniser-boundary check (STIT hybrid) can
  clear these rows.
- **Never-fired** rows (gate silent before file end) are mostly
  correct behaviour: at h=0.64/no-completion, 54 rows never fire —
  their trails are shorter than the hangover, so there was nothing
  to save. `never_fired_ids` are recorded per method.

Serving integration notes (design only, not implemented here): feed
the gate the decoder's emitted-frame levels; set
`completion = 1 − tokens_remaining/target_tokens` (or an EOS-head
posterior mapped to [0,1]) evaluated per codec frame; keep the hard
backstop. Validate on-worker against EOS traces before any serving
claim — this simulation uses post-hoc waveforms and proxy completion.

## 7. NOT verified / limits

- **No human listening was done.** Every category is a measurement
  pattern, not a perception. In particular: the French burst's
  nature, the internal-omission suspicion, and all quiet-tail rows
  need listening or time-aligned recognition to resolve.
- STIT speech_bounds energy estimates are **not calibrated** on these
  packs (its own docstring requires validation before letting them
  decide). Preview2-QC agreement shows reproducibility, not validity.
- ASR/PER completeness signals are **uncalibrated** panel-wide
  (`tts_completion` calibrated=False for 54 rows; PER floor invalid
  or unvalidated for 54 rows, ASR absent for 18). `complete_natural`
  therefore means "no defect evidence on available instruments":
  14 natural rows rest on low-confidence and 4 on no completeness
  instrument. Premature/terminal omission counts of 0 are
  *no-evidence-under-stated-rules*, not proof of absence — a
  calibrated recogniser could resurrect cases this taxonomy cannot
  see (scrambled-script/merged-token ASR failures, e.g. several
  Arabic rows with fuzzy recall 0.2–0.5 but suffix matched and CER
  0.32–0.56, are recorded as natural with the evidence visible).
- The sample is a **demonstration panel**, not a benchmark (manifest
  selection: held-out preferred, category round-robin). Shares
  describe this panel and checkpoint (D3b@3000, seed 11, cfg 2.0),
  not the model in general.
- Mitigation numbers are **offline simulation**: causal in time, but
  completion is proxied, activity thresholds were tuned to the same
  instrument family as the oracle (speech_bounds), and no EOS-head
  trace, live decoder, or worker run was involved. Gate parameters
  (hangover 0.64 s, margins 10/45 dB) are a baseline, not fitted.
- This analysis is **PROVISIONAL** pending independent review
  (`docs/REVIEW_POLICY.md`): a second reviewer should re-read
  `analyze_forensics.py` + `mitigation.py` + tests before any number
  here is cited as established.

## 8. Files and reproduction

- `FORENSICS.md` (this file) · `taxonomy.json` (per-row measures,
  categories, reasons, confidences, simulation stops; aggregates;
  STIT sha256 provenance) · `mitigation.py` (tested causal gate) ·
  `analyze_forensics.py` (measurement + taxonomy + simulation) ·
  `test_mitigation.py` (22 pure tests: gate behaviour incl. causality
  prefix property, hangover/completion/min-speech, quiet-speech and
  quiet-tail cases; taxonomy rules incl. the
  duration-alone-never-premature guard).

```bash
python3 reviews/20261228_forensics/analyze_forensics.py   # writes taxonomy.json, prints summary
python3 -m pytest -q reviews/20261228_forensics/test_mitigation.py   # 22 passed
```

Inputs are read-only (packs under `~/Downloads/` verified by sha256
after the run, §1). No network, no DGX, no edits outside this
directory. Scratch exploration scripts were kept outside the
repository (`$TMPDIR/forensics_explore*.py`) and are not deliverables.
