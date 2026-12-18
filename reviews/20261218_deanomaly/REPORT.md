# DE anomaly diagnostic — the single unit behind SEQSTEP3TRIM2-S11's DE FAIL (2026-12-18)

CPU-only diagnostic on existing artifacts. No new generations, no GPU, no queue
entries touched. All worker Python ran via `~/fable-upb-staging/cpu.sh` on dgx
(scratch `/tmp/deanomaly20261218/`, left in place) with STIT pin
`~/upb-runtime/stit/8b9631f/src` for `stit.speech_bounds`. Scripts:
`analyze_deanomaly.py` (sha256 `f3a33e8a…`), `followup_scan.py`
(`bc594614…`). Deliverables: this report, `deanomaly_out.csv` (per-arm target
table), `deanomaly_out_gate.csv` (gate-sensitivity forms), `base_rate.csv`
(29-arm scan), `deanomaly_out.json` (full machine output), `followup_scan.txt`
(raw follow-up output). Parent readout: `reviews/20261218_trim2prop10p/REPORT.md`
§A2. **Status: PROVISIONAL** (diagnostic, no gate change proposed retroactively).

Headline answers:

1. The unit is `de__5283_4428_000564` (14 phones, the shortest in DE500). It is
   clean in every other arm checked — unique to STEP3TRIM2-S11 among 29 DE arms
   on dgx (next-worst PER 0.286 vs 3.143).
2. Acoustically it is a **repetition loop after a correct first pass**: the
   target phrase, a 17-phone hallucinated bridge, the phrase again, a 13-phone
   tail. Wav 9.92 s speech-filled (healthy arms 1.76–2.00 s), 124 frames vs
   22–25, EOS trace never rises at the expected end and only crosses at the
   last frame. Not truncation, not a silent tail, not frame-capped.
3. The preregistered mean-utterance form FAILs (+0.0328); pooled (+0.0045),
   5%-trimmed (−0.0006) and 5%-winsorized (−0.0003) forms pass the same numeric
   bounds as analogs; 1%-trimmed and PER-clipped-at-1.0 fail on CI-upper.
   Excluding the unit, mean Δ is +0.0021 with CI-up +0.0157 (analog-pass).
   This is sensitivity evidence for a *future preregistered* companion form,
   not a re-gating of this result.
4. Attribution to PT-donor trimming vs stochastic loop: **INCONCLUSIVE** at
   n=1 unit / 1 train seed. The event is checkpoint-specific (MEASURED: unique
   across 29 arms sharing prompt and generation seed), but a checkpoint-specific
   rare loop cannot be separated from a systematic donor-trim effect without
   the s23 replication (not yet generated at analysis time).

---

## 1. Identification and cross-arm table

Target unit (MEASURED from `SEQSTEP3TRIM2-S11DE-EMA_preserve/recognition.json`,
dgx): filename **`de__5283_4428_000564`**, language de, gen seed 11, condition
`upb_true_cfg2`, ref phones (14)
`a ʊ f d ɛ ɾ ʃ ɪ l d v a x ə` (manifest IPA `aʊf dɛɾ ʃˈɪldvaxə`), PER
**3.1429** (44 edits / 14), hyp_len 58, frames 124, `hit_max_frames=False`.
Panel context (same file): it is the **shortest unit in DE500** (ref_len 14,
next shortest 38, median 120, total 11,918 phones; it carries 0.12% of panel
phones but 1% of mean-utterance weight). It is the only PER>1 unit in the
STEP3TRIM2 DE panel (next: 0.684 on a 38-phone unit).

Same item, other arms (all DE500, gen seed 11, identical manifest row — §2):

| arm | PER | edits/ref | hyp_len | frames | cap | wav total |
|---|---|---|---|---|---|---|
| **SEQSTEP3TRIM2-S11 (focal)** | **3.1429** | 44/14 | 58 | 124 | no | 9.92 s |
| SEQTRIM-S11 (step-2 parent) | 0.0714 | 1/14 | 14 | 25 | no | 2.00 s |
| SEQSTEP3TRIM-S11 (untrimmed donor) | 0.0714 | 1/14 | 14 | 25 | no | 2.00 s |
| SEQSTEP3-S11 (λ1, untrimmed step-3) | 0.0714 | 1/14 | 14 | 25 | no | 2.00 s |
| SEQSTEP3L2-S11 (λ2 step-3) | 0.0714 | 1/14 | 14 | 25 | no | 2.00 s |
| SEQQDEREPLAY2-S11 (corrected replay) | 0.2143 | 3/14 | 14 | 24 | no | 1.92 s |
| SEQDEREPLAY-S11 | 0.2143 | 3/14 | 15 | 24 | no | 1.92 s |
| DEACQ-S11E500 (step-0 parent) | 0.2143 | 3/14 | 15 | 22 | no | 1.76 s |

Naming note: no `SEQQDEREPLAY-S11DE-EMA` directory exists on dgx; the corrected
replay arm's DE eval is `SEQQDEREPLAY2-S11DE-EMA` (PER 0.2143 above), and the
original `SEQDEREPLAY-S11DE-EMA` is also listed. Both are clean on this item.

**Base rate (MEASURED, `base_rate.csv`):** scanning every `*_preserve`
recognition file on dgx for this filename (29 DE arms, all with generation
seed 11 for this item — including s23-trained arms, whose DE500 generation
still uses seed 11): PER range **0.071–0.286** in 28 arms, **3.143** in
STEP3TRIM2-S11 alone (11× the next worst). Frames 16–28 in the 28, 124 in
STEP3TRIM2. No other arm exceeds PER 0.3, none is frame-capped. The
degradation is unique to STEP3TRIM2-S11 in this corpus; the item is not
intrinsically fragile across checkpoints (its worst other-arm PER is 0.286,
4 edits).

## 2. Acoustic characterisation (existing artifacts only)

**Hypothesis parse (MEASURED, recogniser phones).** Hyp (58 phones) decomposes
exactly as:

- phones 0–13: `a ʊ f d ɛ ɾ ʃ ɪ l t v a x ə` — the full target phrase
  (Hamming-1 to ref: `d→t` at position 9, the same single substitution seen in
  the healthy arms' 1-edit hyps);
- phones 14–30 (17): `m a n h a t ɛ c d ə r i ː d n a b` — hallucinated bridge;
- phones 31–44: `a ʊ f d ɛ ɾ ʃ ɪ l t v a x ə` — **the target phrase a second
  time** (Hamming-1, same `d→t`);
- phones 45–57 (13): `n e ː n ɜ a n k r a t s t` — hallucinated tail.

So: complete first pass, no truncation (0 deletions in the distance-optimal
alignment; edits 44 = 58−14 inserted phones in that alignment, equivalently
1 sub + 43 insertions under the prefix alignment — a tie, both distance 44;
the CSV's match/sub split follows the insertion alignment). Failure mode =
**repetition loop + continuation after completion**, i.e. the caps_typea v2
`loop_after_completion` pattern (repeat chunk ≥8) — except this generation
**self-terminated** (EOS +5.262 at the final trace frame, `hit_max_frames=
False`), so it is invisible to the frame-cap counts (a caps-table gap worth
noting: a loop that stops before the frame cap costs PER massively but adds
0 caps).

**Wav / speech bounds (MEASURED, `stit.speech_bounds.measure_file`).**

| | STEP3TRIM2-S11 | healthy arms (7 above) |
|---|---|---|
| wav total / effective speech | **9.92 s / 9.12 s** | 1.76–2.00 s / 0.92–1.08 s |
| lead / trail | 0.28 s / **0.52 s** | 0.28–0.34 s / 0.46–0.68 s |
| frames (gen results) | 124 | 22–25 |
| duration_ratio (gen results, vs ref file) | 0.745 | 0.132–0.150 |

Speech fills the file to 9.40 s with only 0.52 s trail — the extra ~8 s is
real recogniser-readable speech (the bridge/repeat/tail above), not silence
and not noise (peak −19.1 dBFS, in family with healthy arms −15.5…−19.0).
Not a silent-after-completion (Type-A) event.

**EOS trace (MEASURED, `gen_de500/eos_traces.jsonl`).** Healthy arms: EOS logit
rises monotonically to its maximum at the last frame (−0.34…−0.96; none cross
0 in the trace, so the trace is a diagnostic logit, not a literal >0 stopping
rule). STEP3TRIM2: trace length 125; at the expected completion (frames
18–30, where healthy arms finish at frame 22–25) values plateau at
−7.1, −2.2, −1.9, −2.1, **−1.69**, −2.09, **−1.61** (frame 24), then fall back
to −2.2…−5.7 and stay negative for ~100 further frames, crossing 0 only at
frame 124 (+5.262, trace argmax). Descriptively: EOS builds toward termination
at the correct end, fails to reach the healthy arms' final level, collapses,
and the generation loops. No mechanism beyond this trace description is
claimed.

**Prompt (MEASURED, identical in all arms).** Every arm's eval manifest row for
this item is identical: speaker `de-5283` (same speaker as target), prompt
`5283_4428_000733.flac`, policy `explicit_independent`. Prompt file measures
10.41 s total, 9.36 s effective speech, lead 0.54 s, **trail 0.51 s** — a
normal prompt tail (well below the multi-second tails flagged elsewhere in the
program). Prompt identity/causation is excluded as the differentiator:
same prompt, 28/29 arms clean.

**Reference-duration caveat (MEASURED, limits the naive comparison).** The
manifest `duration` field (13.32 s) is the full MLS flac duration, not the
sentence duration — panel-wide it is ~10–13 s regardless of ref_len (shortest-10
check in `deanomaly_out.json`). Speech-bounds on the ref flac: speech
1.32–6.90 s (5.58 s effective), trail 6.42 s. The sentence-level human segment
for these 14 phones was not located in the artifacts used here, so
generated-vs-human duration is compared against the healthy *generated* arms
(≈2.0 s total, ≈1.0 s speech for this phrase) rather than the 13.32 s file.
What portion of the flac the IPA spans is NOT verified.

## 3. Gate sensitivity (STEP3TRIM2 vs SEQTRIM step-2 parent, n=100)

Preregistered form (§37-family analog in the parent readout): mean-utterance
paired Δ, bounds point ≤ +0.015 and CI-upper ≤ +0.020. Bootstrap here: paired
unit resample, B=20,000, seed 20261218, percentile 95% (recomputed form per
resample). The FAIL below is the gated result and stands; other rows are
sensitivity only, labelled analog-pass/fail against the same numeric bounds.

| form | point Δ | 95% CI | analog verdict |
|---|---|---|---|
| **mean-utterance (preregistered)** | **+0.0328** | [−0.0071, +0.1026] | **FAIL** (point and CI-up) |
| pooled (Σedits/Σrefs) | +0.0045 | [−0.0062, +0.0172] | pass-analog |
| trimmed mean, 5% symmetric | −0.0006 | [−0.0079, +0.0094] | pass-analog |
| trimmed mean, 1% symmetric | +0.0041 | [−0.0084, +0.0751] | FAIL-analog (CI-up) |
| winsorized mean, 5% | −0.0003 | [−0.0091, +0.0151] | pass-analog |
| per-arm PER clipped at 1.0 | +0.0114 | [−0.0071, +0.0367] | FAIL-analog (CI-up) |
| mean-utt excl. target (n=99, LOO sensitivity) | +0.0021 | [−0.0096, +0.0157] | pass-analog |
| pooled excl. target (n=99) | +0.0009 | [−0.0082, +0.0102] | pass-analog |

Identical pattern vs the DEACQ step-0 anchor (mean +0.0349 FAIL; pooled
+0.0076, trimmed5 +0.0007, winsorized5 +0.0024 pass-analog; excl-target mean
+0.0057 CI-up +0.0170 pass-analog) and vs STEP3TRIM (mean +0.0345 FAIL; pooled
+0.0058, trimmed5 −0.0003, winsorized5 −0.0009 pass-analog). Full table:
`deanomaly_out_gate.csv`.

Notes that matter for any future form design:

- **Influence is extreme and concentrated:** the target unit contributes
  93.7% of the mean Δ vs TRIM (+3.071/100 of +0.0328) and 79.6% of the pooled
  excess edits (43 of 54). Leave-one-out over all 100 units: mean Δ ranges
  [+0.0021, +0.0351] and exactly **1 of 100** removals (this unit) brings the
  point ≤ +0.015; pooled LOO ranges [+0.0009, +0.0061] — every removal passes
  point-wise. W/T/B vs TRIM is 45/10/45 (symmetric absent the outlier).
- **1%-trim and clip-at-1.0 do not rescue the CI**: recomputing the trim inside
  each bootstrap resample lets duplicated copies of the outlier survive a
  1%-trim (CI-up +0.075), and clipping PER at 1.0 still leaves a +0.929 diff
  for this unit (CI-up +0.037). A robustness companion must specify its
  resampling/trim convention in advance; "trimmed" alone is ambiguous.
- **Why pooled passes here:** the unit is 14/11,918 phones (0.12%) but carries
  1/100 mean-utterance weight — an 8.5× overweight, with unbounded upside via
  insertions (PER 3.14). Pooled form is correspondingly *less* sensitive to
  genuine short-unit regressions; switching forms trades one blind spot for
  another, which is exactly why it must be preregistered, not adopted post hoc.

**Implication for future screens (recommendation to coordinator, not a
re-gating):** the §37 mean-utterance form as written has a known
single-short-unit failure mode (one self-terminated loop on the panel's
shortest unit flips the DE leg while 99 units and the pooled form pass).
A preregistered robustness companion is justified for future screens —
e.g. report pooled and 5%-winsorized forms alongside mean-utterance, plus a
catastrophic-loop count (units with PER>1 or hyp_len>2×ref_len, including
non-capped self-terminated loops, which the caps metric currently misses) —
with the decision rule (dual-form gate vs diagnostic-only) fixed before runs.
This readout does not change the STEP3TRIM2 verdict: FAIL stands.

## 4. Attribution: donor trimming vs seed lottery

Established single-variable context (parent readout §A1, MEASURED):
STEP3TRIM2 vs STEP3TRIM differ only in PT donor manifest (trimmed `42e17ef4…`,
2820.6 s vs untrimmed `e86516cf…`, 2900.9 s; same 194 rows, parent, replay,
recipe, seeds identical).

**Evidence consistent with donor-trim causation (labelled HYPOTHESIS-level):**

- On this chain the catastrophic loop occurs in the trimmed-donor arm and not
  in its untrimmed-donor twin (target PER 3.143 vs 0.071; §1), the only
  manipulated variable between them.
- The loop is checkpoint-specific in a strong sense: 0/28 other DE arms on
  dgx (different lineages, train seeds, recipes; same prompt and generation
  seed) show anything beyond PER 0.286 on this item, so "this item/prompt
  breaks generically" is excluded.

**Evidence against a donor-trim attribution / for a stochastic loop (labelled):**

- n=1 unit, 1 train seed (s11), 1 generation seed (11, held fixed across arms
  — so cross-arm uniqueness proves a *checkpoint* effect, not which training
  change caused it). No replication exists yet: STEP3TRIM2-S23 had only a
  `train/` directory at analysis time (21:30Z, 2026-12-18; training started
  21:27Z), no DE generation to score.
- Absent the outlier there is no broad DE degradation to attribute: excl-target
  Δ vs TRIM is +0.0021 (CI ∋ 0), W/T/B 44/10/45. A systematic donor effect
  would more likely shift the bulk, not only produce one tail event — though
  a pure tail-risk effect (raised loop probability, unchanged mean) cannot be
  excluded from one event, and cannot be measured from it either.
- The treatment is small: trimming removes 80.3 s (2.8%) of PT donor audio
  over the same 194 rows. A large targeted DE EOS effect from that alone has
  no articulated mechanism in the artifacts; the same contrast's PT/PV cap
  improvements (4→0, 6→3) are themselves item-count-level on one seed.
- Loop-after-completion is a known stochastic failure mode in this program
  (cap outcomes vary seed to seed historically); the panel's shortest unit
  (14 phones, next 38) is precisely where termination has the least text
  anchoring. A rare loop landing on the shortest unit of one arm among many
  arms examined is not, by itself, surprising.

**Verdict: INCONCLUSIVE** between (a) donor-trim raised this checkpoint's loop
propensity on this item and (b) a rare stochastic loop coincident with the
trimmed-donor chain. MEASURED facts support the narrower claim: the failure
is a real, checkpoint-specific, self-terminated repetition loop
(not recogniser artifact, not prompt artifact, not item fragility). The
discriminating measurement is already in motion: score SEQSTEP3TRIM2-S23 DE500
when its generation completes and check this item plus the panel loop count
(PER>1 / hyp_len>2×ref units); a second trimmed-vs-untrimmed pair at another
seed would be needed for a treatment claim. No new GPU work is requested by
this diagnostic.

## NOT verified

- No listening; all acoustic statements are recogniser/bounds/EOS-trace based.
- Sentence-level human reference segment inside the 13.32 s ref flac not
  located; ref-duration comparison uses healthy generated arms (§2 caveat).
- `speech_bounds` is an energy-bound estimator, not calibrated VAD; lead/trail
  values are estimates (same instrument for all arms, so comparisons stand).
- Bootstrap CIs here differ slightly from the parent readout's (seed/method:
  CI-up +0.1026 vs +0.1020 on the same point estimate) — immaterial to verdicts.
- STEP3TRIM2-S23 replication not available at analysis time (see §4).
- Checkpoint hashes beyond config parentage not re-verified (parent readout §A1).
- Nothing outside `reviews/20261218_deanomaly/` (local) and
  `/tmp/deanomaly20261218/` (dgx scratch) was written. No commits, no GPU.

## Appendix — commands (dgx, via cpu.sh)

```
scp analyze_deanomaly.py followup_scan.py dgx:/tmp/deanomaly20261218/
ssh dgx 'cd ~/upb && . standalone/env.sh && \
  PYTHONPATH=$HOME/upb-runtime/stit/8b9631f/src \
  ~/fable-upb-staging/cpu.sh /tmp/deanomaly20261218/analyze_deanomaly.py \
  $HOME/upb-runtime/exp/nc1 /tmp/deanomaly20261218/deanomaly_out.json'
ssh dgx 'cd ~/upb && . standalone/env.sh && \
  ~/fable-upb-staging/cpu.sh /tmp/deanomaly20261218/followup_scan.py \
  $HOME/upb-runtime/exp/nc1'
```

Outputs fetched to this directory: `deanomaly_out.json/.csv`,
`deanomaly_out_gate.csv`; `base_rate.csv` parsed from `followup_scan.txt`.
