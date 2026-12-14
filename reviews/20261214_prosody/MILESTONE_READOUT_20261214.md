# UPB milestone readout — A0/A1, boundary probe and G1 comparison

Status: **exploratory readout / independently reviewed by Neon; no promotion**.
No release, upload or checkpoint mutation is implied by this note.

## Evidence identity

The A0/A1 full runs used the same 11,412-row train population, 142-row dev
population, parent foundation, seed, recipe, 8,000 steps and checkpoint schema.
The matched generation panel contains 127 common rows: cs 11, en 20, hi 20,
it 20, sw 16, xh 20, yo 20. The decoder was cfg 2.0, temperature 0.3, seed
11, raw weights, max 240 frames. Generation contracts and parity checks passed.

| arm | checkpoint SHA-256 | readout result SHA-256 | conditioning |
|---|---|---|---|
| A0 | `e6732da1dcbc9cced79d04ceb319c8db5ef8d07efbf0a8e600fa7c520775d94d` | `ea1771e0fa3ae8966af1d9b7be8ed9e5b7c9834cec8e4c54c85c9f4e7b267545` | boundary none |
| A1 | `0d516746fb5a10a20bb27f8a3e029717700502595d66724d574e1333795adeb5` | `19bb48db6d4d8882c11601ed96bf6b8bdf49165f75d065160eb9c6f7a398f774` | typed boundaries |

A1's full readout reports 103 non-null boundary events in the panel and
97,588 known boundary positions. A0 reports no boundary events. Both have
`frames == 0` rate 0 and cap rate 3/127 (2.36%) in the matched readout.
This evaluator-level empty rate is distinct from STIT's energy-based `empty`
flag reported below.

## A0/A1 acoustic readout

The following are STIT `genaudio@1` energy estimates at installed STIT
`8b9631f`; silence and speech boundaries are explicitly not calibrated VAD.
All 127 rows are readable. Boolean denominators are the measured rows for the
specific flag (the remaining rows are `ABSTAINED`), while `cap hit` and the
energy-based `empty` flag use all 127 rows.

| measure | A0 | A1 | paired A1−A0 mean |
|---|---:|---:|---:|
| total duration median (s) | 6.88 | 7.44 | +0.012 |
| active speech median (s, estimate) | 3.18 | 3.12 | −0.003 |
| maximum internal pause median (s, estimate) | 0.12 | 0.14 | +0.036 |
| internal-pause flag | 8.87% | 7.26% | −1.61 pp |
| long-trail flag | 77.42% | 79.03% | +1.61 pp |
| premature-end flag | 11.29% | 12.10% | +0.81 pp |
| cap hit | 2.36% | 2.36% | 0 pp |
| STIT energy-empty | 2.36% | 2.36% | 0 pp |

The raw frame readout gives median frames 86 (A0) and 93 (A1), and median
duration ratios 1.1282 and 1.1029 respectively. That shift is not a sufficient
prosody success criterion: A1 does not improve the STIT internal-pause rate,
and long-trail / premature-end estimates are slightly worse. No phonetic error,
ASR completeness or human naturalness claim is available from this evaluator.

## Counterfactual boundary probe

The preregistration is `CAUSAL_PROBE_PREREGISTRATION.md`. A1 was regenerated
with the same text, target audio, prompt, seed and decoder while replacing only
`boundary_events` by null lists. The fail-closed typed-panel contract required
one unchanged event-bearing sentinel; it is excluded from all paired estimates.
The remaining sample is 126 rows. Counterfactual result and STIT outputs remain
worker-local under `A1-boundary-counterfactual-20261214`.

- 48 rows had no original event and were bit-identical between treatment and
  counterfactual.
- 78 rows had at least one original event. 22 changed frame length; the
  counterfactual was on average 0.081 s **longer** than the event-bearing
  treatment (`counterfactual - treatment`; +0.255 s in the 17-row `minor`
  stratum). The aggregate paired median difference is zero.
- Across all 126 rows, the mean counterfactual-minus-treatment duration change
  was +0.050 s. The STIT internal-pause flag was 7.32% with events versus
  8.94% without events, and the long-trail flag was unchanged at 78.86%.
  These flag rates use 123 measured rows; three rows are `ABSTAINED`, so the
  missing-sample bounds remain explicit rather than treating them as zeros.
- 48/126 waveforms were exactly identical; the remaining waveform differences
  had median sample MAE 0.000617. These are model-response facts, not evidence
  of human-like pause placement.

Interpretation before review: the typed channel is causally active for some
event-bearing rows, mostly as a small duration/waveform change, but this probe
does not establish that it learns the intended pause semantics. The control
rows make a global prompt/seed artifact less plausible.

## CPU follow-up on saved counterfactual audio

The bounded CPU diagnostic is recorded in `CAUSAL_CPU_DIAGNOSTIC_20261214.md`.
Excluding the unchanged event-bearing sentinel, 78 event rows contain 11
lengthened, 11 shortened and 56 unchanged result durations; the quantiles of
counterfactual-minus-treatment duration are `[-0.80, 0, 0, 0, +4.40]` seconds.
The event slots do not carry a verified frame/time alignment, so no temporal
pre/post-boundary localisation claim is made. The result supports a sparse,
heterogeneous timing response, not localized pause semantics.

## G1-original comparison

The immutable W2-HYBRID G1 checkpoint was evaluated on the same 127-row panel
using the compatible historical evaluator/encoder pair because its recorded
encoder source is `6e078808…`, not the current A0/A1 encoder. Its raw readout
passed its own contract and has result SHA-256
`2723c4164c8cb8937a8525d9d3c86eac81f7a3498440941506a6efdee183e542`.

G1 raw: median duration ratio 1.0676, median frames 91, cap 18.11%, STIT
energy-empty 4.72%. A0: median ratio 1.1282, median frames 86, cap 2.36%,
STIT energy-empty 2.36%. A1: median ratio 1.1029, median frames 93, cap
2.36%, STIT energy-empty 2.36%. The evaluator-level `frames == 0` empty rate
is zero for all three raw readouts.
This is useful context, but not a clean architecture-matched superiority test:
G1's old encoder/evaluator source and raw-vs-EMA release distinction must be
kept explicit. The completed matched EMA readout is reported separately below
and still does not constitute a release-level superiority comparison.

## EMA matched readout

The queued EMA readouts completed with PASS and the same 127-row panel. Their
result hashes are recorded here; the checkpoint hashes are the immutable
values in the first table. All three STIT observations below use the same
canonical `genaudio@1` source fingerprint
`9dc46ddd20f457d656631c34149b3ea147a6dd4c48d70e21db3aa676515b436f` and
config fingerprint `bf3632b55cc0a89db07fc9f160dd85d3e37c65bddb15f77f161d87446847d159`.

| arm | EMA result SHA-256 | median duration ratio | median frames | evaluator cap | evaluator `frames==0` empty |
|---|---|---:|---:|---:|---:|
| G1-original | `d1c076ec096181c7b603d4c3137e5ddad5b703a86cb41536710ce03bcff133e4` | 0.9781 | 77 | 2.36% | 0% |
| A0 | `77bfdc6a66ce69c9f7d800d13696b3b6839228910a9f976a91743da0b41cf787` | 0.9765 | 75 | 0.79% | 0% |
| A1 | `0f1052ca57a280d435cf4f3b0363ba2c633a785ecd1d6aed6c1cb4f1eacd2b83` | 0.9885 | 77 | 0% | 0% |

The canonical STIT energy estimates are: G1 internal-pause 12/120 (10.00%),
long-trail 100/120 (83.33%), premature-end 11/120 (9.17%), energy-empty
7/127 (5.51%); A0 7/120 (5.83%), 89/120 (74.17%), 11/120 (9.17%), and
7/127 (5.51%); A1 12/122 (9.84%), 95/122 (77.87%), 12/122 (9.84%), and
5/127 (3.94%). STIT returned operational PASS for all three, but these are
energy estimates, not calibrated VAD, ASR, phonetic fidelity or human
naturalness. The different `ABSTAINED` counts (G1/A0: 7; A1: 5 for these
flags) are retained in the denominators.

The EMA comparison removes the raw-vs-EMA confound but does not establish an
A1 prosody improvement: A1 has zero evaluator caps and a duration ratio closer
to one, while its internal-pause and long-trail estimates remain between or
near the controls. No ASR, recognised IPA, WER/CER, or human listening result
has been completed for this panel.

## Frontend track status

The latest deterministic worker derivation (`v46a`) is unchanged from the
recorded CPU audit: 11,412 rows total; 3,464 candidate-rule clean, 9
cleanup-only, 612 unsafe, 2 Yoruba word-alignment failures, and 7,325 rows
without an MIT table (historical routes retained for cs/en/hi/it). Unsafe rows
are sw 32, xh 119 and yo 461. Dominant causes include 362 hyphen removals, 243
unmapped passthrough characters, 75 combining-mark drops, 72 word-count
changes, 56 unexpected edge mutations and 21 schema-unknown characters. The
latest sidecar SHA-256 is
`b9d252b1f7c25efaa15fbc34e950a281bd93cd8d342e2e61ae2d722a50bd2a8f`.

This remains a CPU provenance result, not a training-ready G1.1 pool. No row
is silently repaired, no historical label is overwritten, and the 612/2 gate
is not bypassed. The G1.1 candidate therefore remains HELD pending adjudication,
immutable table provenance/licence records and a reviewed zero-unsafe matched
pool.

## Evidence level and decision

- **Exploration:** A1 has a causal waveform/timing response to typed events at
  cfg 2 on a 126-row counterfactual panel; 78 event-bearing rows are
  responsive, while 48 no-event controls are bit-identical. A1's EMA median
  duration ratio moves closer to one than A0 and has zero evaluator caps, but
  the acoustic proxy does not establish a pause-rate improvement.
- **Confirmation:** not reached for prosody. Boundary recall, phonetic fidelity,
  complete-sentence correctness, naturalness and cross-language generalisation
  are not validated here.
- **Public result:** none promoted. G1-original remains the immutable anchor;
  neither A1 nor a frontend derivation replaces it.

Next safe actions are an offline listening pack containing
positive/negative/regression examples and the calibrated/paired measures
listed by Neon in `NEON_MILESTONE_REVIEW.md`. No new training is proposed by
this readout.
