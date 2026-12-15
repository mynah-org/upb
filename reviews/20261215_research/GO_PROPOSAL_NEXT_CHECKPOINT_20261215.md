# Cumulative GO proposal — next UPB checkpoint

Status: `PROPOSAL / NOT LAUNCHED`. This is the single decision block for the
next concrete research step. It does not publish, upload or start training by
itself. G1-original and all existing HF releases remain immutable.

## Decision in one paragraph

The current evidence supports a useful exploratory lead, not a publishable
checkpoint: A0/A1 avoid the G1 cap on the Czech item and the A1 Italian
`000067` duration is close to the human reference, but A0/A1 still contain
multi-second post-speech tails and no localized semantic boundary control has
been shown. Neon High therefore recommends one bounded generation-only/CPU
block first. A short training pair becomes justified only if that block shows
that the defect persists on clean prompts and is not a measurement, prompt or
alignment artifact. G1.1-MIT remains a separate derivation and is held until
its 623/4,087 routed rows are repaired or explicitly adjudicated without a
non-random data drop.

## Evidence levels

1. **Exploration — current state.** Human listening, saved STIT readouts,
   waveform cap forensics, and the 20 ms target/prompt audit indicate a
   plausible shared A0/A1 recipe effect on timing/stopping. The Italian
   examples are unannotated, so they cannot be credited to A1 boundary inputs.
   The causal EMA suite found a typed-boundary response but no directed pause
   relocation; A1 is not promoted.
2. **Confirmation candidate — this proposal.** Use a calibrated STIT cell,
   forced alignment/ASR sanity checks, teacher-forced EOS/attention traces and
   a small matched prompt factorial. Report paired common samples, missing
   bounds, cap rate, long-tail rate, local rate, pause position, completion and
   false truncation.
3. **Publishable research preview — later gate.** A candidate must show a
   reproducible improvement against G1/A0 controls, no material per-language
   or phonetic regression, independent listening evidence, complete receipts
   and a clean reconstruction check. Only then prepare exact-file HF staging;
   publication still requires a separate owner approval.

## Block 1 — bounded diagnostics, no training

Run the following as one preregistered chain, with one GPU job per worker and
the readout on a worker. CPU work goes through `$STAGE/cpu.sh`; every deployed
script hash is compared with the locally tested hash before queueing. The chain
is monitored through generation, scoring, readout and interpretation.

| phase | work | ceiling |
|---|---|---:|
| 1a | Validate calibrated VAD/forced alignment on a 20-item stratified mini-set, including the three listened rows and cap/long-tail rows; fail closed if synthetic tails are misclassified | CPU-only |
| 1b | Teacher-forced EOS and attention tomography on existing matched outputs; retain the frozen `-1` threshold | CPU/worker |
| 1c | Tiny matched generation factorial: raw prompt, deterministic prompt-trim, and prompt-swap where the manifest supports it; same text, voice, seed and decoder settings; save EOS traces | about 0.6 GPU-h |
| 1d | Full 127-row × seeds 29/47 readout only if 1a passes; use calibrated speech end, internal pause positions, local phone/syllable timing, ASR word completeness and trailing silence | about 0.6 GPU-h |
| 1e | Continue the already registered codec/G-ctl/geodesic calibration gates on validated cells; do not claim composition if the codec cell is invalid | about 1.4 GPU-h |
| 1f | Finish CPU-only MIT adjudication and license/table lineage; preserve unsafe and unresolved rows, no manual label repair | CPU-only |

Hard diagnostic ceiling: **2.6 GPU-h aggregate**. If the calibration gate
fails, stop automated pause/rate claims and do not spend the remaining GPU
allowance on a larger panel. A cap count alone remains valid as a cap count,
not as completion or naturalness.

### Diagnostic gates and interpretations

- Speech-end MAE `<=150 ms` against a small manual boundary set, with no
  catastrophic `>500 ms` miss on synthetic tails.
- For pauses `>=200 ms`: precision and recall `>=0.85`, duration MAE
  `<=100 ms`, and no material human/synthetic false-negative gap. If this
  fails, classify local pause/rate claims `INCONCLUSIVE` and fix STIT before
  using them as a training gate.
- Non-capped alignment coverage `>=95%`, with word-count/ASR checks separating
  silent tail from babble, skipped words and hallucinated speech.
- Compare prompt-trim versus raw conditions without changing the EOS
  threshold. A large reduction in cap/long-tail rate on clean prompts points
  to prompt hygiene; persistence on clean prompts with verified silent tails
  points to an in-model EOS/target-tail problem.
- A1 may be credited with boundary control only if a shifted-boundary matched
  test relocates the pause with adequate alignment and false-alarm controls.
  Otherwise retain the narrower finding: the sidecar is causally active but
  not demonstrated as semantically localized.

## Block 2 — conditional short training pair

This phase is part of the cumulative proposal but is **not launched unless the
owner approves the GO and Block 1 passes its branch gate**. It is intentionally
one-axis-at-a-time and does not mix MIT relabeling with prosody/EOS.

### Preferred branch: target-tail recipe correction

- `C0`: same G1 foundation, historical G1 pool and frontend, order, seed,
  optimizer, exposure and steps as the matched baseline; no typed boundary
  sidecar.
- `P1`: identical to C0 except for a deterministic, receipt-backed target-tail
  policy, and only if the pool audit shows the target-tail distribution is a
  plausible cause. No artificial inference silence and no architecture change.
- If target tails are already clean, do not invent a tail explanation. Prepare
  a separately reviewed EOS-supervision variant rather than silently bundling
  it into P1.
- Six-step smoke per arm precedes the short run. Expected training scope is
  4k–8k steps per arm, with a hard campaign ceiling of **4.8 GPU-h** for the
  pair and matched readout if the historical throughput estimate holds. The
  budget guard, queue gate and storage/recovery policies remain authoritative.

### Promotion criteria, all required

- cap rate and non-capped long-tail rate (`>1.5 s`) each improve by at least
  50% versus the matched C0, with paired tests and no more than one newly
  capped row;
- ASR-verified final-word truncation does not increase beyond +1.0 percentage
  point (upper 95% bound +2.0 pp);
- per-language WER/CER degradation is at most +1.0 pp, speaker similarity
  drop at most 0.01, and alignment coverage remains `>=95%`;
- calibrated pause/rate measures are non-inferior, and a stratified blind pack
  of at least 20 pairs has no new catastrophic artifact;
- a recipe receipt, checkpoint equality/lineage proof, worker hashes,
  manifests, licenses and an offline listening pack are complete.

If the result is only global slowing or better stopping, report that narrower
result. Do not call it boundary control or prosodic understanding. If the
criteria fail, keep G1-original as the anchor and preserve the negative or
inconclusive result.

## Separate Track A — G1.1 MIT

Continue CPU-only repair and adjudication of the `612 unsafe + 9 non-identity
+ 2 Yoruba alignment` rows. Admit a row only when source-word association,
phonetic sequence, Unicode normalization, stress/tones, route, table lineage
and license are proven. Keep `sw/xh/yo` separated from the four historical
routes and never compare a 10,789-row candidate with the 11,412-row G1 pool as
if it were a pure frontend intervention. If unresolved rows remain, the
candidate stays a diagnostic derivation; no G1.1 training or release claim.

## Return to primary UPB research

After Block 1 and the MIT decision, resume the main composition/acquisition
track on the validated historical route. The next cumulative generation-only
block is codec calibration plus paired geodesic/G-ctl/tomography on valid
cells (the registered estimate is about 1.4 GPU-h). A new compositional
training proposal follows only if those measurements establish a calibrated
contrast and is submitted as a separate matched pair. No old C1/zero-shot
claim is revived by an implementation pass.

## Budget and authorization

Last recorded guard state: `115.004 GPU-h` used, `64.996 GPU-h` remaining of
the hard 180 GPU-h ceiling, with both workers idle after the previous
milestone. This must be rechecked immediately before queueing. The proposed
diagnostic block is `<=2.6 GPU-h`; the conditional short training pair is
`<=4.8 GPU-h`, so the combined reservation is `<=7.4 GPU-h` and leaves at
least `57.596 GPU-h` under that last state. No upload, deployment or public
release is included. The exact candidate files and final listening pack must
be shown to the owner before publication.

## Owner GO requested

Approve or edit this single cumulative block. Until that GO is given, the
completed CPU audits and existing generation-only evidence remain recorded,
and no new training or public upload is started.
