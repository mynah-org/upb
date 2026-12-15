# Neon High co-investigator readout — cumulative research block

Date: 2026-12-15  
Reviewer: Neon High (`gemini-4-neon-high`), effort `high`, read-only CLI invocation  
Scope: interpret the measured G1.1 inference-only result and rank E0–E3, M and U.

## Disposition of the MIT result

Neon classifies the result as a narrow serving-path pass only:

- the 11,412-row sidecar has an exact partition, no join/source-IPA/trace miss and
  explicit quarantine of 383 non-clean rows;
- 32/32 strict-IPA renders on the admitted 10-row panel pass for verified G1 and
  staged A0, with zero unknown symbols or inference failures;
- the 12/12 MIT-vs-historical frame-count matches do not establish IPA or acoustic
  equivalence because the panel is small and waveforms are not bit-identical;
- acoustic parity, phonetic correctness, prosodic effects, licence/lineage closure,
  full-scale coverage and any MIT training/release claim remain unestablished.

This agrees with the fail-closed decision in
`G11_MIT_INFERENCE_COMPATIBILITY_20261215.md`.

## Priority assessment

| Priority | Work | Rationale |
|---|---|---|
| 1 | E0 calibrated VAD/alignment | Establishes a trustworthy ruler for EOS, prosody and acoustic MIT readouts at negligible GPU cost. |
| 2 | E1 teacher-forced EOS/attention tomography | Separates stop-head miscalibration from attention stall/loop and decides whether stop-head training is meaningful. |
| 3 | E2 within-speaker prompt factorial | Highest chance of an immediate inference-only improvement by isolating prompt-tail and prompt-duration effects. |
| 4 | M scaled MIT compatibility/adjudication | Important independent milestone; expected outcome is parity/diagnosis rather than an assumed quality gain. |
| 5 | E3 stop-head refit | Only worthwhile if E1 shows intact final-token attention and residual cap-hits remain after prompt controls. |
| 6 | U | Defer the expensive cross-host/geodesic/G-lang work until E0–E2 calibrate the measurement and prompt confounds. Run only the low-cost probe calibration first. |

## One cumulative owner-GO proposal

This is a proposal, not an authorization and nothing from it was queued.

| Phase | Worker allocation | Cost | Gate / conditional branch |
|---|---|---:|---|
| P0: E0 + MIT token/waveform determinism and failure taxonomy | CPU; then split across workers | 0 GPU-h | VAD speech-end MAE <=50 ms and trailing-silence false-alarm <=5%; explain the existing paired waveform differences and classify all non-clean rows. Stop GPU readouts if the ruler fails. |
| P1a: E1 EOS/attention tomography | DGX1 | 0.6 GPU-h | Cap-hit rows versus length/language-matched controls. Unlock E3 only if final-token attention is intact on >=80% of cap-hit rows and EOS margin is depressed. |
| P1b: E2 prompt factorial | DGX1, parallel with P1a where queue capacity permits | 1.2 GPU-h | Within-speaker prompt-tail/length cells. Require >=40% relative or >=3 pp absolute cap-hit reduction, premature-truncation increase <=0.5 pp, and no alignment regression. |
| P1c: M scaled matched serving panel | DGX2 | 1.2 GPU-h | At least 150 rows/language for sw/xh/yo on G1/A0; zero crashes/unknowns, cap-hit delta <=1 pp, calibrated duration/contrast checks. Failure means CPU table repair only, no MIT training. |
| P2a: held-out prompt-hygiene confirmation | DGX1 | 0.4 GPU-h | Only after E2. Require replication on unseen speakers/texts, premature-truncation increase <=0.5 pp and no acoustic/prosody degradation. |
| P2b: E3 frozen stop-head refit | DGX1 | 2.6 GPU-h | Training branch only after E1 and P2a pass, residual cap-hit rate remains >=2%, six-step smoke passes, and a separate owner GO authorizes training. Must beat matched EOS-bias/threshold sweep by >=2 pp with premature-truncation increase <=1 pp. |
| P2c: U-0 probe calibration | DGX2 | 1.5 GPU-h | Known positive contrasts and twin negatives with clean prompts. Only calibrated cells can unlock a future U block. |

Neon’s envelope is **7.5 GPU-h plus 0.3 GPU-h reserve**, with a lower-cost
zero-training entry of **4.9 GPU-h** through P2a/P2c. The conditional E3 branch
is **2.6 GPU-h** and must not be inferred from this proposal as already approved.
Global safeguards remain: one GPU job per worker, >=100 GB free disk, no budget
transfer to unregistered training, and no promotion of an uncalibrated cell.

## Additional falsifiable mechanism

Neon proposes testing a zero-parameter `CFG-DeltaEOS` diagnostic alongside E1/E2:
compare conditional and null-text EOS logits and the norm of conditional-minus-
unconditional flow velocity. The hypothesis is that prompt continuation bias and
CFG can depress the EOS signal after the last phoneme. It must be compared with a
raw EOS-threshold sweep on the same samples and accepted only if cap-hit reduction
improves without increasing mid-utterance premature truncation, especially on
multi-clause inputs. If successful, it is an inference-only recommendation; if
not, it strengthens the evidence needed for any future stop-head refit.

## Constraints and non-claims

No training, upload, MIT promotion or release promotion follows from this review.
The release milestone remains independent: A0 can be assessed as a preview
candidate, A1 as experimental, and G1 remains available pending the owner’s upload
GO. The MIT result remains a compatibility result, not a quality claim.
