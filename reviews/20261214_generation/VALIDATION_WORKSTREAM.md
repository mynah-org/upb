# Workstream A — validation status (2026-12-14)

This is the validation lane. It must not be used to block clearly-labelled
exploration, and no gate is weakened to obtain a result.

| item | status | boundary |
|---|---|---|
| ZS1 paired/twin readout | HELD — correctly blocked | The registered amendment requires four-way exact/nearest/other/deletion outcomes, C-core-only headline, same-language unseen-S negative control, readable-type thresholds, paired common tokens and missing bounds. The existing free-CTC JSON strips modifiers/splits tied segments, so Neon rejected the attempted preflight before execution; see `NEON_ZS1_PREFLIGHT_REVIEW.md`. |
| Negative controls | PARTIAL | The dose readout shows a plain-z negative control moves with dose; this is exploratory acoustic evidence, not a calibrated identity control. A valid ZS1 control must use the same null-language unseen-S panel and the same scorer. |
| VAD / completion calibration | COMPLETION PARTIAL; VAD PENDING | On 20 real French recordings, complete/cut-30/cut-last/wrong-final/babble controls were all measured. The exact rule separates complete from cut-30, but tolerant completion accepts wrong-final and exact completion accepts babble-tail; this is a completion calibration, not a validated VAD/speech-bound instrument. A real STIT speech-bound/VAD comparison is still required. |
| Geodesic contract | HELD | The intervention/access and holdout contracts exist, but no new readout is authoritative until the cell, controls, and final-revision worker evidence are frozen. |
| G-ctl contract | HELD | The causal single-feature contract is retained. It needs a valid identity cell, unchanged-input control, intervention provenance and paired target/twin outcomes before execution. |

The current action is to audit schemas and prepare reviewed, fail-closed
contracts. This is not a request to run training or a new GPU experiment.
