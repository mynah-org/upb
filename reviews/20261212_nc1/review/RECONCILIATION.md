# Independent deep review (Neon High, two parts, 2026-12-12): what was accepted, what was not, and why

Files: `PROMPT_NEON_DEEP_A.md` / `NEON_DEEP_A.md` (science: encoder and objective code, readout sections 13-26,
the running cycle), `PROMPT_NEON_DEEP_B.md` / `NEON_DEEP_B.md` (the model as a product, release, consolidation).
The reviewer saw code and raw numbers, not summaries. **Agreement with a reviewer is not validation**: a point is
"CONFIRMED" below only where we re-checked it in the code or the numbers ourselves.

## Part A — science
| point | disposition |
|---|---|
| The calibrated two-class rule counts deleted tokens as positive (floor tie) and cannot see a third sound | **CONFIRMED and corrected the same hour**: readout section 27, ledger D12-15. Seen q: 0.35, not 0.70. Seed 2 of the joint holdout is at the flat level: section 25.4's correction withdrawn. |
| The twin-margin term raises the plain twin's error (no detach, no anchor) | **CONFIRMED by reading `objective3.py`** (lines 250-254): ledger D12-16. Corrected term = new trainer revision: first proposed experiment of the next session (0.43 GPU-hours), not launched today. |
| "Equal norms rule out the encoder front" is a non sequitur (direction, core, language FiLM can differ) | ACCEPTED: the amendment's sentence is narrowed (section 27). Direction check on CPU is the next step; the seeds 1 and 2 swap is queued. |
| The swap should use seeds 1 and 2, not 2 and 3 | ACCEPTED: queued in addition (the 2 / 3 swap was pre-registered and is kept). |
| "Modifier absorbs donor averages" does not explain identical-data seeds or relational parent 2; alternative: the held-out emphatic falls into the nearest supervised emphatic's basin because the layer norm shrinks the core | Both kept as HYPOTHESES; the modifier-transplant and swap diagnostics separate them. The measured ratio (modifier norm 5.4 against core 3.0) supports the reviewer's mechanism as possible, not as shown. |
| Rule 4 should be a paired difference, not an absolute threshold | NOT changed (the rule was fixed before the readouts); the paired difference against A-only and C_A is reported beside it. |
| Capability B (ħ) is a twin-destroying artefact; drop C_B and B→A | Partly: B stays labelled probe-only with plain h reported; the arms were already queued and are cheap; no follow-up budget goes to B. |
| Task-vector merging of A-only and B-only as a consolidation test | **NOT run**: the owner's standing instruction is not to merge independently trained weights blindly. It is a diagnostic, not a release route; proposed to the owner as a 0.35 GPU-hour test with its controls. |
| Codec (copy-synthesis) condition missing from every calibration | ACCEPTED as the main gap of the evaluator; not done today. |
| Small-share rehearsal, function-space anchoring to A-only, self-rehearsal | Recorded as the retention candidates for the next cycle, in the reviewer's order. |
| Row exclusion: check the upper duration tail and plain-segment ratios, not the median | ACCEPTED: to be reported with the cycle's results. |
| Literature (PanPhon; phonological-feature zero-shot TTS; LoRA / orthogonal subspaces; task arithmetic / TIES; learning without forgetting; preference optimisation with a reference model) | Filed as pointers. The reviewer states it verified them by search; we did not re-verify: UNVERIFIED on our side. |

## Part B — the model as a product
| point | disposition |
|---|---|
| W2-HYBRID cannot be published today (no loader, no listening, yo stopping, weak evaluator on three languages) | Same conclusion as `docs/MODEL_CAPABILITY.md` section 5, reached independently. |
| Minimum evaluation set before a preview (paired intelligibility, stopping with truncation controls, speaker similarity, listening pack with human references and legacy baselines, speed / memory, long utterances) | ACCEPTED as the preview gate (`docs/RELEASE_POLICY.md`); thresholds proposed by the reviewer are recorded as proposals, not adopted without the owner. |
| yo: blocker for "supported"; cheapest order = prompt hygiene, threshold with hysteresis and a minimum-duration floor, then a head refit on free-running states with truncation controls | ACCEPTED as the order of work; note that no completion rule has passed its controls so far. |
| Numbering `v0.1.0-preview.0` | **NOT adopted**: the reviewer's bundle did not contain the public `v0.1.0` (generation 0). Numbering continues it: `v0.2.0-preview.1`. |
| Roadmap criticisms: anchor designated before its own gate is met; no class for public previews; no schema / frontend version contract; GPU resume defect open; foundation is a hard link into a cache; Universal10 framing premature; legacy frontends must be kept runnable; no takedown procedure | ACCEPTED: a preview class and the release manifest are in the policy; the others are listed as open items in `docs/RELEASE_POLICY.md` ("Open items"). The anchor designation is the owner's decision and is recorded as a research designation with its unmet gates stated. |
| Consolidation: joint multi-donor training from the anchor as the vehicle for the next generation, sequential acquisition as a research testbed; fix the twin term and stopping inside training FIRST | ACCEPTED as the proposed route for G2, subject to cycle NC1's results; nothing launched. |
| Risks: licences of the existing seven sets, voice-cloning misuse, IPA normalisation, language-FiLM behaviour off-distribution, single-recogniser dependence, tone blindness, memorisation, half precision | Added to the draft card's limitations and to the blocking list of the release manifest. |
