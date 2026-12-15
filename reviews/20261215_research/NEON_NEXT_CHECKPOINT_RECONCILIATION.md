# Reconciliation — Neon next-checkpoint review

Review: `NEON_NEXT_CHECKPOINT_REVIEW_20261215.md`

## Accepted findings

- The three-item listening lead is `INCONCLUSIVE`, not a promotion: the
  single-listener comparison is unblinded and A0/A1 share the relevant recipe
  changes.
- The Czech non-cap result still contains a multi-second tail, so cap rate is
  not a sufficient EOS or completion metric.
- The Italian `000067` duration match is compatible with global/local timing,
  but the current pause instrument does not demonstrate localized boundary
  control.
- Prompt hygiene is a plausible, cheap confound, especially for the Czech
  self-split prompt; it must be tested before an EOS training intervention.
- The MIT candidate's unresolved 623/4,087 routed rows create a non-random
  data-drop confound; no MIT training is justified on the current split.

## Accepted actions

The proposed decision block adopts the calibrated VAD/alignment gate,
teacher-forced EOS/attention traces, prompt trim/swap factorial, and paired
127-row readout before training. It also keeps the frozen EOS threshold and
separates the MIT route from the prosody/EOS route.

## Deliberate scope difference

Neon gave a broad conditional training ceiling of up to 16 GPU-hours for a
future 4k–8k-step pair plus evaluation. The cumulative proposal uses a tighter
4.8 GPU-hour ceiling, based on the observed G1/A0/A1 throughput and the goal of
a short release-oriented matched test. This estimate is **UNVERIFIED** until
the worker smoke and budget guard report it; it cannot be used to bypass a
queue or ledger gate.

## Not verified

No calibrated VAD/forced alignment, target-pool tail census, prompt causal
intervention, EOS retraining, MIT acoustic superiority, G1.1 checkpoint or
public release was performed by this review.
