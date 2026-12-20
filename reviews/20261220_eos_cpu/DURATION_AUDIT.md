# Duration / speech-rate pool audit — Neon #16 Q2 test (2026-12-20)

Script `duration_rate_audit.py` on dgx2 (cpu.sh), 0 GPU-h.
Phones = IPA chars minus stress/space (Q3-3 proxy).

| pool | n | speakers | dur med (p25-p75) s | rate med (p25-p75) ph/s |
|---|---|---|---|---|
| AR donor | 10074 | 159 | 3.71 (2.81-5.17) | 10.45 (8.73-12.15) |
| PT replay slice | 196 | 28 | 14.05 (12.07-17.25) | 9.74 (8.59-10.99) |
| PV replay (non-PT) | 2825 | 1986 | 7.97 (3.99-12.39) | 11.13 (9.42-12.84) |
| PT11 eval | 100 | 14 | 12.11 (11.18-13.15) | 10.42 (9.55-11.99) |
| PV11 eval | 202 | 183 | 5.11 (3.67-6.92) | 9.76 (8.15-11.63) |

## Reading (HYPOTHESIS strengthened, not proven)

AR donor utterances are ~4× shorter than PT replay/eval utterances
at similar phone rate (AR is not faster than PV; PT is slowest).
A duration-sensitive EOS prior trained with 25% short AR targets
for 2000 steps shifts earlier — predicting exactly the observed
joint pattern: PV late-stop DOWN (.50→.36, B3b) and PT
premature-stop UP (.17→.30), with long-duration PT eval items
hurt most. Combined with Q3-3 (late=fast items, early=slow items),
the stop decision behaves substantially like an elapsed-duration
prior rather than content-completion tracking.

Discriminators queued: R1@2000 EOS (seed variance), D3a EOS
trajectory 1000/2000/3000 (dose monotonicity). If confirmed,
candidate EOS arm = duration/rate-balanced replay curation or
rollout-state content-progress supervision (Neon #16 Q2) — not
trimming, not bias. Audit alone does not prove causation
(pool durations confound with language identity).
