# Neon reconciliation — EOS redesign candidates (2026-12-28)

Neon bundle: NEON_BUNDLE.md (5 files, marker confirmed). Answer:
NEON_ANSWER.md. Subagent A ranking (EOS_CANDIDATE_MECHANISMS.md):
D factorised > A joint aux > C monotonic > B recurrent > E NeuTTS events.
Neon ranking below. Disposition per candidate:

| Candidate | Neon | Coordinator disposition |
|---|---|---|
| **#6 IPA-prefix attention-cursor diagnostic + on-manifold flow-feedback training (NEW)** | PURSUE FIRST (0.1–0.2 GPU-h diag; ~2 GPU-h training) | **ADOPT as P0 LAN experiment.** Attention-cursor readout on existing captures is cheap and unprobed; on-manifold feedback directly targets the measured RT→GENflow/TF→free shift (0.446/0.639) that killed G2b. No words[] dependency, no inference module. |
| Factorised linguistic-completion × acoustic-ending heads | PURSUE SECOND (Stage-0 taxonomy first; internal heads only; reject external SSL verifier at serving) | **ADOPT as P1.** Precondition now measured (Track B): dominant pathology is complete+excess terminal silence (19.8% of 96) — boundary/tail errors are substantial, so the factorised test is triggered. Stage-0 taxonomy: reviews/20261228_forensics/. |
| Joint progress/on-track aux supervision (backbone-adapted) | CONDITIONAL after words[] QA; Stop-Gradient Twin form | **CONDITIONAL P2.** Blocked on C-3 (words[] QA closure incl. EN anomaly) on LAN. Twin form adopted (head-discarded vs head-trained free-run comparison is the discriminating control). |
| Boundary/event prediction coupled into acoustics | DEFER (gated on uncoupled success) | **DEFER.** Agreed; 80 ms frame collisions + second exposure-bias loop. |
| Monotonic soft alignment (3B) | DEFER (fallback if attention cursor weak/non-monotonic) | **FALLBACK.** CPU prototype exists (proto/monotonic_tracker.py, 10 tests) as diagnostic only. |
| NeuTTS-style interleaved events + hard FSM (3A) | REJECT-FOR-NOW | **REJECTED for now.** Symbolic-completion illusion + missing NeuTTS scaffolding (20 ms offsets, 3-branch CFG, timed prefill) make retrofit cost/ risk disproportionate. Ideas-only remains. |
| Recurrent temporal state in-loop | REJECT-AS-SPECIFIED | **REJECTED.** Unmotivated by FREEZE/RATE/TRUNC causal evidence; amplifies exposure bias instead of fixing shift. Revisit only for long/repetitive failures vs parameter-matched stateless control. |

Point of agreement with Neon §1: S74-05+S74-08 abandon *linear
final-layer/EOS-tap probes and TF-only-trained probes*, not readouts
as a class — the #6 diagnostic is precisely a readout on a different
signal (prefix attention mass), in-domain.

## LAN queue order (next window)

P0: attention-cursor diagnostic on existing captures (CPU/GPU-light)
→ on-manifold flow-feedback training screen (~2 GPU-h, matched
control, retention guard).
P1: factorised completion×acoustic-end heads (~1.5 GPU-h) informed
by taxonomy shares; terminal-silence mitigation baseline
(forensics mitigation.py) as serving-side comparator.
P2 (after C-3 words QA): stop-gradient twin aux screen (~2 GPU-h).
Deferred/rejected as above.
