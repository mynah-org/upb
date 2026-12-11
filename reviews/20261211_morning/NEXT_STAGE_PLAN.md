# Next-stage plan (2026-12-11; nothing here is queued or authorised)

Budget: 36 GPU-hours authorised, about 34 consumed when the morning queue ends. Everything below needs a new authorisation.
Estimates from measured durations: acquisition training 0.28 h (donor) / 0.16 h (control), standard readout 0.2–0.3 h,
held-out panel readout 0.1–0.15 h (job wall time, as the budget guard counts it).

## Order and conditional branches

| # | work | precondition | GPU-h | branch on the result |
|---|---|---|---|---|
| 0 | CPU: probe the kept training audio for emphatic z; consonant identity (voicing, place) of the realised zˤ on existing audio; plain-z false alarm on the standard panel rows without zˤ | none | 0 | if the realised segment is not a voiced alveolar fricative, or kept rows carry many emphatic z: the claim narrows to "pharyngealisation transfers", steps 1–4 keep their value |
| 1 | Inference-only causal checks on `R10-HYBRID-XZ`: modifier feature of zˤ zeroed; interaction term zeroed; pseudo-emphatics absent from Kabyle (dˤ, lˤ); carrier pairs without other emphatics; parents with raw weights; non-Kabyle prompts | an evaluator option for feature interventions and free-text rows: new evaluation code, independent review, end-to-end smoke | 1.0 | modifier zeroed and recall collapses → mechanism located; no collapse → the result is not the modifier lane: stop before step 3 and re-examine |
| 2 | Analogical atomic control: row(zˤ) = row(z) + mean[row(Xˤ) − row(X)] in a DERIVED copy of the atomic held-out checkpoint (never the parent); panel + standard readout. Tool: a checkpoint-derivation script with the equality proof for every other tensor; the encoder analogy diagnostic `upbn/analogy.py` first (CPU) | review of the derivation tool; CPU run under the memory guard | 0.4 | atomic-analogy recall near hybrid → learned rows already carry the offset: the hybrid advantage is "free" structure, not capacity to compose; near the floor → supports the hypothesis |
| 3 | Replication: hybrid, flat, shuffled seen + held-out arms on seeds 2 and 3 (flat seed 3 exists) | a ledger stage for the replication (same commands as C6ZH / C6ZS with another seed), the current ledger installed on the workers with its test evidence | 5.5 | 3 of 3 hybrid seeds above their shuffled twins → replicated; mixed → report the variance, no claim |
| 4 | Second held-out segment: sˤ (same lane; 60 evaluation tokens, validated probe, panel by `build_xz_panel2.py`), then q (place lane, 444 tokens) for hybrid / flat / shuffled | step 3 not negative | 4.5 | sˤ transfers and q does not → modifier-lane composition only; both → general |
| 5 | EOS: D1-style refit of the 1,025-parameter head on the model's own free-running states for two arms; free-running confirmation with `eos/truncation_check.py` (exact screen + paired trailing deletions), acquisition recall and preservation re-read | trajectory dump ported to the native evaluator (review + smoke) | 2.0 | caps removed with recall, completeness and retention intact → refit becomes the last step of every arm; else the trimmed-target question (RV-07) is next |

Total 13.4 GPU-hours for 1–5. Not proposed: trainer changes, hyperparameter sweeps, more recipe variants.

## Infrastructure that must exist first (CPU, reviewable)

- Evaluator path for rows without a target recording (free-text cases, minimal pairs) and for feature interventions.
- Ledger stages for the replications; workers' ledger updated from 218 to the current findings with TESTS evidence.
- One scorer version on both workers (OWN-41).
- Listening laboratory: Mixed23 baseline generations of the focus panels through the legacy path; human references from
  Wikimedia Commons / Lingua Libre with their licence and attribution (none is cited today: only evaluation recordings).
