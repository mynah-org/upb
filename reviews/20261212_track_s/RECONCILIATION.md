# Reconciliation of the independent review of Track S (2026-12-12)

Reviewer: Neon, high effort; it read `acquire3.py`, `train.py`, `encoder.py` and the supplied records, ran nothing.
Its literature list was not checked reference by reference: it is the reviewer's, quoted as such.

| # | finding | class | disposition |
|---|---|---|---|
| 1 | the project over-emphasised held-out composition; no plain supervised run exists on the anchor | E | ACCEPTED: `K0` launched as the first run of Track S (section 9) |
| 2 | the anchor is not validated as a TTS beyond a recogniser that is blind on hi, xh, yo | E | ACCEPTED: anchor audit added before any generation (section 10.6); the matched panel is its first part |
| 3 | the legacy record narrows the hypothesis: 4-8 h languages kept large gaps; cloned voices much worse | E | ACCEPTED: written into the document; a distant language is the conditional arm when French passes |
| 4 | "7.5 times fewer draws" compares two recognisers; Mixed23's xh / sn row has no metric | E | ACCEPTED: the comparison is labelled not comparable in section 2's readings (it already said "not a proof"); the Mixed23 row stays as a training fact only |
| 5 | EMA restart at a fork (decay 2/11 at step 1) | E, verified in `train.py` | ACCEPTED: ledger finding; not changed in revision 5 (pinned). Readouts of cycle NC1 use RAW weights, so they are not affected; EMA readouts of acquisition arms and any export of an arm are |
| 6 | constant learning rate, flow-batch multiplier 1 by default, encoder at 20 times the backbone's rate | E | PARTLY: the cycle's recipes already pass multiplier 4; cool-down and encoder rate go into the stabilised-recipe arm, not into `K0` (matched to the seen arm) |
| 7 | donor and replay draws share one random stream: "identical replay rows" is false across arms | E, verified | ACCEPTED: the claim is withdrawn in the document; a per-stream generator is a trainer change (next revision) |
| 8 | `S0` draws twice the replay rows per step | E | ACCEPTED: `S0` is described as a continuation-drift control, not an identical-replay arm |
| 9 | exposure arithmetic wrong by 3x; reader-balanced 1 h breaks prompt assignment | E, verified (4,832 rows / 20 h) | ACCEPTED: corrected; reader cap added |
| 10 | French cannot answer whether the twin term is needed; Kabyle can | E | ACCEPTED: order changed |
| 11 | dose confounded with passes; checkpoints at 250 / 333 / 500 / 750 / 1,000 separate them at no extra training | H | ACCEPTED |
| 12 | rules underpowered (60 sentences, 27 per language, aggregate cap rule, two-seed range) | E | ACCEPTED: rules replaced (section 10.4); `K0`'s own coarse bar is stated as coarse |
| 13 | selection: matched pool, hours, readers and duration buckets; contextual units; quality pre-filter; CPU headroom check first | E / H | ACCEPTED: `stit.select` has contexts, speaker cap, duration limits and exclusions; duration-bucket quotas and a quality pre-filter are the next items of STIT's coverage-engine plan; the CPU headroom check precedes any `P1` run |
| 14 | replay bank size and validation (30-60 min per language, at least 10-20 speakers, short and long rows, regression slots; three-way comparison) | H | ACCEPTED as the design of replay bank v1 |
| 15 | missing gates (cross-lingual cloning, new-phone confusion, cumulative drift, trailing silence, evaluator calibration, leakage / licence, null language) | E | ACCEPTED: added (section 10.5) |
| 16 | two-tier retention testing | H | ACCEPTED |
| 17 | risks: compounding stopping failure; rank-16 language FiLM and shrinking replay share per language; speaker-language leakage from single-corpus additions; evaluator circularity; licence tainting; G2P drift | E / H | RECORDED in the document's risk list by reference; the FiLM rank and the replay share per language become measurements of the second expansion |
| 18 | benchmark the feature encoder against the legacy tokenizer / atomic encoder under supervised expansion | H | DEFERRED: a real gap; it needs a matched training of a second encoder arm on the same expansion (about 0.5 GPU-hours per arm), outside this authorisation's remainder |
| 19 | versioned IPA / G2P contract across espeak and rule-table languages | H | DEFERRED: belongs to the release policy's open item on the feature-mapping contract |
| 20 | keep revision 6 in Track C; graduation rule; composition probe per generation | H | ACCEPTED |
| 21 | readout cost of the pilot likely optimistic | H | ACCEPTED: dev losses at intermediate checkpoints, generation at the last and the best |
