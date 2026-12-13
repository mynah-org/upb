# Track C: the extra-high review of 13 December, point by point

`PROMPT.md`, `NEON.md` (Neon, effort extra high; the bundle held readout sections 13, 15, 33, the probe, the encoder
and the variant sketch — it did NOT hold section 28.4, the encoder / backbone swaps, which matters below).
| point of the review | class | what was done |
|---|---|---|
| 1. The first probe's reading "the normalisation is not operative" rests on a scale-blind measure; "share of the base direction" is not recoverability; the probe ran with the null language and one-segment sequences | CONFIRMED NEW | readout 33.1 (withdrawn and restated); probe P2 written on the right quantity, with the language and real sentences (readout 36) |
| 2. Mechanism ranking: backbone first, encoder context layers second, front geometry third | **REJECTED WITH EVIDENCE for the first place** | the swaps of readout 28.4 already show that seed 2's ENCODER carries the base loss on either other backbone, and 28.5 that a lower strength restores the base. The review was not given that section (the coordinator's omission in the bundle). Readout 36.1 |
| 3. Variant V1 changes little of what reaches the backbone, the interaction term reads the modifier bits, two changes at once; re-initialising the front on the anchor is not a valid test | CONFIRMED NEW | the variant is not pursued as written (`docs/NEXT_CYCLE.md`) |
| 3. A split-subspace variant with a bounded modifier share | UNVERIFIED HYPOTHESIS | not started: nothing measured so far shows which property of seed 2's encoder causes the loss |
| 4. Tonight's experiment: plain supervision on the joint holdout {zˤ, sˤ}, two seeds, strength sweep, raw weights | CONFIRMED (adopted) | block C1, pre-registered, verified by a second reviewer and queued (`docs/NEXT_CYCLE.md`, `specs/`) |
| 5. What must not be claimed | CONFIRMED | carried into block C1 and readouts 33.1, 36 |
| 6. EMA: partial average, noisy constant-rate path, or lag; module swaps and an earlier raw checkpoint as the test | PARTIALLY CORRECT | the EMA holds every trainable tensor (checked: key audit of the checkpoint); the module mixes are pre-registered and queued (`docs/SUPERVISED_TRACK.md` 14.2); the encoder is where raw and EMA differ most (2-6 % against 0.3 % for the backbone) |
| CPU contextual probe of the encoder | DONE | readout 36: equal across seeds on its linear measures — which, with 28.4, means those measures miss the operative difference (36.1) |
