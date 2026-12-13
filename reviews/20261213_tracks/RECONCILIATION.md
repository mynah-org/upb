# Scientific review of the supervised track's readings (Neon, high effort, 13 December) — dispositions

`PROMPT.md`, `NEON.md`. One pass.
| point of the review | disposition |
|---|---|
| 3,000 steps is defensible only as a provisional ceiling on the fixed-replay recipe; the paired parent table settles 3,000 against 4,000 | DONE: paired table run (`docs/SUPERVISED_TRACK.md` 16.1, third reading): Swahili +0.086 and +0.083 at 4,000 with intervals excluding zero, +0.031 and +0.046 at 3,000 |
| cause 1 of the Swahili loss: its share or profile in the replay pool | share REJECTED with evidence: the capped pool is not stratified and Swahili has the largest share (623 of 2,997). Its duration and speaker profile are not audited yet |
| cause 2: the same pool re-read as steps double; free check: Swahili under the French donor | ADOPTED as a reading addition to block F2 (17.1); and block R1 (section 18) tests the pool size directly |
| cause 3: interference from Kabyle; check: phone-level confusions of the Swahili recognitions | OPEN (CPU, existing files) |
| cause 4: recogniser artefact; check: per-sentence distribution and listening to the largest deltas | OPEN (the sentence-level table exists; listening is the owner's or a later pack) |
| cause 5: EMA window; check: raw panels at 4,000 | OPEN (a 5-minute generation per seed; not queued tonight) |
| experiment R1: reuse the curve as baseline, a larger untargeted pool, a targeted pool of equal size | PARTLY ADOPTED: the larger pool is pre-registered and queued (section 18, the review's pass rule); the targeted pool is written only if it fails, after the audits above |
| raw / EMA: fork from the parent's exported weights; evaluate both sets of a candidate on the complete gate suite; default EMA on a null difference | ADOPTED as the working rule (section 14 item 2 stays open until the gates exist); a fork ablation is not planned yet |
| block F2's table is not sufficient for a joint run: step 3,000 absent; Swahili; joint exposure | ADOPTED as reading additions 17.1; step 3,000 generations queued |
| minimum effective dose | recorded; no new experiment tonight |
