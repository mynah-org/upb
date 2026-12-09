# G2PMT readout - EXPLORATORY interpretation note (next to the preregistered verdict; READOUT.json unchanged)

Preregistered verdict (as recorded, unchanged): DECISION FAIL - yo median NEW/OLD duration ratio .865 < .90.

EXPLORATORY: the duration bound was triggered by trailing silence in the OLD arm (yo mean trail OLD 7.1 s vs NEW 3.1 s),
with effective speech NEW/OLD = 1.017 [.93, 1.10]; the preregistered metric (total wav seconds) therefore measured an EOS /
stop difference, not a speech-rate or omission regression (CER and word deletions by position unchanged; YO_DURATION_DECOMP.md).

yo trailing silence by arm and seed (speech_bounds/0 energy estimates; mean over 24 clips each):

| arm | seed 5 trail s | seed 6 trail s | seed 5 speech s | seed 6 speech s |
|---|---|---|---|---|
| BASE (N@14250; seed 5 = archived E/N, seed 6 = BASE6) | 4.96 | 4.06 | 11.81 | 12.22 |
| OLD (raw 16250) | 5.02 | 9.15 | 11.18 | 11.24 |
| NEW (raw 16250) | 3.08 | 3.09 | 12.00 | 11.19 |

Which arm is anomalous: OLD seed 6 (9.15 s trail, about twice BASE6's 4.06 s and OLD seed 5's 5.02 s). NEW trails about
1-2 s LESS than BASE in both seeds, i.e. NEW also stops earlier than the base model. Both deviations are stop-time
effects, not speech-length effects. One training seed per arm; NOT VERIFIED by listening.
