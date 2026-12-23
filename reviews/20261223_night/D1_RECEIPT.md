# D1 receipt — §69c fix-only sweep on real PT speech (2026-12-23 night, dgx1)

Question (preregistered §69c, `docs/SUPERVISED_TRACK.md`): does the
S69-04 span-indexing fix restore lv60 front-end calibration on real PT
speech, and does a front-end lock under the §69c rule (AUC >= 0.80
overall AND >= 0.70 per vowel pair with >= 30 held segments; lowest
passing layer, mean preferred over centre3 at equal layer)?

Run: fixed `sweep69c.py` (sha `707750fe…`, deployed D0) via `cpu.sh` on
dgx1, pool `replay_pvdeespt_trim.jsonl` PT rows (196 rows), lv60 snapshot
`ae45363b…`, STIT pin current src. Split: md5(speaker) % 3 == 0 held out
(identical rule to §69b/§69c original). Output:
`~/upb-runtime/d1_sweep69c_out.json` (copied to Mac `/tmp` for analysis;
numbers below are read from that file).

## Results (fixed code)

| layer | AUC overall | ɐ pair AUC (n held) |
|---|---|---|
| 6 | 0.926 | 0.937 (171) |
| 8 | 0.947 | 0.965 (171) |
| 10 | 0.940 | 0.955 (171) |
| 12 | 0.936 | 0.944 (171) |
| 16 | 0.960 | 0.970 (171) |
| 20 | 0.944 | 0.950 (171) |

Segments: 3621 total (train 2610 / held 1011), nasal 106 pooled.
Reasons: `align_abstain 138` (row-level map/alignment abstentions);
**empty_span abstentions: 0** (the buggy run recorded 1816).
Span length: median 1 frame, p10 1 — lv60 CTC peakiness is real even
with correct spans; mean and centre3 poolings are therefore identical
features (span of 1 frame), which the identical AUCs confirm.

## Lock decision (preregistered rule)

- Overall AUC >= 0.80: every layer passes (0.926–0.960).
- Per-pair >= 0.70 for pairs with >= 30 held segments and both classes:
  only ɐ qualifies (171 held, AUC >= 0.937 at every layer). Other pairs
  have < 30 held segments or a single held class after alignment
  survival (106 pooled nasals over 7 pairs, held subset smaller) and are
  excluded by the preregistered rule — they are NOT evidence of failure,
  and NOT evidence of success either (see caveats).
- Lowest passing layer = 6; mean preferred over centre3 (identical here).
  **Locked front-end: layer 6, mean pooling.**

## Attribution control (same pool, buggy replica) — exact

A replica of the pre-fix sweep (single-line mutation back to
`s == 2*j+1`, the exact line changed in commit `89cab852`) was run on
the same pool/args (`d1_sweep69c_buggy_out.json`). Its output is
**dict-equal to the original buggy §69c output** (`sweep69c_out.json`):
same pool (`replay_pvdeespt_trim` PT rows), AUCs identical to all
digits (6_mean 0.5787900526064085), segments 1805, nasal 58,
empty_span 1816. The one-line indexing change alone moves AUC
0.53–0.58 -> 0.93–0.96, empty-span abstentions 1816 -> 0, and surviving
segments 1805 -> 3621. Attribution is therefore exact, not confounded:
the §69/§69b/§69c calibration failures were caused by the consumer
indexing bug on this pool. (Span-length median stays 1 in both: the
buggy indexing kept only coincidentally-indexed frames, which are
1-frame peaks; the fix recovers the full segment set, whose median
span is still 1 frame because lv60 CTC is peaky.)

## Caveats (load-bearing)

1. **Per-pair coverage is thin** (see lock section): only ɐ qualifies
   for the per-pair gate. The lock is for the overall front-end plus
   the ɐ pair; §70's cleaner-anchor calibration in B must not read
   other pairs as calibrated.
2. **Per-pair coverage is thin**: only ɐ clears n>=30 held. The lock is
   a lock for the overall front-end plus the ɐ pair; §70's cleaner-
   anchor calibration in B must not read other pairs as calibrated.
3. **1-frame spans**: features are CTC-peak single-frame samples.
   Calibration succeeds, but the measurer reads peak-frame identity,
   not segment-average acoustics; windowing (§69d peak-window) remains
   an alternative front-end, not a correction.
4. **ũ collision** (D0): lv60 vocab has both `ũ` (191) and `ũ` (374).
   The sweep's nasal counts for the u pair are not separately gated
   (n<30 held), so the lock does not depend on resolving it; the locked
   scorer must still report ũ-pair behaviour explicitly.

## Next

Locked scoring of steered cells with `acoustic_probe69c.py` at
(layer 6, mean): decide69c gates (G_ac sign/consistency, anchor
distribution overlap, dM(C1-C9) >= 0.25*G_ac, muffled control,
non-target preservation; random control NOT RUN without a GPU cell —
reported as weakening SUPPORTED to descriptive if absent).
