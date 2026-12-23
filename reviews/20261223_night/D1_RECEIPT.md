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

1. **Per-pair coverage is thin**: only ɐ clears n>=30 held. The lock is
   a lock for the overall front-end plus the ɐ pair; §70's cleaner-
   anchor calibration in B must not read other pairs as calibrated.
2. **1-frame spans**: features are CTC-peak single-frame samples.
   Calibration succeeds, but the measurer reads peak-frame identity,
   not segment-average acoustics; windowing (§69d peak-window) remains
   an alternative front-end, not a correction.
3. **ũ collision** (D0): lv60 vocab has both `ũ` (191) and `ũ` (374).
   The sweep's nasal counts for the u pair are not separately gated
   (n<30 held), so the lock does not depend on resolving it; the locked
   scorer must still report ũ-pair behaviour explicitly.

## Locked steered-cell scoring — verdict INCONCLUSIVE-measurer-calibration

`acoustic_probe69c.py` at (layer 6, mean), panel `pt_nasal_pairs.jsonl`,
output `d1_probe69c_out.json`. Preregistered `decide69c` verdict:

- Coverage 8/15 anchors and all-sources (7 pairs `unmapped_or_dropped`:
  PT nasal phones absent from the lv60 vocab — the same 7 as §69).
  Coverage gate passes (8/15 >= 50%).
- Calibration: G_ac = +5.13 (median clean_mod − clean_host), sign
  positive 6/8 (gate >= 75% met exactly), **anchor_in_real_iqr = False**
  → calibration gate fails → verdict **INCONCLUSIVE-measurer-calibration**.
  Per the locked rule the steered contrasts are NOT judged.

Descriptive only (recorded for diagnosis, NOT evidence, gates not run):
C9 median equals clean_host median (−7.47; identity sanity holds);
C1−C9 median +6.59 (6/8 positive, descriptively ≈1.28×G_ac);
C1−C3 median −0.07 (4/8 — descriptively no C1-over-C3 separation, a
specificity concern if calibration is ever repaired); C2−C9 median
−0.61 (4/8); non-target dM median −0.02; muffled control median −1.03;
random control NOT RUN (needs a GPU cell; absence alone would cap any
SUPPORTED at descriptive).

Diagnosis hypotheses for the IQR failure (unverified): synthetic anchor
scores are domain-shifted vs held-out real-speech scores (clean_host
median −7.47, clean_mod +2.90 on the LDA scale), so the 1.5×IQR overlap
gate fails even though within-synthetic contrasts are large and
sign-consistent. Discriminating this needs the held-out real score
percentiles alongside anchor medians (not saved by probe69c; a
training-only diagnostic rerun is a defined follow-up, CPU ~9 min).

Consequences: the acoustic leg remains **not SUPPORTED**; §70 stays
blocked (also per Neon Q1 scope: cross-vowel calibration unproven).
Neither is this a NEGATIVE-acoustic result — the equivalence-bound
path was not reached because calibration failed first. Next evidence
in order: D1b LOVPO/per-pair audit (running), anchor domain-shift
diagnostic, random control cell (GPU queue) only if calibration is
repaired by a preregistered amendment — gates are not lowered
post-hoc to convert this verdict.

## D1b LOVPO / per-pair audit (Neon Q1 follow-up, same pool)

Script `lovpo_audit.py` (independent re-extraction, fixed convention),
output `d1_lovpo_out.json`. Findings:

- Per-pair held AUCs: only the schwa pair has both classes held
  (21 nasal / 150 oral; AUC 0.904 at L6 rising to 0.959 at L16 —
  small extraction differences vs the sweep's 0.937 at L6 do not
  affect any gate). u-tilde pair: 11 nasal / 0 oral held; o-tilde:
  2/0; a/e/i pairs: 0 nasal held. No other pair is gated, confirmed
  under independent extraction.
- Pooled non-schwa AUC 0.90-0.94 is NOT within-pair evidence: the
  "rest" pool mixes nasal tokens of orphan bases (u-tilde, o-tilde
  precomposed glyphs do not base-match their oral counterparts under
  combining-mark stripping) against all oral vowels.
- LOVPO transfer is asymmetric: fit-schwa -> test-rest AUC 0.83-0.89
  across layers; fit-rest -> test-schwa 0.54-0.69. A schwa-trained
  direction transfers to unseen vowel pairs far better than the
  reverse; the pooled direction is schwa-dominated.
- Context stratification is vacuous on held-out data: zero held
  segments have a nasalised preceding phone (ctx nasal-adjacent n=0),
  so no context claim is licensed either way.

Disposition: Neon Q1 scope restriction stands (lock = overall+schwa,
~not~ calibrated for other pairs or sec.70). LOVPO schwa->rest transfer
(0.83-0.89) is encouraging but confounded as noted; a clean cross-pair
claim needs held nasals for >=2 more pairs (speaker-disjoint data
with ã/ẽ/ĩ/ũ/õ nasals held out) — a data/cardinality problem, not a
threshold problem.
