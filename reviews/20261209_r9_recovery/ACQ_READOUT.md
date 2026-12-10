# Kabyle admission screen — readouts (append-only)

Tool: `experiments/r9/acq/acq_table.py` (read-only). Probes decide only in validated cells (q|k, sˤ|s, zˤ|z, ħ|h,
ħ|χ, ʕ|ħ); tˤ|t, ðˤ|ð and ʕ|ʁ are REJECTED by calibration and are not read. Values: rate judged marked on the
marked phone / on its plain twin, in-donor, held-out speakers, 400 generated items, cfg 2, raw weights of the
parent. Real-speech reference of the same scorer: q|k .97/.00, sˤ|s .78/.07, zˤ|z .95/.04, ħ|h 1.00/.08,
ħ|χ 1.00/.03, ʕ|ħ 1.00/.04.

## 2026-12-09 20:20 UTC — first 1,000-step arms (MEASURED)

| arm | q\|k | sˤ\|s (n 9) | zˤ\|z (n 19) | ħ\|h (plain n 13) | ħ\|χ | ʕ\|ħ | preserve PER (8 lang.) | caps /188 |
|---|---|---|---|---|---|---|---|---|
| FLAT-P (parent)        | .15/.03 | .44/.15 | .47/.24 | .83/.61 | .70/.59 | .97/.51 | .315 | 8 |
| FLAT-A0 (replay only)  | .06/.00 | .44/.18 | .21/.26 | .87/.31 | .66/.62 | .97/.38 | .324 | 16 |
| FLAT-A1 (encoder only) | .11/.00 | .22/.06 | .16/.11 | .57/.31 | .93/.82 | .97/.26 | .310 | 7 |
| FLAT-A2 (selective)    | .07/.00 | .44/.07 | .53/.17 | .81/.46 | .89/.65 | 1.00/.13 | .318 | 7 |
| HYBRID-P (parent)      | .14/.00 | .33/.09 | .10/.26 | .74/.31 | .89/.79 | .98/.45 | .308 | 34 |
| HYBRID-A0 (replay only)| .06/.00 | .00/.11 | .10/.17 | .81/.31 | .74/.62 | .98/.34 | .333 | 25 |

Host reuse, usable cells (q|k 32 pairs, zˤ|z 21 pairs), host voice and Kabyle voice: d within [-.06, +.16] in
every arm, every interval touching 0 except FLAT-P q|k host (+.16 [.03, .28], a parent that never saw Kabyle:
a false-alarm level of the probe on generated audio, not reuse).

Readings:
- q|k is NOT acquired by 1,000 steps of the selective scope in the flat arm (.07 against .97 on real speech),
  with a probe that separates perfectly on real speech. Donor dev flow loss was still falling (.271 -> .241).
- ʕ|ħ: the marked rate was already at ceiling in the parent; what moved is the plain twin's false alarm
  (.51 -> .13 in A2; .38 with replay only, .26 with the encoder only). The parent's "ʕ" result is therefore not
  evidence of a pharyngeal: without the twin it would have been read as acquired before training.
- ħ|h and ħ|χ: plain twins are judged marked at .3 - .8 in every arm: no specificity; not acquisition.
- Checkpoint-to-checkpoint noise is large in the small cells (replay only moves ħ|h plain from .61 to .31).
- Preservation: no arm crosses the harm margin on PER (+.05). FLAT-A0 doubles the caps (8 -> 16; rw 5, sw 6),
  under the +.05 cap margin (16/188 = .085 vs .043: +.043); recorded, see `EOS_INVESTIGATION.md`.
- The hybrid parent caps 34/188 on this panel with raw weights (flat: 8), spread over all languages (en 9/24).
- Nothing here separates hybrid_v3 from flat_v2 yet: the hybrid acquisition arm A2 has not been read
  (its chain lost 55 minutes to a power cut on its worker; the A1 readout is being regenerated).

Follow-up queued (`acq/queue_acq_dose.py`): A2L = A2 unchanged for 4,000 steps, read at 2,000 and 4,000, both
parents. The pre-registered arms A2K ... A6 stay queued unchanged; their comparisons are with A2 at equal dose.

## Correction after the independent review (2026-12-09 ≈21:20 UTC; the text above is kept as first written)

Three statements above are wrong and one number is mislabelled (`reviews/20261209_neon_r9_review/VERIFICATION.md`):
"400 generated items" is 200 generated + 200 real references on one noise stream; ðˤ|ð and ʕ|ʁ are NOT rejected
(validated in medial / final and initial / medial cells; only tˤ|t is rejected); preservation PER was averaged
over all eight languages including three whose real-speech floor fails. Re-read with the fixed table
(valid languages cs, en, it, sw, xh; marked / plain rates; real reference in brackets):

| stage | q|k (.97/.00) | ðˤ|ð final (.90/.13) | ðˤ|ð medial (.77/.09) | ħ|h (1.00/.08) | ʕ|ħ (1.00/.04) | zˤ|z (.95/.04) | preserve PER | caps |
|---|---|---|---|---|---|---|---|---|
| FLAT-P | .15/.03 | .30/.13 | .35/.04 | .83/.61 | .97/.51 | .47/.24 | .242 | 8/188 |
| FLAT-A0 replay only | .06/.00 | .47/.14 | .41/.09 | .87/.31 | .97/.38 | .21/.26 | .249 | 16/188 |
| FLAT-A1 encoder only | .11/.00 | .40/.13 | .35/.09 | .57/.31 | .97/.26 | .16/.11 | .236 | 7/188 |
| FLAT-A2 selective | .07/.00 | .60/.10 | .41/.09 | .81/.46 | 1.00/.13 | .53/.17 | .248 | 7/188 |
| FLAT-A2K + twin margin | .18/.03 | .77/.00 | .53/.00 | .85/.00 | .95/.11 | .37/.02 | .273 | 16/188 (yo 13/24) |
| HYBRID-P | .14/.00 | .10/.10 | .18/.09 | .74/.31 | .98/.45 | .10/.26 | .234 | 34/188 |
| HYBRID-A0 | .06/.00 | .23/.14 | .18/.04 | .81/.31 | .98/.34 | .10/.17 | .262 | 25/188 |

Readings (one noise stream, small cells: descriptive):
1. The twin-margin arm (A2K) is the first to move both sides: ðˤ|ð final .77 with no false alarm (real .90/.13),
   ħ|h .85/.00 (real 1.00/.08). Target recall and twin false alarms both improve, which is what acquisition
   requires. It costs preservation (+.03 PER on the valid languages, xh .32 -> .39, en .21 -> .27) and Yoruba
   stopping (13/24 capped). It was trained with the margin defect of finding E6 (noisier margin, same direction).
2. q|k stays unacquired in every arm (.06 - .18) although q is frequent in the donor rows (926 tokens in 3 000
   rows). Dose (A2L) and scope (A4) are the queued tests. The label count rules out raw scarcity only: effective
   exposure, the contexts q occurs in and label quality remain open (owner, 2026-12-09).
3. Replay alone (A0) moves several cells by .1 - .3 (ħ|h plain .61 -> .31, zˤ marked .47 -> .21): differences of
   that size between arms are within what a 1K-step fork does without any donor signal.
4. The hybrid screen starts from raw parent weights that cap 34/188; hybrid-vs-flat at this stage compares
   parents in different stopping states as much as encoders.

Follow-up queued 2026-12-09 ≈22:00 UTC (second worker): A2K is kept as the promising candidate as it is. Repeats
with the review's defects removed (twin loss restores the flow-time generator; fork from the parent EMA): `A2K2`
a-priori selective scope, `A4K` joint scope with the twin margin only, `A6E` scope from this parent's gradient
anatomy; `PE` = the parent EMA readout as their floor. Three sentinel readouts of arms without q acquisition are
HELD (not removed) to make room. The hybrid repeats wait for the interaction-residual diagnostic.

Hybrid encoder-only arm (`ACQ-HYBRID-A1`, 22:22 UTC; marked / plain, one stream): ðˤ|ð final .57/.06 and medial
.59/.04 from the hybrid parent's .10/.10 and .18/.09, with preservation unchanged (.235 against .234 on the valid
languages) and the parent's caps unchanged (33/188). The flat encoder-only arm moved the same cells from
.30/.13 to .40/.13 and from .35/.04 to .35/.09. Encoder-only access to ðˤ is larger in the hybrid arm; small
cells, raw parents in different stopping states, one stream: a lead for the composition question (A2X), not a
result. q|k stays at .10/.03.

## Readouts of 2026-12-09 22:53 - 23:48 UTC (one stream, 1K steps, raw parents; marked / plain)

| stage | q|k | ðˤ|ð final | ðˤ|ð medial | zˤ|z | ħ|h | ʕ|ħ | preserve PER | caps |
|---|---|---|---|---|---|---|---|---|
| real reference | .97/.00 | .90/.13 | .77/.09 | .95/.04 | 1.00/.08 | 1.00/.04 | | |
| HYBRID-P | .14/.00 | .10/.10 | .18/.09 | .10/.26 | .74/.31 | .98/.45 | .234 | 34/188 |
| HYBRID-A1 encoder only | .10/.03 | .57/.06 | .59/.04 | .32/.07 | .47/.15 | .88/.38 | .235 | 33/188 |
| HYBRID-A2 selective | .17/.03 | .80/.10 | .77/.00 | .58/.11 | .81/.46 | 1.00/.09 | .247 | 21/188 |
| FLAT-A2 selective (for comparison) | .07/.00 | .60/.10 | .41/.09 | .53/.17 | .81/.46 | 1.00/.13 | .248 | 7/188 |
| FLAT-A3 twin + contrast invariance | .07/.00 | .23/.07 | .29/.00 | .05/.13 | .76/.69 | .92/.41 | .233 | 9/188 |

1. HYBRID-A2 reaches the real-speech level on ðˤ|ð in both validated positions (recall .80 and .77 with false
   alarms .10 and .00; real .90/.13 and .77/.09) and on ʕ|ħ, with preservation +.013 and fewer caps than its
   parent. Target recall rose and twin false alarms did not: by the screen's own rule this is acquisition of
   those contrasts. With the same recipe the flat arm reaches .60 and .41. Hybrid ahead of flat on the same
   contrast in both the encoder-only and the selective arm; still one stream, small cells and parents in
   different stopping states, so it is the strongest lead for the architecture question, not yet a result.
2. FLAT-A3 (twin margin plus contrast-direction invariance across voices, old margin code) is BELOW the plain
   selective arm on every emphatic and pharyngeal cell and loses ħ|h specificity (.76/.69). In this form the
   invariance term works against acquisition; the host-voice readout decides whether it buys anything in return.
3. q|k is unacquired in every arm so far (.06 - .18).

Hybrid dose arm at 2 000 steps (`ACQ-HYBRID-A2L`, 23:57 UTC; pooled or per-position validated cells, one stream):
q|k .29/.00 (1K: .17/.03), ðˤ|ð final .83/.07 and medial .82/.04, zˤ|z .58/.07, ʕ|ħ .98/.07, ħ|h .94/.61;
preservation .244 on the valid languages (parent .234), caps 12/188 (parent 34). More dose moves q slowly and
keeps the acquired contrasts with low false alarms; q is still far from real speech (.97). The 4K readout is
running.

## Readouts of 2026-12-10 00:26 - 00:46 UTC (flat parent; one stream; marked / plain)

| stage | q|k | ðˤ|ð final | ðˤ|ð medial | zˤ|z | ʕ|ħ | preserve PER | caps |
|---|---|---|---|---|---|---|---|
| FLAT-P | .15/.03 | .30/.13 | .35/.04 | .47/.24 | .97/.51 | .242 | 8/188 |
| FLAT-A2 (1K) | .07/.00 | .60/.10 | .41/.09 | .53/.17 | 1.00/.13 | .248 | 7/188 |
| FLAT-A2L at 2K | .38/.00 | .73/.13 | .77/.14 | .53/.09 | 1.00/.02 | .238 | 1/188 |
| FLAT-A2X (no ðˤ in the donor rows) | .17/.00 | .10/.04 | .12/.09 | .37/.07 | .85/.06 | .248 | 16/188 |
| HYBRID-A2L at 2K (for comparison) | .29/.00 | .83/.07 | .82/.04 | .58/.07 | .98/.07 | .244 | 12/188 |

1. Dose matters on the flat arm: from 1K to 2K steps q|k goes .07 -> .38 with no false alarm, ðˤ|ð medial
   .41 -> .77, preservation does not move (.238) and the caps of the preservation panel fall to 1 of 188. At 2K
   the two arms are close (hybrid ahead on ðˤ|ð, flat ahead on q); the hybrid advantage seen at 1K is at least
   partly a speed advantage. The 4K readouts decide whether q keeps rising.
2. Composition, flat arm (A2X: 2 806 donor rows containing ðˤ removed, the rest unchanged): ðˤ|ð falls to
   .10/.04 and .12/.09, BELOW the untouched parent (.30/.13, .35/.04). The flat encoder does not build ðˤ from ð
   (other languages) and the emphatic modifier seen on zˤ / sˤ / tˤ; without direct exposure the contrast is
   not acquired. This is the floor the hybrid A2X (queued on the first worker) is compared with: the
   compositional claim of the hybrid encoder stands or falls on that cell.

## 2026-12-10 02:45 UTC — hybrid twin margin (A2K) and hybrid 4K dose (A2L)

One seed, marked / plain twin, pooled over items ("all"); real-speech reference q|k .97/.00, ðˤ|ð final .90/.13,
medial .77/.09, zˤ|z .95/.04.

| Arm | q\|k | zˤ\|z | ðˤ\|ð final | ðˤ\|ð medial | ħ\|h | ʕ\|ħ | preserve PER | caps |
|---|---|---|---|---|---|---|---|---|
| HYBRID-A2 (1K) | .17 / – | – | .80 / .10 | .77 / .00 | – | – | .247 | 21/188 |
| HYBRID-A2K (1K, twin margin) | .25 / .00 | .47 / .00 | .53 / .04 | .53 / .00 | .77 / .08 | .93 / .28 | .245 | 14/188 (yo 9/24) |
| HYBRID-A2L @2K | .29 / .00 | – | .83 / .07 | .82 / .04 | – | .98 / .07 | .244 | 12/188 |
| HYBRID-A2L @4K | .62 / .06 | .68 / .04 | .87 / .09 | .82 / .09 | .96 / .31 | .95 / .06 | .260 | 3/188 |

- **Dose (MEASURED, one seed):** q|k rises .17 → .29 → .62 from 1K to 4K steps with the plain twin at .06; novel
  words .64/.00. This is the first arm where q moves most of the way to the real level; it is still below it (.97).
  ðˤ|ð saturates at about the real level by 2K.
- **Cost at 4K:** preservation mean .244 → .260, carried by sw (.311) and xh (.351); en improves (.208). ħ|h false
  alarms rise to .31 (n=13 plain tokens). Caps fall to 3/188.
- **Twin margin on the hybrid:** A2K does not improve ðˤ|ð over A2 (.53 vs .80 final, .53 vs .77 medial) and keeps
  the Yoruba caps (9/24). The flat-parent gain of A2K is not reproduced on the hybrid parent. The corrected-RNG
  repeats (A2K2, A4K) are still queued on the flat parent only.
- **Host reuse:** q|k stays at 0.00–0.03 edited rate in the host cells for both arms (n=32): no transfer of q into
  host voices or languages at either dose.
- Not established: seed stability (one stream), whether the 4K preservation cost is dose or drift (no matched
  4K no-Kabyle control).

Queue notes, 02:40 UTC: `R9-RECOVER-B-LRFORK-CUM6K` ended by its 14400 s limit a second time under five-lane GPU
contention with 1429 of about 1620 generations journalled; the retry tool refuses a third retry (cap of two) and
the cap was not bypassed: the readout stays FAILED/incomplete, journal kept. The remaining historical readouts
(ORIG-6K, LISTEN-RECOVERY, CFGSWEEP, both lanes) are HELD behind the REPA chains and released on-box
(`after_w3r_<lane>.sh`) when no W3R entry of the lane is pending or running.

## 2026-12-10 03:15 UTC — flat 4K dose (A2L)

| Arm @4K (marked / plain) | q\|k | zˤ\|z | ðˤ\|ð final | ðˤ\|ð medial | ħ\|h | preserve PER | caps |
|---|---|---|---|---|---|---|---|
| FLAT-A2L | .54 / .03 | .74 / .02 | .73 / .04 | .88 / .04 | .96 / .46 | .257 (sw .319, xh .346) | 8/188 |
| HYBRID-A2L | .62 / .06 | .68 / .04 | .87 / .09 | .82 / .09 | .96 / .31 | .260 (sw .311, xh .351) | 3/188 |

At the same dose the two encoders are within one-seed noise of each other on every validated pair (n = 72 marked q
tokens: .54 vs .62 is 39 vs 45 tokens). The dose effect on q (flat .07 → .38 → .54; hybrid .17 → .29 → .62) and
the 4K preservation cost on sw/xh are shared by both parents. No encoder advantage for seen-contrast acquisition is
supported at 2K or 4K; the remaining architectural discriminator is the composition arm (flat A2X floor .10/.12,
hybrid A2X readout pending). Host q reuse: flat .03 (kab-voice tag .10), i.e. none.

## 2026-12-10 03:30 UTC — flat A4 (joint scope + twin margin + cross-voice invariance, 1K)

FLAT-A4: q|k .11/.06, ðˤ|ð final .17/.12, medial .29/.14, zˤ|z .37/.20, ħ|h .81/.85 (no contrast), ʕ|ħ .85/.28;
host q d=+0.03 (none); preserve .263 (parent .242; xh .377), caps 13/188 (yo 9/24).

NEGATIVE (one seed): full plasticity with the invariance term acquires nothing — every emphatic cell is at or below
the untouched parent (ðˤ final .30/.13, medial .35/.04) and plain-twin false alarms rise. Together with FLAT-A3
(selective scope, same two terms: ðˤ .23/.29) the invariance term, as implemented, removes the acquisition that
A2 / A2K reach, in both scopes; it does not buy host reuse. A4 was trained after the twin-margin RNG fix (deployed ≈21:20 UTC);
FLAT-A3 started within minutes of that deployment and which code it ran is NOT VERIFIED, so the A3 half of this
reading may carry the old RNG handling. Preservation loss (+.021) is under the pre-registered harm
threshold (+.05).

Queue note: `R9b-W2-ATOMIC-EVAL-FINAL-RAW` ended by its 18000 s limit (non-resumable evaluator, four to five jobs
on the GPU); partial output moved aside (`eval_final_raw_timeout_20261210T0322Z`), limit 28800 s, first retry.

## 2026-12-10 04:20 UTC — hybrid A3 (invariance) and flat PE (EMA parent floor)

- HYBRID-A3 (A2K + cross-voice invariance, 1K): q|k .03/.00, zˤ|z .21/.02, ðˤ|ð final .53/.01, medial .41/.00,
  ħ|h .74/.15; host q d=0.00, zˤ d=0.00 (n=32, 21); preserve .232, caps 15/188 (yo 9/24).
  Against HYBRID-A2K (q .25, zˤ .47, ðˤ .53/.53): the invariance term lowers q and zˤ, leaves ðˤ about where A2K
  has it, and buys no host reuse at all. Third arm (after FLAT-A3, FLAT-A4) where this term costs acquisition
  without the reuse it was built for: NEGATIVE for the mechanism as implemented, both encoders.
- FLAT-PE (the flat parent with EMA weights, no training; floor of A2K2 / A4K / A6E): q .06/.00, ðˤ final .33/.16,
  medial .23/.04, ħ|h .89/.46, preserve .240, caps 7/188 (all yo). Same level as the raw-weight floor FLAT-P.

## 2026-12-10 05:20 UTC — hybrid composition arm (A2X: no donor row contains ðˤ)

| ðˤ\|ð marked / plain | final (n=30/69) | medial (n=17/22) | novel words final / medial |
|---|---|---|---|
| FLAT-P → FLAT-A2X | .30/.13 → .10/.04 | .35/.04 → .12/.09 | – |
| HYBRID-P → HYBRID-A2X | .10/.10 → .23/.06 | .18/.09 → .29/.04 | .27/.25, .30/.20 |
| HYBRID-A2 (ðˤ seen, ceiling) | .80/.10 | .77/.00 | – |

HYBRID-A2X also: q|k .18/.00, zˤ|z .42/.09, sˤ|s .44/.03, preserve .252, caps 22/188, host d=0.00.

Reading (one seed): without ðˤ in the data the hybrid moves the marked rate from 3 to 7 of 30 tokens (final) and
3 to 5 of 17 (medial), where the flat encoder moved down. The direction differs between the encoders, but the
hybrid reaches about a quarter of its own ceiling, on novel words the marked and plain rates are equal, and the
token counts do not separate this from noise. The compositional claim (ðˤ from ð plus the emphatic modifier
learned on zˤ / sˤ) is NOT SUPPORTED at a useful level; a weak directional difference is recorded as a
hypothesis needing more seeds, not as a result.

## 2026-12-10 06:50 UTC — acquisition–retention trade-off over the dose points (checkpoints preserved)

Single-seed screening. Acquisition = marked/plain rates; retention = calibrated PER on the preservation panel (cfg 2).
A0 = replay only, no Kabyle rows (1K): the drift control.

| arm | steps | q\|k | ðˤ\|ð final | ðˤ\|ð medial | preserve mean | cs | en | it | sw | xh | caps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HYBRID-P | 0 | .14/.00 | .10/.10 | .18/.09 | .234 | .216 | .214 | .185 | .237 | .319 | 34/188 |
| HYBRID-A0 (replay only) | 1K | .06/.00 | .23/.14 | .18/.04 | .262 | .224 | .215 | .185 | .314 | .374 | 25/188 |
| HYBRID-A2 | 1K | .17/.03 | .80/.10 | .77/.00 | .247 | .241 | .225 | .181 | .261 | .325 | 21/188 |
| HYBRID-A2L | 2K | .29/.00 | .83/.07 | .82/.04 | .244 | .216 | .206 | .176 | .295 | .330 | 12/188 |
| HYBRID-A2L | 4K | .62/.06 | .87/.09 | .82/.09 | .260 | .241 | .208 | .191 | .311 | .351 | 3/188 |
| FLAT-P | 0 | .15/.03 | .30/.13 | .35/.04 | .242 | .216 | .212 | .186 | .275 | .319 | 8/188 |
| FLAT-A0 (replay only) | 1K | .06/.00 | .47/.14 | .41/.09 | .249 | .215 | .217 | .182 | .294 | .338 | 16/188 |
| FLAT-A2 | 1K | .07/.00 | .60/.10 | .41/.09 | .248 | .233 | .222 | .176 | .293 | .316 | 7/188 |
| FLAT-A2L | 2K | .38/.00 | .73/.13 | .77/.14 | .238 | .214 | .202 | .177 | .278 | .317 | 1/188 |
| FLAT-A2L | 4K | .54/.03 | .73/.04 | .88/.04 | .257 | .228 | .212 | .180 | .319 | .346 | 8/188 |

- Retention cost at 4K is +.026 (hybrid) / +.015 (flat) mean PER against the parent, under the pre-registered
  harm margin (+.05), and it sits entirely in sw and xh; cs, en, it stay within ±.025.
- The replay-only control at 1K already shows the same sw / xh loss (hybrid .262, flat .249) with no Kabyle data
  at all. So the measured cost is not attributable to acquiring Kabyle: it is at least as large when nothing is
  acquired. Candidate cause (HYPOTHESIS): the replay sample (3,000 rows) under-represents sw / xh or the fork's
  optimiser restart drifts them; not tested.
- 2K is the best measured point on both parents: preservation at or better than the parent (.244 / .238), caps
  down, ðˤ at the real level; q needs 4K.
- Preserved checkpoints (untouched, in each arm's `train/`): `ACQ-{HYBRID,FLAT}-A2/checkpoint_001000.pt`,
  `ACQ-{HYBRID,FLAT}-A2L/checkpoint_002000.pt` and `checkpoint_004000.pt` (3.09 GB each, with their `.json`
  sidecars and `config.json`), HYBRID on the first worker, FLAT on the second.
- Listening: `listening_packs/latest_kabyle` on each worker (14 fixed probe sentences; parent, 1K, 2K, 4K, twin
  margin, composition arm; rebuilt every 30 min by `listening/kabyle_pack_loop.sh`).

## 2026-12-10 06:55 UTC — corrections after the independent review (see `../20261210_neon_r9_night_review/VERIFICATION.md`)

- WITHDRAWN: "the measured cost is not attributable to acquiring Kabyle" (trade-off section). A0 drew 8 replay rows
  per step, the acquisition arms 4 (run configs): A0 is not the matched control. Matched control A0M queued.
- WITHDRAWN: "the flat-parent gain of A2K is not reproduced on the hybrid parent". FLAT-A2K ran the trainer before
  the twin-margin RNG fix, HYBRID-A2K after it (source hashes in the run configs). Like-for-like: FLAT-A2K2.
- RECLASSIFIED: composition arm A2X from NEGATIVE to INCONCLUSIVE — the emphatic modifier itself was only half
  acquired at 1K (seen zˤ / sˤ .42 / .44) and the token counts cannot separate 3/30 from 7/30.
- NARROWED: "zero host reuse" holds for host text with the host language id; with a Kabyle voice the same cell is
  also low (.10 at flat 4K), so the readout does not isolate voice gating.
- Provenance by source hash — pre-fix trainer: FLAT A0, A1, A2, A2K, A3; HYBRID A0, A1, A2L. Fixed trainer: FLAT
  A2L, A2X, A4, A2K2, A4K, A5; HYBRID A2, A2K, A2X, A3, A4. (Arms without the twin term are unaffected by the fix.)
- Telemetry: the invariance term keeps the twin gap at about zero (−.012 … +.012) where arms without it reach
  +.03 … +.06: it cancels the contrast. Its loss value is small (.07–.09), not exploding.

## 2026-12-10 07:05 UTC (machine clock) — FLAT-A2K2 and HYBRID-A4

Timestamp note: three headings written minutes earlier as "08:30 UTC" were estimated; the machine clock was
≈06:55 UTC and they have been corrected. Section times of this night are within about 20 minutes of the clock.

| arm (trainer after the RNG fix) | q\|k | zˤ\|z | ðˤ\|ð final | ðˤ\|ð medial | ħ\|h | preserve | caps |
|---|---|---|---|---|---|---|---|
| FLAT-PE (EMA parent, floor) | .06/.00 | .32/.28 | .33/.16 | .23/.04 | .89/.46 | .240 | 7/188 |
| FLAT-A2 (raw fork, no twin term; pre-fix trainer, term unused) | .07/.00 | .53/.17 | .60/.10 | .41/.09 | .81/.46 | .248 | 7/188 |
| FLAT-A2K2 (EMA fork, twin margin, 1K) | .28/.00 | .53/.02 | .67/.01 | .59/.00 | .93/.00 | .233 | 9/188 |
| HYBRID-A2K (raw fork, twin margin, 1K) | .25/.00 | .47/.00 | .53/.04 | .53/.00 | .77/.08 | .245 | 14/188 |
| HYBRID-A4 (joint scope + twin + invariance, 1K) | .06/.03 | .74/.00 | .83/.04 | .82/.00 | .94/.15 | .232 | 26/188 |

- **Twin margin, like for like (fixed trainer on both parents):** q|k at 1K is .28 (flat) and .25 (hybrid) against
  .07 / .17 without the term, plain-twin false alarms fall to .00–.04 on every pair, and preservation is at or
  better than the parent (.233 vs .240 flat). Single seed; the direction agrees on both encoders. The earlier
  preservation damage of FLAT-A2K (.273, pre-fix trainer, raw fork) is not seen in the corrected repeat.
- **HYBRID-A4 contradicts the blanket negative on the invariance term:** with the joint scope on the hybrid
  parent the emphatics reach the best 1K values of the screen (zˤ .74, ðˤ .83 / .82, false alarms ≤ .04) with
  preservation intact, while q stays at the floor (.06) and host reuse is zero (host q d=0.00). FLAT-A4 (same
  recipe) acquired nothing. So "the invariance term destroys acquisition" holds in 3 of 4 arms and is NOT a
  general statement; arm × parent interaction on one seed. No further invariance variants are launched.
- Host reuse of q remains ≤ .07 in every arm (host text + host language id; see the narrowing above).

## 2026-12-10 07:15 UTC (machine clock) — FLAT-A4K (joint scope, twin margin only, EMA fork, 1K steps)

| arm | q\|k | zˤ\|z | ðˤ\|ð final | ðˤ\|ð medial | ħ\|h | host q (edited − control) | host q with Kabyle voice | preserve | caps |
|---|---|---|---|---|---|---|---|---|---|
| real speech | .97/.00 | .95/.04 | .90/.13 | .77/.09 | 1.00/.08 | – | – | – | – |
| FLAT-PE (floor) | .06/.00 | .32/.28 | .33/.16 | .23/.04 | .89/.46 | – | – | .240 | 7/188 |
| FLAT-A2K2 (selective scope) | .28/.00 | .53/.02 | .67/.01 | .59/.00 | .93/.00 | +.06 [.00, .16] | +.07 [−.07, .20] | .233 | 9/188 |
| FLAT-A4K (joint scope) | .60/.00 | .74/.02 | .93/.04 | .88/.09 | .98/.08 | +.19 [.06, .34] | +.37 [.20, .53] | .267 | 19/188 |

- **Strongest acquisition of the screen, at 1K steps:** q|k .60 with zero false alarms (the selective scope needs
  4K for .54–.62), ðˤ and ħ at the real-speech level. One seed.
- **First non-zero host reuse:** q appears in host-language sentences in host voices (+.19, interval excludes 0,
  n=32) and more with a Kabyle voice (+.37, n=30). Every earlier arm was ≤ +.07.
- **Cost:** preservation .267 against .240 (+.027, under the +.05 harm margin), carried by xh (.383) and sw
  (.310); Yoruba caps 11/24.
- Reading: the scope, not only the dose, limited q — consistent with the review's remark that layers 16–23 and the
  flow head were frozen in every clean arm before this one. FLAT-A4 (same scope plus the invariance term)
  acquired nothing, so on the flat parent the invariance term is what removed the acquisition.
- Checkpoint preserved: `ACQ-FLAT-A4K/train/checkpoint_001000.pt` (second worker). Added to the Kabyle pack loop
  list already (`A4K`).

## 2026-12-10 07:45 UTC (machine clock) — FLAT-A5 (A2K recipe with voice-prompt dropout 0.5; fixed trainer, raw fork)

q|k .22/.00, zˤ|z .63/.00, ðˤ|ð .80/.00 final and .65/.04 medial, ħ|h .85/.00; host q d=0.00 [0, 0] (n=32), with a
Kabyle voice +.07 [0, .17]; preserve .271 (en .257, sw .320, xh .361); caps 14/188 (yo 11/24).
Single seed: more voice-prompt dropout on all rows gives the same in-donor acquisition as the twin-margin arm and
NO host reuse, at a larger preservation cost than A2K2 (.233). Symmetric prompt dropout is not the mechanism
that produced A4K's reuse. Asymmetric (donor-only) dropout stays deferred until the decomposition below is read.

## 2026-12-10 07:45 UTC — work queued on the owner's instructions of this morning

1. **Reuse decomposition** (inference only; `experiments/r9/acq/reuse/`): text (100 held-out Kabyle probe
   sentences / the pre-registered host pairs) × voice (Kabyle / host speaker) × language id (kab / null / host),
   12 cells per model, seed 11, cfg 2, pinned evaluator and standard scorers. Models, in this order on the second
   worker: FLAT-A4K (raw weights, as in its readout), its EMA parent, FLAT-A2K2. Every prompt is level-controlled:
   active-speech RMS −23 dBFS (one gain per file, reduced only where the peak would pass −1 dBFS: 1 of 200
   prompts, at −25.5). The original prompts span −64 to −9 dBFS active RMS, so level was confounded with
   everything in the earlier host readouts. Kabyle sentences get host voices round-robin from 67 host prompts
   (independent of the text); the "host" language id of a Kabyle sentence is the language of that voice.
2. **Corrected recipe on the joint scope** (`experiments/r9/acq/queue_acq_recipe.py`, pre-registered reading
   rule inside): A4KC (stratified replay + multiplier 1), each correction alone (A4KS, A4KF), matched replay-only
   controls with 4 replay rows per step (A0K with A4K's replay recipe, A0C with the corrected one), EMA readouts
   of A4K and A4KC beside the raw ones. Hybrid parent on the first worker: PE floor and A4K like for like, then
   A4KC and A0C. A 12-step smoke of the new trainer options gates every arm. Trainer change: `--replay-stratified`
   (defaults unchanged; deployed copy `0cbfd304…`, previous kept beside it).
3. The joint scope unlocks all backbone layers, the flow network and the heads together; no statement about
   layers 16–23 is made from A4K.
4. **One heavy job per machine:** the wave-2 holdout / noise / fallback chains (30 + 29 pending entries), the
   hybrid sentinels, hybrid A5, flat A6E, factorial stage 3 and the remaining historical readouts are HELD with
   recorded reasons. Stopped by exact process id: the idle three-way waiter that held the lane in front of the
   voice-prompt intervention (twice; now re-queued HELD as THREEWAY5), the shuffled arm's raw final readout
   (non-resumable, secondary, 22 min in; partial output set aside) and the holdout training that its lane started
   right after (2 min in; entry FAILED, partial run directory left in place, to be retried when the chain is
   released).
5. **Voice-prompt intervention:** its first start failed at once on my design file (prompt paths relative to the
   staging directory); paths made absolute (original kept), failed start set aside, first retry running since
   07:33.

## 2026-12-10 08:45 UTC (machine clock) — reuse decomposition, FLAT-A4K, first six cells (INTERIM)

`R9c-REUSE-FLAT-A4K` still running (host text under Kabyle voice and Kabyle id not generated yet). 100 held-out
Kabyle sentences, seed 11, cfg 2, raw weights, prompts level-controlled to -23 dBFS active speech; tool
`experiments/r9/acq/reuse/reuse_table.py`. Recall on the marked phone / false alarm on the plain twin; bracket =
paired bootstrap over sentences of the recall difference against the first row.

| Kabyle text | q recall / FA (38:17 tok) | zˤ (11:16) | sˤ (7:79) | ħ (26:5) | caps |
|---|---|---|---|---|---|
| Kabyle voice, Kabyle id | .66 / .06 | .82 / .00 | .71 / .03 | 1.00 / .00 | 2/100 |
| Kabyle voice, null id | .66 / .06 [-.08,+.07] | .82 / .00 | .71 / .03 | 1.00 / .00 | 2/100 |
| Kabyle voice, host id | .71 / .06 [-.09,+.19] | .64 / .00 [-.47,.00] | .57 / .04 | 1.00 / .20 | 1/100 |
| host voice, Kabyle id | .21 / .00 [-.62,-.28] | .73 / .00 [-.33,.00] | .43 / .03 | 1.00 / .20 | 4/100 |
| host voice, null id | .21 / .00 [-.62,-.28] | .73 / .00 | .43 / .03 | 1.00 / .20 | 3/100 |
| host voice, host id | .26 / .00 [-.55,-.25] | .73 / .00 [-.33,.00] | .71 / .01 | .96 / .60 | 1/100 |

Host text, host voice: q|k d = +.19 [.06,.34] with the own language id and +.19 [.06,.34] with the null id
(32 pairs; paired difference [-.16,+.16]); zˤ|z d = +.30 [.10,.50] and +.25 [.10,.45] (21 pairs).

Interim reading (one model, one seed; the parent and A2K2 follow):
- **Access to the acquired uvular stop follows the voice prompt, not the language id.** With Kabyle text the
  language id changes nothing (three ids, same recall within each voice); replacing the Kabyle voice by a host
  voice takes q from .66 to .21 with the interval away from zero.
- **The emphatic z and the pharyngeal are largely voice-independent** in Kabyle text (zˤ .82 -> .73, ħ 1.00 in
  every cell; ħ|h has only five plain tokens, so its false alarm is not readable).
- The level control removes most caps of the earlier readout (2-4/100 here; the earlier preservation panel is a
  different panel, so this is not a like-for-like comparison).
- EVALUATOR LIMIT: the probes were validated on real Kabyle speakers. No real recording of Kabyle in a host
  voice exists, so part of the q drop under host voices could be probe domain shift; the unchanged zˤ and ħ
  under the same voices argue against a general shift but do not exclude a q-specific one. The same 38 marked
  and 17 plain tokens are scored in every cell.
- ðˤ, tˤ and ʕ are printed by the tool but their `*|all` probe cells are not validated: not read.

## 2026-12-10 09:00 UTC (machine clock) — matched replay-only control (HYBRID-A0M) and gradient-chosen scope (A6)

**HYBRID-A0M** — replay only, 4 replay rows per step as in the acquisition arms (A0 had 8), selective scope, 1K
steps, same replay selection (first 3,000 rows by hash: cs 602, en 523, hi 376, it 425, sw 623, xh 145, yo 303).

| | preserve mean | sw | xh | caps |
|---|---|---|---|---|
| parent (P) | .234 | .237 | .319 | 34/188 |
| A0M, replay only, matched | .253 | .291 | .354 | 25/188 |
| A0, replay only, 8 rows | .262 | .314 | .374 | 25/188 |
| A2K, Kabyle + replay | .245 | .261 | .293 | 14/188 |

Reading (single seed): with the exposure matched, replay alone moves preservation by +.019 mean (sw +.054, xh
+.035), and the arm that also learns Kabyle is not worse than its control (.245 against .253). On the hybrid
parent the retention cost of the 1K selective recipe is therefore **drift of the replay recipe itself, not a
cost attributable to the donor** — the statement withdrawn at 06:55 for lack of a matched control now has one.
The replay draw is the suspect (145 Xhosa rows of 2,997, unstratified): this is what the stratified arm tests.
Kabyle probes on A0M stay at the parent's floor (q .14 / .03, zˤ .16 / .24), as they must. FLAT-A0M: readout
running.

**A6** — A2K recipe (twin margin, 1K, selective) with the trainable layers chosen by the gradient anatomy
(0, 1, 8, 13, 16-23) instead of the a-priori set (0-3, 8-15), raw fork, fixed trainer.

| | q recall / FA | zˤ | ðˤ final / medial | host q d (host voice; Kabyle voice) | preserve | caps |
|---|---|---|---|---|---|---|
| HYBRID-A2K (a-priori layers) | .25 / .00 | .47 / .00 | .53 / .04 ; .53 / .00 | +.03 ; +.03 | .245 | 14/188 |
| HYBRID-A6 | .25 / .00 | .90 / .02 | .93 / .09 ; .88 / .04 | .00 ; +.10 [.00,.23] | .255 | 20/188 |
| FLAT-A2K2 (a-priori, EMA fork) | .28 / .00 | .53 / .02 | .67 / .01 ; .59 / .00 | +.06 ; +.07 | .233 | 9/188 |
| FLAT-A6 (raw fork) | .36 / .12 | .53 / .00 | .90 / .03 ; .82 / .00 | +.06 ; +.23 [.10,.37] | .250 | 8/188 |

Reading (single seed, screening): on the hybrid parent the gradient-chosen set reaches the emphatics at
real-speech level (zˤ .90, ðˤ .93 / .88, false alarms .02-.09) where the a-priori set reached about half, with
q unchanged and preservation .01 worse; this pair is like-for-like (same trainer, same raw fork). On the flat
parent the comparison is CONFOUNDED (A6 raw fork and newer trainer file, A2K2 EMA fork) and q's false alarm
rises to .12, so its q gain is not counted. Neither A6 reaches A4K on q. The layer set of A6 is a data-driven
choice of one run; **no claim that any particular group of layers is the bottleneck follows from it** — the
full-scope arm unlocks everything at once and remains the stronger result.

## 2026-12-10 09:20 UTC (machine clock) — q probe under speaker change: acoustic cross-check (FLAT-A4K), first read

Tool `experiments/r9/acq/reuse/q_acoustic.py` (release spectrum and adjacent-vowel formants with STIT's numpy
extractors; token located with the probe's own label-independent alignment). Calibration on real Kabyle speech,
661 tokens (433 q, 228 k), 265 speakers split in two halves: held-out AUC .70 with the release spectrum alone,
**.81 with release + following-vowel F1 / F2** (real q judged q .75, real k .23). This is a WEAK measure (the
hidden-state probe has AUC 1.00 on real speech): it can support a direction, not a rate.

| FLAT-A4K, Kabyle text | acoustic: q judged q | acoustic: k judged q | F2 after q / after k (Hz, median) | probe recall / FA |
|---|---|---|---|---|
| real Kabyle speech | .75 (held-out) | .23 | 1494 / 2107 | .97 / .00 |
| Kabyle voice, Kabyle id | .90 (n=20) | .07 (n=14) | 1279 / 2013 | .66 / .06 |
| Kabyle voice, host id | .83 (n=18) | .14 (n=14) | 1386 / 2039 | .71 / .06 |
| host voice, Kabyle id | .63 (n=19) | .25 (n=16) | 1734 / 2105 | .21 / .00 |
| host voice, host id | .63 (n=19) | .27 (n=15) | 1663 / 1962 | .26 / .00 |

Reading: the independent measure agrees on the DIRECTION (under a host voice the q tokens are less uvular: the
F2 lowering after q shrinks from about 730 Hz to about 370 Hz, against 610 Hz in real speech) but not on the
SIZE: by the acoustic measure host-voice q is partially realised (.63 against .90, with k false alarms rising
from .07 to .25), by the probe it mostly fails (.21 against .66). Together with the probe scores of host-voice q
lying between the k and q modes (earlier section), the supported statement is: **q is voice-dependent in
A4K, and the probe's threshold probably overstates how much; the true size is not established** (about 19
tokens with a following vowel per cell, one model, one seed, weak acoustic measure, shared alignment).
Listening pack `listening_packs/q_voice_FLAT-A4K` (second worker) is the remaining check.

## 2026-12-10 09:40 UTC — corrections after the independent training review

Earlier text is kept; these statements replace the ones named.
- **A6 layer set.** Hybrid A6 trained layers 0, 1, 8, **15**, 16-23 (run config); only flat A6 used 13. The 09:00
  entry gave the flat set for both.
- **Replay-only drift.** "The replay draw is the suspect (145 Xhosa rows of 2,997)" is withdrawn as the explanation:
  in A0M Swahili was the largest replay language (623 rows) and lost most (+.054); Xhosa's share (4.8 %) was above
  its pool share (3.0 %). Cause open; the stratified and batch-multiplier arms remain the tests.
- **Reuse table.** The `del 0.000` column printed so far was a readout bug (wrong key), now fixed; PER values and all
  probe numbers were unaffected.
- **Flow losses.** The objective's learned loss weight drifts linearly in every joint-scope run (0 → 0.075 over 8K
  steps of W2-FLAT, checked on the checkpoints) and lowers the logged flow loss by about 0.0035 per 500 steps
  whatever the model does; it is frozen in selective runs. Dev / replay flow losses must not be compared across
  step counts or scopes.
- **A5.** Voice dropout was applied to the main batch only; the contrast pass always kept the voice.
- **A4K host-voice q.** .21 against .18 for the EMA parent with a Kabyle voice on the same panel: the gain is not
  established until the parent's host-voice cells are read.
Full check: `reviews/20261210_neon_training_review/VERIFICATION.md`.

## 2026-12-10 10:05 UTC — corrective phase: first CPU results

**Reuse tables regenerated** (`summaries/reuse_r2/` on worker 2; real deletion rate, missing values reported).
Deletion rate of the independent recogniser: .035-.051 on Kabyle text, .011-.013 on host text; no cell stands out,
so the voice and language-id contrasts are not explained by dropped phones. PER and probe columns unchanged.

**A4K against its EMA parent on the same cells, same sentences and noise** (Kabyle text; paired cluster bootstrap
over sentences; recall on the marked phone, false alarm on the plain twin):

| cell | contrast | A4K recall / FA | parent recall / FA | recall diff CI | FA diff CI |
|---|---|---|---|---|---|
| Kabyle voice | q\|k | .66 / .06 | .18 / .00 | [+.32, +.66] | [.00, +.19] |
| Kabyle voice | zˤ\|z | .82 / .00 | .45 / .38 | [+.09, +.70] | [−.57, −.14] |
| Kabyle voice | ħ\|h | 1.00 / .00 | .92 / .80 | [.00, +.18] | [−1.00, −.25] (5 plain tokens) |
| host voice | q\|k | .21 / .00 | .08 / .00 | [−.02, +.28] | — |
| host voice | zˤ\|z | .73 / .00 | .45 / .31 | [−.10, +.60] | [−.56, −.11] |
| host voice | sˤ\|s | .43 / .03 | .43 / .11 | [−.43, +.43] | [−.17, −.02] |
| host voice | ħ\|h | 1.00 / .20 | .81 / .60 | [+.04, +.38] | [−.75, .00] (5 plain tokens) |

Reading. (1) q is acquired with the donor's voices; under host voices the gain over the parent is +.13 and its
interval includes zero: **not established**, neither transfer nor absence of transfer. (2) For zˤ and ħ the parent
already "recalls" the marked phone because its probe score is high on both members (false alarm .31-.80): it has
no contrast. What A4K adds, and what survives under host voices, is mostly the **removal of the false alarms on
the plain twin**. Recall alone would have hidden both facts. (3) Host-text cells of the parent: still running.

**Encoder analogy on the pharyngealisation offset** (`runs/ANALOGY3/`, CPU, tool `v3/analogy_emphatic.py`, statistics
and reading rule of `upbn/analogy.py`): top-1 and offset cosine of emphatic = plain + shared offset.

| encoder | checkpoint | seen pairs | held-out ðˤ | null p95 | verdict |
|---|---|---|---|---|---|
| flat | parent EMA (no emphatic ever seen) | 1.00 / .75 | — | .50 | PRESENT |
| flat | A2X (ðˤ held out) | 1.00 / .84 | 1.00 / .74 | .50 | PRESENT |
| flat | A4K | 1.00 / .95 | — | .48 | PRESENT |
| hybrid | parent EMA | 1.00 / .93 | — | .46 | PRESENT |
| hybrid | A2X (ðˤ held out) | 1.00 / .92 | 1.00 / .93 | .46 | PRESENT |
| shuffled features | parent EMA | .10 / .15 | — | .40 | ABSENT |
| atomic | parent EMA | .00 / .54 | — | .25 | ABSENT |

With true features the encoder puts an unseen emphatic where the seen ones predict, before and after acquisition;
the controls do not. This is a property of the encoder's output space only. It moves the open compositional
question to the backbone (does it realise an encoder vector it was never trained on) and removes the encoder as
the suspect for the A2X result; it is not evidence that composition works.

**ZEROCHECK**: DIFFERENT (encoder tensors differ by up to 1.13 after 250 steps): the wrapped trainer at weight 0
does not reproduce W1-DROP, as the review predicted from the shifted random stream; the wrapped zero-weight arm is
training and becomes the REPA baseline.

Operations: worker 2 runs one GPU job at a time from now on (`serial_gate.py`, order in
`serial_order_dgx2.json`); the three jobs that were already running finish first.

## 2026-12-10 10:20 UTC — analogy result audited: correction of the 10:05 reading

The 10:05 entry said the encoder "puts an unseen emphatic where the seen ones predict" and that this "removes the
encoder as the suspect for the A2X result". The audit (`v3/analogy_audit.py`, `runs/ANALOGY3/audit/`) keeps the
numbers and withdraws that reading for the flat encoder.

Audit design: offset from the other pairs only (target pair excluded), estimated in contexts disjoint from the test
contexts (carrier vowel; word-initial; word-final), 5 targets, 43 candidates each; controls: no offset at all,
the voicing offset, 500 random offsets of the same length, and a freshly initialised encoder of the same
configuration. Training exclusion checked in the run config: 2,806 donor rows with ðˤ removed in both A2X runs.

| encoder | state | top-1 with offset | no offset | voicing offset | random offsets | held-out ðˤ rank (no offset) |
|---|---|---|---|---|---|---|
| flat, A2X | trained | 5/5 | **5/5** | **5/5** | **1.00** | 1 (1) |
| flat, A2X config | fresh initialisation | 5/5 | 5/5 | 3/5 | .69-.73 | 1 (1) |
| hybrid, A2X | trained | 5/5 in all four splits | 0-2/5 | 0/5 | .09-.18 | 1 (2-3) |
| hybrid, A2X config | fresh initialisation | 5/5 | 0/5 | 0/5 | .07 | 1 (39) |
| shuffled parent | trained | 0/5 | 0/5 | 0/5 | .01 | — |
| atomic parent | trained | 0-2/5 | 0/5 | 0/5 | .01-.02 | — |

- No leakage of the held-out phone was found (rows excluded, target excluded from the offset, disjoint contexts).
- **Flat: the test is vacuous.** The emphatic is the nearest phone to its plain twin with no offset, and any offset
  retrieves it. The analogy score says only that the two vectors are almost the same.
- **Hybrid: the geometry is real but built in.** The offset is needed and specific (the voicing offset and random
  offsets fail), and it holds across contexts; a freshly initialised encoder already has it. It is a property of the
  architecture (additive modifier vector), not something learned, and it is not acoustic compositionality.

**Twin separation in the encoder output, every existing arm** (`v3/twin_separation.py`; cosine between the marked
phone and its plain twin; 1 = identical; fork value in the first row):

| arm | flat z:zˤ | flat ð:ðˤ | flat k:q | hybrid z:zˤ | hybrid ð:ðˤ | hybrid k:q |
|---|---|---|---|---|---|---|
| A0 (replay only) | .98 | .98 | .83 | .67 | .72 | .80 |
| A2 (flow loss only) | .93 | .91 | .78 | .70 | .70 | .70 |
| A2X (ðˤ held out) | .96 | .98 | .75 | .68 | .66 | .70 |
| A2K / A2K2 (twin margin) | .64 / .54 | .58 / .44 | .51 / .44 | .46 / — | .37 / — | .60 / — |
| A6 (twin margin) | .61 | .51 | .50 | .47 | .44 | .54 |
| A4K (twin margin, joint) | .62 | .52 | .39 | .51 | .50 | .47 |
| A5 (twin margin + voice dropout) | .53 | .55 | .52 | — | — | — |
| A3 / A4 (invariance term) | **1.00 / 1.00** | **1.00 / 1.00** | **.98 / .98** | .87 / .77 | .85 / .68 | .92 / .85 |

Readings (measured, encoder output only):
1. With the flow loss alone the flat encoder leaves marked and plain phones nearly identical after 1K steps
   (.91-.98); the twin margin is what separates them (.39-.64). Every flat arm that acquired a contrast has the
   separation; no flat arm without it did.
2. The invariance term **collapsed** the separation (flat .98-1.00, above the fork value): direct evidence for the
   review's mechanism for A3 / A4 (the term pulled the two encodings together). A3 / A4 are a negative for that
   implementation, now with a measured cause.
3. Flat A2X never separated even the seen emphatics (.96), and its held-out ðˤ sits at .98: that run could not
   test composition. Hybrid A2X gives the held-out ðˤ the same separation as the seen ones (.66 against .68-.70),
   which is the built-in level of its replay-only control (.72): there the open question is the backbone.
4. A5's separation equals the other twin-margin arms: its failure is not an encoder-side collapse.

## 2026-12-10 11:15 UTC — revision-3 smoke failure and fix; interpolation (provisional); control arms

**Smoke `R9d-ACQ3-SMOKE-HYBRID`: FAILED 11:06 (kept in the entry's history), trainer defect, fixed.** The anchor
teacher could not be loaded: `add_language` on the student appends to the language list of the configuration object
it was built from, which was the parent checkpoint's own `cpe_config`; the teacher was then built with 9 language
rows against 8 stored. Not caught by the CPU tests (they never went through `main`). Fix: `acquire3.fresh_encoder`
builds every encoder on a private copy; regression test added (16 tests pass on worker 1 CPU; the old path
reproduces the smoke error). Sources list refreshed on both workers (previous list kept next to it), failed run
directory moved aside, entry retried (1 of 2). Revision-2 trainers and running jobs untouched. Worker 2's flat smoke
had not started and will run the fixed file.

**Interpolation parent → A4K (flat), alpha .25 / .5 / .75; endpoints provisional** (historical PE and A4K
evaluations; the alpha 0 / 1 evaluations under the same contract are still queued, the final table and the
endpoint identity check follow). Selection criterion, written before the read: on SELECT, among alphas with q
recall ≥ .60 and twin false alarm ≤ .06, the lowest preservation PER; if none, no interior point is selected.

| alpha | SELECT q recall / FA (42:21) | REPORT q recall / FA (30:13) | REPORT ħ recall / FA (27:8) | preserve mean S / R | caps ALL |
|---|---|---|---|---|---|
| 0 (PE) | .07 / .00 | .03 / .00 | .85 / .50 | .25 / .25 | 7/188 |
| .25 | .10 / .00 | .03 / .00 | .89 / .00 | .25 / .26 | 7/188 |
| .50 | .10 / .05 | .03 / .00 | .85 / .00 | .24 / .25 | 13/188 |
| .75 | .31 / .00 | .27 / .00 | .96 / .00 | .24 / .26 | 14/188 |
| 1 (A4K) | .60 / .00 | .60 / .00 | .96 / .00 | .28 / .28 | 19/188 |

- SELECT: no interior alpha meets the criterion; none selected. REPORT agrees: q stays at the parent's floor up to
  alpha .5 and reaches less than half of A4K at .75. **Weight interpolation offers no better acquisition /
  retention point**: q and the preservation cost both arrive in the last quarter of the path. The hypothesis in
  RECLASSIFICATION section 6 is answered NEGATIVE for this pair (one training seed, one path).
- Host-text d for q (ALL): .06 / .00 / .06 / .06 / .19 with host voices, .03 / .03 / .07 / .10 / .37 with Kabyle
  voices: same shape.
- Frame caps grow along the path from alpha .5 (7 → 13 → 14 → 19 of 188) before q appears.
- ħ twin false alarm falls early (REPORT .50 → .00 at alpha .25; ALL .46 → .15 → .08) while recall is unchanged:
  8-13 plain tokens only, an observation, not a result. zˤ / sˤ halves hold 2-19 marked tokens: not read per half.
- The historical token files use the scorer's earlier schema (no status field); `split_table.py` reads both. The
  final table uses the queued endpoint evaluations (current schema).

**Control arms on the full panel (no choice is made here; Kabyle voice, Kabyle text recall / twin FA):**

| arm | q | zˤ | ħ | host text q d (host / Kabyle voice) | preserve mean / sw / xh | caps |
|---|---|---|---|---|---|---|
| hybrid PE | .14 / .03 | .16 / .13 | .66 / .38 | .00 / .00 | .25 / .28 / .36 | 10/188 |
| hybrid A0M (replay only, selective, raw parent, multiplier 4) | .14 / .03 | .16 / .24 | .70 / .31 | .00 / .03 | .26 / .30 / .38 | 25/188 |
| hybrid A0C (replay only, joint, EMA parent, stratified, multiplier 1) | .12 / .00 | .28 / .20 | .68 / .38 | .00 / .00 | .27 / .29 / .41 | 7/188 |
| hybrid A4K | .38 / .00 | .79 / .04 | .98 / .31 | .00 / .00 | .27 / .29 / .39 | 28/188 |
| hybrid A4KC (stratified, multiplier 1) | .42 / .00 | .79 / .04 | .96 / .00 | +.06 / +.10 | .25 / .29 / .37 | 31/188 |
| flat PE | .06 / .00 | .32 / .28 | .89 / .46 | +.06 / +.03 | .25 / .31 / .35 | 7/188 |
| flat A4K | .60 / .00 | .74 / .02 | .98 / .08 | +.19 / +.37 | .28 / .33 / .41 | 19/188 |
| flat A4KC (stratified, multiplier 1) | .50 / .00 | .58 / .09 | .94 / .08 | +.09 / +.17 | .28 / .35 / .41 | 37/188 |

- Replay-only continuation without any donor (hybrid A0C) moves preservation by +.02 (xh +.05): the same size as
  the cost of the donor arms. The retention cost of A4K is therefore not attributable to the donor on this
  evidence; a paired interval on the 24-items-per-language panel is still owed before calling it drift.
- Stratified replay with multiplier 1 did not improve retention in flat (.28 = .28) and gave less q (.50 against
  .60) and more caps (37 against 19); in hybrid it is equal or slightly better on every column except caps. One
  seed each: no recipe conclusion, and the stratified recipe is not adopted as the corrected default on this basis.
- Frame caps rise in every arm trained with donor rows (19-37 of 188 against 7-10 for the parents) and in A0M;
  consistent with the untrimmed pool targets defect. Caps are reported next to every arm from now on.
- Hybrid acquires less q than flat (.38-.42 against .50-.60) with the same recipe, and shows no host-text q.

## 2026-12-10 11:30 UTC — revision-3 smoke, second failure: the check, not the trainer

Both smokes ran to the end after the 11:15 fix and were marked FAILED (hybrid 11:26, flat 11:25; both verdicts kept
in the entries' history) by two conditions of the check:

1. **Bit-exact resume** not met: resumed against straight run differ by 7e-8 (model) to 1e-6 (encoder). Measured
   cause: the two runs already differ by 6e-8 to 1e-7 at step 3, where both were straight runs, with every generator
   state equal (CPU, CUDA, Python, flow) and identical logged losses to 7 digits at all 6 steps. This is the
   run-to-run GPU arithmetic already found by the revision-2 smoke, not a resume defect; the bit-exact condition
   was a mistake of mine in writing the revision-3 check. Criterion now in force is the revision-2 one, unchanged
   (`v2/run_smoke.sh`, `acq/run_rng_audit.sh`): generator states and sampler position equal, tensor differences
   within 3x those between two straight runs (a third run C added as the reference), post-resume loss differences
   below 1e-4. The bit-exact verdict is still computed and stored as `resume_exact`.
2. **Loss weight "changed" by 0.0076**: the check compared the checkpoint with the parent's raw weights while the
   trainer starts from the EMA weights (stored bias 0.0675 EMA, 0.0752 raw). The check now compares with the loaded
   weights. The constant weight (log-variance 0) and its absence from optimiser and EMA were already verified.

Everything else in the first complete smoke passed: separate terms logged, gradient in flow head / layers 0, 1,
23 / EOS / encoder and none in the loss weight, anchor terms 0 at step 1 and positive after. Failed run
directories moved aside; both entries retried (hybrid 2 of 2, flat 1 of 2).

## 2026-12-10 11:47 UTC — revision-3 smoke, third verdict: criterion transcribed incompletely

Flat smoke with the rerun reference: FAILED 11:31 (kept). Measured: resume against straight 3.8e-7 / 1.1e-6 / 1.1e-6
(model / encoder / EMA), rerun against straight 6e-8 / 1.2e-7 / 1.2e-7, generator states and sampler equal in
both comparisons, post-resume loss difference 6e-8, loss weight unchanged against the loaded parent (0.0).
The 11:30 check required "within 3x rerun noise" only. The revision-2 acceptance is `EXACT or CLOSE or
equals-rerun` (`v2/run_smoke.sh` line 42; CLOSE = states equal and every tensor within 1e-4,
`v2/compare_checkpoints.py`), with floors of 1e-7 and 1e-4 on the two noise terms; I had left out the CLOSE branch
and the floors. Completed now, nothing else changed. For scale: the recorded revision-2 values are rerun noise
1e-7 to 5.6e-7 on training and 2.5e-4 on acquisition, resume difference 8.4e-5 on acquisition; revision 3 is at
1e-6. Observation kept open: the resume difference is about 10x one rerun sample on both parents; with one rerun
sample per parent this is not shown to be systematic, and it is 200 times below one encoder learning-rate step.

Queue actions: flat smoke retried on worker 2 (2 of 2). Hybrid smoke's last retry was already running with the
11:30 check; if it fails, a detached helper on worker 1 (`ops/rewire_smoke_hybrid2_20261210.py`) adds the same
smoke as `R9d-ACQ3-SMOKE-HYBRID2` and points the dependent entries to it (previous dependency lists kept in
`depends_history`); the failed entry stays.

## 2026-12-10 13:25 UTC — pending controls reconciled before the bridge (G0, G2)

Implementation audit of the revision-3 trainer and its outcome: `reviews/20261210_neon_r3_audit/VERIFICATION.md`.

**Interpolation, final table (endpoints evaluated under the same contract).** Endpoint identity: alpha 0 against the
historical parent readout and alpha 1 against the historical A4K readout have identical frame counts on every item
(kab 200/200, host 168/168, Kabyle-voice host text 89/89, preserve 188/188) and identical metrics. The 11:15 table
stands unchanged with these endpoints (SELECT q recall / FA .07/.00, .10/.00, .10/.05, .31/.00, .60/.00): **no
interior alpha is selected**; on REPORT q is .03, .03, .03, .27, .60.

**Retrospective terms at one fixed loss weight** (200 donor dev rows, 142 replay dev rows, common random numbers;
unweighted per-dimension flow_diag, and flow_distill x 1e3; no intervals: small differences are not results):

| checkpoint | donor flow_diag / distill | replay flow_diag / distill | sw | xh | stored weight |
|---|---|---|---|---|---|
| flat parent step 0 | .445 / 5.6 | .463 / 6.3 | .565 | .371 | 0 |
| flat parent 2K / 4K / 8K raw | .420 / .421 / .426 | .371 / .365 / .362 | .475 / .471 / .468 | .311 / .303 / .296 | .018 / .037 / .075 |
| flat parent 8K EMA | .421 / 5.1 | .356 / 4.4 | .462 | .291 | .068 |
| flat A0 / A0M (replay only) | .428 / .427 | .360 / .360 | .467 | .292 | .075 |
| flat A2 / A2L / A2X (no margin or longer) | .390 / .385 / .391 | .360 / .363 / .360 | .465-.470 | .294-.295 | .075 |
| flat A4K raw / EMA | .399 / .398 | .363 / .361 | .468 / .466 | .297 / .294 | .077 |
| flat A2K / A5 (selective, margin) | .432 / .429 | .364 / .363 | .471 / .469 | .300 / .299 | .075 |

The hybrid parent's numbers are within .002 of the flat ones on every row. Readings: on replay almost all of the
parent's gain is there by 2K steps (.463 → .371, then .362 at 8K); the unseen donor is not helped by more parent
training (.420 → .426); acquisition arms lower the donor's flow_diag by .03-.04 and move replay by .001-.007. The
flow_distill term is about 100 times smaller and shows no pattern. The stored-weight column is the verified drift.

**Flat control arms (full panel; no choice is made here). Kabyle voice and text: recall / twin false alarm.**

| arm | q | zˤ | ħ | host text q d (host / Kabyle voice) | preserve mean / sw / xh | caps | encoder cosine z:zˤ, k:q |
|---|---|---|---|---|---|---|---|
| parent EMA | .06 / .00 | .32 / .28 | .89 / .46 | +.06 / +.03 | .25 / .31 / .35 | 7/188 | .98, .83 (A0) |
| A0K: replay only, A4K's recipe | .07 / .03 | .37 / .26 | .81 / .54 | +.03 / +.07 | .26 / .28 / .37 | 2/188 | .97, .85 |
| A0C: replay only, stratified, multiplier 1 | .10 / .00 | .47 / .20 | .89 / .38 | +.03 / +.03 | .27 / .30 / .38 | 10/188 | — |
| A4K raw | .60 / .00 | .74 / .02 | .98 / .08 | +.19 / +.37 | .28 / .33 / .41 | 19/188 | .47-.51 |
| A4K EMA | .49 / .00 | .74 / .00 | 1.00 / .08 | +.03 / +.20 | .25 / .32 / .30 | 22/188 | — |
| A4KS: + stratified replay | .43 / .00 | .79 / .02 | .98 / .15 | +.03 / +.17 | .26 / .27 / .40 | 47/188 | .57, .42 |
| A4KF: + multiplier 1 | .71 / .00 | .68 / .07 | .89 / .08 | +.38 / +.30 | .27 / .29 / .36 | 22/188 | .70, .36 |
| A4KC: + both | .50 / .00 | .58 / .09 | .94 / .08 | +.09 / +.17 | .28 / .35 / .41 | 37/188 | — |
| A4KC EMA | .49 / .00 | .42 / .00 | .98 / .08 | +.03 / +.17 | .25 / .30 / .37 | 23/188 | — |

On the REPORT half q recall is .03 (parent), .10 (A0K), .07 (A0C), .60 (A4K), .53 (A4K EMA), .47 (A4KS), .73 (A4KF),
.50 (A4KC), false alarm .00 everywhere. One training seed per arm: differences between twin-margin arms are not
recipe conclusions.

- **Replay-only drift is small in flat with A4K's own recipe**: A0K .26 against .25 (xh +.02), caps 2/188. A4K raw
  is .28 (xh .41): about +.02 of A4K's preservation cost is not explained by replay-only continuation. This
  corrects the hybrid-only reading of 11:15 (where replay-only moved as much as the donor arms).
- **The EMA readout keeps most of the acquisition at the parent's preservation**: A4K EMA q .49 / .00, zˤ .74 / .00,
  preserve .25 (xh .30); A4KC EMA .49 / .00, preserve .25. Host-text q under host voices is lost in the EMA
  readouts (+.03). Caps stay high (22-23). The bridge reads raw and EMA for both arms and for the historical control.
- **Multiplier 1 (A4KF)** gives the highest q (.71 / .00) and the largest host-text q under host voices
  (+.38 [.38 / .00, n 32]) at preserve .27; stratified replay (A4KS) the lowest q and the most caps (47). One seed.
- Twin-margin arms separate the twins in the flat encoder (cosine .36-.70), replay-only does not (.97 / .85),
  as recorded at 10:20.
- Frame caps rise in every donor arm (19-47 of 188 against 2-10).

**Reuse panel of the selective twin-margin arm A2K2 (flat), and the parent's host cells now present.** A2K2, Kabyle
text: q recall / FA .32 / .00 with Kabyle voices and .18 / .00, .13 / .00, .08 / .12 with host voices (kab, null,
host id; paired interval against the reference cell [−.30, +.02], [−.37, −.02], [−.41, −.08]); zˤ .64-.82 / .00 in
every cell; ħ .81-.88 / .00. Host text q d +.06 [0, +.16] with host voices, 0 to +.07 with Kabyle voices: at the
parent's floor (parent: +.06 [0, +.16] host voice; edited .03-.06, control .00-.03). So the selective arm's q is
voice-dependent like A4K's and does not reach host text; its emphatics hold across voices with no false alarm.

**Bridge released at 13:21** as `R10c-FLAT-*` on worker 1, pinned to the audited code revision; the first entry
waits (no GPU) for the two CPU resume verdicts on the final code.

## 2026-12-10 14:55 UTC — bridge, first arm: R10-FLAT-A4K (revision 3) against historical A4K (gate G3)

Released through the audit ledger gate (`R10_RELEASE` COMPLETE 13:58), trained 13:59-14:16 on worker 1 with the
pinned revision, no recovery event. Read after the readout gate (`R10_READOUT` COMPLETE: the six evaluation
directories used here pass `v3/readout_check.py`). Same parent (EMA), data, seed, steps, batch, multiplier, panels and
evaluation seeds as A4K; differences: fixed loss weight and the corrected margin (declared in the queue entry).
**One training run per arm**: the intervals below are paired bootstraps over panel sentences / items (2000
resamples); they describe the panel, not run-to-run training variation. Tool: `experiments/r9/v3/paired_bridge.py`
(inline helper, candidate for STIT's cluster bootstrap).

Kabyle voice and text, full panel: recall / twin false alarm.

| model | q | zˤ | sˤ (9 tokens) | ħ | host text q d: host / Kabyle voice | preserve mean / sw / xh | caps |
|---|---|---|---|---|---|---|---|
| parent EMA | .06 / .00 | .32 / .28 | .44 / .19 | .89 / .46 | +.06 / +.03 | .25 / .31 / .35 | 7/188 |
| A0K (historical replay only) | .07 / .03 | .37 / .26 | .33 / .18 | .81 / .54 | +.03 / +.07 | .26 / .28 / .37 | 2/188 |
| A4K raw (revision 2) | .60 / .00 | .74 / .02 | .33 / .04 | .98 / .08 | +.19 / +.37 | .28 / .33 / .41 | 19/188 |
| **R10-A4K raw (revision 3)** | **.62 / .00** | .63 / .02 | .78 / .03 | 1.00 / .08 | +.25 / +.57 | .26 / .34 / .33 | 6/188 |
| A4K EMA (revision 2) | .49 / .00 | .74 / .00 | .44 / .04 | 1.00 / .08 | +.03 / +.20 | .25 / .32 / .30 | 22/188 |
| **R10-A4K EMA (revision 3)** | **.61 / .00** | .68 / .00 | .67 / .02 | .96 / .00 | +.25 / +.47 | .25 / .29 / .33 | 12/188 |

REPORT half, q: parent .03, A4K .60, R10-A4K .67, A4K EMA .53, R10-A4K EMA .63; false alarm .00 in all.

Paired differences, revision 3 minus revision 2 (raw): q recall +.03 [−.11, +.16], q false alarm 0; zˤ recall −.11
[−.27, 0]; ħ recall +.02 [0, +.06]; sˤ recall +.44 [+.13, +.78] on 9 tokens (not for conclusions); preservation
PER −.027 [−.054, −.005] over 60 calibrated items (xh −.091 [−.169, −.030], sw +.014 [−.028, +.057]); frame caps
30 → 5 of 551 recordings, −.045 [−.064, −.029]. EMA: q recall +.13 [0, +.25]; preservation −.015 [−.040, +.011];
caps 39 → 17, −.040 [−.060, −.022].

Against the parent (same panels): R10-A4K raw q +.57 [+.46, +.69] with false alarm 0; zˤ recall +.32 [+.06, +.57]
with false alarm −.26 [−.40, −.12]; ħ false alarm −.39 [−.73, −.13]; preservation +.013 [−.007, +.034]; caps 7 → 5.
R10-A4K EMA: q +.56 [+.44, +.66]; preservation −.010 [−.028, +.008]; caps 7 → 17, +.018 [+.005, +.031].

- **G3 (the corrections do not remove the acquisition): PASS.** q recall is reproduced within the paired interval
  (.62 against .60, false alarm .00 in both); the fallback condition (q < .45 or false alarm > .10) is not met.
  Emphatic and pharyngeal recall with their false alarms are at the historical level (zˤ lower by .11 with an
  interval touching 0, 19 tokens).
- **Retention and frame caps are better than in the historical run, on this single pair of runs**: preservation is
  back within the interval of the parent (+.013 [−.007, +.034] raw; the historical arm was at +.03), caps fall from
  30 to 5 recordings. This is one training run against one training run: it is an observation on the corrected
  recipe, not yet an effect of the corrections. The replay-only pair (`R10-FLAT-A0` against A0K, training now)
  isolates the fixed loss weight; a second seed would be needed to call the retention difference established.
- **The EMA readout keeps the host-text q in revision 3** (+.25 [.25 / .00, n 32] with host voices; it was +.03 in
  the revision-2 EMA readout) at the parent's preservation (.25), with more caps than the parent (17 against 7).
- Host-text q under Kabyle voices is higher (+.57 against +.37 raw); under host voices +.25 against +.19. Parent
  floor +.06 / +.03. The paired tests on host-text units against the historical arm are still to be computed.
- Encoder twin cosine after training (flat): z:zˤ .56, s:sˤ .63, ð:ðˤ .50, k:q .51 (historical A4K .47-.51;
  replay-only .97 / .85): the corrected margin separates the twins as the historical one did.
- Training telemetry (first use on a full run): backbone clipped on 6-8 % of the steps of the last 100 (about 30 %
  in the revision-2 joint runs, where the loss-weight gradient entered the norm); encoder never clipped; margin
  active on 14 % of the contrast rows after step 500 (mean gap .22 in objective units against a margin of .05:
  the margin is mostly satisfied); largest gradient group flow_net (.54), then input_linear (.20). Fixed-weight
  dev terms: donor flow_diag .421 → .403, replay .356 → .363 (step 0 values equal the retrospective ones of the
  parent EMA to 4 digits: the two tools agree).

## 2026-12-10 15:25 UTC — bridge, control pair: R10-FLAT-A0 (revision 3) against historical A0K; bridge complete

Replay-only continuation, joint scope, batch 4, multiplier 4, EMA parent, same seed and data: the two runs differ in
the fixed loss weight only (stored configurations compared; `recipe_revision` 3 against none). Evaluation
directories validated (`readout_check_r10_a0.json` COMPLETE). One training run per arm; intervals are paired
bootstraps over the panel.

| model | q recall / FA | zˤ | ħ | host text q d: host / Kabyle voice | preserve mean / sw / xh | caps |
|---|---|---|---|---|---|---|
| parent EMA | .06 / .00 | .32 / .28 | .89 / .46 | +.06 / +.03 | .25 / .31 / .35 | 7/188 |
| A0K raw (revision 2) | .07 / .03 | .37 / .26 | .81 / .54 | +.03 / +.07 | .26 / .28 / .37 | 2/188 |
| R10-A0 raw (revision 3) | .08 / .00 | .53 / .26 | .85 / .62 | +.03 / +.13 | .26 / .31 / .37 | 2/188 |
| A0K EMA (revision 2) | .07 / .00 | .37 / .30 | .87 / .54 | +.03 / +.03 | .27 / .32 / .38 | 16/188 |
| R10-A0 EMA (revision 3) | .11 / .03 | .58 / .22 | .92 / .54 | −.03 / .00 | .27 / .32 / .38 | 14/188 |

Paired, revision 3 minus revision 2: raw q recall +.01 [−.05, +.08], preservation +.009 [−.009, +.029], caps 2 → 2;
EMA q +.04 [−.02, +.11], preservation −.007 [−.024, +.007], caps 16 → 20 of 551 (+.007 [−.002, +.018]).
R10-A0 against the parent: preservation +.018 [−.006, +.043] (xh +.05 [−.03, +.13]), caps 7 → 2.
R10-A4K against R10-A0 (the donor arm against its own replay-only control, both revision 3): q recall +.54
[+.43, +.65]; preservation −.005 [−.034, +.022]; caps 2 → 5 of 551 (+.005 [−.002, +.013]).

- **The fixed loss weight alone changes no measured outcome of a replay-only continuation** (q, emphatics,
  preservation, caps: every paired interval contains 0). Its verified effects are on what the optimiser sees
  (backbone clipped on 4-8 % of the steps instead of about 30 %) and on the logged losses, not on these readouts
  at 1,000 steps.
- Consequently **the better retention and the fewer frame caps of R10-A4K against the historical A4K are not
  explained by the fixed weight**: they come with the corrected margin, or they are run-to-run variation of the
  donor arm (one run each). Deciding between the two needs a second seed of the donor arm; it is not claimed.
- **In revision 3 the donor arm costs no measurable preservation over its own replay-only control** (−.005
  [−.034, +.022]) while acquiring q (+.54) with no false alarm; in revision 2 the same comparison was .28 against
  .26. Both arms sit at +.01 to +.02 above the parent with intervals that include 0.
- Replay-only EMA readouts have more caps than raw ones in both revisions (14-16 against 2 of 188); the donor arm
  shows the same direction (12 against 6). Recorded; not explained.
- zˤ recall in the replay-only arms (.37-.58 with false alarm .22-.30) is the parent's high-false-alarm pattern,
  not acquisition.
- Fixed-weight dev terms of this run start at donor .4194 / replay .3565, the donor arm's at .4211 / .3562: the
  common random numbers of `eval_terms` depend on the batch size (4 here, 8 there), so these dev terms are
  comparable between runs of equal batch size only (ledger OWN-19); `retro_terms.py` is the tool for comparisons
  across runs.

**Bridge stage C0: complete.** G3 PASS (14:55). Budget used by the bridge: about 1.3 GPU-hours on worker 1
(13:59-15:17, two trainings, five evaluations).

## 2026-12-10 17:05 UTC — second seed of the bridge pair (R10-FLAT-A4K-S2, R10-FLAT-A0-S2; seed 20261211)

Criteria written before the result (OVERNIGHT_PLAN_20261210.md, S2): q ≥ .50 with FA ≤ .06; preservation within +.02
of its own control (paired interval); caps ≤ 12/188. One run per seed: two seeds are a replication, not a proof.

Validity: both evaluations of the donor arm pass `readout_check.py` against the checked reference. The control's
two evaluations were first REFUSED by the check, wrongly (ledger OWN-31: the check assumed one token inventory for
every model; the Kabyle scorer writes no token for a generated file it cannot align). With the corrected identity
(every panel file accounted for, identical tokens on the files both scorings aligned) all four pass; files not
scored: A0-S2 raw 11 alignment abstentions (+5 unmapped, as every system), EMA 6; A4K-S2 0; seed 1 0.
**Their tokens are in no recall / false-alarm rate** (ledger OWN-32): the control's rates are over surviving sentences.

| system (full panel) | q recall / FA | zˤ recall / FA | host-text q (host voice ; Kabyle voice) | preserve mean (sw, xh) | caps |
|---|---|---|---|---|---|
| R10-FLAT-A0 (seed 1, control) | .08 / .00 | .53 / .26 | +.03 ; +.13 | .26 (.31, .37) | 2/188 |
| R10-FLAT-A0-S2 (control) | .03 / .00 | .26 / .19 | +.00 ; +.07 | .26 (.31, .34) | 23/188 |
| R10-FLAT-A4K (seed 1) | .62 / .00 | .63 / .02 | +.25 ; +.57 | .26 (.34, .33) | 6/188 |
| R10-FLAT-A4K-S2 | .57 / .00 | .68 / .00 | +.09 ; +.17 | .25 (.30, .34) | 19/188 |
| R10-FLAT-A4K-S2 (EMA) | .42 / .00 | .58 / .02 | +.06 ; +.10 | .24 (.29, .32) | 20/188 |
| R10-FLAT-A0-S2 (EMA) | .04 / .00 | .37 / .28 | +.00 ; +.00 | .25 (.30, .35) | 24/188 |

Paired bootstrap (sentences / items):
- donor arm against its own control, seed 2 (raw): q **+.53 [+.41, +.65]**, zˤ recall +.42 [+.20, +.67] with FA
  −.19 [−.30, −.08]; preservation −.004 [−.021, +.014]; all recordings' cap rate +.013 [−.009, +.036] (29 → 36 of 551).
  EMA: q +.39 [+.28, +.49]; preservation −.001 [−.023, +.021].
- seed 2 against seed 1, donor arm: q −.06 [−.19, +.08]; preservation −.011 [−.027, +.004]; cap rate
  **+.056 [+.038, +.076] (5 → 36 of 551)**.
- seed 2 against seed 1, control: preservation −.012 [−.036, +.011]; cap rate **+.049 [+.031, +.069] (2 → 29 of 551)**.

Reading, gate by gate:
1. **Acquisition: replicated.** q .57 / .00 (criterion met), zˤ .68 / .00, again with the plain twins protected
   (FA of zˤ falls against the control). The donor effect over its own control has the same size as in seed 1 (+.54).
2. **Preservation: replicated.** The donor arm costs nothing against its own control (interval within ±.021).
3. **Frame caps: criterion NOT met (19/188 > 12/188), and the reading of the bridge changes.** The control of the
   same seed has 23/188: the cap level is a property of the continuation's seed, with or without the donor
   (2 → 23 in the replay-only control). The bridge's "30 → 5 of 551 caps with the corrected trainer" compared one
   seed of each trainer: it is NOT established as an effect of the correction. Caps / EOS stay an open, separate
   problem of every 1,000-step continuation of this parent (stage EXTW tests the trimmed parent tonight).
4. **Host-text transfer: not replicated in size.** q on host text +.09 (host voices) / +.17 (Kabyle voices) against
   +.25 / +.57 in seed 1 (n = 32 / 30 pairs: wide intervals). The first seed's transfer must not be quoted as the
   recipe's value; the third seed (worker 2) and the reuse panels decide.
5. EMA of the donor arm is lower than raw on q in both seeds (.42 here): readouts stay raw AND EMA.
