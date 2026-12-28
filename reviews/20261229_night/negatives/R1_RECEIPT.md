# R1(ii) strict-coverage recomputation — receipt (2026-12-28 night, dgx1 CPU)

Spec: NEGATIVES_AUDIT.md §5 R1 (NEG-15). Scope executed tonight: part (ii)
only — strict minimum-duration coverage over existing oracle spans.
Part (i) Part-A trigger re-evaluation (S71B stop-frame join) NOT executed;
recorded as remaining R1 item below.

Code: `r1_strict_coverage.py` (this dir; deployed copy
`~/upb-runtime/staging-night28/r1_strict_coverage.py`, run via `$STAGE/cpu.sh`).
Inputs (worker, unmodified):
- PT: `~/upb-runtime/exp/nc1/TFPROBE-M1/EOSORACLE/oracle_v1.json` (100 rows)
- AR: `~/upb-runtime/exp/nc1/ARORACLE/oracle_ar_v1.json` (rows per file)
Outputs fetched to this dir: `r1_strict_pt.json`, `r1_strict_ar.json`.

Definition: strict-complete at k iff `nat_align.reached_idx == L-1` AND
final-phone span `end[L-1]-end[L-2] >= k` recogniser frames. Primary k=2
(40 ms per spec); sensitivity k=1,4. Control gate (fail-closed): complete-band
strict-complete rate at k=2 must be ≥0.80 else INCONCLUSIVE-measurer.

## Measured results (executed numbers)

| panel | band | n | strict-incomplete k=2 | frac (decided) | Wilson95 | k=1 | k=4 |
|---|---|---|---|---|---|---|---|
| PT | premature | 18 | 4 | 0.2222 | [0.090, 0.452] | 0.0 | 0.7222 |
| PT | complete (control) | 80 | — | rate 0.9125 ≥0.80 PASS | | | |
| AR | premature | 30 | 1 | 0.0333 | [0.006, 0.167] | 0.0 | 0.3333 |
| AR | complete (control) | — | — | rate 0.9571 ≥0.80 PASS | | | |

Abstentions: 0 in all premature cells (no missing/non-monotone spans).
Falsification rule (spec): premise reopens iff premature incomplete frac
≥0.50 at k=2 with control gate passing. **Outcome: premise HOLDS at the
preregistered k=2 on both panels** (PT upper Wilson bound 0.452 < 0.50;
AR 0.167). Sensitivity note: at k=4 (80 ms) PT premature incomplete rises
to 0.722 — final phones in the premature band are predominantly short;
the k=2 primary and control gate are the preregistered readings, k=4 is
reported as a limitation, not a verdict. At k=1 both panels are 0.0
(the original oracle's visited-phone definition).

## NOT done / remaining R1 items

- Part (i): Part-A trigger re-evaluation under the locked ≥50% rule with
  fixed phone-index alignment and stop-sliced audio (needs S71B receipt
  join + EOSDUMP stop frames; EOSDUMP run dirs S71-D3A3000-pv11/pt11 exist
  on the worker under `worker/standalone/runs/`).
- No GPU-h spent (CPU recomputation over receipted spans; recogniser was
  not re-run — spans are the original oracle's, so this audit inherits
  that recogniser's calibration limits, stated in NEG-16).
- Evidence class: MEASURED recomputation on existing artifacts; the
  zero-premature-headroom premise survives at k=2 as *realised-phone*
  (≥40 ms final span) rather than visited-phone evidence.

## Coordinator addendum post-Neon-XHigh (2026-12-28 night) — k=4 controls

Neon XHigh Q2 correctly noted the receipt table omitted k=4 control rates.
They were computed in the same run (`r1_strict_*.json`, all bands × k):

- PT k=4: premature 13/18 = 0.722 [0.491, 0.875] vs complete 47/80 =
  0.588 [0.478, 0.689]. Intervals overlap; excess = +13.5pp, identical to
  k=2 excess (0.222 vs 0.088). AR k=4: premature 0.333 vs complete 0.343
  (no excess). At k=1 all bands 0.0.
- Corrected reading: the k=4 PT majority is predominantly definitional
  (59% of natural complete PT items have final-phone spans <80 ms), with a
  consistent ~+13.5pp premature-band excess at both k=2 and k=4 that is
  statistically inconclusive at n=18 (Wilson intervals overlap at every k).
  AR shows no excess at any k. NEG-06 therefore stands as VALID WITH
  LIMITED SCOPE downgraded: PT premature band may contain a small clipped
  minority (~4 excess items per 100-item panel at k=2); the battery's
  content-completeness leg (not duration alone) is required. The
  "premise holds" line above is superseded by this addendum for PT.
- R1(i) (Part-A trigger with stop-sliced audio) remains NOT executed.
