# DGX2 weekend track - Saturday 11:00 UTC handover (written 2026-12-05 ~03:00 UTC; queue drained at 02:59 UTC)

All paths relative to ~/fable-upb-staging on worker B unless absolute. Times are UTC (worker `date -u`); run-dir names
(e.g. WKD2-B30-train-20261205T023314Z) carry the worker LOCAL time (UTC+1), not UTC. Running log: regression/weekend_dgx2/RUNLOG.md.
Taxonomy per record: TECHNICAL_FAILURE / BLOCKED / INCONCLUSIVE / FAIL (scientific, preregistered rule) / PASS.

## Per-slot verdicts
| slot | verdict | taxonomy | GPU-min | key evidence |
|---|---|---|---|---|
| B00 U7G | COMPLETE, forwarded (U7G_FORWARD.md) | primary host = supported null | 0 after handoff | in-language donor gains large in every arm; host contrasts all ~; preserve a/b/d PASS, c INCONCLUSIVE |
| B00 A2 (CPU) | historical C-MERGE INCONCLUSIVE (exact parity) kept; Amendment 2 = NO_GO / NAIVE_ADDITION_PARTIAL | FAIL (A2 rule) | 0 | 23 identical + 1 within 2e-3; ta ɻ|r FAIL complete-case (-.042 [-.130,.042]) but all-item +.016 [-.082,.121]: denominator-sensitive; 7 other cells PASS |
| G2PMT | DECISION FAIL (preregistered) | FAIL | 143 (T 50+50, E 20+17, BASE6-R 6) | sole trigger yo median NEW/OLD duration .865 < .90; no African CER cell INFERIOR; EXPLORATORY: trigger = OLD trailing silence (7.1 vs 3.1 s; OLD seed 6 9.15 s anomalous; effective speech NEW/OLD 1.017) - an EOS / stop difference, not speech rate or omission |
| B10 | BLOCKED | BLOCKED | 0 | harness on worker A; recovery copy done; port needs a new driver (RECOVERY_B10_B20.md) |
| B25 | FAIL, no arm selected | FAIL | 24 (+15 supplementary seed 12) | every merge arm fails >= 1 dev cell vs the specialists (sum11 ɻ|r -.205 [-.411,-.002]; small dev cells); gains over Mixed23 large in both languages (partial cumulative-acquisition evidence) |
| B30 | FAIL, no arm selected | FAIL | 23 | from Mixed23, 600 steps: Tamil ɻ|r acquired (targeted vs B11 +.011 [.000,.038]) but Kabyle not (q|k -.57, ðˤ|ð -.72 vs KC); targeted replay: no clip-tail reduction shown (net harm +.036 [-.018,.089]) -> no credit |
| B30M | FAIL, no arm selected | FAIL | 12 | from c1_75: no recovery of the merge-lost cells vs the merged start (ɻ -.080, ɭ -.070, ðˤ -.059, CIs include 0); keeps Kabyle far above B30 (q|k +.41, ðˤ|ð +.60); 7 unconfirmed stress continuation signatures |
| B30-REP | FAIL (same per-cell verdicts as b30m) | FAIL | 12 | seed 20261202: rep - b30m within CI on every cell (ɻ -.102 [-.323,.035], q|k -.102 [-.316,.150]); the dev conclusion replicates |
| B40 | B40F: no dev-eligible candidate | INCONCLUSIVE (no candidate verdict) | 13 controls + 25 pregen (archived unscored) | matched hold controls base / B11 / KC seeds 11/12 exist |
| B20 | BLOCKED (handled on worker A) | BLOCKED | 0 | recovery copy done; not duplicated here |
| Total | | | 267 of 585 billed | 1 idle hour (wrapper stall, billed 0); GPU idle after 02:59 by design (no approved job with ready prerequisites; B10 BLOCKED) |

## Sunday question status
Not supported. Native retention: no shared checkpoint cleared the dev specialist bounds (B25 / B30 / B30M, replicated);
cross-language reuse: unmeasured on a candidate (B40F; U7G host reuse null); clip / legacy preservation: unresolved
(unconfirmed continuation signatures, listening pending). First failed part: native retention vs the single specialists
(Kabyle under joint training from Mixed23; Tamil ɻ / ɭ and Kabyle ðˤ under merging). Smallest discriminating follow-up
(candidates): longer joint training from the merged start with upweighted lost cells (the BLOCKED optional arm), or
teacher distillation from B11 / KC (spec bullet 4), evaluated on the same frozen dev panel with larger dev cells.

## Frozen inputs and hashes
- Splits weekend/shared/{dev,hold,stress}.json (+ .jsonl, SPLIT_REPORT.json; SPLITS_SHA256SUMS): dev c83f34ce, hold 71fdc999,
  stress 29c83974 (v2, 10 files x seeds 11/12; v1 moved to weekend/shared/superseded_v1_stress5/).
- Merge deltas (immutable): weekend/shared/preserved_b25_merges/ (SHA256SUMS, MANIFEST.json): sum11 76faf5a6 (= historical
  C-MERGE), c75_75 e9f0875e, c1_75 20e2e9f8, conflict d6640ab8. Strongest-merged rule: STRONGEST_MERGED_RULE.md -> c1_75.
- Joint plans weekend/shared/joint (SHA256SUMS, EXPOSURE.json PASS, STIT preflight rc 0, coverage loss none): uniform
  c4a279f9, targeted 28569b3c.
- Research checkpoints (base-relative to Mixed23 08d0698a, stock EOS head, RESEARCH_ONLY_EOS_LIMITED; worker-runtime/dgx2/runs):
  B30 uniform300 fbdcf85c / uniform600 f49578c1 / targeted300 89a6027e / targeted600 344ff317 (WKD2-B30-train-20261205T023314Z/export);
  B30M b30m300 36d41286 / b30m600 ca408cf5 (WKD2-B30M-train-20261205T025520Z/export); rep300 / rep600 (WKD2-B30-rep-20261205T033129Z/export).
  Disposable scratch bases under weekend/shared/init/ (c1_75 d8b32ff2). Never production, never CUM3 / selector inputs.
- G2PMT: arms/{OLD,NEW}/milestones (OLD checkpoint_00016250 fcf2ad70), eval/{OLD,NEW,BASE6}, eval/READOUT.json (+ READOUT_EXPLORATORY_NOTE.md,
  YO_DURATION_DECOMP.{md,json}, SPK_SIM_CPU_SUMMARY.json; v1 partial readout kept as READOUT_v1_BASE6partial.json).

## Per-clip evidence
- Readouts: regression/weekend_dgx2/out/{B25_dev, B25_dev_pooled_SUPPLEMENTARY, B30_dev, B30M_dev (+ PAIRED.json), B30REP_dev}:
  cand/<arm>/CMERGE.{txt,json} (frozen cmerge_readout per arm), triage_dev.json / triage_stress.json (per-clip flags, net harm,
  UNCALIBRATED repetition cues, listening list), DECISION.{txt,json}.
- Stress keys (named, outside the estimand): Polish item 1 pl__3492_2857_000019, F-divergent es/it/nl/pl/pt keys, continuation
  keys fr x2 / pl x3 (seeds 11/12), with B11 stock / B11+F / base+F anchors in the B25 stress run.
- Repetition detectors for independent review (not in src/stit): regression/weekend_dgx2/review_repetition_detectors/.

## Listening (to do Saturday)
regression/weekend_dgx2/LISTEN_PACK_SAT: 22 blinded families (Polish known positive separate; 4 stress continuation; 4 ta
twins; 4 kab twins; 4 legacy; 3 triage-flagged b30m; 2 held-out host q|k), 20 real + 20 Mimi-codec anchors, key hidden.

## Open items for the independent review
1. Confirm / reject the unconfirmed continuation and loop signatures by blind listening (clip gates are PENDING_LISTEN).
2. Decide whether the dev bound (lower 95 >= -.10 vs the specialist on 48 ta / 72 kab items, one seed) is adequately powered;
   the pooled-seed supplementary readout did not change any verdict.
3. B10: write the driver (B11 system, stock-head rule table with F, prompt toggle, policy items) or run on worker A.
4. G2PMT: decide whether the duration bound should measure effective speech instead of wav seconds (a new metric version;
   the recorded FAIL stands).
5. STIT: encode the Polish-loop / F-divergence / continuation fixtures as regression cases (staged in stress.json and the
   review copy; not yet in the suite); move wk_triage per-clip logic into stit regress after calibration.

## Addendum (03:00-04:00 UTC; coordinator / owner directive 03:00)
| slot | verdict | taxonomy | GPU-min | key evidence |
|---|---|---|---|---|
| B30U seed 1 (b30u, a168c16b) | dev FAIL | FAIL | 12 | vs c1_75: ɻ +.103 [-.022,.333], ɭ -.019, ðˤ -.077, q|k +.043; vs B30M ɻ +.183 [.011,.407]; no recovery credit vs c1_75 |
| B30U seed 2 (b30u2, de6124a6) | dev FAIL; replicates seed 1 direction | FAIL | 12 | vs c1_75: ɻ +.080 [-.243,.415], ɭ -.024, ðˤ +.018, q|k +.202 [.040,.427] |
| B30D (distillation) | BLOCKED (gate keep .462; after Amendment 1 .847 < .90; teacher frames -33 %) | BLOCKED | 8 (render only) | KC teacher renderings fail the gate in 30 % of Kabyle rows; length-matched teacher data needed |
| Power (DEV_POWER.md) | dev underpowered for ɻ / ɭ / q|k / ðˤ (P(show NI at true 0) .12-.55) | - | 0 | ~65-140 marked units needed per cell |
Bugs found and fixed tonight (TECHNICAL_FAILURE, outputs kept): arm_readout.sh name shadowing (first B30U paired readout); g2pmt readout scored before BASE6-R finished; coordinator wrapper rc suffix (main-lane stall 23:36-00:37).
DEVX (EXPLORATORY, PREREG_DEVX.md, 49 GPU-min): Kabyle-only dev extension (613 utterances, training / dev / hold / stress-disjoint
speakers; Tamil unreachable: 1 disjoint speaker). With 207-255 marked units per cell: sum11 vs KC q|k -.032 [-.100,.035], ðˤ|ð -.021
[-.077,.030] (zˤ|z -.147); c1_75 vs KC q|k -.245, ðˤ|ð -.154; consolidation from c1_75 recovers part (b30u q|k +.094 [.013,.172],
ðˤ|ð +.123 [.069,.179] vs c1_75). Implication for the review: the dev-based strongest-merged rule (min gain over Mixed23) chose a
variant that sacrifices Kabyle; sum11 is the better merged start for Kabyle; Tamil retention still needs more Tamil speakers.
out/DEVX/DEVX_ESTIMATES.md. B30U-S (EXPLORATORY, post-DEVX choice of start; PREREG_B30US.md; 36 GPU-min): B30U recipe from sum11, two seeds (b30us600 e38000e2,
b30us2 600 5f4703a6). On DEVX Kabyle it keeps the sum11 level (vs sum11 q|k -.019 / -.049, ðˤ|ð +.016 / +.001; vs KC q|k -.051 / -.081,
ðˤ|ð -.006 / -.020, zˤ|z -.158 / -.056) and beats B30U-from-c1_75 on q|k (+.10 / +.08); on dev it moves Tamil toward B11 (vs sum11
ɻ|r +.114 / +.026, ɭ|l +.130 [.014,.259] / +.061; underpowered, direction only). Best candidate for the next confirmatory step
(needs Tamil power: more Tamil speakers, and listening of the persistent Polish / French continuation signatures).
out/DEVX_B30US/ESTIMATES.md, out/B30US_dev, out/B30US2_dev. GPU total 384 of 585 GPU-min; idle from ~06:38 UTC by design (reason in RUNLOG).
