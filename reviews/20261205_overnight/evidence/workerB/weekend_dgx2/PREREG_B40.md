# PREREG B40 - held-out confirmation of the dev-selected shared backbone (weekend DGX2, written 2026-12-04 ~22:10 UTC,
before any held-out generation or score)

Authority: DGX2_PLAN_REVISED.md section B40 and "Confirmatory bar for B40" / "Per-clip bar". Research lineage only.

- Held-out set: weekend/shared/hold.json (frozen, wk_split.py; 64 Tamil / 112 Kabyle / 72 legacy items, speakers and
  sentence families disjoint from dev and stress; never used for selection). Seeds 11 and 12.
- Systems (one generator wk_gen.py, stock serving settings): candidate (one acoustic checkpoint frozen from B25/B30 dev
  before any held-out access) and Mixed23 on all items; B11 on Tamil; KC on Kabyle; named stress keys seeds 11/12 with the
  B25 anchors (B11 stock / B11+F / base+F). Controls may be generated before the candidate is chosen (candidate-
  independent); the candidate job re-renders 12 control clips and requires bitwise identity (same-run tie).
- Host panel (supplementary, descriptive for positive reuse): u7 eval_items h1_qk_held (208 texts, unseen host voices,
  seed 11) for the candidate, scored with h1_score.py together with the exact-identity CMERGE-gen h1 outputs of Mixed23
  and KC (same weights, generator, prompt, item, seed, settings). No verified STIT calibration of the host q cell is
  applied: the host result cannot decide; cross-language reuse is NOT claimed from it.
- Deciding readout: frozen cmerge_readout.py per cell (candidate vs single specialist), d = hit - FA, 2000 paired
  item-cluster bootstrap draws seed 0 (seeds of an item together), speaker-cluster sensitivity, complete-case and
  all-item (missing = miss / FA) denominators. Cell bar: delta d lower 95 >= -.10 and FA rise upper 95 <= +.10 vs the
  single specialist; >= 10 marked and >= 10 plain units; validated positions only; conclusion change across denominators
  -> INCONCLUSIVE. Previously weak Tamil ɻ|r and Kabyle q|k (and ðˤ|ð where evaluable): lower 95 delta d > 0 vs Mixed23
  required (reported from the paired bootstrap of candidate - base).
- Clips: wk_triage net harm (candidate-only minus reference-only severe flags; ta vs B11, kab vs KC, replay vs Mixed23)
  upper 95 <= +.05 per group; named stress keys reported per system; flagged severe clips go to the blind listening list;
  unresolved severity -> INCONCLUSIVE for the clip gate. PER per language on legacy replay reported (short panel: scoped).
- PASS (scoped native/legacy screen) = all evaluable cells pass + ɻ|r, q|k lower > 0 vs Mixed23 + clip gate PASS.
  FAIL = a failing evaluable cell or clip net-harm lower 95 > +.05. Else INCONCLUSIVE. One small held-out screen licenses
  a research follow-up only. Cross-language reuse is reported separately and is required for a positive Sunday answer.
- If no dev-eligible candidate exists at slot start: B40F = the matched base / B11 / KC controls only; no candidate verdict.

## Amendment (2026-12-04 ~22:10 UTC, before any B25/B30/B40 generation): stress set v2
The named stress set adds the coordinator triage continuation / re-reading keys fr__10065_10039_000443, fr__11954_7727_000042,
pl__3492_2857_000012, pl__3492_2857_000038, pl__7014_6254_000414 (seeds 11/12); splits rebuilt by the same rule (hold unchanged in
counts, dev legacy re-drawn). Per clip the triage also reports the repetition_check cues (loop >= .75, stationarity >= .30,
vowel-run excess >= 4), item1_type and continuation, all UNCALIBRATED triage signals; on stress keys an item1_type /
continuation signature on the candidate (and not on Mixed23) is an unconfirmed severe signature (PASS_PENDING_LISTEN).
Success direction for targeted replay: removing these signatures while keeping the native contrasts.
