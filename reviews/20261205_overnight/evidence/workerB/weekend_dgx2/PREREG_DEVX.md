# PREREG DEVX - exploratory dev-extension panel (written 2026-12-05 04:04 UTC per worker `date -u`, before any DEVX generation)

EXPLORATORY estimation only: it never changes a recorded verdict (B25 / B30 / B30M / B30U / B30-REP stay as recorded), the
hold split is untouched, no selection is made on it.
- Feasibility (CPU, devx_build.py): candidates = Tamil / Kabyle manifest rows whose speaker is in no training role / train
  manifest used tonight (B11/ta3, KC/kab1c, kab1/kab1b, ta/ta2, U7/CUM/B30 plans, ta2_realign) and in none of dev / hold /
  stress. Reachable: Tamil 25 utterances from ONE speaker (ɻ 1, ɭ 6, ʈ 5) -> Tamil cells NOT reachable (stated, not
  estimated); Kabyle 1,078 utterances / 303 speakers (q 284, ðˤ 215, ħ 270 carrier utterances). Two deciding cells (kab q|k,
  kab ðˤ|ð) can exceed 60 marked units -> the coordinator's condition holds for Kabyle only.
- Panel weekend/shared/devx/devx.json (sha 28a941b9): 463 utterances carrying q or ðˤ + 150 plain-only utterances (k / ð),
  266 speakers, prompt = another utterance of the same speaker (never the item itself). Some of these utterances were part
  of the historical C-MERGE evaluation pool (not of dev / hold); noted, irrelevant for an exploratory estimate.
- Arms (fixed): Mixed23 (base), B11 (ta_orig), KC (kab_orig), c1_75, sum11, b30m600, b30u600 (b30u), b30u2 600; one decoder
  (wk_gen.py), stock serving settings, seed 11 only (budget), recognition as tonight.
- Readout (lane 2): Kabyle probe_L12_neutral (validated positions only) per token; frozen cmerge_readout per arm vs KC (and
  vs Mixed23), d = hit - FA, 2000 paired item-cluster bootstraps seed 0, complete-case and all-item; paired b30m / b30u /
  b30u2 - c1_75 with the comparator in the single role; per-clip triage reported. Precision report: interval width / MDE
  per cell (DEV_POWER method). Statements are estimates with intervals; no PASS / FAIL is assigned.
- Cap: 150 GPU-min booked as 90 for generation + recognition; hard stop as the track (11:00 UTC).
