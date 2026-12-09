# P-DOSE replication plan (prepared 2026-12-04; NOT queued)

Queue this only if P-DOSE reads R1 + R2 with R3 not SPILLOVER, i.e. a selective dose response at probe level. The
design copies P-DOSE: same ladder, controls, pairing, shape / context / acoustic readout and decision rules. Changes:
- the edited encoder columns;
- the carrier selection;
- the system;
- the probe cell.

## Instruments
Replication is only on cells with a calibrated instrument. Status from `kab_calibration_summary.json`,
`ta_acq/ssl_probe_v2/calibration.json` and the donor atlas.

| contrast | encoder column(s) edited | instrument | validated cells | usable here |
|---|---|---|---|---|
| zˤ\|z (Kabyle) | pharyngealized on z | Kabyle L12 neutral probe | pooled, initial, medial | YES. Seen feature × base, so this is a within-encoder replication, not a held-out one |
| sˤ\|s (Kabyle) | pharyngealized on s | Kabyle L12 probe | pooled, medial | count-limited (57 marked calibration tokens); secondary |
| q\|k (Kabyle) | place_velar → place_uvular (two-column edit) | Kabyle L12 probe | pooled, medial, final | YES. A place change, not an additive bit |
| ħ\|h, ħ\|χ, ʕ\|ħ, ʕ\|ʁ (Kabyle) | place / manner columns | Kabyle L12 probes | medial (and initial) | possible. Multi-column edits; ħ\|h FA is high on host voices |
| tˤ\|t (Kabyle) | pharyngealized on t | — | UNUSABLE (calibration rejected) | NO |
| ɖ\|d, ʈ\|t (Tamil retroflexion) | place_alveolar / place_dental → place_retroflex | Tamil SSL L12 probes | ɖ\|d pooled + medial; ʈ\|t medial only | YES (retroflexion) |
| ɻ\|r, ɭ\|l (Tamil) | place_retroflex (+ approximant / lateral) | Tamil SSL L12 | ɻ\|r pooled + medial; ɭ\|l final only (medial REJECTED) | ɻ YES; ɭ final only |
| voicing (b\|p, d\|t, ɡ\|k) | voiced | — | NO CELL (atlas) | NO: instrument missing |
| aspiration (pʰ\|p, tʰ\|t, kʰ\|k) | aspirated | — | NO CELL | NO: instrument missing |
| labialization (kʷ\|k, ɡʷ\|ɡ) | labialized | — | development only (sn zʷ\|z), NO CELL | NO |
| vowel length (aː\|a, …) and consonant length (tː\|t, …) | long | — | NO CELL | NO: needs a duration instrument (E-ANN or a calibrated duration cue) |

The owner's candidates voicing, aspiration, labialization and vowel length have no calibrated instrument today. Running
them would give INCONCLUSIVE by rule. They wait for instrument development: STIT contrast-validate on native real
speech, then a registry cell.

## Replications (priority order)
1. **R-ZH: pharyngealized dose on z, Kabyle, same U3-ho system** (`v0_gen.py --design pdose`, base symbol z instead of
   ð).
   - Carriers with ≥ 2 plain z (eval roles and the cv17-test pool); validated cells initial / medial.
   - Tests whether the graded, local response is a property of the column or of the held-out conjunction. The feature
     is seen with z in HO training.
   - GPU ≈ .5–.7 h (fewer carriers than ð; 10 conditions).
2. **R-RETRO: retroflexion dose, Tamil**.
   - System: Mixed23 + ta2 delta (`checkpoints/ta2_deltas`) + released UPB-23 encoder. The atlas gives released-encoder
     access ≈ table access (.95 vs .96 for ɖ), so the encoder path is live.
   - Edit: place_alveolar (or dental) 1 → 1 − s and place_retroflex 0 → s at one /d/ or /t/ in carriers with two, s on
     the same ladder.
   - Readout: Tamil SSL L12 cells ɖ\|d (pooled / medial), ʈ\|t (medial).
   - Acoustic: F3 / centroid lowering (retroflex) instead of F2.
   - Preflight: confirm the Tamil probe scorer's token export and the carrier counts; a FAIL here = do not queue.
   - GPU ≈ .7–.9 h.
3. **R-UVU: place swap k → q on the U3-ho system** (optional). A two-column place edit with the q\|k probe. GPU ≈ .5 h.

Shared decision rule per replication: P-DOSE's R1 / R2 / R3, and shape. The response is called a general property of
the feature columns only if ≥ 2 of 3 replications show R1 + R2 with R3 not SPILLOVER. One success is a contrast-specific
result. Total ≤ 2.1 GPU-h. Each replication is pre-registered separately before its generation.
