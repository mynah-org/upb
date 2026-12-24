# ES V4 receipt — PER floor + completeness battery (2026-12-24, dgx1)

Design: `V4_BATTERY_DESIGN.md`. Script: `es_battery_v4.py`
(battery_version 4), tests `tests/test_es_battery_v4.py` (9/9 pure).
PT gates/records unchanged. Output: worker
`~/upb-runtime/es_battery_v4_out.json`.

## PER floor (lv60, real ES pool)

`es_per_floor.py` on replay pool ES rows: n_selected 241,
n_measured 239 (2 mapping abstentions), **PER micro 0.122**,
median-row 0.113. Recognizer competence clears the 0.25
admissibility discussion threshold by a wide margin. (Floor rows
overlap battery rows by construction — same pool; the floor gates
instrument competence, the battery gates completeness discrimination.)

## Battery v4 verdict: LOCK_FAILED (all 3 length bins)

Frozen bins (phones): [0-130], [131-164], [165+]. Attempted per bin:
positives 162/162/154 (REAL+RT), tiers n=154-162. At descriptive
best-Youden audit taus (bin0 0.872 / bin1 0.769 / bin2 0.229 —
calibration drift confirmed):

| tier (gate) | bin0 | bin1 | bin2 |
|---|---|---|---|
| recall REAL+RT (>=0.90/0.85) | 0.920 | 0.944 | 0.955 |
| TRUNC_ONLY_30 (<=0.05) | 0.049 | 0.000 | 0.000 |
| WRONG_FINAL (<=0.10) | 0.000 | 0.000 | 0.013 |
| ZERO_AUDIO (=0) | 0.000 | 0.000 | 0.000 |
| DROP160 >=160ms (<=0.10) | 0.238 | 0.242 | 0.500 |
| INTERNAL_OMIT (<=0.10) | 0.901 | 0.975 | 0.974 |
| APPEND+REPEAT (<=0.10) | 0.914 | 0.957 | 0.948 |
| PAUSE ctrl (>=0.85) | 0.926 | 0.963 | 0.974 |
| RATE_SLOW ctrl (>=0.85) | 0.877 | 0.914 | 0.935 |
| LAST2 ctrl (>=0.85) | 0.914 | 0.914 | 0.961 |
| DROP_LAST1 >=80ms (diag 0.25) | 0.600 | 0.683 | 0.889 |

Diagnosis (measured, structural): `stit.ctc_tail.verify`
p_complete ("full prefix emitted somewhere") detects truncation and
wrong finals, but is blind by construction to internal omissions and
appended content (extra/missing-middle audio does not reduce the
prefix-end posterior), and remains weak on final-phone drops even at
>=160 ms excised. This is a scorer-class limitation, not an ES or
threshold problem: no feasible tau exists in any bin. The v4 lock
correctly FAILED; no gate was moved.

## Consequence: automated D3 stays off; human oracle instead

R_oracle on ES is measured with the owner as blind measurer of
record (Neon-listed fallback, 0 GPU-h instrument): fork-eval
generation with K in {5,10,20,40} past first EOS crossing on the
prevalence early-stop subset (entry SA-E1-DGX-ESORACLE), blind
A/B pack (baseline vs K40 + 20% duplicates) built by
`build_oracle_pack.py`. Automated D3 remains gated on a future
scorer with internal-omission/tail-residual sensitivity (STIT-side
design, separate pre-registration).

## Not verified

- Owner blind ratings (pending).
- Whether a tail-residual/internal-fit score can reach the tier
  gates (requires STIT scorer work; fit_full AUC was ~0.49 on PT).
- ES floor speaker-disjointness vs battery rows (same pool).
