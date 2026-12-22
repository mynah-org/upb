# H1 sec.67 EOS readout receipt (2026-12-22 night)

Arm T01 = H1T01@1000 (sb-trimmed replay, verbatim donor R1, parent
PAR23; train receipt H1_TRAIN_RECEIPT.md) vs control D3a@1000
(existing). Matched EOS dumps (eos_dump, cfg2 seed11 ema, threshold
1e9 recording): H1 pv11/pt11 PASS (retried after mkdir/out-exists
entry bug); D3a pv11b regenerated PASS (historical S61 pv11 entry had
FAILED rc6 with empty out dir); D3a pt11 from the eosmech relay.
Readout: `h1_eos_readout.py` with the shared eosmech items file
(matched clock both arms; absolute rates inherit that convention),
threshold −1.0, countdown 1, classify margins early 0.1 s / late 0.6 s.
Raw: h1_eos_readout.json (this dir, regenerated at readout time).

## Numbers (common judged items)

PV (n=85): late rate D3a 0.459 → H1 0.459, paired Δ = 0.000,
CI95 [−0.059, +0.059]. Silent-tail median 0.35 s → 0.52 s (worse).
Caps 0 → 0. Duration-ratio medians identical (3.71).

PT (n=31): early rate 0.258 → 0.323, paired Δ = +0.065,
CI95 [0.000, +0.161]. Silent-tail median +0.16 s → −0.02 s.
Caps 0 → 0.

## Verdict (sec.67 locked rule): INCONCLUSIVE

No decision branch fires: PV late Δ (0.000) is not ≤ −0.05 (no
improvement signal); PT premature Δ (+0.065) exceeds both the +0.03
guard and the +0.05 tradeoff branch point estimate, but its CI95
includes 0, and both-|Δ|≤0.03 (abandon) fails on PT. Per the locked
rule: **no 3000-step continuation without a design change**; H1 is
not promoted. Point estimates are adverse on both endpoints (PV late
unchanged with longer silent tails; PT premature up). Retention
duals and AR /q/ recall were not computed: the sec.67 decision rule
gate is on these EOS endpoints, and with no positive EOS signal there
is nothing to promote for the guards to protect. Target-end-truth
labelling remains adopted for future pool builds on the Phase-0
evidence (census asymmetry is measured fact), but the training-side
hypothesis "trimming replay tails fixes the completion signal at
1000 steps" is not supported by this screen.

Caveats: small judged n (PV 85 / PT 31 common items under the shared
old-clock items file); single seed (23) by design; donor verbatim per
amendment (donor trim is 0.2% of seconds, not the active ingredient
hypothesis).
