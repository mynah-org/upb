## 62. Enlarged q panel evaluation (PREREGISTERED 2026-12-20; Neon #16)

DIAGNOSTIC_ONLY. Promotion remains HALTED; this section licenses at
most a §60-style promotion-candidate DESIGN if every §59 branching
condition holds on the enlarged panel. No §62 generation entry may
queue before the panel manifest is built, hash-frozen, and recorded
here (Neon #16: enlarged panel must be preregistered before §62
evaluation; thresholds unchanged).

**Panel.** Plain-k/q Arabic evaluation items, n ≥ 150 target items
(current §59/§60 panel: 54 common items, 24 speakers,
`r1_probe_delta.json`; recall SE ≈ 0.065 — the CI-lo leg
is under-powered at that size). Construction reuses the existing
ar-probe panel builder and item filters verbatim; only the item
count grows (next eligible items from the same eval pool, same
selection rules). Frozen manifest sha256 recorded in this section
before first generation. Speakers eval-disjoint from the AR donor
train pool (asserted by builder, receipted). GT-side twins (plain k)
included per existing panel form; FA estimand unchanged.

**Gate form (unchanged from §59, verbatim legs):** q pass = recall
≥0.40 OR Δrecall ≥+0.30 (speaker-cluster CI-lo ≥+0.20), AND FA point
≤0.15 AND cluster CI-up ≤0.25, AND AUC ≥0.75; computed by the frozen
readout (`corrected_readout.py` v2 hashes). ʕ retained form and PT
dual-bulk Q3 form also unchanged and reported alongside.

**Primary comparisons (predeclared, no seed shopping):**
1. Dose: D3a@3000 (seed 23) vs B3b@2000 (seed 23), enlarged panel.
2. Context: D3b@3000 (seed 23) vs D3a@3000 (seed 23), enlarged panel.
Secondary (reported, not decisive alone): R1 (seed 11) endpoints on
the enlarged panel; D3a/D3b intermediate checkpoints if the dose
curve legs warrant. Both train seeds reported for every checkpoint
that has them.

**Power note.** At n=150, recall SE ≈ 0.04 near 0.35; the Δrecall
CI-lo ≥+0.20 leg remains the binding constraint and is the point:
a pass must be a measurement, not a lucky draw.

**EOS legs.** PV47S multi-seed gens + caps-8 required before any
promotion-candidate design (Neon #15 gate 2); §62 diagnostic
readouts report PV47 single-seed as-is and label caps8 NOT MEASURED
where absent. EOS diagnose dumps at D3a@1000/2000/3000 and
D3b@3000 (fixed retry entries; mkdir defect per D3B-02) precede any
§62 claim about EOS state.

**Budget.** Generation + scoring only; cap 3.0 GPU-h for this
section (expected ~1.5–2.5). Budget at preregistration:
188.5/380 (guard read 2026-12-20T23:41Z, incl. 0.5 peer margin).

**§62 addendum (Neon #17, 2026-12-21; `reviews/20261221_neon17/`).**
CPU sizing done before freeze: parent p0 = 0.056, paired SD(d) =
0.505, speaker ICC rho = 0.082, DEFF = 1.11 at n=54 (optimistic —
few clusters). Pool ceiling MEASURED: the heldout written pool has
95 q-rows / 28 speakers — n≥150 and G≥40 are unreachable from it.
Panel source therefore expands to the full CV17 Arabic test split
under the same written-IPA route as the heldout pool, receipted,
speaker-disjoint from donor train, targeting n≥150, G≥40,
per-speaker cap ≤6, seeded-hash-shuffle builder ordering
(documented). Estimands: full panel AND disjoint fresh extension
side by side (extension = unpeeked confirmatory estimand; promotion
may not rest on the original 54 alone). Holm-Bonferroni 97.5% CIs
across the two primary comparisons (no fixed-sequence gatekeeper);
tie-break prefers simpler D3a unless D3b beats it on its criterion
without regressions; second-seed confirmation required if the
winner clears only via the delta leg below recall 0.40. FA=0 uses a
non-degenerate speaker-level exact bound (n_eff), not the degenerate
bootstrap CI-up = 0. MDE predeclared ≈12–14pp: arm-vs-arm CIs
spanning zero are INCONCLUSIVE, never equivalence. Sizing target
n_eff ≥110. Fallback if pool expansion slips: heldout-only panel
(≤95 items, G=28) labelled UNDER-POWERED in advance.

**Panel freeze (2026-12-21, CPU build on dgx).** Builder
`reviews/20261220_s61prep/build_s62_panel.py` (seeded hash order
`s62panel-v1`, cap 6/speaker, duration [1,15] s, audio-exists
assert; fail-closed). Manifest
`staging-step4/s62panel/s62_q_panel.jsonl` sha256
`48744a7c6e45e3a436e0aed9be5e4a695d1e2cce40c235df23801db2b7d6635a`:
**150 items / 81 speakers** (current 34 unique items / 54 marked
rows locked in; extension 116 items). Tier composition: written
44 items (34 current + 10 extension), other tiers 106 — the
written subset is reported as a continuity stratum alongside the
full panel and the disjoint extension (116 items). No §62
generation may run on any other manifest; deployment to the second
worker requires the same sha256 verified.

**§62 outcome (2026-12-21; `reviews/20261220_s61prep/D3_REPORT.md`).**
Enlarged panel (213 marked / 81 speakers): D3a@3000 recall .446
(Δ+.404, CI-lo +.338, AUC .893, FA .038) and D3b@3000 .502
(Δ+.460, CI-lo +.386, AUC .922, FA .009) pass the §59 q form on
full AND extension-only estimands; B3b passes via the delta leg
(Δ+.300, CI-lo +.226). Primary comparisons at 97.5% simultaneous
CIs: dose D3a−B3b +.103 [+.023,+.190] (real); context D3b−D3a
+.056 [−.004,+.120] (INCONCLUSIVE — tie-break selects the simpler
D3a recipe; D3b PT-retention advantage recorded). EOS diagnose on
all D3 checkpoints: EOS_PATHOLOGY throughout (PV late .42–.47,
PT premature .24–.32) — clean-EOS gate not met, promotion stays
HALTED per §59 branching (EOS mechanism track next, AR recipe
frozen at D3a-3000-natural). Seed-11 @3000 replica queued for the
two-seed gate. Endpoint-checkpoint builder defect S62-04 recorded
(first-pass endpoint cells ran @2000; corrected entries reran).

