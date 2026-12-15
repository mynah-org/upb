# Neon High validation — B3 donor-share preregistration (SUPERVISED_TRACK section 25)

Role: independent scientific validation before launch (not approval to
train; the owner envelope and budget guard still apply). Read the actual
inlined sections and receipts. Classify findings CONFIRMED / FIX-FIRST /
REJECTED-WITH-EVIDENCE and end with a verdict: PASS / PASS-WITH-FIXES /
FAIL, plus the exact fixes if any. Confirm the END OF INPUT marker and
file count in your first line. Do not edit, launch, or grant GO.

Context in one paragraph (all inlined): B1 falsified replay composition;
B2-B (cosine LR to 0.1) falsified as 4k rescue (D2 below); split-loss shows
500 steps = retention-preserved acquisition, 4000 = donor memorisation on
both arms (train flow down, dev up, parent TF loss improving). Section 25
proposes B3: CTRL-11 identical except `--donor-share 0.25` (2 donor + 6
replay rows/step), seed 11 first, FR EMA 500/4k + PV EMA 500/4k evals,
D3 three-way rule mirroring D2 thresholds, conditional CTRL@2k bracket.

Questions: (Q1) Is donor-share the right next single variable, or does the
evidence (memorisation at 22 passes; replay rows/step rising 4→6 as a
confound) make the comparison uninterpretable as preregistered?
(Q2) Are the D3 thresholds (copied from §24.1 D2) the right decision
statistic here, given panel_test8 power (macro CIs straddle at n=60)?
(Q3) Equal-steps primary vs equal-donor-exposure secondary (B3@4000 draws
= CTRL@2000 draws): is the conditional CTRL@2k evaluation correctly
triggered only under partial, or needed unconditionally to read dose?
(Q4) Seed-11-only first with within-arm confirmation: acceptable adaptive
design, or does the missing CTRL-23 arm make any implicated reading
unclaimable? (Q5) Budget 2.5 GPU-h, ceiling 5.0: sufficient/necessary?
(Q6) Any missing preflight (config parity, manifest hashes, sampler
semantics at share 0.25 with batch 8 — check the trainer constraint that
share<1 leaves replay rows; contrast pass is off in CTRL, twin_weight=0)?
(Q7) Failure interpretation if B3@4k passes FR but PV4000 still FAILs:
does the falsified clause fire correctly, and what is the next variable?
