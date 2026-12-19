# EXP274 ç|x retention for TRIM25P-S11 lineage (dgx) — 2026-12-19 (CPU readout)

Completes the day-2 NOT-verified item ("EXP-scale ç FA on TRIM25P-S11 —
only the s23 lineage pair run", `reviews/20261219_day2/RECEIPT.md`).
Parent `SEQTRIM-S11` (ckpt sha `42ca04f8…`) vs arm `SEQSTEP3TRIM25P-S11`
(ckpt sha `229dc6ab…`, == exptrim25p §0 record), both EMA, EXP274 panel
(sha `1880f62c…` == dgx2 record), eval preset `expde274`. Entries
`SA-E1-DGX-EXPTRIM{,25P}11R-EXP274-{GEN,SCORE}` all PASS (parent GEN
first, outputs read: 274 wav COMPLETE; then rest). Identical chain to
`reviews/20261219_exptrim25p` §A (make_panels → contrast_export ç:x →
identity_calib apply codec/real → sens_cx sweep+paired), scripts copied
verbatim (sha-verified) except `exps11_sanity.py` (S23→S11 path
adaptation of `exptrim_sanity.py`).

**Status: PROVISIONAL readout** (adapted sanity script new this session;
contrast chain scripts are verbatim reviewed precedents).

## Verdict

> **Absolute EXP cell PASS on both arms under both locked rules**
> (recall ≥585/615 and FA ≤10/210): parent codec ç 608/615, x 4/210;
> arm codec ç 600/615, x 5/210; real rule ç 608/600, x 8/8.
> **Paired:** ΔFA +1 token codec (5 vs 4, McNemar p=1.0), 0 real —
> no measurable FA worsening. Δrecall −8 tokens (600 vs 608; file-cluster
> CI [−0.0248,−0.003], speaker-cluster [−0.0275, 0.0], McNemar p=0.0386):
> a small paired recall dip whose speaker-cluster interval includes 0.
> EXP retention replication on S11 therefore **passes the absolute and
> FA legs; the recall leg carries a −1.3% paired dip** (s23 precedent:
> −1 token). Paired PER Δ −0.0009 [−0.0069,+0.0050] ns; caps 3 vs 4.

Coverage: 825/825 tokens read both arms (ç 615, x 210), 0 abstentions,
255/274 files ok + 19 no-token (both arms, as s23). NO_EVIDENCE: parent
ç2/x4, arm ç5/x2 (selected denominators throughout). Sensitivity sweep
(`A/cx_sensitivity.csv`): both arms pass the cell over codec thresholds
−3.87…−2.19 and real −3.85…−2.64 (arm fails below codec−0.15/real−0.05
on FA, like s23's margin structure); swap-rule rows pass both.

## NOT verified

- Independent review of `exps11_sanity.py` adaptation (paths only;
  paired semantics unchanged from the reviewed precedent).
- EXP-scale read is train-seed-11 only; s47 lineage EXP not run.
- No listening; recogniser/probe numbers only.
