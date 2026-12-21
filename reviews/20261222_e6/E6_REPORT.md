# E6 CPU diagnostic on frozen z-state dumps (2026-12-22)

Script: `e6_diag.py`; results: `e6_results.json`. Arms R1 (PAR), D3A3000,
E4C3000 x panels pt/pv. Pre-end frames only (t < Tend), grouped 5-fold CV
by item, ridge probes. Lsym = IPA chars excluding spaces (proxy for the
CPE symbol count). Prompt length is constant (voice_sec=5) in eval, so
the H5 prompt arm is untestable here. E4 head alignment uses the PAR
head (E4 head npz not relayed); cos values are ~0 in all arms anyway.

## Measured results (consistent across all 6 arm x panel cells)

- Remaining-content probe: R2 from z alone ranges -0.38..0.49; adding z
  beyond covariates (t, Lsym) NEVER helps: partial dR2 in
  [-0.32, +0.03], significantly negative for D3A3000 on both panels
  (pt CI [-0.38,-0.13], pv [-0.58,-0.09]). Elapsed time IS decodable
  from z (R2 0.52-0.71).
- EOS head direction is orthogonal to every progress probe direction:
  |cos| <= 0.05 for elapsed, remaining, and remaining-perp-elapsed.
- Drift: early-stopping items sit CLOSER to the good-item PCA manifold
  near their cutoff (D_M 28-42) than good items near their true end
  (63-65), at every u bin. No pre-cutoff drift elevation.
- Stop-time regression (fired judged items): stop ~ 0.1-0.35 x Tend +
  0.33-0.63 x Lsym; beta_Tend in [-0.91,-0.64] (all CIs exclude 0),
  resid SD 11-20 frames. Stop time compresses true duration strongly
  and scales with symbol count: long items stop prematurely, short
  items late. This accounts for PT premature + PV late in one law.

## Interpretation (branch rules per Neon EOS review)

CPU evidence supports H4 (no generalizable linear remaining-content
representation in z; head reads an orthogonal direction) over H2
(drift root cause not observed). H5 duration compression is measured,
not a separate mechanism candidate at this point: it is the observable
consequence of a stop rule driven by elapsed/symbol-count-like signals
instead of remaining content. H1 (target-end quality) remains untested
by this diagnostic. The 0-training teacher-forced counterfactual is
still the discriminating test between H2-residual and H4 and is queued
as a small GPU diagnostic; an H8-lite auxiliary-progress-supervision
screen is justified only if TF also fails to fire correctly.

## Limits

Linear probes only (nonlinear remaining signal not excluded);
Tend from human reference timing (model pace legitimately varies);
pt probe sets are small (27-34 items); drift metric is diagonal-PC
Mahalanobis, insensitive to low-variance drift directions.
