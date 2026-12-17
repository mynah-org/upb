# Night-5 receipt — 2026-12-17 (D1 tool closure, dose attribution, SEQ localization)

## EOS repair tool (eos_repair.py)

Official gated tool shipped + deployed symmetric (sha 1705b82a… pre-fix;
fix pass in working tree). Evidence across checkpoints:
B3 PASS (PV 0, FR +0.0035), PT in-regime PASS / unseen-FR FAIL,
T3C2 PASS (PV 0, FR +0.0055), DE healthy HARMED (+0.04). Neon #6a/#6b:
SHIP-WITH-FIXES; #6c confirm BLOCKED narrow surgical pass (delegated,
in flight at close). Tool stays Experimental; promotion requires the
surgical pass + re-review + fresh-checkpoint pipeline smoke.

## Dose/content attribution (§§33/36/41)

- Speakers excluded (FR72 caps 4/3 = FR24), no universal 3h cliff
  (DE3H caps 1/2), nasal-final partial (FRNAS 7/7 vs 10/13, PER +0.012;
  PT 13.8% nasal-final caps 12/11 convergent).
- TRIM (target-end trim): s11 caps 1 PER +0.014; s23 caps 7 PER +0.019 —
  seed-variable partial prevention. Census (E-A): trail distributions
  overlap across corpora → trail content alone doesn't explain ordering;
  generated wasted-trail scales with training pad (late-stop ≠ caps).

## SEQ interference localization (causal swaps)

SEQ blocks into DE@500, DE panel ΔPER vs DEACQ (control SEQ +0.0372):
ENC −0.0009 (0%), **L0–17 +0.0383 (103%)**, L18–23+other +0.0085 (23%),
flow_net +0.0028 ns. Branch-point audit (fork-extended DE@500):
backbone band cosines −0.03…−0.07 (small negatives, 2 layers <−0.10),
encoder −0.152, drift peaks mid-backbone (L6–17 rel 0.30–0.36).
Neon #7: velocity distillation FIRST (exact Gauss-Newton, full-module
coverage), preconditioning only if Rule-2 conditions fire. r8
(`anchor_vel_term`) implemented + Neon #8 surgical fixes applied
(34 tests, units verified on real code); deployment/registration/smoke
pending Neon #8b confirm.

## Prosody/M1

Fixture built (24 items, owner labelling sheet blank — awaits owner).
boundary_gaps calibration on real refs: forced-mode mean bias ≈0
(EN −0.009 s, FR +0.017 s), B2 usable now, B0/B1 edge provisional.

## PT / anchors

PT acquired to floor by 250 steps (FS0 clean); PV caps 12/11 (nasal
pattern). Anchor-transfer Stage-1 falsified @100 (FR−DE −0.006 ns).
PT nasal cell INCONCLUSIVE (posterior confusability measured).

## Pocket Duplex

sw-<unk> verified NOT a UPB confounder (external ASR path; UPB
inventories zero unknown segments). Interface policy in AGENTS.md.

## Not verified / next

- Neon #8b confirm → r8 registration + symmetric deploy + 6-step smoke →
  SEQ distillation screen (λ_vel=1.0, broad DE replay incl. general DE,
  null share per audit Rule 1).
- M1 owner labels; T3 share tuning; PT nasal instrument; Tamil recogniser.
