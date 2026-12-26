# Domain-shift decisive control — verdict (dgx1, 2026-12-26 night)

Run: `domshift_analysis.py` (reviews/20261226_night/) on worker via
cpu.sh, output `domshift_v1.json` (schema upb-domshift/1, replica
gates PASS exact vs m3_phone_v1/m3_gen_train_v1 after adding the two
reverse contrasts). GENmimi cell captured tonight by queue entry
SA-E1-DGX-DOMSHIFT-GENMIMI-2 (PASS COMPLETE, 100 items re-encoded
from FREECAP/pt ev wav through checkpoint Mimi encoder, cuda).

## Decisive comparison (frozen RT-trained heads, speaker-disjoint)

| train→test | mean AUC (6 contrasts) |
|---|---|
| RT→RT | 0.868 |
| RT→GENflow (native flow latents) | 0.446 |
| RT→GENmimi (GEN audio re-encoded) | 0.511 |

Per-contrast GENmimi: VOWNAS_vs_VOW .492, VOW_vs_VOWNAS .535,
STOP_vs_FRIC .521, FRIC_vs_STOP .504, VOW_vs_STOP .498, NAS_vs_VOW
.513 — all chance (CIs include 0.5). RT→GENflow inverts several
contrasts (.333–.447, CIs below 0.5): flow-latent geometry is
systematically misaligned with RT space, not merely noisy.

Full 3×3 (means): GENflow→GENflow .828 · GENmimi→GENmimi **.527** ·
GENmimi→RT .585 · GENmimi→GENflow .618 · GENflow→RT .492 ·
GENflow→GENmimi .517. Diagonal renorm (train-stats affine) does not
recover RT→GENflow (e.g. VOWNAS .647 vs raw .664). Domain classifier
RT-vs-GENflow: frame .736 / utterance .827 (S2b within-RT
speaker-heldout .39/.32 — speaker-split artifact, recorded).

## Interpretation

- **H1 (acoustic realization/domain) supported; H2
  (normalization-path) rejected as primary cause.** GEN audio encoded
  into RT's own Mimi space is internally near-chance for broad
  phonetic contrasts (GENmimi→GENmimi .527) while the same audio in
  flow-latent space separates at .828: the generated waveform does
  not realize phonetic classes the way real speech does in Mimi
  geometry at 12.5 fps ±1-frame windows. RT-trained verifiers cannot
  certify generated content; GEN-domain training is required
  (consistent with M3 .84–.91 GEN-trained recovery).
- Consequence for residual-head: supervision/evaluation must live in
  GEN domain (flow latents or GEN-trained acoustic heads); RT-space
  verification of generated audio is invalid at frame level.
- Not tested: phone-level (tiling/erosion) separability in GENmimi
  beyond broad classes; CORAL/Procrustes mappings (skipped by design,
  diagonal only); stream [:,1,:] (S6 in output JSON).

Status: PASS (protocol executed, replica gates exact). This closes
Track E's decisive control; no serving mechanism follows from it.
