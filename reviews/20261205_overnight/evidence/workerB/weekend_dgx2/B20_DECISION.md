# B20 (encoder access on the actual backbone) -> B20F, recorded 2026-12-04 ~21:55 UTC before any B20 GPU use

Status: B20 cannot run as specified on worker B tonight -> B20F ("If trainer or data are unavailable").
- Trainer: the KR2/U3 recipe (u3_realign.sh + train_cpe_distill.py, feature v1 / stress attach, layers 4/12, the
  z / hidden / flow / EOS weights) lives on worker A. Worker B holds train_cpe_distill.py only inside an audit copy
  (fable-upb-staging/cross-audit/neon-orig/...), not the validated KR2/U3 pipeline; the corrected data/ta2_realign
  construction is absent on worker B.
- Generator: worker B has no validated batch generation path for a CPE-driven backbone with a delta (released S1 on
  B11 or on a shared candidate); the release script upb_tts.py is single-utterance, Mixed23-only.
- B20F inputs with matching identities on worker B: none (PX / ER-F worker-B outputs are table-path only; the S1 outputs
  of A9 / the alpha pack were produced on worker A on Mixed23, not on B11). A fresh paired access screen would need the
  missing generator.
Result: B20F = INCONCLUSIVE, "missing pair, no claim of restored access"; the table stays the reference; zero GPU.
The released S1 and the acoustic weights stay frozen. Saturday handover: run the exact-B11 pairing (or the shared
teacher if B40 passes) on worker A, where the recipe, data construction and the CPE generator are verified.
