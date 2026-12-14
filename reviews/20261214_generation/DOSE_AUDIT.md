# Dose readout audit — 2026-12-14

Status: **PROVISIONAL / negative-control confounded**. This is a CPU-only
re-read of the existing `dose_cpu_fixed_m000_v3.json`; no audio was generated
and no GPU time was used.

## Provenance

- Input: worker-2 `~/upb-runtime/audit/research_cpu_20261214/dose_cpu_fixed_m000_v3.json`
- Output SHA-256: `afa07d6620596687a00f9579ff2ca6b885d548a5a4d3725fffb240ee9b8f0f45`
- Schema: `upb-dose-cpu-fixed-m000/2`
- Script SHA-256: `5cdb32193ef82cbf9513fb51b92a584e59a1fc033824b3610cce4ae779f3abb9`
- Complete arms: `PXZS2`, `PXZS3`, `PXZS4`; `PXZS1` remains incomplete.
- The source contains all four acoustic metrics, paired 95% cluster-bootstrap
  intervals and missing-sample bounds. Identity is explicitly
  `NOT_MEASURED` because there is no calibrated `decode_symbol`.

## Paired consonant-centroid deltas versus M000

The table gives the range across the three complete arms. Every value is in
Hz; negative values are lower centroid than M000.

| strength | zˤ delta range | plain z negative-control range |
|---:|---:|---:|
| 0.5 | −313 to −304 | −454 to −378 |
| 0.75 | −694 to −442 | −760 to −194 |
| 1.0 | −1536 to −1081 | −1015 to −413 |
| 1.25 | −3259 to −2315 | −1111 to −299 |
| 1.5 | −3450 to −3210 | −1238 to −683 |

At strength 1.5, the target 95% intervals are entirely negative in all three
arms: PXZS2 `[-3482, -3064]`, PXZS3 `[-3405, -3013]`, PXZS4 `[-3634, -3269]`.
The plain-z negative control is also entirely negative in all three arms:
`[-1153, -285]`, `[-1941, -581]` and `[-1219, -331]`, respectively. The
negative control therefore cannot be treated as an isolated host-entanglement
observation.

At strength 1.5 the zˤ sibilance-share deltas are −0.383 to −0.389, and its
following-vowel centroid deltas are −199 to −220 Hz. Plain z also loses
sibilance share (−0.142 to −0.189), while its following-vowel intervals
include zero. `tˤ` is heterogeneous at the available eight-token cell and is
not used for a mechanism claim.

## Alignment drift and interpretation

The mean absolute centre drift for zˤ ranges from 0.023–0.170 s across the
strengths, with per-cell maxima up to 7.64 s. Plain z has smaller mean drift
(0.032–0.097 s) and maxima up to 0.66 s, but its consistent paired shift is
still a live negative-control failure for the fixed M000 window. The existing
measurement therefore establishes a dose-sensitive acoustic change, not a
model-side host-entanglement mechanism.

**MEASURED:** zˤ and plain z both move directionally under the current
M000-anchored acoustic instrument.

**INCONCLUSIVE:** whether the plain-z movement is timestamp/window drift,
global perturbation, or genuine host coupling; and consequently whether the
zˤ response is identity-preserving or compositional.

The next valid step is an arm-own alignment-sensitivity and drift-stratified
re-read, followed by codec/identity calibration. Geodesic and G-ctl remain
held until this negative control is resolved.
