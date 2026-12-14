# Context-aware encoder geometry — 2026-12-14 night

Status: **COMPLETE / PROVISIONAL encoder geometry**. No training, generation,
deployment or GPU-hours were used.

## Question

Does a real full-utterance `zˤ -> z` pair alter only the target encoder token,
how much does the context stack propagate that change to neighbours, and does
target geometry grow from modifier scale 1.0 to 1.25? This is a prerequisite
for a valid geodesic intervention; it is not an acoustic capability test.

## Contract and execution

- Neon High implementation follow-up: **PASS**, recorded in
  `NIGHT_NEON_CONTEXT_FOLLOWUP.md`.
- Source: `context_geometry_probe.py`, SHA-256
  `08e06fc9e0e06bfd69e8bb0fa36b09afe6b858ff41db0d83b46b212c19b5b871` on both
  workers and locally.
- Actual EMA checkpoints, strict EMA key coverage (302/302), exact singleton
  `zˤ`, pure `mod_pharyngealized` feature difference, scale-1 forward parity,
  and language registration were checked by the probe.
- Same manifest family on each worker; 121 eligible singleton rows, first 12
  selected per checkpoint, 12 target tokens per result; context receptive
  field radius is 3 tokens.
- CPU-only execution through each worker's `cpu.sh`, with outputs retained on
  the workers under:
  `~/upb-runtime/audit/research_cpu_20261214/context_geometry_night/`.
- Output hashes: PXZS1 `e981bf2857118637ff7f7cc49c4e31eb5eba1d5a91e33931ac9bb9073c6ba949`;
  PXZS2 `601d28a292ed211ed83670f32ad22fa63236d893060a27049d36468804fb9e2f`;
  PXZS3 `2da4bc2e8195557d2fde308d5ad9ee55b69bfbc98c9f8a866ccc8333c9e83f5f`;
  PXZS4 `54a62f6132aa22f0bfa0d262c7b6f8efb853306491d7df9879bbb773a23d76dc`;
  PYZS1 `29dc42277283304e2e1054fc3ada841ee138da2ab2c7f1b271706a6a1058e613`;
  PYZS2 `ed14739b77dd2327d0f2fda62e2abd4f510e10130957c61d03abc53f48252b69`.

## Results

Angles are radians from the plain target-token vector. Neighbour deltas are
post-encoder Euclidean changes from the plain pair, not phonetic measures.

| checkpoint | post angle 1.0 | post angle 1.25 | pre angle 1.0 | post angle 1.25 vs 1.0 | max neighbour delta 1.0 | max neighbour delta 1.25 |
|---|---:|---:|---:|---:|---:|---:|
| PXZS1 | 0.899 | 1.024 | 1.075 | 0.126 | 0.107 | 0.121 |
| PXZS2 | 0.916 | 1.037 | 1.091 | 0.123 | 0.110 | 0.122 |
| PXZS3 | 0.872 | 0.990 | 1.086 | 0.119 | 0.101 | 0.113 |
| PXZS4 | 0.927 | 1.053 | 1.090 | 0.127 | 0.099 | 0.111 |
| PYZS1 | 0.777 | 0.884 | 1.064 | 0.108 | 0.080 | 0.089 |
| PYZS2 | 0.821 | 0.928 | 1.081 | 0.108 | 0.090 | 0.099 |

The target post displacement at scale 1.0 is approximately 0.47–0.52 in
PX/PY. The tabulated maximum adjacent-token displacement is 0.080–0.110 at
scale 1.0 and 0.089–0.122 at scale 1.25, about 15–23% and 17–26% of that
target range. Two-token leakage is about 0.03–0.05 and three-token leakage
about 0.002–0.005. Scale 1.25 raises the target angle by about 0.108–0.127
rad and raises neighbour leakage in the same local pattern. No locality or
parity failure occurred.

## Scientific reading

**Measured:** acquisition checkpoints produce a large, reproducible target
encoder displacement, with a smaller and strongly local context propagation
through the ±3-token ConvNeXt receptive field. The scale increase is not a
simple linear re-label: the target angle grows by roughly 12–14% and the
post-context geometry differs from pre-context geometry.

**Supports:** the context stack is a real but bounded confound for any
post-context intervention. A future primary geodesic must intervene before
`ctx_blocks` and preserve the ordinary context propagation; a post-context
ambient random vector is not a valid matched control.

**Does not establish:** learned backbone entanglement, acoustic sibilance,
phonetic identity, target recall, twin false alarms, codec validity or speaker
independence. The PX/PY differences are descriptive, not a causal comparison;
the 12-row selection is not stratified and there is no matched random-direction
or trained-host control in this probe.

## PXZS1 recovery

PXZS1 was not missing as a checkpoint: its EMA checkpoint at step 2,000 and
`gen_zx/results.json` (146 records, `COMPLETE`) are present on `dgx`. The
earlier missing status applies to a dose-specific token export, not the
checkpoint or base generation. No new audio was generated.

## Next gate

This CPU result clears the geometry pre-flight, but not the calibrated
identity/readout gate. Keep the geodesic GPU block HELD until the paired ZS1
readout and a reviewed launcher with in-subspace, column-space, trained-host,
null-parity and M000-alignment controls are complete.
