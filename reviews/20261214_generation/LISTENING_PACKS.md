# Exploratory listening packs — 2026-12-14

These are worker-local packs made only from existing audio. They are
`EXPLORATORY`, supplementary, and not release artifacts or evidence by
themselves.

## ZS1 C-core and S controls

- Worker: `dgx`.
- Path: `~/upb-runtime/audit/research_cpu_20261214/listening_zs1_core_controls/`.
- Builder: `build_zs1_listening_pack.py`, SHA-256
  `81f87581e4e5d4b60ec617187f00b9d8e764c5b65f3031f00a3b2a6fa0482e93`.
- 15 rows, 75 clips: 10 C-core-oriented rows covering y/ø/ɨ/ɯ/β and 5
  unseen-language S controls (zu/lg/ha/es/rw). Each row contains the real
  reference, independent prompt, and HYB-G1, HYB-G2, FLAT at seed 11.
- `pack.json` SHA-256:
  `23746712bb4faaed6caefca849c2d2b1992a29cf00be4957a881c090e88db89c`.

## C1 dose / plain-z drift

- Worker: `dgx2`.
- Path: `~/upb-runtime/audit/research_cpu_20261214/listening_dose_plainz/`.
- Builder: `build_dose_listening_pack.py`, SHA-256
  `3ccec1bb2d25214b639fa2fd1c483f650d221cebdb850d8f19620e2d00462c47`.
- 6 paired utterances (two per PXZS2/3/4) × six saved strengths, 36 clips;
  generated-only, with z and zˤ present in each selected utterance.
- `pack.json` SHA-256:
  `85cd4a82b57a360dda3bd6868c14eaa4ff914c8b8b7ef2c32eec16d8baaa88e1`.

The packs are intentionally not copied to the development checkout because
audio stays on the workers under the UPB storage rule.
