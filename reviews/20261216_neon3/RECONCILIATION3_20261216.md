# Neon #3 reconciliation (2026-12-16 night)

Source: `NEON_RAW3_20261216.txt` (31,503 B, marker + 5 files confirmed, read-only
plan mode). Prompt: `PROMPT_NEON3_20261216.md` (121,786 B). Dispositions:

## Confirmed / adopted
- **Q1 Rank I1 BB-INTERP first** (inference-only α-grid) — adopted as §32;
  agrees with EOS subagent Rank 1. Tool gap closed same-night:
  `experiments/prosody/blend_subset.py` (subset lerp; see RESEARCH_TOOLS §29).
- **Q1 stop-list if LRBB fails on magnitude** (scalar LR sweeps, warmstart
  dose-down, isotropic L2-SP without knee, 4k runs) — adopted; LRBB s11
  calibrated caps 5 vs gate ≤4 (B3=10): partial dose effect, gate fail —
  final branch after PV2000 caps + s23 (see LRBB receipt §31 addendum in
  the E1 receipt).
- **Q2 Step 0 done by prosody subagent** tonight (0 GPU-h): late stops exist
  in W2 itself (8/188) → parent-baseline property with recipe modulation
  (XL 17, s23-train 16; B3 shifts mass to caps 24). Threshold scan: neither
  pure hypothesis (plateau ≈ −5.1; −6 rescues 11/17 XL late but 6 never,
  with early-crossing risk on normals). Adopted: seed×item grid folded into
  variance work; NO none-mode punctuation perturbation; M1/M2 measurers
  required before pause claims (both still missing — recorded, not built
  tonight beyond the subagent's glue probes).
- **Q3 ES near / far language + gates + promotion rule** — adopted with one
  substitution: far = **DE tonight**, not TA. Neon itself gates TA training
  behind recogniser floor ≤0.40 + D1 calibration; the measured inventory
  (subagent, same night) shows no W2 Tamil baseline and no authoritative
  ta pool receipt, while DE is buildable now (ç 14,125 vs 0 parent; PER
  headroom real). TA remains the far candidate after its receipts/floor.
  KAB held (`INVALID_EVALUATOR`) — agreed.
- **Q4 variance decomposition V1** — adopted in reduced form: prosody
  subagent's existing-artifact join (V0) is done; the 7×36×6 generation
  grid is queued only if GPU time remains after BB-INTERP + ES/DE
  zero-shot cells (it is diagnostic, not on the critical path).
- **Q5 allocation** — adopted with the DE-for-TA substitution and the
  inventory's corrected costs (~0.12 GPU-h loop per 500-step train).

## Rejected / corrected with evidence
- Neon Q3 donor volumes (600–1,000 utterances, 20+ speakers, FLEURS/ta
  sources): the measured MLS `build_dose` path (FR precedent, receipts in
  hand) needs only R1 ≈240 rows / 24 readers for a 500-step screen; larger
  pools are a dose question after the screen, not a prerequisite.
- Neon Q1 T3 (fragment-matched FR donor) is retained as the pivot if
  BB-INTERP shows no knee, but ranked after §32 (it needs a new donor
  build; interp needs only derived checkpoints).

## Not verified
Neon's GPU-h estimates are analogue-based; its TA floors/D1 status were
stated conditionally and are not tonight's measurements. No Neon verdict
authorises training by itself — §31/§32 preregistrations + guard reads do.
