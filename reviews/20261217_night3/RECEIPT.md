# Night-3 receipt — 2026-12-17 (storage, history recovery, dose×content, SEQ preservation screen)

Budget ≈146–150 used / 380. All queues drained at close.

## 0. Storage (structural, owner-authorised)

dgx 368→**545 GB free** (+177 GB): deleted 14 regenerable E1-DERIVED
checkpoints (66 GB, receipts kept) + 24 hash-verified FROM-PEER duplicate
dirs (112 GB; sha256 MATCH fetch.json 24/24 + originals present on dgx2).
Excluded R10-HYBRID-XZS-S3 kept (BLOCKED refs). dgx2 527 GB untouched
(already compliant). Receipt: `reviews/20261217_storage/RECEIPT.md`.
No external backup was accessible (no volume mounted; on-worker archives
exclude checkpoints) — no deletion relied on it. Gate unchanged (375 GB).

## 1. Historical architecture recovery (verbatim)

26 proposals catalogued (`reviews/20261217_arch_recovery/`). Owner's memory
confirmed: **Neon H4 (2026-11-30)** gated rank-4/8 LoRA/FiLM packs at
L12–20, soft-gated by AEAM alignment, claiming bit-exact preservation at
gate 0 — shelved same-day by Fable (soft gate never exactly zero) and
self-demoted by Neon. Never implemented. Also recovered: ARCH-02 PCGrad
gradient-conflict audit (never run on GPU), ARCH-03 null-space projection
(SPECULATIVE), ARCH-26 O-LoRA (Dec-12 literature import). EWC/Fisher/MoE
hard masks: NOT FOUND (grep evidence).

## 2. Sequential preservation screen (all s11, gates per Neon #5)

Control SEQ (conventional replay): DE Δ+0.0372.
- **SEQREP capability replay: Δ+0.0369 — FAIL** (no protection).
- **SEQENC encoder freeze: Δ+0.0324 — FAIL** (gate ≤+0.0185; −13% only).
- **SEQANCHOR replay+EOS-anchor: Δ+0.0360 — FAIL.**
Regression decomposition (CPU): diffuse — other subs 59%, deletions 23%,
ç/x subs 4% (ç cell retained 0.965). EOS replay promotion gate not met.
Phase A gradient audit at SEQ θ: backbone cosines ≈0 all bands (PCGrad
stays dead at backbone level; subgroup attn/mlp all |cos|≤0.08);
**encoder cos −0.167** (real but freezing it barely helps → backbone
drift suffices). Activation-drift path of the tool is BUGGY (all-zero
drift) — gradient results valid, drift NOT verified.
Next lever (needs r8 + Neon impl review): selective distillation
(velocity/hidden matching to DE parent on DE replay rows) or ARCH-03
soft (I+λC_DE)⁻¹ preconditioning in L0–17. Isolated-acquisition then
consolidate (LoRA-fold/merge) designs to Neon #6.

## 3. Dose × content (§§33/36/41)

- FR72 (72 spk, 1 h): caps 4/3 = FR R1 (24 spk) → speaker count excluded.
- DE3H (62 spk, 3.1 h): caps 1/2 → no universal 3 h cliff.
- FRNAS (0% nasal-final, 2.7 h): caps **7/7** vs B3 10/13, PER +0.012 —
  nasal-final load is a partial cause (~40% cap reduction), not sole.
- PT (13.8% nasal-final): caps **12/11** like FR; acquired to floor by
  250 steps (0.224/0.227; FS0 0.365). Nasal languages FR/PT cap-heavy,
  DE/ES lighter — content×hours interaction. Inference-side nasal-final
  items show no worse stopping on B3 (caps 1/24 vs 2/76) → effect is
  training-distribution, not per-item EOS difficulty.

## 4. T3 matched-seconds (§§35/38)

| arm | donor sec/step | PV caps s11/s23 | full-FR ΔPER |
|---|---|---|---|
| B3 full | ×1 | 10/13 | 0 (0.105) |
| T3 frag ×1 | ×⅓ | 3/2 | +0.040/+0.037 |
| T3-C1 full ×⅓ | ×⅓ | 11/– | +0.030 |
| T3-C2 frag ×3 | ×1 | 5/6 | +0.011/+0.024 |

Fragment structure prevents caps (C1 at matched-low seconds still caps
11); higher frag exposure recovers PER but caps creep to 5–6. No free
win; operating point to tune (share ~0.5?). Late-stop falsifiers clean.

## 5. DE milestone closed

ç|x cell **QUOTABLE incl. codec tier** (tool PASS: cross recall 0.923,
FA 0.033, ΔFA −0.0045, AUC drop 0.0144). DE@500 ç 0.996/0.991 vs ZS 0.314.

## Not verified / next

- PT nasal cell calibration running (CPU subagent); PT promotion gated on it.
- Distillation/preconditioning implementation (r8) + Neon #6 re-evaluation
  of H4-style temporary-pack-then-consolidate designs (owner §2/§3 points).
- Phase A drift path bug; branch-point (pre-ES-step) gradient audit needs
  fork-init replication — not run.
- Tamil held (floor invalid); ES instruments missing.
