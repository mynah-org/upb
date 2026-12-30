# UPB handoff — fresh-session entry point (2026-12-30, evening)

Read this first, then `STATE.md` (2026-12-30 evening section) and
`PLAN.md` §14. Detail lives in the receipts below; this file only points.

## Operational state (verified 2026-12-30T18:39Z)

- Budget: **258.681 / 380 GPU-h used, 120.819 remaining** (after 0.5 h
  stage reserve; `standalone/budget.py` on DGX1). Ceiling unchanged.
- DGX1 queue: empty. No processes from the previous session running.
  DGX2 untouched (Pocket Duplex).
- Checkpoints/artifacts on DGX1 `upb-runtime/exp/nc1/`: seed-29 arms
  `N28C2A0-S29`, `N28L2-S29` (+@485), EMA variants; uncensored captures
  `N28{A0,L2,ABS}CAP30U`. Staging scripts: `staging-next30/` (hashes in
  receipts). Private research stays local-only under `reviews/` (never
  force-add; see AGENTS.md local-only section).

## Verified (MEASURED + independent review; ledger S74-62…66)

- Keeper wake fix deployed/tested/committed (`cbb93e58`): qadd wakes the
  lane keeper; controlled recovery demonstrated. Receipt (local):
  `reviews/20261230_next/h3/KEEPER_RECEIPT.md`.
- Probe3/3d (local `reviews/20261230_next/h3/PROBE3_RECEIPT.md`): frozen
  BCE-window head ≡ native EOS at A0-calibrated τ*=−7.88 frozen transfer
  (identical cut3/trail; McNemar discordant 0–2); clock_ipa frozen worse
  (trail 32–35%). No KEEP gate met for any candidate. Helium:
  CONDITIONALLY CONFIRMED (offline only).
- H3 seed-29 replication (local `SEED29_RECEIPT.md`): trimming effect did
  NOT replicate; aggregate INCONCLUSIVE. Single-seed evidence only.
- P2 G1-lite (local `reviews/20261230_next/p2/G1_RECEIPT.md`): fv2
  features predictable for unseen base phones (cos 0.844 vs 0.563);
  emphatics/clicks infeasible via XLSR alignment path.

## Invalidated (do not cite as evidence)

- Probe2 in full (censoring/leakage/forced labels). v1 L_FP collapse was
  a gradient sign error, not an objective falsification.
- Probe3 first run (peaks-only τ grid artifact; "BCE-allpost harmful"
  and "head decisively beats native" retracted in receipt CORRECTION).
- L_FP superiority over BCE-window: not shown.

## Open hypotheses → deciding tests (PLAN §14.4)

- H-A native τ retuning safe? → F6 human anchor + live shadow test.
- H-B content-vs-clock tracking? → same shadow test (pause/rate strata).
- H-C factorized emission for emphatics/clicks? → full G1 protocol.
- H-D H3 trimming real-but-variable? → F6-certified endpoints + seeds.

## Exact next actions (ordered)

1. Owner listening verdict (packs unchanged). Then F6 human anchor pack
   (spec: local `reviews/20261230_next/h3/F6_CALIBRATION_RECEIPT.md`).
2. Live shadow-test design + Helium/Neon review BEFORE any GPU spend:
   arms τ∈{−1, −7.9, −7.9+debounce} × frozen bce_win; pause/quiet-final/
   incomplete gates pre-registered.
3. Full G1 (CPU) per `reviews/20261230_next/p2/FEASIBILITY.md` §7.
4. H3 contract decision only after 1–2, with retention gates.

## Hard rules (unchanged)

DGX1 only for UPB GPU; 380 GPU-h ceiling; clone_guard-verified entries
only; CPU Python on DGX via `$STAGE/cpu.sh`; exact-PID kills only; no
default-on promotion, no HF publication, no locked-gate edits, no
listening-pack/blind-key changes without owner GO. Private R&D sync is
manifest-first with SHA-256 verification (docs/LOCAL_ONLY_RESEARCH.md).
