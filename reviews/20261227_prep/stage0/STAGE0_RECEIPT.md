# Stage-0 CPU block — LAN night 2026-12-27 (coordinator, dgx1)

Budget snapshot pre (guard, estimate 0): **228.153/380 GPU-h**
(overnight snapshot was 227.751; +0.402 recount variance — known
non-monotonic accounting, S74-02). Queue was drained; keeper cron
alive but worker loop had expired — restarted by cron tick 20:50Z
after qadd (admission verified READY by direct queue_worker call).

## Replay census (Tamil) — DONE, zero-AR execution-confirmed
- L1: as-run entries `UPB_REPLAY_MANIFEST=.../staging-step4/replay_pvdeespt_trim.jsonl`.
- L2: 3,021 rows, **0 AR**; config.json: steps=500, share=0.25, seed=23,
  scope=joint, replay_languages without ar. Pool sha256 prefix 1b421863.
- L3 frame-exposure: not needed (0 rows ⇒ 0 frames). S74-01 upgraded
  from builder-proved to execution-confirmed.

## PLAST auditor (CPU, cpu.sh, staging-stage0) — DONE both seeds
- seed23: L3 ||Δbb||=2.9396, L4=3.77828 → α=0.7780; L1 Δbb=0.
- seed11: L3 ||Δbb||=2.93709, L4=3.77555 → α=0.7779.
- frozen_moved=0 all arms (scope integrity holds on real checkpoints).
- progress.jsonl @500 near-identical L3 vs L4 (donor 0.3157 vs 0.3180).
- Screen next: L4@250 GEN/SCORE queued (SA-E1-DGX-PLAST-L4-S{11,23}-{E250,DE250},
  clones of E500 entries, 1.2 GPU-h est). Interpolation only if @250 does not
  already match L3 on (ES,DE).

## GENmimi identity + channel stats — DONE (fallback path)
- Sorted-index pairing GENflow[i]↔GENmimi[i] INVALID: GENflow npz carry
  no filenames; cells are TF (tf/probe) vs free-run ev re-encodes;
  per-index lengths differ widely (2/100 equal).
- Label-free cell stats: GENflow len 139.4±28.7, GENmimi 152.3±14.7;
  channel sd ratio mean 0.971 (min .838/max 1.249), mean-vector corr .840.
  No normalization catastrophe. Lag sweep with labels deferred to E2
  (needs GEN-side label alignment; span pooling per Neon amendment).

## KABIG dump audit — DONE
- Velar EJ: 39 aligned tokens, **31 distinct sentence_id clusters**
  (night summary's "3 clusters" is wrong vs primary dump; PDF final
  corrected by coordinator). FS0 ICC ρ≈0.065 (MSB .1359/MSW .1250);
  per-cluster Δ D1000−FS0 = +0.129, sd .577 → SE≈.104 (CI incl. 0 ✓).
- MNAR: NOT testable from dump (only aligned/selected tokens dumped;
  selection receipt projects 72 raw → 41 at cov .57). KAVEL Stage-0
  must audit selection counts pre-dump.

## KAVEL-V1 supply — DONE (with caveats)
- ka donor pool: 219 vel-EJ rows; 188 disjoint from KABIG vel sentences
  (filename identity) — enough for 110–130 panel.
- Speakers: panel vel rows = 1 speaker; donor = 2. Licence field absent
  in rows ('?') — licence/route audit still owed (route field present).
- Sizing at ρ=.065, ~1.26 tok/sentence: 120 sentences → SE≈.05, CI
  halfwidth ≈.10 < .15 target, IF selection yields similar tokens/sentence.

## Hindi A0 calibration — IN PROGRESS
- 181 hi retroflex rows from replay pool (speaker/audio/IPA present).
- Raw IPA unrepresentable in recognizer vocab (stress marks ˈˌ +
  combining tilde on ALL rows); normalized-IPA extraction (stress/tilde
  stripped, segment targets unchanged) → 2,010 tokens, 3 unrepresentable.
- Multiclass cells all skipped-small (test_hull=0: hull input must be
  it/es/cs rows, not hi plain). Re-extraction with staging-ta1
  hull_manifest.jsonl running (detached on worker); then recalibrate.
- Scope limit recorded: aspirated/unstressed variants partially excluded
  by TOKEN_CLASS; aspiration hard negatives owed beyond plain cells.

## EOS census — DONE; rerun launched
- PT taps census PASS (100 items, all layers; eos_len_mismatch=100 known
  off-by-one systematic, recorded).
- AR FREECAP absent (G2a NOT_TESTED by construction). ev/ has no tap npz.
- Clarification: FREECAP/pt captures are FREE-RUN (tf_freecap --free-capture,
  EOS active, checkpoint D3A3000) — night G1 primary was already free-domain.
- Rerun launched (bootstrap 1000, D3A3000 FREECAP+oracle_v1) detached CPU.
- E1 D3b capture queued: SA-E1-DGX-FREECAP27-PT (clone of FREECAP-PT,
  D3b@3000, EOS-active freecap) — needs oracle pass on its ev wav after.

## Queue state at receipt time
PLAST@250 screen (8) + gallery G27 gens (3) + expressive (1) + FREECAP27 (1)
queued behind keeper; first PLAST GEN RUNNING 20:50Z.
