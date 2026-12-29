# Helium XHigh historical adjudication — coordinator reconciliation

Date: 2026-12-29 (Mac-only continuity window). Reviewer output:
`HELIUM_ANSWER.txt` (30,762 bytes, marker + 8 files confirmed, read in full).
This file classifies every material Helium finding against repository source
verified by the coordinator. Classes: **CONFIRMED** (verified in source this
session), **CONFIRMED-ALREADY-KNOWN**, **ACCEPTED-LAN-EXPERIMENT**,
**ACCEPTED-DESIGN** (adopted into prereg/code), **DEFERRED**, **REJECTED**
with evidence. A Neon verdict never replaces evidence; the same applies here.

## 1. Verified factual claims (coordinator-checked against source)

| Helium claim | Verification | Class |
|---|---|---|
| `controller_gen.py` decrements the EOS countdown before the `isfinite` check (its lines 254–258 vs 263) | Read directly: arm/decrement/`countdown == 0` break precede the `torch.isfinite(latent)`/`math.isfinite(eos_val)` guard. A NaN `eos_val` compares False against the threshold, so the countdown still runs; the numerical guard fires only under `_ctrl_on` and after the stop decision. | CONFIRMED |
| `max_frames > 60` silently disables the controller (line 220) | Read directly, line 220: `_ctrl_on = CTRL["on"] and max_frames > 60`. The 60-frame parity probe is never controller-stopped; any short diagnostic reuse inherits the disable without a signal. | CONFIRMED |
| Chunk-quantized RMS (12f→13f effective trail) | `controller_gen.py` decodes only when the latent chunk reaches 2 frames; served-trail granularity is therefore chunk-quantized, not frame-exact. Consistent with torture v1 p95=p99=max=1.04 s pattern. | CONFIRMED-ALREADY-KNOWN |
| C0→A0 jump: p90 trail 6.26 s → 3.10 s, caps 10/188 → 4/188, on the *control* arm (progress weights 0) | `PILOT_RECEIPT.md` line 30 (C0 0.52/6.26 s) and line 27 (C0 capped = 10, via D3−C0 10→14); `C2_READOUT_RECEIPT.md` line 13 (A0 p90 3.10 s). A0 differs from C0 by the CTC-filtered C2 pool (and its D1-clean target-end construction), same 500-step recipe family. | CONFIRMED (numbers); cause UNRESOLVED |
| Within-item AUC ≡ 1.0 degeneracy (monotone suffix vs monotone clock) | Matches `C2_FORENSIC.md` independent finding and `c2_auc.json` saturation. | CONFIRMED-ALREADY-KNOWN |
| Pool hard-drop biases supervision (donor ar 2541/4000 kept) | `C2POOL_RECEIPT`/`ARABIC_AUDIT.md`: reject_unmapped ≈ 1.4k rows dropped, not masked. | CONFIRMED-ALREADY-KNOWN |
| `anchor_terms` anchors only the conditioned pass, frame-averaged (~1:80 dilution) | Consistent with `objective3.py` structure read in prior sessions; terminal-slot telemetry is not separately logged. Exact line-level re-verification owed at r12 trainer-revision time (worker tree is hash-pinned; Mac copy differs post-portability-fix). | CONFIRMED-ALREADY-KNOWN (re-verify at r12) |

## 2. C3 simplification to C3-min — ACCEPTED-DESIGN

Helium's critique (4 correlated signals + unspecified recovery ahead of
evidence) is accepted. The shipped preset set already spans C3-min as a
subset, so no new controller is needed:

- **C3-min ≈ preset D with `hangover=4..6`** (progress gate + short RMS
  hangover), or preset C + hangover override. Ending head and EOS vote are
  deferred to ablation *after* C3-min is measured on held-out data.
- Gate 0 (below) decides `z_cond` vs `z_guided` readout before any serving
  wiring; default is `z_cond` (training-time input, no `z_null` noise
  amplification).
- Bounded recovery stays, but only as fail-closed accounting (explicit
  FAILED reason), not as speculative resampling: no KV-rewind retry is
  implemented or claimed. If LAN evidence later justifies bounded suffix
  recovery, it ships as a separate preregistered arm.

## 3. Gate 0 CPU audit on C2CAP-S12 captures — ACCEPTED-LAN-EXPERIMENT (step 1)

Artifacts live on dgx1; Mac-only window cannot run it. Pre-registered for
the LAN window as step 1 (see `LAN_PLAN.md`): fixed `c2_auc.py` filename
matching, the 11 dropped items listed with reasons, `progress_rem` MAE and
ending-head Brier/PR-AUC stratified by speech / internal pause ≥0.4 s /
terminal silence / tail>2s, `z_cond` vs `z_guided` vs `z_null` margins,
pooled cross-item PR-AUC (never within-item AUC), mid-utterance dip rates,
and offline C3-min replay over a `τ_done × K × hangover` grid. Falsifier
H1 applies verbatim.

## 4. H3 — matched D1-clean control for the C0→A0 jump — ACCEPTED-LAN-EXPERIMENT

Highest-value overlooked lead. LAN experiment: parent D3A3000-EMA, identical
filtered pool/recipe/seed, trimmed vs untrimmed target-end control, ≥300-item
panel readout (trail>2s, capped, p90) with paired CIs. Falsifier: CIs include
0 ⇒ D1 trimming is not the cause; the gain must then be attributed to pool
filtering/subset composition, which changes the M1 v2 design materially.

## 5. M1 v2 sequencing and the synthetic tail-extension arm — ACCEPTED-DESIGN

- M1 v2 runs only behind a matched D1-clean control (per `M1V2_PREREG.md`
  stage ordering); pool admission changes from hard-drop to **mask**
  (`progress_mask=False` for unaligned rows) before any new pool build.
- Helium's synthetic tail-extension control (append 0.5–4.0 s silence
  latents after `speech_end`, `flow_loss` masked off, supervise
  `eos_guided=1`/`progress=0` only) is adopted as an M1 v2 arm: it is the
  zero-ASR, all-language-safe control that isolates the tail-supervision
  mechanism from CTC-label circularity. Recorded as an addendum in
  `LAN_PLAN.md` step 5; `M1V2_PREREG.md` amendment to be committed with the
  r12 trainer revision (no Mac-side trainer edit in this window).
- CTC contamination risk on `yo`/Arabic-emphatic/skipped-word rollouts is
  accepted as a design constraint: rollout labels restricted to
  aligner-calibrated languages with resume-verified negative pause frames.

## 6. Acquisition-preservation anchors — ACCEPTED-DESIGN (r12 scope)

`anchor_eos_term` (terminal-slot weighted), `anchor_eos_null/guided`, and
frozen-head `anchor_progress` on replay rows are adopted into the r12
trainer-revision scope, together with split telemetry (terminal vs interior
BCE, per-branch EOS margins, progress MAE by speech/pause/tail). They are
**not** implemented in this Mac window: `objective3.py` on the worker is
hash-pinned under r11, and a trainer change requires its own review cycle
before deployment. Recorded in `LAN_PLAN.md` step 0.

## 7. Historical negative classes 1–4 — ACCEPTED as adjudication frame

No historical experiment is reopened on Helium's authority alone. The
class-4 set (mechanisms never given causal stop authority — C2 head above
all) is exactly the C3 program; class-2/3 items require the concrete-defect
evidence Helium lists before any rerun is preregistered. The torture-v1
verdict (controller NOT adopted; cuts 11/616) stands unchanged.

## Verdict of this reconciliation

Helium's factual claims checked here all verified. Adopted: C3-min
prioritization, Gate 0 audit, H3 matched control, mask-not-drop pool
semantics, synthetic tail-extension arm, r12 anchor upgrades. Deferred with
reasons: exact `objective3.py` line re-verification (r12), KV-rewind
recovery (no evidence yet). Nothing in this review grants GO for training,
deployment changes, or publication.
