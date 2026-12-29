# LAN execution plan — EOS/bounded generation (prepared 2026-12-29, Mac-only)

Status legend: **READY-FOR-LAN** (artifacts + prereg exist; run in order),
**CONDITIONAL** (gate criteria below must pass first), **BLOCKED** (named
blocker), **DESIGN-ONLY** (design exists; implementation or evidence missing).
Budget reference: 233.566/380 GPU-h used, 146.434 remaining (fresh reading,
`budget.py EST OUT` + `check_fresh` guard). Estimates below are planning
envelopes measured against the C2-shootout precedent (500-step arms +
battery readout ≈ 0.3–0.5 GPU-h per arm-chain); re-measure at queue time.

## Step 0 — Redeployment and r12 registration — CONDITIONAL (review gate)

- Redeploy HEAD to dgx1 staging; verify SHA-256 of every deployed executable
  against the locally tested revision; refresh `tests_repo` (worker test
  evidence lags the Mac portability fix: `objective3.py` `randn_like` →
  `randn`, deployed r11 hash `b1e94468…` differs from Mac HEAD by design).
- Register trainer revision **r12** before any gated training: anchor
  upgrades (`anchor_eos_term`, `anchor_eos_null/guided`, frozen-head
  `anchor_progress`), split terminal/interior/branch EOS telemetry, and
  pool mask-not-drop semantics (Helium reconciliation §5–6). r12 requires
  independent review of the actual diff before deployment.
- Observe one live keeper renewal cycle (deployed Dec 29; expiry ~13:06Z
  was not reached with pending work — renewal behavior still UNVERIFIED).
- DGX2: r11/r12 deployment only into its Pocket Duplex staging when that
  program's owner task requires it; never touch its active tree. Symmetric
  deployment rule applies to environments, not to interrupting experiments.

## Step 1 — Gate 0: C2CAP-S12 CPU re-audit — READY-FOR-LAN (0 GPU-h)

Prereq: step 0 deployment of the fixed audit script. On existing captures:
z_cond vs z_guided vs z_null progress/EOS margins; the 11 dropped items
named with reasons; MAE + ending Brier/PR-AUC stratified by speech /
pause ≥0.4 s / terminal silence / tail>2s; pooled cross-item PR-AUC
(within-item AUC is degenerate — retired); mid-utterance dip rates.
Falsifier **H1**: no `τ_done` reaches ≥95% completion recall within 0.4 s
at ≤1% pause false-trigger, or >5% of tail>2s items stay >0.10 ⇒ progress
head does not separate pauses from completion; C3-min authority is denied
and M1 v2 becomes the primary path.

## Step 2 — C3-min offline replay on real captures — READY-FOR-LAN after step 1 (0 GPU-h)

`reviews/20261229_c3/controller.py` + `replay.py` (Neon-fixed, 35 tests).
Grid: `τ_done` (eps) × sustain K × hangover 4/6/12f, presets C/D-min/E/F
ablation, matched clock control (causally computed reference duration,
never oracle duration). Dev partition for calibration; locked partition
untouched until step 4. Fractional-eps length scaling (Neon §3) is
calibrated here per length stratum. Output: trail-vs-cut frontier on real
trajectories, including the 11 torture-battery content cuts where captures
permit. **Exit criterion:** a preregistered (τ, K, hangover) triple with
dev-partition trail>2s ≈ 0 and no content-cut increase vs native.

## Step 3 — C3 live inference smoke with OFF parity — CONDITIONAL on step 2 (≤0.5 GPU-h)

Wire the controller into a serving loop behind `enable_ctrl`: heads read
`z_cond.float()` (pending step-1 verdict), one packed GPU→CPU transfer per
frame for (eos, progress, ending), rms from 1-frame streaming decode.
Parity gate: controller OFF output bit-identical to baseline at matched
seed/prompt (instrumentation must not alter generation). Smoke panel:
6–12 items incl. a ≥0.8 s internal pause, a quiet final coda, one long
item. Any parity mismatch ⇒ stop, diagnose, do not proceed.

## Step 4 — Held-out controller validation — CONDITIONAL on step 3 (envelope ≤2 GPU-h)

Permanent torture battery, arms: native (A), RMS (B), C3-min, D, E, F —
616 generations per arm (308 items × 2 seeds). Locked evaluation partition
only; thresholds preregistered before outcomes are inspected. Release
objectives (unchanged): zero frame-cap failures; zero successful outputs
with trail>2s; trail p95 <0.8 s; no material increase in premature stops,
omissions, repetitions; retention intact. Falsifier **H2** applies.
Queue PASS ≠ scientific PASS; raw and served metrics reported separately
with paired CIs and denominators.

## Step 5 — H3 attribution (REVISED 2026-12-29 per Helium challenge) — stages 0–3

Full design: `reviews/20261229_h3/C0A0_DIFF.md` +
`reviews/20261229_h3/helium/HELIUM_RECONCILIATION.md`. The naive
L0→L1→L2 ordering is **withdrawn** (confounded dose/repeat/EMA-window
and non-equivalent trimming populations). Revised sequence:

- **Stage 0 (0 GPU-h, CPU preflights — hard gate):** Mac Stage-0a
  decomposition DONE 2026-12-29 (`reviews/20261229_h3/stage0_mac/`:
  −6.91pp CI excludes 0, McNemar 17v4, gain not yo-concentrated).
  Worker preflights under `cpu.sh`: **P1** read C0/A0 `config.json`
  (replay langs, donor cap, `trim_silence_env`, shadow restore,
  warmup, LR) — any mismatch aborts training arms until that factor
  is isolated; **P2+** trimmed-and-kept share and reject splits after
  all filters (if trimmed_and_kept ≈ 0%, trimming is falsified at
  0 GPU-h); **P3** source trailing-silence mass + STIT-vs-alignment
  end bias; **P4+** full evaluator-bundle diff (not one file).
- **Stage 1 (~0.3–0.6 GPU-h, gen-only):** conditional C0 re-gen on
  C2's exact bundle (only if P4+ finds drift; TOST ±2pp), `A0-raw`
  volatility probe (≥3pp or ≥3 caps ⇒ multi-step ckpts + 2nd seed
  everywhere; raw≈EMA leaves parent-retention P9 **UNTESTED**), fused
  with the Gate-0 C3 capture audit on the same forward passes.
- **Stage 2 (~0.55 GPU-h):** `L2` first — P_filt (exact A0 kept
  filenames, original untrimmed wavs, r11, seed 23, checkpoints at
  100/250/500 + raw + EMA). `A0 − L2` = pure trimming contrast on
  identical 5,323 rows (A0 reused free); `L2 − C0(C2-bundle)` tests
  filtering+coverage. Pools built/validated under the EOS-aware
  contract v0.1 (`reviews/20261229_h3/preprocess_contract.py`).
  Endpoints: paired trail>2s (exact McNemar + CI) **and** Δlog(1+trail)
  co-primary; yo/non-yo always; credit iff ≥65% of verified gap with
  both endpoints agreeing; falsified by TOST [−2,+2]pp; else
  INCONCLUSIVE → 2nd seed, never attribution.
- **Stage 3 (~0.55 GPU-h, strictly contingent):** exactly one of
  L1 (trim wins), L3_strat (filter wins), or L0 + 2nd seed
  (split/borderline/volatile). Constant-0.999 EMA fork deferred
  unless Stage 1 flags volatility. Happy path ≈0.85 GPU-h total.

Falsifier **H3** (unchanged in spirit, corrected in form): trimming is
credited only via the Stage-2 `A0 − L2` contrast under the criteria
above; a TOST-null result attributes the C0→A0 gain to filtering/
coverage/dose and redesigns M1 v2 accordingly.

## Step 5b — EMA delivery audit experiments — CONDITIONAL, after H3 Stage 0/1 (no Gate-0/H3 delay)

Evidence: `reviews/20261229_ema/` (history, kernels + diagnostics
module, RAW/EMA evidence inventory, alternatives, Helium
reconciliation). Established: EMA is delivery-only; ramped fresh-fork
parent retention at 500 steps = 1.7e-18 (vs fixed-0.999 0.606; resume
from 3000 keeps 0.250); C2 heads sit outside EMA. Helium verdicts:
H-a untestable/implausible-as-lag, H-b implausible (EMA mitigates late
degradation in long runs), H-c plausible secondary variance modifier,
H-d implausible for parent-interpolation policies.

- **E0 (fused into H3 preflight P1, 0 GPU-h):** inventory saved RAW
  checkpoint sequences per arm (cadence, existence) + `--ema-decay`
  overrides in worker entries.
- **E-hist (gen-only, ~0.3 GPU-h):** read existing French/PV/N2 RAW
  checkpoints at trough/degradation points — decides H-a/H-b shares
  before any EMA trainer arm is designed.
- **E1** = H3 Stage-1 `A0-raw` probe (already planned; volatility only,
  retention UNTESTED by construction).
- **E2-lite:** reconstruction from L2's planned 100/250/500 raw saves
  as a delivery-variance probe ONLY (STIT trails; anchors confound
  retention readings — not a retention vehicle).
- **E3 (deferred to r12 + census-ready calibrated fork):** one run
  tracking exact per-step shadows at multiple decays, read out with
  recall+FA+retention+EOS battery. Dual-EMA/carried-step deferred
  until that readout demands them. No live trainer/policy change
  before E-hist + E3 preregistration.

## Step 6 — M1 v2 free-running supervision — CONDITIONAL on steps 1+5 (≈0.3–0.4 GPU-h for stages B+E)

Per `M1V2_PREREG.md` as amended by Helium reconciliation §5: stage B
(frozen-head free-running adaptation) + stage E (synthetic tail-extension
with masked flow loss) first — the cheapest discriminating arms. Labels
from independently validated acoustic/linguistic evidence only (never
native-EOS self-labels); calibrated languages only for CTC-labeled
rollouts; resume-verified negative pause frames. Kill criteria in the
prereg stand. Full backbone adaptation only if B+E justify it.

## Step 6b — M-R2 validation ladder (Stages 0–5) — CONDITIONAL on Gate-0

Protocol: `reviews/20261229_mr2/MR2_PROTOCOL.md` (end-to-end signals,
mandatory-for-success matrix, Mimi 75 Hz facts, training contract,
permanent-resolution contract). Evidence: `reviews/20261229_arch/`
+ `reviews/20261229_mr2/` (Helium/Neon DP reviews applied; CPU
prototypes: controller presets R/M2, `capped_remaining`, `g50_dp.py`
v2 with correct CTC graph, backtrace latch, brute-force verified).
H-v0/I-v1 withdrawn — do not implement.

- **Stage 0 (= Step 1 Gate-0):** C2CAP-S12 CPU re-audit incl. r_frac
  end-resolution by length stratum (motivates r_cap) + C3-min fused
  probes. Exit: z-readout decision + dev/locked split frozen.
- **Stage 1 (= Steps 2–3):** C3-min offline replay → live smoke with
  OFF parity. Exit: parity bit-identical + frontier on real captures.
- **Stage 2 — R_cap+ probe (~0.3–0.5 GPU-h):** frozen-backbone
  `r_cap`+`r_frac`+`ending` heads on D3A3000-EMA (mask-not-drop pools,
  contract v0.1), live replay torture v1 vs RMS/C2-fractional/Clock.
  Falsifier T1: kill standalone promotion if p95 ≥0.8 s, cuts >0.5%,
  quiet babble leaks as success, coverage < native −2pp (adjudicated
  completeness), or r_cap end MAE ≥0.6 phones / no better than
  fractional+clock length-stratified.
- **Stage 3 — G-50Hz-v2 (~1.5–2.5 GPU-h est., offline first):** Mimi
  impulse-lag test, then emission-net training (CTC-only + VAD head,
  causal STFT bit-identical train/serve, licence-clean + Mimi
  round-trip + negative VAD regimes; kappa_skip/backtrace thresholds
  calibrated on refs, worst-language floors). Falsify OFFLINE on clean
  refs (seen + held-out) and all 616 torture-v1 OFF waveforms: kill if
  clean-ref false-FAILED_OMISSION >3% or false-FAILED_REPETITION >1%,
  omission/babble AUROC <0.90, or p95 ≥0.8 s at ≤0.5% cuts. Only then
  wire Tier-2 serving (decoupled conjunctive auditor, preset M2).
- **Stage 4 (= Step 4 instrument):** integrated M-R2 (diagnostic
  Tier-2 or authoritative per Stage-3 verdict) vs native EOS, RMS-only
  (preset B), C3-min (preset D/R): 616 gens/arm, locked partition,
  permanent battery + coverage floor + overhead measurement.
- **Stage 5 (= Step 9 candidates):** next phonetic acquisition under
  M-R2 serving, then identical permanent EOS regression battery +
  verifier false-alarm check (frozen Tier-2 drift gate). Promotion
  requires EOS properties to survive the acquisition.
- **I-0 (0-param probe, optional, before any I-v2 discussion):**
  guided-monotonic-attention regularizer on 2–4 existing SA heads.
  I-v2 clean-room pretraining is an owner-level budget decision,
  not scheduled here.

## Step 7 — Arabic frontend vs realization A/B — DESIGN-ONLY

Blockers: the 10 diagnostic rows lack frontend/route metadata (4 stale
prompt IPA); no calibrated emphatic-consonant evaluator exists among
current recognizers (zero emphatic token emissions), so human adjudication
is a required gate. Work order: (i) recover provenance from source records
where possible — never invent; (ii) independently verified IPA arm B vs
current route A at matched checkpoint/prompt/seed; (iii) explicit
stress/duration arm C only where the frontend genuinely supports it.
Realization verdicts stay separate from EOS verdicts.

## Step 8 — Expressive/temporal fidelity (fixed-Tv) — DESIGN-ONLY

Prereq: content-preservation check on shortened fixed-Tv outputs before
any "temporal control" interpretation. Italian tense/angry observation
remains a hypothesis (shorter spans, fewer internal pauses), not an
emotion label. No action until step 2's temporal machinery exists to test
whether pause/duration control is real.

## Step 9 — Phonetic acquisitions (KA-VEL2, Amharic census) — CONDITIONAL on census

CPU census first (velar-ejective supply, ቀ-series inventory, speaker
disjointness, licence/source verification, calibrated contrast cells).
Training only for census-ready candidates, smallest informative budget,
permanent EOS regression battery (step 4 instrument) as promotion gate.
Labial-ejective result preserved; velar result stays unresolved until a
calibrated cell exists.

## Step 10 — HF release candidate — BLOCKED on gates + owner GO

Requires: step-4 objectives met on held-out data, retention across ≥5
languages, two-seed robustness, step-9-style acquisition survival (EOS
property persists after further training), serving-cost measurement, and
explicit owner approval. Zero observed failures on a finite panel is
reported with confidence bounds, never as proof of zero risk.

## Ordering summary

0 redeploy/r12 → 5-Stage0 preflights (hard gate, 0 GPU-h) → 1 Gate 0 fused
with 5-Stage1 gen-only probes → 2 offline replay → 5-Stage2 L2 → 3 live
smoke → 4 held-out validation; 5-Stage3 contingent single arm; 6 M1 v2
B+E only after H3 attribution. 7–9 CPU-first in parallel; 10 blocked.
Total planned envelope ≈ 2.2–4.3 GPU-h (H3 happy path ≈0.85) — well
inside the remaining 146.434 GPU-h; the rest stays unspent until
evidence justifies it.

## Overnight runbook 2026-12-29→30 (Track F append, Mac-prepared)

Dependency-ordered; every step lists prerequisites, artifacts, kill
criteria and the contingent next action so the GPU never idles with
authorized work pending. Budget at Mac handoff: 233.566/380 GPU-h
used, 146.434 remaining. DGX1 UPB-exclusive; DGX2 untouched.

### F0 — Preflight (0 GPU-h, hard gate before any queue entry)
- Worker health: `date -u`, queue state, budget guard
  (`budget.py` reading via the corrected check_fresh contract),
  disk ≥100 GB free, keeper liveness + heartbeat (renewed keeper;
  a PENDING queue with no live worker is FAILED, never progress).
- Redeploy this commit symmetrically (code only, never while a
  process from the tree is RUNNING); record SHA-256 of every
  deployed executable + environment fingerprint on dgx1.
- **P1 config read (hard gate):** confirm on dgx1 which checkpoint
  config actually carries the Stage-3 heads/`capped_remaining`
  support before referencing D3b@3000-R1 anywhere; record the
  inspected config hash. If absent → R_cap+ POC (F5) is the path,
  not a probe of a nonexistent head.
- Trainer r12 registration: hash-pin the registered trainer
  revision on the worker (Mac objective3.py differs post-portability
  fix); `verify_entry_before_queue` (clone_guard) on every entry:
  checkpoint identity, env-vs-positional bundle conflict,
  training-vs-bundle encoder hash. STIT pin re-verify:
  `8b9631f3df872982909d914f60b2b949442844ff`.

### F1 — Gate-0 C2 trajectory audit (CPU, 0 GPU-h)
Runnable entry already prepared in the 5-Stage plan (step 1).
Kill: labels leak future duration → C3 uses clock-replacement
control only; progress claims downgraded per §13.46 audit.

### F2 — C3-min real-trajectory replay + live smoke (~0.1–0.3 GPU-h)
Offline replay on captured trajectories; then live inference smoke
with OFF parity (wrapper `serving_mr2.py`, mr2=None bit-exact;
ON receipts: termination_reason/source/completeness/trail).
Kill: OFF parity breaks, or ON stops damage content vs native on
the same seeds → controller stays diagnostic-only, go F3/F4.

### F3 — H3 matched controls (L2-first pure trim contrast, ~0.85 GPU-h happy path)
Same donor/replay rows, seeds, exposure, parent; arms = original
targets vs terminal-clean vs validated acoustic-ending (per §13.48
Stages 0–3). Kill per stage gates; no arm is promoted on EOS alone.

### F4 — Historical RAW/EMA inventory (CPU, 0 GPU-h)
Reconstruct alternative EMA outputs from existing raw checkpoint
sequences where they exist (kernel: `reviews/20261229_ema/`);
document where sequences are missing (then E-hist stays INCONCLUSIVE).

### F5 — R_cap+ training POC (small, gated; only if F1/F2 justify)
Trainer integration prepared Mac-side (`capped_remaining` label +
fraction-divergence head); minimal backbone adaptation arm vs
frozen-head arm, matched budget. Kill criteria pre-registered in
PLAN §13.51; independent completion evaluation (not train AUC).

### F6 — G emission calibration + verifier POC (CPU-first, then small GPU)
Tiny verifier candidates benchmarked Mac-side
(`reviews/20261229_prep/BENCH.md`: gru64 cheapest contextual,
0 accuracy claim). Calibrate emissions on licence-clean Mimi-RT
audio; DP = `g50_dp.py` v2 + Helium fixes. Kill: calibration
cannot separate clean vs omission/babble controls at the
pre-registered operating point.

### F7 — Integrated M-R2 evaluation on the torture battery
Only with F2+F5/F6 prerequisites green: native vs RMS-only vs
C3-min vs M-R2 on held-out panel (308 items × 2 seeds × 2 arms =
616 generations/arm). Release objectives unchanged (PLAN §13.51):
zero frame-cap successes, zero successful outputs with terminal
silence >2 s, p95 < ~0.8 s, no premature/omission/repetition
regression. Raw and served metrics reported separately.

### F8 — Track-C phonetic probe (0 GPU-h, after F6 RT cache)
Helium-revised probe (see PHONETIC_VERIFIER.md addendum): W0/W1/W2
windows, F1–F3 falsifiers. Downstream consumer of the F6 RT cache;
never blocks F1–F7.

### Standing rules for the night
- One GPU job per machine via queue + keeper; adaptive waits via
  completion events, no busy polling.
- Failed/inconclusive stage → next independent authorized step in
  this runbook; idle GPU requires a written blocker in STATE.md.
- No HF publication; Dec-27 deliverables frozen; checkpoints
  never overwritten.
