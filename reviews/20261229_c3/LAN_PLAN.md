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

## Step 5 — H3 matched D1-clean control — READY-FOR-LAN recipe (≈0.3–0.5 GPU-h)

Explains or kills the C0→A0 jump (p90 6.26→3.10 s, caps 10→4 on the
no-loss control arm). Parent D3A3000-EMA; identical filtered pool subset,
recipe, lr, seed; trimmed (D1-clean, 0.2 s margin) vs untrimmed target-end
arms; battery readout with raw trail>2s/>5s, caps, dur_ratio. Falsifier
**H3**: paired CIs include 0 ⇒ trimming is not the cause; attribute to pool
filtering/subset composition and redesign M1 v2 accordingly.

## Step 6 — M1 v2 free-running supervision — CONDITIONAL on steps 1+5 (≈0.3–0.4 GPU-h for stages B+E)

Per `M1V2_PREREG.md` as amended by Helium reconciliation §5: stage B
(frozen-head free-running adaptation) + stage E (synthetic tail-extension
with masked flow loss) first — the cheapest discriminating arms. Labels
from independently validated acoustic/linguistic evidence only (never
native-EOS self-labels); calibrated languages only for CTC-labeled
rollouts; resume-verified negative pause frames. Kill criteria in the
prereg stand. Full backbone adaptation only if B+E justify it.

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

0 redeploy/r12 → 1 Gate 0 → 2 offline replay → 3 live smoke → 4 held-out
validation; in parallel after 0: 5 H3 control → 6 M1 v2 B+E. 7–9 proceed
CPU-first in parallel; 10 blocked. Total planned envelope ≈ 1.3–3.4 GPU-h
— well inside the remaining 146.434 GPU-h; the rest stays unspent until
evidence justifies it.
