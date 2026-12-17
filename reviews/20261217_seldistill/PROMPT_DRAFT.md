# DRAFT — Neon High prompt for the post-SEQDIST selective-distillation decision

Status: **draft only. Do NOT invoke from this file without coordinator review.**
No Neon call was made by the author of this design. Invocation, when the
coordinator decides: the binding runbook in `AGENTS.md` ("Neon invocation
runbook") — verified selector `gemini-4-neon-high`, command
`/Users/gabrielemastrapasqua/.local/bin/agy --model gemini-4-neon-high --effort high --mode plan --print-timeout 900s -p "$(cat /tmp/NEON_BUNDLE.md)"`,
first invocation plain `--mode plan`, read-only inline bundle, retry at most
once with `--dangerously-skip-permissions` only on a permission refusal with
no answer. Save prompt/answer/reconciliation under
`reviews/<date>_seldistill_neon/` (coordinator-owned).

## Bundle plan (inline, sanitized, <150,000 bytes, END OF INPUT marker last)

Build with explicit extracts; never inline all of `docs/SUPERVISED_TRACK.md`
(186 KB alone) or worker paths/credentials. Estimated total ≈118–133 KB (re-measure after build; keep <150,000 bytes).

| # | file (repo-relative) | extract | ~bytes |
|---|---|---|---|
| 1 | `reviews/20261217_seldistill/DESIGN.md` | full (the decision document under review) | 37,012 (at draft time) |
| 2 | `reviews/20261217_seqdist/REPORT.md` | full (s11 readout: gates, telemetry, decomposition) | 22,512 |
| 3 | `docs/SUPERVISED_TRACK.md` | lines 1985–2143 only (§37 gates, §40/§41 falsifications, §45 queued λ=2 + s23) | 10,053 |
| 4 | `upbn/objective3.py` | lines 1–27 (docstring/limits) + 105–316 (`native_loss3` anchor block, `anchor_terms`, `anchor_vel_term`) | ~19,000 |
| 5 | `upbn/acquire3.py` | lines 122–133 (CLI flags) + 566–592 (teacher==parent construction) + 785–838 (anchor rows by position, training loop call) | ~7,000 |
| 6 | `reviews/20261217_phaseA2/REPORT.md` | lines 107–197 (§4 subgroup table + Neon Q4 outcome map) | ~8,000 |
| 7 | `reviews/20261217_neon7/NEON_RAW7_20261217.txt` | lines 25–119 (Q1 distillation comparison, Q2 preconditioning order + Rule 0/1/2) | 14,014 |
| 8 | `reviews/20261217_neon5/NEON_RAW5_20261217.txt` | lines 42–61, 80–86, 158–166 (ARCH-03 verdict, Rank-2/Rank-4 arms, Q4 outcomes) | 8,429 |
| 9 | `reviews/20261217_r8impl/REPORT.md` | §9 addendum only (Neon #8 fix pass: null weight invariance, sliced pass, smoke status) | ~4,000 |

Header of the bundle must state: read-only review; no edits, no commands, no
GPU, no GO; confirm the `END OF INPUT` marker and the file count in the first
line of the answer; separate MEASURED facts from HYPOTHESES; end with a clear
verdict per question. Sanitise: no home paths, hostnames, addresses,
credentials, or speaker names (none expected in these extracts; check anyway).

## Questions for Neon

Context given in the bundle header (one paragraph): SEQDIST s11 cut the SEQ
DE regression ~60% vs matched controls at λ_vel=1 (weighted ratio ~0.009)
but failed §37 on CI-upper/PV caps; λ=2 and s23(λ=1) are queued (§45);
encoder freeze and EOS-only anchor already falsified as sufficient (§§40–41);
backbone gradient cosines ≈0 at SEQ point, drift localization pending the
64-row branch-point audit. DESIGN.md §1 pre-commits λ=2 branch rules; §2
ranks five selective variants; §3 states ARCH-03 Rule-2 conditions and finds
0/4 met.

- Q1 (dose logic): Are the §1.2 branch thresholds (improve = ≥0.008 paired
  point + CI excluding 0; stall = <0.008; ES-degrade = pooled >0.095 or
  mean-utt Δ>+0.010 vs λ1) the right pre-committed rules for a 100-unit
  paired panel? Is the "improves but PV-only gate fails → no λ=4 if DE
  ≤+0.005" refinement sound, or does it smuggle a gate weakening? What
  would you change, with numbers?
- Q2 (variant ranking): Is the §2 ranking — (a) null-branch first, (d1)
  final-z second, (b) DE-rows-only third, (e) two-phase fourth,
  (c)/(d2) band/hidden last — correct by information/cost? Argue any
  reordering from the code (does final-z add anything velocity matching
  does not already constrain? does null p=0.5 vs p=1.0 change the
  attribution against the queued λ=2 arm?).
- Q3 (feasibility challenges): Attack the §2 feasibility claims from the
  inlined source: (i) is (b)'s acquire3-only mask change really
  objective-untouched? (ii) is (e)'s teacher≠init separation correctly
  scoped, including the language-list asserts? (iii) is there any
  existing-hook route to band-restricted velocity matching short of
  hidden-state capture?
- Q4 (ARCH-03): Are the Rule-2 conditions (§3, Neon #7 Q2) the right gate,
  and is "0/4 met" the correct audit? Which single measurement (64-row
  audit extension, covariance spectra, ρ_l, module swap) most cheaply
  discriminates preconditioning from further distillation — or should
  ARCH-03 stay held even if Rule 2 fires, given the frozen-covariance vs
  per-step Gauss–Newton argument?
- Q5 (sequencing): Given λ=2 and s23(λ=1) already queued, is the §4 order
  (λ2 branch → zero-GPU telemetry extractions → null smoke/drift pre-checks
  → first selective screen) optimal, or should any selective screen run in
  parallel on the second worker before the λ=2 readout? What is the risk
  of stacking (a) on λ=1 if λ=2 later wins?
- Q6 (verdict): For each question give a one-line verdict (confirm /
  modify / reject) and the single most important correction to DESIGN.md,
  if any. Classify every factual claim you use as MEASURED (cite the file)
  or HYPOTHESIS (yours).

## Acceptance criteria for the answer (coordinator checklist, from AGENTS.md)

Non-empty; confirms END OF INPUT + file count (9 files above); identifies the
actual files read; separates measured facts from hypotheses; ends with a
clear verdict per question. Save the exact bundle, the sanitized answer, and
a reconciliation (confirmed / already known / rejected with evidence /
unverified) under `reviews/<date>_seldistill_neon/`. A Neon verdict is
scientific input only — not an implementation test, gate, or authorization.
