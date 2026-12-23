# §71b EOS identifiability readout + Part A (2026-12-23, descriptive-pattern)

TF cells (D3A3000, items_gt Tend_GT clock, tf_eos deployed dgx1 sha
f817653e9832ea16e29200ed8e7af40621e13d8a9a74812a46675696d7caaded;
independent review of the sec.71b delta: no blocking defect,
`reviews/20261223_a2acoustic/REVIEW_tf71b.md`; q2 identity check is
degenerate (checked=0) for trunc/rate-slow by construction — prefix
identity is instead guaranteed by the stream builders and unit tests).
Matched BASE = sec.66 BASE cells. Raw JSON: `q2_s71b_pv.json`,
`q2_s71b_pt.json` (this directory).

## RATE_SLOW (1.25x uniform warp, full content preserved)

| panel | n | median d_orig | median d_manip | window fired | median Δlogit k3 |
|---|---|---|---|---|---|
| pv | 159 | +14 | 0 | 149/159 | +0.16 |
| pt | 100 | +33.5 | 0 | 100/100 | -0.34 |

Firing lands exactly at warped content completion (d_manip = 0) with
BASE-like logits on both panels. Locked timer prediction (fire before
completion, d_manip <= -0.10*Tend) is not observed; any elapsed-time
contribution is below the warp discrimination (0.25*Tend shift tracked
in full). **Pure elapsed timer rejected again, now without any
discontinuity confound.**

## TRUNC_ONLY (last 25 speech frames cut; Tend_manip = Tend_orig - 25; fed silence 50)

| panel | n | median d_orig | median d_manip | window fired | median Δlogit k3 |
|---|---|---|---|---|---|
| pv | 159 | +61 | +86 | 17/159 | -10.85 |
| pt | 100 | +47 | +72 | 22/100 | -9.07 |

Locked pure-progress-x-silence prediction (fire at manip end:
d_manip ~ 0, d_orig ~ -25, Δlogit within +-0.5 of FREEZE_TRUNC25 ≈ -2)
**rejected**: firing is suppressed far past manip end and even past
Tend_orig (medians over the few in-window firings; most items do not
fire in window), with logit depression ~5x FREEZE_TRUNC's. Missing
terminal content actively suppresses EOS; fed silence does not
substitute for it, and elapsed time does not rescue it (no firing at
Tend_orig either). Contrast FREEZE_TRUNC (same missing content, but
manip end = Tend_orig after insertion): firing occurs at manip end
with moderate depression — total consumed stream length and content
completeness gate jointly.

## Joint mechanism reading (sec.66 + sec.71 + sec.71b)

- Insertions (FREEZE, SILENCE) shift firing by exactly K at K=25 and
  K=50: inserted/held time is tracked as content-time.
- Uniform warp (RATE_SLOW): firing tracks warped completion exactly.
- Truncation (TRUNC_ONLY, FREEZE_TRUNC dose series): missing terminal
  content suppresses/depresses EOS in proportion to what is missing
  and how early acoustic end arrives.
- Deletion (DELETE, DELETE_ABS): incoherent derailment at any D;
  retired as a probe (sec.71 receipt).

Reading: EOS behaves as a **content-plan completion detector** —
(text exhausted) x (acoustic end reached) — with no measurable
pure elapsed-time component. This refines the sec.66 corrigendum
(S69-02): timer-vs-progress is now resolved AGAINST a timer by
RATE_SLOW + TRUNC_ONLY jointly, and also against a pure
progressxacoustic-silence detector (TRUNC_ONLY suppression). What
remains open is the internal variable: remaining-content fraction vs
cross-attention terminal mass vs decoder-state plan — TF stream
manipulations at item level cannot separate those further; they need
representation-level interventions (Track C machinery) or training-side
probes. H8-lite stays excluded (sec.64c trigger unmet: closed-loop
tracking was not falsified; DELETE_ABS incoherent, FREEZE50 exact).
H1 not reopened. No promotion; research cells only.

## Part A free-run decomposition — INCONCLUSIVE-measurer (trigger evaluation INVALID, see corrigendum)

Corrigendum 2026-12-23 (ledger S69-04): the Part A alignment classifier
contained the sec.69-family state-encoding bug (final-phone test
`2*(L-1)+1` unsatisfiable under STIT's phone-index path convention),
so `complete` was impossible by construction and any trigger fraction
from `decomp_trigger.json` is vacuous. The trigger is NOT evaluated;
it must be re-run after the fix (DGX, tonight). The TF-cell conclusions
above do not use alignment spans and are unaffected.

Run on EOSDUMP-S71 pv11 (202 wavs) + pt11 (100 wavs) via
`freerun_decomp71b.py` (STIT speech_bounds + lv60 forced alignment of
manifest IPA on generated wavs; `decomp_pv.json`, `decomp_pt.json`,
`decomp_trigger.json` in reviews/20261223_a2acoustic/). The locked
architectural trigger (≥50% of pt early stops with genuine missing
terminal phones, or ≥50% of pv late stops with >0.6 s silent tail after
complete realisation) is **not evaluable**: the alignment classifier
never certifies "complete" — 0/23 on-time stops (|offset| <= 0.1 s)
classify complete in either panel (pt ontime: 4 abstain/1 omission;
pv ontime: 15 omission/3 abstain) — the same lv60-on-generated-speech
alignment weakness as sec.69 (S69-01/03). Trigger verdict:
INCONCLUSIVE-measurer; the explicit-progress-readout architecture
question therefore remains gated off, and the TF evidence above
(content-plan tracking already present) removes the urgency in any
case. Descriptive components (not gated): pt fr_offset median -13.9
frames (n=98 with fired stop); pv late-stop tail_lag median 0.0 s
(stop coincides with energy end — no post-completion silent-tail
signature at scale in the energy measure); pv fr_offset median +3.8.

## Ops record

First §71b dispatch attempt failed ×4 (staged tf_eos lacking sibling
eos_replay import; artifacts moved aside to
`TFEOS-S71B/D3A3000/*.failed-attempt1-stagingimport`, ~0.9 GPU-h spent),
then redeployed (f817653e) + requeued: all 4 cells PASS on retry.

## Corrigendum (2026-12-23, Neon consultation #3)

Two sentences in the reading above are withdrawn as overclaimed:
(1) Part A section: "the TF evidence above (content-plan tracking
already present) removes the urgency in any case" — conflates TF
capacity with free-run reliability; pt fr_offset -13.9 remains
undiagnosed while Part A is INVALID. Urgency stands until the
calibrated autopsy (ROADMAP P0-3).
(2) Joint reading: "with no measurable pure elapsed-time component" —
precise form: pure elapsed timer rejected and pure progressx-silence
rejected, while consumed stream length still interacts with missing
terminal content (FREEZE_TRUNC vs TRUNC_ONLY contrast). Measured
values unchanged.
