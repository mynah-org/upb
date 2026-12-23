# Neon High consultation #2 — architecture implications of UPB sec.66–69 evidence

You are the independent ML/scientific co-reviewer for UPB (Universal Phonetic
Backbone): one compact shared backbone that acquires phonetic capabilities
from real speech of few languages, retains them under replay, composes
phonetic identities and modifiers (including untrained combinations), and
serves many languages/speakers with no per-language modules at inference.
Current foundation: a Pocket-TTS-style flow-matching model with a factorised
phonetic encoder; EOS (end-of-speech) is decided by a small head over the
decoder state. This consultation is read-only: diagnose and propose, do not
edit code, do not grant GO. Classify every claim you make as MEASURED (in the
inlined receipts), INFERENCE (your reasoning from them), or HYPOTHESIS.

Files inlined after this prompt, in order: Q2_FINAL_RECEIPT (sec.66 EOS
mechanism), A2_READOUT_RECEIPT (sec.68 Track C A2 steering), excerpt_69_71
(sec.69 acoustic leg + fallback, sec.70 conditional design, sec.71 EOS
follow-up preregistration), H1_EOS_READOUT_RECEIPT (sec.67 speech-bounds
trim screen). The sec.69b acoustic probe result is PENDING at bundle time;
sec.71 cells are queued/running; treat both as open.

Answer these questions, each with: your diagnosis, the strongest alternative
explanation, and the single most informative next experiment (measurer,
controls, decision rule) —

Q1 (EOS mechanism -> representation). Sec.66 found a MIXED timer+progress
mechanism: content insertions shift EOS firing by exactly the inserted
length, yet freeze-trunc (same total length, less content) still fires near
the original clock with depressed EOS logits. TF-vs-free calibration: under
teacher forcing the EOS head fires at true completion (median offset 0),
while free-running stops early (median -13.9 frames) — premature stopping
looks like a trajectory phenomenon upstream of the EOS head. Does this
evidence justify giving a future backbone EXPLICIT temporal state (e.g. a
remaining-content/plan representation, explicit duration modelling) over
relying on implicit KV/decoder state? What observation would prove implicit
state insufficient? Address identifiability: freezing a frame repeats
content AND time; deletion removes both. Is there an intervention that
separates "elapsed time" from "progress through content" more cleanly than
freeze/delete/truncate, given only latent-stream manipulation is available?

Q2 (Track C bottleneck). A1 steering at an early span attenuated to 0.38 of
its own-unit effect at the probe position; A2 steering at the probed segment
position reached 0.64 and satisfied the preregistered directional criterion
(median effect ~0.99 of the clean gap, specificity and dose gates passed),
while A3 (A1 at larger dose) stayed INCONCLUSIVE. Representation-level
causal control is therefore supported for A2-position interventions.
Diagnose where the remaining bottleneck most likely sits —
intervention geometry, downstream propagation through the decoder, or the
measurement chain — and what evidence would distinguish these. The waveform
leg (sec.69) is currently blocked by measurer calibration, not by the model:
a CTC contrastive measurer failed its clean-anchor gate (0/8 positive on
Portuguese nasal vowels), and the fallback is a linear probe on frozen
self-supervised features trained on real speech. Is training a probe on
real speech and applying it to synthetic speech sound for a REALISATION
claim? What calibration/negative-control design would make such a claim
trustworthy (speaker disjointness, anchor separation, context-preservation)?

Q3 (compositionality claims ladder). Distinguish rigorously: (a) information
present in a representation, (b) decodable information, (c) causal control
of the representation, (d) acoustic realisation, (e) zero-shot compositional
generalisation to untrained modifier x host combinations. Sec.70 (conditional
on the acoustic leg) proposes applying a donor-language modifier delta in a
host language whose training pool never contained that contrast. What is the
minimal evidence ladder you would require before the words "zero-shot
composition" are used, and which confounders (alignment, prosody, speaker,
measurer language bias) would you gate on first?

Q4 (architecture proposal). If you were designing the next backbone revision
from this evidence alone: which ONE explicit-representation change (phonetic
and/or temporal) gives the highest information gain per experiment, how would
you implement it reversibly alongside the current model, and what is its
falsifier? Consider also: shared articulatory features across languages
vs learned per-language embeddings; content/realisation/temporal separation;
compact capability replay for continual acquisition. Prefer the smallest
change that the current evidence actually motivates; say explicitly what the
evidence does NOT motivate.

End with: (1) a ranked list of the three most informative next experiments
across EOS and Track C, (2) anything in the receipts you judge OVERCLAIMED or
UNDERCLAIMED relative to the locked decision rules, (3) your overall verdict
on whether the sec.66+sec.68 evidence changes the architecture roadmap or
only the measurement roadmap.


===== FILE: reviews/20261222_neon_h1/Q2_FINAL_RECEIPT.md =====
# Sec.66 Q2 pause/stretch — final readout receipt (2026-12-22 night)

Cells on dgx1, D3A3000, Tend_GT clock (items_gt, STIT speech_bounds on
GT audio), tf_eos feb16eab (all cells) except pvftrunc2 2f2fcdaf
(tail-refusal fix; freeze-trunc short items only). Raw: q2_pv.json,
q2_pt.json (this dir, readout_a2-independent `q2_readout.py`).
Pre-insert identity exact[0..ins] vs BASE: **0 divergent items in every
cell** (pv 200/200 freeze/silence/delete, 104/104 freeze-trunc applied;
pt 100/100 all cells). Manipulations are therefore causally clean at
the prefix by construction check.

## pv panel (primary; BASE n=159 primary, manipulations n=159 except freeze-trunc n=104 applied)

| cell | median d_orig | median d_manip | fire during insert | window fired | median Δlogit k3/k6/k12 vs BASE |
|---|---|---|---|---|---|
| BASE | — | — | — | 143/159 | — |
| FREEZE_FULL | +25.0 | 0.0 | 5 | 147/159 | +0.26/+0.12/+0.12 |
| SIL_FULL | +25 | 0 | 5 | 138/159 | +0.33/+0.66/+0.65 |
| FREEZE_TRUNC | 0 | 0 | 2 | 77/104 | −1.96/−1.07/−0.20 |
| DELETE | −10.0 | +2.0 | 0 | 97/159 | −1.94/−0.73/−0.27 |

## pt panel (secondary; n=100 all cells)

| cell | median d_orig | median d_manip | fire during insert | window fired | median Δlogit k3/k6/k12 vs BASE |
|---|---|---|---|---|---|
| BASE | — | — | — | 96/100 | — |
| FREEZE_FULL | +25.0 | 0.0 | 0 | 99/100 | +0.61/−0.17/+0.20 |
| SIL_FULL | +25.0 | 0.0 | 1 | 98/100 | +0.76/+0.39/+0.53 |
| FREEZE_TRUNC | +1.5 | +1.5 | 0 | 75/100 | −1.95/−2.64/−1.05 |
| DELETE | +23.0 | +58.5 | 0 | 22/100 | −10.70/−5.96/−2.93 |

## Reading against the preregistered patterns (sec.66)

- **Insertions shift the firing clock by exactly K on both panels**
  (d_orig median +25 = K, d_manip ≈ 0). Consistent with both an
  elapsed/remaining timer and progress-tracking-with-pause; not
  discriminating alone.
- **FREEZE_TRUNC fires at the ORIGINAL clock** (pv median d_orig 0,
  pt +1.5) — the TIMER signature for first-crossing — **but with
  strongly depressed EOS logits vs BASE at that clock** (Δk3 ≈ −2.0
  both panels; pt Δk6 −2.64). A pure open-loop timer predicts
  BASE-like logits at original Tend; the model instead registers the
  missing/truncated content. Pure TIMER (i) is rejected as the whole
  mechanism.
- **DELETE is panel-divergent**: pv fires at the remaining-content
  clock (d_manip +2; RESIDUAL/PROGRESS-like), pt does not (d_manip
  +58.5, window 22/100, Δk3 −10.7). The delete operationalisation is
  the weakest discriminator (deletion size D scales with Tend:
  pv D≈13 < fed silence 25 vs pt D≈36 > 25, so the pt timer
  prediction is silence-starved by construction); per sec.66,
  non-convergent kinds admit no claim from DELETE alone.
- **No SILENCE-CUE separation**: during-insert fires are rare and
  disjoint by item (pv silence-only 8 / freeze-only 7 / both 0 on the
  full panel; pt 1 silence-only), i.e. threshold-proximity noise, not
  an acoustic-silence trigger.

**Synthesis**: the EOS response is a completion-contingent signal
with an elapsed-time component: pauses delay firing by exactly their
length (timer-like), yet truncated/deleted content depresses the EOS
logit at the would-be completion clock (progress/residual-sensitive).
Neither pure open-loop timer (i) nor pure content-progress (ii)/(iii)
fits all cells; the preregistered patterns resolve to a mixed
mechanism. H8-lite remains excluded (closed-loop tracking is not
falsified — sec.64c reopening trigger not met).

## Incidents (recorded, artifacts preserved on worker)

- pvftrunc first attempt FAILED on item 1 (tail<=K plain-ValueError
  crash). Fix: StretchTailRefusal -> BASE-fed unapplied item
  (reviewed, deployed 2f2fcdaf). Retry pvftrunc2 COMPLETE:
  104 stretched / 96 tail-refused — the pv freeze-trunc estimand is
  therefore the Tend>~4 s subpopulation only.
- All other cells COMPLETE first try; receipts in worker
  `exp/nc1/TFEOS-S66/D3A3000/<cell>/tf/`.


===== FILE: reviews/20261222_neon_h1/A2_READOUT_RECEIPT.md =====
# Track C A2 (sec.68) readout receipt (2026-12-22 night)

Cells on dgx1 (activation_patching 9237dea2, sec.68 A2 unlock):
A2-C9 smoke PASS (identity exact, see below), batch C1/C2/C3 PASS.
Readout `readout_a2.py` on dgx1 (cpu.sh): thresholds reproduce the
frozen Gate-0a values exactly (probe_frozen −4.857163,
probe_primary −6.958065, posterior_f5 −2.093172); 15 pairs, 60 cell
items, 0 skipped dirs. Raw: A2_READOUT.json (this dir). Worker-side
decide initially failed on a parents[2] path bug in the /tmp copy
(IndexError); fixed by upward repo-root search, verdict reproduced
identically on worker and locally.

## Numbers (per-pair estimand, probe_frozen)

| quantity | value |
|---|---|
| clean gap median (15 pairs) | +3.430 (replicates A3/Gate-0b) |
| floor (25% of gap) | 0.857 |
| A2-C1 (tgt a1.0) median d | **+3.384** (CI95 [0.798, 4.486]) |
| A2-C2 (tgt a0.5) median d | +1.277 |
| A2-C3 (wrong a1.0) median d | +0.205 |
| S = median[d(C1)−d(C3)] | +2.954, CI95 [1.118, 3.602] |
| A2-C9 identity | exact_zero true, token_exact true (n=14 usable, 1 cap-excluded) |
| cap excluded | C1 1, C3 1, C9 1 (frames ≥240) |

## Verdict (sec.68 locked rule): SUPPORTED-directional

Median d(C1) +3.384 ≥ floor 0.857; S CI95 lower bound +1.118 > 0;
dose monotone (C2 +1.277 ≤ C1). For contrast, A3's A1 cell read
C1 median +0.212 (INCONCLUSIVE, below floor) on identical pairs —
the A2 segment-final site delivers ~16× the A1 suffix site's median
effect, consistent with the geometry prediction (attenuation 0.64
own-units at d vs 0.38 at d+1 measured on captures; the causal
readout ratio is larger than the geometric ratio, so geometry is a
contributing, not sole, explanation).

Scope of the claim: directional causal control of the nasal modifier
by LOPO steering at the differing segment, on these 15 PT pairs,
probe_frozen leg. Not a compositional-generalisation claim (no held-
out modifier/host combinations here), not acoustic-realisation
evidence (probe leg only, as sec.65/68 define), and C1's CI95 lower
bound (0.798) sits just below the floor — the SUPPORTED gate rests
on the point median + specificity CI as preregistered, not on the
C1 CI excluding the floor. Next per sec.68: propagation/acoustic
legs and held-out-combination tests need their own preregistrations.


===== FILE: reviews/20261223_neon_arch/excerpt_69_71.md =====
### 69. Track C A2 acoustic-realisation leg (2026-12-23, PREREGISTERED)

Context: sec.68 A2 steering is SUPPORTED-directional on the
representation (probe_frozen) leg. This section tests whether the
effect propagates to the waveform as a realised nasalisation.
Measurer (calibrated by construction against clean anchors): CTC
forced-alignment contrastive score with the lv60 snapshot
(ae45363b, same recogniser as the Phase-0 terminal-phone gate) via
stit.ctc_tail (expected_phones/map_phones/viterbi_states). For each
wav and each pair (single differing segment, SUBSTITUTION_SPAN):
align the HOST phone sequence, take the differing segment's frame
span, measure M = mean per-frame [logp(mod phone) − logp(host phone)]
over that span (host-span frame-restricted contrast; the symmetric
mod-span value is secondary). Items abstain (counted, never scored)
when either phone is unmapped in the recogniser vocab, sequences do
not differ by exactly one substitution, or alignment is infeasible.
Material (existing, no new generation): clean anchors = Gate-0B
evaluator wavs (__base__/__replace_nasal__, cfg9101); steered =
A2-C9 (a0.0) / A2-C2 (a0.5) / A2-C1 (a1.0) / A2-C3 (wrong a1.0)
evaluator wavs (cfg9201), identical pair/seeds.

Calibration gate (measurer believed only if): median M(clean_mod) > 0
AND median M(clean_host) < 0 AND paired sign consistency >= 75% of
scored anchor pairs each way (and >= 6 scored pairs; AMENDED with the
measure change above — absolute 12/15 assumed full coverage).
Failure -> leg INCONCLUSIVE-measurer
(no acoustic claim either way; fallback measurer needs its own
preregistration).
Decision (locked): SUPPORTED-acoustic iff calibration passes AND
median paired ΔM(C1 − C9) > 0 with bootstrap CI95 excluding 0 AND
sign consistency >= 75% of scored pairs AND specificity median
ΔM(C1 − C3) > 0 with CI95 excluding 0. Dose descriptive: median M ordered
C9 <= C2 <= C1 expected (monotone check reported, not gated).
Preservation reported: non-target context logscore (host alignment,
all frames outside the target span) paired Δ C1−C9 with CI95
(descriptive; detectable context damage flagged if CI95 excludes 0
with |median| > 25% of the clean-anchor context variability).
NEGATIVE-acoustic iff calibration passes and the C1−C9 CI95 includes
0 with sign consistency < 11/15 (representation control does not
propagate to acoustics at detectable level). Otherwise INCONCLUSIVE.
Item coverage < 50% non-abstained -> INCONCLUSIVE-coverage regardless.
No checkpoint promotion; this leg gates only the sec.70 design.

Amendment (2026-12-23, before any steered-cell contrast was read): the
lv60 contrastive measurer FAILED anchor calibration (clean_mod median
M < 0 on total-LL and on both span variants; 0/8 positive) — the
recogniser is not calibrated for PT nasal vowels (6/15 pairs also
abstain on unmapped nasal phones). Fallback measurer §69b: acoustic
probe trained on REAL Portuguese speech. Front-end: frozen lv60
wav2vec2 hidden layer 12, segment-mean features over forced-aligned
vowel spans (alignment by the same CTC machinery; segments labeled
nasal vs oral from the IPA of real pool recordings). LDA (shrinkage)
trained on real-pool segments from train speakers, calibration on
held-out real speakers (AUC gate >= 0.80 segment-level) AND clean
anchor separation (median M_ac(clean_mod) > median M_ac(clean_host),
sign consistency >= 75% of scored anchor pairs). M_ac = LDA decision
value at the differing segment of generated wavs (host-alignment
span). Decision rule otherwise identical to sec.69 (SUPPORTED /
NEGATIVE / INCONCLUSIVE with the same gates). A PT grapheme snapshot
(jonatasgrosman xlsr-53-portuguese 634ac655) was downloaded and
rejected: orthographic vocab cannot express the IPA contrast.
Steered-cell M_ac values are computed only after the calibration
gates are evaluated on anchors + held-out real speech.

### 70. Held-out modifier x host composition (CONDITIONAL on sec.69)

Recorded design, executed only if sec.69/69b reads
SUPPORTED-acoustic. Three-way distinction enforced in all reporting:
(a) supervised acquisition = capacity trained from real speech of
that language/contrast (e.g. PT nasalisation after PT donor training);
(b) interpolation = steering effect inside the trained modifier/host
distribution (sec.68 pairs: LOPO-held-out hosts, trained modifier);
(c) zero-shot composition = a modifier delta estimated from language
A pairs applied at the corresponding segment in a language-B host
whose pool never trained that modifier contrast, with clean-anchor
calibration in B (measurer of sec.69/69b must calibrate on B clean
generations first). Candidate design (to be preregistered in full,
with its own measurer calibration, only after the sec.69 gate):
PT-nasal A2 delta applied to ES/DE hosts at vowel segments with
matched clean anchors. No universality claim from sec.68 alone.

### 71. EOS mixed-mechanism follow-up: strengthened DELETE, dose, TF/free calibration (2026-12-23, PREREGISTERED)

Context: sec.66 resolved to a mixed timer+progress mechanism with
DELETE panel-divergent under a known operationalisation weakness
(D scaled with Tend: pv D~13 < fed silence 25, pt D~36 > 25).
TF-vs-free calibration on existing artifacts (pt, D3A3000, n=98,
Tend_GT clock): TF firing offset median 0 frames vs free-run stop
median -13.9 frames, paired diff median +17, Pearson r=0.16 —
teacher forcing supplies correct content and the EOS head fires on
completion; free-run premature stopping is a trajectory phenomenon
upstream of the EOS head, not an EOS-clock offset.

New TF cells (D3A3000, items_gt, K dose): DELETE_ABS (fixed D=25
frames deleted at midpoint, both panels; kind delete-abs),
FREEZE50 (freeze K=50), FTRUNC50 (freeze-trunc K=50), pv+pt each
(6 cells). Plus FREE-RUN pv dump for D3A3000 (eos_dump pv11, fresh
out dir) to complete the TF/free calibration on the primary panel.
Predictions (locked):
- DELETE_ABS under pure TIMER: fire at original Tend (d_manip ~ +25,
  window at manip clock largely unfired since D=25 <= fed silence).
  Under RESIDUAL/PROGRESS: fire at manip Tend (d_manip ~ 0) on BOTH
  panels (the sec.66 panel divergence should collapse with D fixed).
- FREEZE50: clock shift +50 (d_manip ~ 0) if elapsed/remaining
  tracking is exact; shift < 50 quantifies partial tracking.
- FTRUNC50 vs FTRUNC25: logit depression at original clock monotone
  in truncated amount if content-progress gated.
Decision (descriptive-pattern, no promotion): report per-cell
medians/windows/dlogits vs sec.66 cells; a coherent pattern requires
DELETE_ABS convergence across panels. H1 not reopened (sec.67
INCONCLUSIVE stands); H8-lite stays excluded unless DELETE_ABS +
FREEZE50 jointly falsify closed-loop tracking (sec.64c trigger).


===== FILE: reviews/20261222_neon_h1/H1_EOS_READOUT_RECEIPT.md =====
# H1 sec.67 EOS readout receipt (2026-12-22 night)

Arm T01 = H1T01@1000 (sb-trimmed replay, verbatim donor R1, parent
PAR23; train receipt H1_TRAIN_RECEIPT.md) vs control D3a@1000
(existing). Matched EOS dumps (eos_dump, cfg2 seed11 ema, threshold
1e9 recording): H1 pv11/pt11 PASS (retried after mkdir/out-exists
entry bug); D3a pv11b regenerated PASS (historical S61 pv11 entry had
FAILED rc6 with empty out dir); D3a pt11 from the eosmech relay.
Readout: `h1_eos_readout.py` with the shared eosmech items file
(matched clock both arms; absolute rates inherit that convention),
threshold −1.0, countdown 1, classify margins early 0.1 s / late 0.6 s.
Raw: h1_eos_readout.json (this dir, regenerated at readout time).

## Numbers (common judged items)

PV (n=85): late rate D3a 0.459 → H1 0.459, paired Δ = 0.000,
CI95 [−0.059, +0.059]. Silent-tail median 0.35 s → 0.52 s (worse).
Caps 0 → 0. Duration-ratio medians identical (3.71).

PT (n=31): early rate 0.258 → 0.323, paired Δ = +0.065,
CI95 [0.000, +0.161]. Silent-tail median +0.16 s → −0.02 s.
Caps 0 → 0.

## Verdict (sec.67 locked rule): INCONCLUSIVE

No decision branch fires: PV late Δ (0.000) is not ≤ −0.05 (no
improvement signal); PT premature Δ (+0.065) exceeds both the +0.03
guard and the +0.05 tradeoff branch point estimate, but its CI95
includes 0, and both-|Δ|≤0.03 (abandon) fails on PT. Per the locked
rule: **no 3000-step continuation without a design change**; H1 is
not promoted. Point estimates are adverse on both endpoints (PV late
unchanged with longer silent tails; PT premature up). Retention
duals and AR /q/ recall were not computed: the sec.67 decision rule
gate is on these EOS endpoints, and with no positive EOS signal there
is nothing to promote for the guards to protect. Target-end-truth
labelling remains adopted for future pool builds on the Phase-0
evidence (census asymmetry is measured fact), but the training-side
hypothesis "trimming replay tails fixes the completion signal at
1000 steps" is not supported by this screen.

Caveats: small judged n (PV 85 / PT 31 common items under the shared
old-clock items file); single seed (23) by design; donor verbatim per
amendment (donor trim is 0.2% of seconds, not the active ingredient
hypothesis).


===== END OF INPUT. Files inlined above, in order: reviews/20261222_neon_h1/Q2_FINAL_RECEIPT.md; reviews/20261222_neon_h1/A2_READOUT_RECEIPT.md; reviews/20261223_neon_arch/excerpt_69_71.md; reviews/20261222_neon_h1/H1_EOS_READOUT_RECEIPT.md =====
First line of your answer: state whether you can see this END OF INPUT marker and the file count (4).