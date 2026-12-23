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
