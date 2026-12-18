# PT nasal contrast cell — second calibration attempt (ɐ̃|ɐ, ũ|u): marking legs quotable incl. codec tier; ɐ̃ joint cell quotable on the eval-reader population; ũ identity leg still blocked

Date: 2026-12-18. Task: close the SPEC §39 promotion block ("Promotion blocked
until nasal contrast cell calibrated", `docs/SUPERVISED_TRACK.md` §39) left
INCONCLUSIVE by `reviews/20261217_ptnasal/REPORT.md`. CPU only, on dgx2 via
`$UPB_STAGE/cpu.sh` (scratch `/tmp/ptnasal18/`); no GPU job queued, no TTS
training or generation. Prior worker scratch
(`~/upb-runtime/readout-input-r0r5/night2/ptnasal/`) read-only. All numbers
below were executed; commands and hashes in the appendix. No listening.

**Status: PROVISIONAL.** `pt_hidden_export.py`, `feat_candidates.py`,
`probe_fit.py`, `confirmatory.py`, `diag_eval.py`, `gen_apply.py`,
`codec_eval.py` are new measurement code without the independent review
`docs/REVIEW_POLICY.md` requires before results are authoritative (the FR/DE
cells carry the same status). Pure cores are unit-tested (5 tests, §2.5) and
the posterior reading was verified token-identical to the prior validated
extract (3,856/3,856, §2.1). Nothing here promotes a checkpoint; §39 promotion
remains the coordinator/owner decision on a reviewed instrument.

## Headline (evidence classes per leg)

- **Marking leg (hidden-state LDA probe, frozen configs): CALIBRATED /
  QUOTABLE incl. codec tier, both cells (MEASURED).** Dev (R1 speakers, both
  directions): ɐ̃ win/L10/rel1.0 min-dir AUC 0.989 / BA 0.963; ũ
  span/L18/rel1.0 0.988 / 0.914. Confirmatory on 14 fresh eval-reader speakers
  (thresholds/probes fit on all 28 R1 speakers only): ɐ̃ AUC 0.984
  [0.971, 0.998], BA 0.963, recall 0.959, twin FA 0.032; ũ AUC 0.985
  [0.968, 0.999], BA 0.938, recall 0.926, FA 0.050. Codec tier (Mimi
  roundtrip of the same eval speech, CPU): AUC drops −0.001 / +0.002 → PASS.
- **Posterior identity leg, ɐ̃: QUOTABLE on the eval-reader population incl.
  codec tier (MEASURED), with the load-bearing caveat below.** Frozen
  diphthong-aware pairwise feature f5 on eval speakers: AUC 0.943
  [0.920, 0.964], BA 0.938, recall 0.892, FA 0.016; codec AUC 0.924
  (drop 0.019) PASS. **Caveat (MEASURED):** on R1-internal speaker halves the
  same posterior family fails in both directions for *every* candidate
  feature (best min-dir AUC 0.862); on eval speakers *every* candidate passes
  (incl. the prior baseline f0, AUC 0.944). Posterior-leg transport across
  speaker populations is therefore unstable; the probe leg passes on both
  populations. The ɐ̃ **joint** cell (marking ∧ identity, Kabyle precedent)
  is quotable on the eval-reader population — which is also the voice-prompt
  population of all generation arms scored here — and is **not** established
  on the R1-reader population.
- **Posterior identity leg, ũ: REJECTED on both populations (MEASURED).**
  Eval confirmatory (frozen f2): AUC 0.925 [0.884, 0.966], BA 0.843, FA 0.258;
  all 9 candidate features fail on FA (0.26–0.45) or CI-lower; codec tier
  also fails (BA 0.807, FA 0.293). The ũ **joint** cell therefore remains
  INCONCLUSIVE — §39's block is lifted for ɐ̃ and for ũ-marking claims only.
  §4.3 specifies the single missing measurement (a hidden-state identity leg)
  with costs.
- **Generations scored** (5 arms × 100 files, 100% token coverage): marking
  rates are quotable-tier diagnostics per leg above; ɐ̃ joint rates quotable
  on the eval-reader population; ũ joint rates descriptive only (§3).
  Headline pattern (MEASURED, provisional): zero-shot already nasalizes
  acoustically (ɐ̃ marking 0.954) but joint identity is low (0.440);
  PTACQ raises joint ɐ̃ to 0.772/0.801 (s11/s23) vs FS0 control 0.270;
  SEQSTEP3 retains 0.772. ũ marking: ZS 0.796 → PTACQ-s11 0.926.

Goal (a) is met for the ɐ̃ cell and for both marking legs; goal (b) remains
for the ũ identity leg (§4.3). ʊ̃|ʊ and õ|o remain instrument-blocked exactly
as in the prior attempt (no recogniser symbol / <20 tokens) — unchanged.

## 1. Prior blocker, restated precisely

Prior attempt (`reviews/20261217_ptnasal/REPORT.md` §3.1, same R1 panel,
fit half0 → report half1, gates AUC ≥ 0.90 / BA ≥ 0.85 / ≥20 per class/half):

| cell | AUC [95% CI] | BA | recall | twin FA | failing gate |
|---|---|---|---|---|---|
| ɐ̃\|ɐ (f0 OvR) | 0.8365 [0.772, 0.889] | 0.797 | 0.696 | 0.102 | AUC *and* BA; CI entirely <0.90 |
| ũ\|u (f0 OvR) | 0.8379 [0.786, 0.878] | 0.772 | 0.821 | 0.277 | AUC *and* BA (+F8 FA bound 0.15) |

Coverage was 100% and counts sufficient — the failing property was the
feature's class ranking (AUC), diagnosed as nasal posterior confusability:
NO_EVIDENCE mass on real nasal tokens, ɐ̃ʊ̃ diphthong-symbol theft, and oral
vowels before nasal consonants carrying nasal posterior (prior §3.2). The
conclusion "valid negative for the posterior instrument at these gates" was
scoped to the R1-internal halves; this attempt shows the scope matters (§3.1
caveat) but does not overturn the R1-internal numbers, reproduced exactly
here (f0 screen: 0.8365 / fit1→rep0 0.8726; ũ 0.8379 / 0.8976).

## 2. Method

### 2.1 One recogniser pass, two readings

`pt_hidden_export.py` reuses the prior exporter's primitives verbatim
(neutral Viterbi timing: pair members share the plain vowel token; any tilde
segment times by its plain base; ±6-frame midpoint-clamped window; 0.001
floor) and additionally stores per-token mean-pooled wav2vec2-xlsr-53 hidden
states (layers 6–24 step 2) over (a) the vowel's assigned span and (b) the
posterior window. Verification gate before any probe number: the new
max_post JSONL reproduces the prior R1 extract token-for-token —
**3,856/3,856 identical** (`compare_extract.py`, `r1_compare` in appendix;
smoke 57/57). Alignment tooling therefore exists and is reused, not new:
STIT-pin `stit.ctc_tail.expected_phones`/`viterbi_states` (eos_label/CTC
prefix family) via the prior exporter. Panels: R1 (196 files, 28 speakers,
prior `panel_pt_r1.jsonl`) and eval (100 files, 14 speakers,
`pt_dose/eval.jsonl` via prior `make_panels.py panel`); speaker sets verified
disjoint (intersection ∅). Eval readers were held out of all prior
calibration (counts only); no eval posterior/probe score existed before the
configs in §2.3 were frozen (2026-12-18T02:34:41Z, SHA-256 in appendix).

### 2.2 Stage 1 — dev screens on R1 only (both speaker directions)

*Posterior features* (`feat_candidates.py`, recomputed from the existing
extract, no new pass): 9 candidates motivated by the prior diagnostics —
f0 baseline OvR; f1 diphthong-aware OvR (pos ∪ {ɐ̃ʊ̃}); f2/f3 nasal-consonant
ensembles; f4/f5 pairwise-vs-twin; f6 OvR excluding nasal-cons rivals;
f7 ensemble-vs-twin; f8 sum-of-maxes. **No candidate clears AUC ≥0.90 in both
R1 directions for either cell** (best: ɐ̃ f7 min-AUC 0.862/min-BA 0.853, f5
0.861/0.863; ũ f2 0.865/0.823) — `screen_r1.json`. The posterior family at
this window is exhausted on R1; redefinition alone does not fix it.

*Hidden-state marking probes* (`probe_fit.py`, standardised LDA, shrinkage
rel·mean-diag; 2 poolings × 10 layers × 3 rel): both cells pass strongly.
Top by min-direction AUC subject to min-direction BA ≥0.85, frozen in
`probe_config_frozen.json`: ɐ̃ **win/L10/rel1.0** (0.9894/0.9925 AUC,
0.9631/0.9727 BA), ũ **span/L18/rel1.0** (0.9883/0.9916, 0.9299/0.9144).
The a-priori primary (span/L12/rel0.1, Kabyle mould) is also strong for ɐ̃
(min-AUC 0.984) but threshold-fragile for ũ (AUC 0.975/0.984 yet recall
0.357/0.333 at the transported threshold — a measured score-scale transport
defect at rel0.1, cured at rel1.0). Frozen posterior features
(`feat_config_frozen.json`, best worst-direction BA): ɐ̃ f5, ũ f2.

### 2.3 Stage 2 — confirmatory on fresh eval-reader speakers (the quotable test)

Thresholds/probes fit on **all 28 R1 speakers**; read once on the 14 eval
speakers; speaker-cluster bootstrap (2,000, seed 12345, threshold fixed).
Quotable rule (task + prior gates, nothing loosened): AUC point ≥0.90 **and**
AUC 95% CI lower ≥0.90 **and** BA ≥0.85 **and** recall ≥0.80 **and** twin
FA ≤0.15 **and** ≥20 tokens/class. Coverage on eval: 1,355/1,355 selected
tokens read for ɐ̃ (241 pos / 1,112 neg), 457/457 for ũ (54 / 403) — 100%.

| cell · leg | AUC [CI] | BA | recall [CI] | twin FA [CI] | quotable |
|---|---|---|---|---|---|
| ɐ̃ posterior f5 (frozen) | 0.9429 [0.920, 0.964] | 0.938 | 0.892 [0.846, 0.930] | 0.016 [0.008, 0.025] | **yes** |
| ɐ̃ probe frozen (win L10 r1.0) | 0.9844 [0.971, 0.998] | 0.963 | 0.959 [0.932, 0.981] | 0.032 [0.022, 0.041] | **yes** |
| ɐ̃ probe primary (span L12 r0.1) | 0.9839 [0.969, 0.997] | 0.965 | 0.950 [0.910, 0.984] | 0.020 [0.012, 0.028] | **yes** |
| ũ posterior f2 (frozen) | 0.9249 [0.884, 0.966] | 0.843 | 0.944 [0.882, 1.000] | 0.258 [0.207, 0.299] | **no** |
| ũ probe frozen (span L18 r1.0) | 0.9852 [0.968, 0.999] | 0.938 | 0.926 [0.836, 1.000] | 0.050 [0.021, 0.079] | **yes** |
| ũ probe primary | 0.9619 [0.917, 0.998] | 0.869 | 0.741 [0.627, 0.864] | 0.003 [0.000, 0.007] | **no** (recall) |

`confirmatory_eval.json`. Descriptive (same set, all features,
`diag_eval.json`): every posterior candidate passes for ɐ̃ on eval speakers
(f0 baseline AUC 0.9438 [0.921, 0.966] included); none passes for ũ
(FA 0.256–0.459). Context guard (probe, eval): oral-before-nasal-cons FA
ɐ̃ 0.111 frozen / 0.089 primary (5/45, 4/45); ũ 0.145 / 0.009 (16/110, 1/110)
vs recall in-stratum 0.971/0.926 — the probe is not merely detecting the
following nasal consonant, but a residual stratum FA elevation remains
(§4). ũ has no non-nasal-adjacent positives (0 tokens) — unchanged from prior.

### 2.4 Codec tier (CPU Mimi roundtrip of the eval panel)

Roundtrip via deployed `experiments/prosody/codec_ceiling.py` step 1 with
`--device cpu` (foundation `english24l`; CPU path verified — a prior
GPU-only assumption in the FR report §4.3 does not hold for this tool):
100/100 files, 3m27s wall on dgx2. Same export (100% coverage, 1,810 tokens),
R1-real thresholds/probes applied unchanged (`codec_eval.py`). PASS rule:
AUC drop ≤0.05 (FR tolerance precedent, stated not calibrated) + real-tier
point gates still met.

| cell · leg | codec AUC [CI] | drop vs real | BA / recall / FA | codec |
|---|---|---|---|---|
| ɐ̃ posterior f5 | 0.9241 [0.901, 0.947] | 0.019 | 0.917 / 0.863 / 0.029 | **PASS** |
| ɐ̃ posterior f0 (descriptive) | 0.9231 [0.901, 0.945] | 0.021* | 0.914 / 0.880 / 0.051 | PASS* |
| ɐ̃ probe frozen | 0.9856 [0.972, 0.996] | −0.001 | 0.953 / 0.942 / 0.035 | **PASS** |
| ɐ̃ probe primary | 0.9868 [0.976, 0.995] | −0.003 | 0.959 / 0.942 / 0.024 | **PASS** |
| ũ posterior f2 | 0.8853 [0.841, 0.935] | 0.040 | 0.807 / 0.907 / 0.293 | FAIL |
| ũ probe frozen | 0.9838 [0.969, 0.997] | +0.002 | 0.930 / 0.889 / 0.030 | **PASS** |
| ũ probe primary | 0.9475 [0.892, 0.992] | 0.014 | 0.786 / 0.574 / 0.002 | FAIL (recall) |

`codec_tier_eval.json`; *f0 drop derived from `diag_eval.json` real-eval AUC
0.9438 (script leaves it None by design). Roundtripped real speech is not
generated speech — the codec tier closes the codec condition only (§4).

### 2.5 Tests

`python3 -m pytest -q reviews/20261218_ptnasal/test_pt_hidden.py` — 5 passed
(codepoints incl. diphthong symbol; hidden pooling on numpy stand-ins;
f0/f1 port agreement with `identity_calib.feature`; synthetic LDA
separation; compare-extract detects a planted diff). Mutation honesty: the
compare test's planted diff is the kind the R1 3,856/3,856 gate would catch;
no test exercises the worker recogniser pass itself (covered by the
identical-extract gate, §2.1).

## 3. Application to generations (conditional legs only)

All five arms exported with the same pass (100/100 files, 1,810/1,810 tokens
each; panels: prior `genpanel_pt_{s11,s23,fs0,zs}_500.jsonl` + SEQSTEP3 panel
built this session). Frozen instruments fit on all R1 speakers
(`gen_apply.py`). Rates below: positive = expected nasal-vowel tokens
judged-positive; FA = expected oral-twin tokens judged-positive. ɐ̃ n_pos=241,
n_neg=1,112 per arm; ũ n_pos=54, n_neg=403 (binomial noise at n=54 ≈ ±7pp —
read ũ rates accordingly). **Quotable-tier reading:** ɐ̃ marking, ɐ̃ joint,
ũ marking. ũ posterior/joint: descriptive only (identity leg rejected).

| arm | ɐ̃ probe+ (FA) | ɐ̃ post+ (FA) | ɐ̃ joint+ (FA) | ũ probe+ (FA) | ũ joint, descr. |
|---|---|---|---|---|---|
| PTZS-W2 (zero-shot) | 0.954 (0.023) | 0.448 (0.013) | 0.440 (0.001) | 0.796 (0.052) | 0.481 |
| PTFS0-S11@500 (control) | 0.959 (0.023) | 0.270 (0.012) | 0.270 (0.003) | 0.889 (0.050) | 0.593 |
| PTACQ-S11@500 | 0.983 (0.029) | 0.776 (0.015) | 0.772 (0.009) | 0.926 (0.030) | 0.907 |
| PTACQ-S23@500 | 0.996 (0.024) | 0.801 (0.013) | 0.801 (0.004) | 0.870 (0.037) | 0.852 |
| SEQSTEP3-S23 PT | 0.992 (0.017) | 0.772 (0.012) | 0.772 (0.002) | 0.870 (0.037) | 0.833 |

Reading (MEASURED, provisional): (i) acoustic nasalization marking at the
aligned vowel span is already near-ceiling zero-shot for ɐ̃ (0.954) — the
zero-shot deficit is at the recogniser-identity leg (0.448), not marking;
(ii) PTACQ training lifts the ɐ̃ joint rate to 0.77–0.80 vs 0.27 for the
FS0-analog control (and below zero-shot 0.44 — FS0 training *reduced*
recogniser ɐ̃ emissions; mechanism NOT verified here); (iii) SEQSTEP3
retains PTACQ-level joint ɐ̃ (0.772) and ũ marking (0.870 = its PTACQ parent
arm) through the sequential steps. Judged-positive is probe/posterior
preference at forced-aligned expected positions, not a listening judgement.

## 4. Limits, NOT-verified, and the remaining ũ gap

### 4.1 Speaker-population transport (load-bearing)

Posterior leg: fails R1-internal halves (both directions, all features),
passes R1→eval for ɐ̃ (all features), fails both for ũ. Probe leg: passes
R1-internal both directions *and* R1→eval. Cause of the posterior
population gap (recording conditions, dialect, label conventions per reader
group) is **NOT verified** — no per-group acoustic audit was run; the
eval<->R1 reader split correlates with the pt_dose train/eval assignment.
Quotable claims above are therefore scoped: probe legs — two independent
speaker populations; ɐ̃ posterior/joint — the eval-reader population (the
generation prompt voices). A reviewer should adjudicate whether the joint
ɐ̃ cell's status is "quotable (eval population)" or "inconclusive pending a
third population"; this report does not hide the discrepancy.

### 4.2 Other NOT-verified items

- Independent review of all new code (this session's scripts) — owed before
  any number here is authoritative; regression evidence on final revisions
  (incl. a re-run of the 5 pure tests on the deployed copies) is in-session
  only.
- Codec tier = roundtripped *real* speech. Generated speech adds a TTS
  domain gap the tier does not measure; gen rates in §3 inherit it.
- Probe = marking leg at forced-aligned expected positions (alignment uses
  expected phones; timing neutral within the pair). It does not by itself
  establish host identity, deletion, or substitution behaviour — hence the
  two-leg reading. On generations the same forced alignment applies.
- Context transport: positives exist only in nasal-adjacent contexts
  (ɐ̃ 570/573 R1; ũ 116/116; eval ũ 54/54 next-is-nasal-cons). The cell
  measures realised nasal-vowel identity in its licensing contexts; the
  nasal-adjacent stratum FA elevation (ũ frozen 0.145) is reported, not
  gated separately.
- Bootstrap CIs hold thresholds fixed (no threshold uncertainty), as in the
  precedents; thresholds fitted on 28 speakers here vs 14 in the prior
  internal-split protocol.
- No gender/dialect fields in the pools; no claim across those strata.
  No listening performed. ʊ̃|ʊ (no symbol) and õ|o (<20/half) unchanged.

### 4.3 The single missing measurement for the ũ joint cell (goal-b residue)

Precise statement: every posterior-family identity feature fails on ũ in
both speaker populations because oral /u/ before a nasal consonant carries
genuine decomposed-ũ recogniser mass (prior §3.2: FA 0.49 in-stratum at the
prior threshold; here FA 0.26–0.46 on eval across features) — plausibly
real coarticulatory nasalization that the frontend labels oral, so the
*label definition* and the *recogniser's symbol* disagree in exactly the
only context where ũ occurs. No threshold/feature redefinition of the same
window posteriors can fix a label/realisation mismatch (9 candidates × 2
populations measured).

Minimal new measurement (spec, not attempted): a **hidden-state identity
leg for ũ** — 3-way LDA/logistic on the same pooled spans: ũ vs {u-before-
nasal-cons (hard twin), other vowels (identity negatives), } with the
marking probe's span pooling (span/L18/rel1.0 configuration family),
preregistered with the same gates (AUC/CI-lower ≥0.90, BA ≥0.85, recall
≥0.80, FA ≤0.15, codec drop ≤0.05), fit on R1 speakers, confirmed on eval
speakers. Data: existing R1+eval ũ/u tokens suffice for the hard-twin leg
(eval stratum n=54 pos / 110 neg already pooled); the other-vowel negatives
need one widened export selecting all vowel tokens on both panels (same
exporter cost as §2.1: ≈4 min/100 files CPU → ≈12 min for both panels,
observed timings) plus one fit-code extension (~1 dev-hour; LDA machinery
exists in `probe_fit.py`). No GPU, no new recordings, no panel growth
needed for the CI width: at n_pos=54 the frozen marking CI already clears
0.90 by 0.068, so the identity leg is the binding constraint, not sample
size. Alternative cheaper partial: preregister a *context-matched* ũ cell
(positives ũ-before-nasal-cons vs negatives u-before-nasal-cons only) —
marking leg in that stratum is already measured above (recall 0.926,
FA 0.145 at the R1 threshold); it still needs an identity leg to be joint.

## Appendix — commands, hashes, costs

Local (dev machine, pure only):
```
python3 -m pytest -q reviews/20261218_ptnasal/test_pt_hidden.py   # 5 passed
```
Worker (dgx2; `cd ~/upb && . standalone/env.sh`, every run via
`$UPB_STAGE/cpu.sh`; scratch `/tmp/ptnasal18/`; prior scratch read-only):
```
$C feat_candidates.py night2/ptnasal/real_pt_all.jsonl night2/ptnasal/panel_pt_r1.jsonl screen_r1.json --csv screen_r1.csv   # 0.5 s
$C pt_hidden_export.py night2/ptnasal/panel_pt_r1.jsonl /tmp/ptnasal18/r1_hidden --exporter-dir /tmp/ptnasal18            # 196 files, 3856 tok
$C compare_extract.py night2/ptnasal/real_pt_all.jsonl /tmp/ptnasal18/r1_hidden.jsonl r1_compare.json                     # 3856/3856 identical
$C probe_fit.py /tmp/ptnasal18/r1_hidden probe_dev_r1.json --csv probe_dev_r1.csv                                          # 21 s
$C make_panels.py panel /tmp/ptnasal18/panel_pt_eval.jsonl exp/s1/pt_dose/eval.jsonl                                      # 100 rows, 14 spk
# configs frozen 2026-12-18T02:34:41Z (probe b9ea1bb8…, feat 022abd1b…) BEFORE eval scoring
$C pt_hidden_export.py /tmp/ptnasal18/panel_pt_eval.jsonl /tmp/ptnasal18/eval_hidden --exporter-dir /tmp/ptnasal18         # 100 files, 1810 tok
$C confirmatory.py --out confirmatory_eval.json --r1-extract …/real_pt_all.jsonl --r1-panel …/panel_pt_r1.jsonl \
   --eval-extract eval_hidden.jsonl --eval-panel panel_pt_eval.jsonl --r1-prefix r1_hidden --eval-prefix eval_hidden \
   --probe-config probe_config_frozen.json --feat-config feat_config_frozen.json                                          # 6 s
$C diag_eval.py --out diag_eval.json … (same inputs)                                                                       # descriptive
$C pt_hidden_export.py <genpanel> /tmp/ptnasal18/gen_{s11,s23,fs0,zs,seq3} …  # ×5 arms, ~4 min/arm, 1810 tok each
$C gen_apply.py --out genapply_<arm>.json --r1-prefix r1_hidden … --gen-prefix gen_<arm> … --arm <arm> …                  # ×5
$C ~/upb/experiments/prosody/codec_ceiling.py --manifest panel_pt_eval.jsonl --out-dir /tmp/ptnasal18/codec_eval \
   --model-dir $HOME/upb-runtime/foundation/english24l --pocket-root …/upb-pocket-tts \
   --phoneme-root …/upb-remote --device cpu                                                                               # 100 files, 3m27s
$C pt_hidden_export.py codec_eval/roundtripped.jsonl /tmp/ptnasal18/codec_eval_hidden …                                   # 100 files, 4m08s
$C codec_eval.py --out codec_tier_eval.json … --real-conf confirmatory_eval.json
```
Hashes (local checkout; worker copies deployed by scp, pt_nasal_export
`c4d5bf1b…` identical to prior attempt's deployment): pt_hidden_export
`73a3e6b0…`, feat_candidates `1db156b2…`, probe_fit `6fe1c27d…`,
confirmatory `9eb7ac2f…`, diag_eval `754a44e2…`, gen_apply `52b13f92…`,
codec_eval `94153400…`, compare_extract `d450d7b1…`, test_pt_hidden
`b314b1cc…`. Recogniser snapshot `2c733782…` (vocab `d732ab24…`), STIT pin
`8b9631f` — as prior attempt. Token-level pools/extracts stay in worker
scratch (`/tmp/ptnasal18/` on dgx2, incl. `r1_compare.json`); JSON receipts
and summaries are in this directory. Total worker CPU ≈ 35 min across jobs
(observed wall times above); zero GPU-seconds.
