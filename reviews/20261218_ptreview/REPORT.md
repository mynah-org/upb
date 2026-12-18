# Independent review of the PT nasal hidden-probe chain (Task D) — representation ≠ control ≠ acoustic parity (2026-12-18)

CPU-only independent review. I did not write any of the PT nasal probe code.
No GPU job, no queue entry, no commit. Worker use was read-only except my own
scratch `/tmp/ptreview18/` on dgx2 (removed after readout, verified absent);
every worker Python run went through `$UPB_STAGE/cpu.sh` after
`cd ~/upb && . standalone/env.sh`. Deliverables: this report plus the audit
scripts used here (`audit2.py`, `audit3.py`, `check_overlap.py`, preserved in
this directory).

**Status before this review: PROVISIONAL** (`reviews/20261218_ptnasal/REPORT.md`
header, correctly self-declared). This report is the independent reading of the
actual code plus re-execution on the surviving artifacts. It does not by itself
make the chain AUTHORITATIVE: the coordinator must reconcile §5, as with the
cxreview precedent (`reviews/20261218_cxreview/REPORT.md`).

## Claim separation — the three claims are different claims

The instrument under review is a probe on **wav2vec2-xlsr-53 hidden states of
the audio** (real or generated), pooled at forced-aligned vowel positions
(`pt_hidden_export.py`). It is not a probe on PocketTTS/TTS-backbone hidden
states. That single fact decides most of the separation:

| # | Claim | What would establish it | Verdict |
|---|---|---|---|
| 1 | **Representation** (recogniser): wav2vec hidden states at the vowel position linearly decode nasalized-vs-oral on real speech, transportably | Speaker-disjoint calibration + fresh-speaker confirmatory + codec tier | **QUOTABLE for both cells** (ɐ̃, ũ), context-bound scope (§3). MEASURED |
| 2 | **Causal control**: manipulating "the probe direction" changes TTS synthesis | An intervention on the *generator* | **NOT TESTED — no evidence. REJECTED if claimed.** The probe direction lives in wav2vec space; there is no generator-side direction here to manipulate, and no manipulation of any kind was performed. §4 designs the single test that could upgrade this |
| 3 | **Acoustic realization**: the model actually produces nasalized acoustics in generations | Calibrated legs applied to *generated* audio | **ɐ̃: supported (MEASURED, eval-prompt population scope). ũ marking: supported; ũ joint: descriptive only** (§3.3, with my paired audit) |

Per-cell × leg verdicts (real-speech calibration, the quotable test):

| cell · leg | R1-internal (both directions) | R1→eval confirmatory | Codec tier | Verdict |
|---|---|---|---|---|
| ɐ̃ marking (probe) | min-AUC 0.989 / min-BA 0.963 | AUC 0.984 [0.971, 0.998], BA 0.963 | PASS (drop −0.001) | **QUOTABLE** incl. codec |
| ɐ̃ identity (posterior f5) | FAIL, all 9 features (best min-AUC 0.862) | AUC 0.943 [0.920, 0.964], BA 0.938 | PASS (drop 0.019, CI-low 0.901) | **QUOTABLE on eval-reader population only; REJECTED on R1 population** (transport instability, §3.2) |
| ũ marking (probe) | min-AUC 0.988 / min-BA 0.914 | AUC 0.985 [0.968, 0.999], BA 0.938 | PASS (drop +0.002) | **QUOTABLE** incl. codec (in-stratum caveat §3.1) |
| ũ identity (posterior f2) | FAIL | AUC 0.925 but FA 0.258 [0.207, 0.299] | FAIL (BA 0.807, FA 0.293) | **REJECTED on both populations** (MEASURED negative for the posterior family, not for ũ acoustics) |

**Blocking numeric defects: none found for the scoped claims above** (§5 lists
latent/low-severity items with file:line). The load-bearing adjudication is
scope, not arithmetic: the ɐ̃ **joint** cell is quotable only with its
population lock written into the claim (§3.2 recommends exact wording); ũ
joint remains INCONCLUSIVE.

## 1. Leakage audit

### 1.1 Speaker / file / token overlap — MEASURED disjoint

The R1 panel (196 files, 28 speakers) and eval panel (100 files, 14 speakers)
were compared directly on the worker (`check_overlap.py`): speaker intersection
∅, filename intersection 0, audio-path intersection 0. Token overlap is
therefore ∅ by construction (tokens are (filename, j)). This closes the check
the builders left to `diag_eval.json` (speakers only,
`reviews/20261218_ptnasal/diag_eval.json:3-7`) and matches the cxreview §6.4
standard. R1-internal speaker halves use the precedent hash rule
`sha256("identity-calib:"+speaker)%2` (`probe_fit.py:39-40`,
`feat_candidates.py:63-64`) — speaker-disjoint halves in both directions.

One scope correction to the builders' framing: the eval readers are the
**voice-prompt population for the generation arms** and were "held out of all
prior calibration (counts only)" (`REPORT.md:98-100`). The prior attempt's
scratch (`~/upb-runtime/readout-input-r0r5/night2/ptnasal/`, Dec 17) contains
`counts_r1eval.json` — segment *counts* over R1+eval, no scores — and no eval
extract. Counts cannot select a threshold or a probe config, so this is not
leakage into the frozen choices; it is noted for completeness.

### 1.2 Config freezing order — MEASURED on the worker (recorded artifacts)

Local-checkout mtimes are copy-back times and prove nothing (they even place
`probe_dev_r1.json` 13 s after the configs). The worker scratch timestamps are
authoritative for execution order (`/tmp/ptnasal18/`, dgx2, this review):

| artifact | worker mtime (CET) |
|---|---|
| `screen_r1.json` (posterior dev screen) | 03:23:23 |
| `probe_dev_r1.json` (probe dev screen) | 03:34:31 |
| `probe_config_frozen.json` + `feat_config_frozen.json` | **03:34:40** (= 02:34:40Z; report states 02:34:41Z — rounding, consistent) |
| `eval_hidden.jsonl` (first eval scores exist) | **03:38:50** |
| `confirmatory_eval.json` | 03:39:01 |

So: both dev screens complete → configs frozen → eval export → confirmatory
read. The mechanism is code-enforced where it matters: every script refuses to
overwrite its output (`probe_fit.py:110-112`, `confirmatory.py:150-152`,
`pt_hidden_export.py:83-86`, `codec_eval.py:57-59`), and `confirmatory.py`
stamps both config SHA-256s into its output (`:156-159`; hashes match the
frozen files byte-for-byte, verified). The frozen choices also **reproduce
exactly from the stated selection rules applied to the R1-only dev JSONs**
(this review, recomputed): ɐ̃ `win_L10_rel1.0` is the unique max-min-AUC
config with min-BA ≥ 0.85 (0.9894/0.9631); ũ `span_L18_rel1.0` likewise
(0.9883/0.9144, 17 of 60 configs eligible); posterior ɐ̃ f5 has the best
worst-direction BA (0.8628; f7 has marginally better min-AUC 0.8620 vs 0.8610 —
the stated rule is BA-first and f5 wins it); ũ f2/f3 tie exactly (they are the
same feature for ũ, §2.3).

Residual, stated plainly: an *unrecorded* eval scoring between panel creation
(03:24:34) and the freeze (03:34:40) leaving no artifact cannot be excluded by
timestamps alone. Against it: the selection rules reproduce the frozen choices
from R1-only data exactly, the a-priori primary config is reported regardless
of outcome (and fails for ũ — §3.1), and the outcome pattern (all 9 posterior
features pass ɐ̃ on eval, none passes ũ) is not a pattern a peek-and-pick
selection would produce. I class the freeze as MEASURED for all recorded
artifacts; the unrecorded-peek hypothesis is unfalsifiable here as in every
precedent chain, and is not treated as a defect.

### 1.3 Multiple comparisons / selection bias — contained, and partly self-defusing

- **Probe screen:** 60 configs/cell (2 poolings × 10 layers × 3 rel) × 2
  directions on R1. Winner's curse inflates the *dev* numbers (R1 min-AUCs are
  selection-biased upward); it does not bias the confirmatory eval read, which
  is a fresh-speaker test of the single frozen config. The honest dev claim is
  therefore "the frozen config's R1-internal numbers are optimistic; its eval
  numbers are not" — which is how the builders present them.
- **Posterior screen:** 9 features/cell. Effective distinct features for ũ are
  7 (f0≡f1, f2≡f3, f4≡f5 for ũ — verified in code `feat_candidates.py:86-95`
  and by direct evaluation). Selection bias cannot explain the eval results:
  for ɐ̃ *every* feature passes on eval including the unselected baseline f0
  (AUC 0.9438 [0.921, 0.966]); for ũ *none* passes (FA 0.256–0.459). The frozen
  choice is not load-bearing in either direction — the population effect (§3.2)
  is.
- **Primary config discipline:** `span/L12/rel0.1` is declared a-priori in
  `probe_fit.py:14-15` and reported beside the frozen choice everywhere
  (confirmatory, codec, gen-apply). Its ũ failure (AUC 0.962–0.985 yet recall
  0.741 real / 0.574 codec at the transported threshold) is a measured
  score-scale transport defect at rel=0.1 (§2.2), visible already in both R1
  dev directions (recall 0.357/0.333). Reporting it is exactly the
  anti-cherry-picking behaviour the cxreview §6.3 standard asks for.

### 1.4 Threshold derivation — BA-optimal, left-endpoint; stable where it matters

`best_threshold` (`feat_candidates.py:129-135`, identical port
`probe_fit.py:58-64`) maximises sensitivity+specificity (= 2·BA) over observed
fit-half values, keeping the **lowest** maximiser (strict `>`). This is the
cxreview F1 left-endpoint rule. Two qualifications, both measured here:

- On the **eval** population the frozen operating points are *not* weakly
  identified in effect (`audit3.py` + posterior sweep, this review): shifting
  the ɐ̃ f5 threshold by ±0.5 log-units moves eval BA within 0.936–0.938
  (recall 0.884–0.896, FA 0.012–0.022 — verdict never flips); shifting either
  frozen probe threshold by ±0.5 score-SDs keeps eval BA ≥ 0.906 (ũ) / ≥ 0.929
  (ɐ̃). This contrasts with the ç cell, where ±0.3 flipped 4 of 5 arms
  (cxreview §3.1). The reason is mundane: n_neg = 1,112 (ɐ̃) and strong
  separation, vs n=70 borderline tokens there.
- On **R1-internal** halves the thresholds do move (f5: −2.093 vs −1.831 across
  halves; ũ frozen probe: 0.04 vs 4.44 in dev score units) — but both
  directions still pass their report halves for the frozen probe configs.
  Thresholds are fitted on in-sample fit-half scores (LDA trained and scored on
  the same half in `probe_fit.py:139-143`; all-R1 in `confirmatory.py:198-201`)
  — optimistic placement, standard in this chain family, and precisely what
  the both-directions dev + fresh-speaker confirmatory design measures.

## 2. Code reading (line-by-line findings)

Reproduction first: I re-ran the pure tests on the dev machine — **5 passed**
(`reviews/20261218_ptnasal/test_pt_hidden.py`, this review). I re-ran
`confirmatory.py`, `codec_eval.py` and `gen_apply.py` (SEQSTEP3 arm) on dgx2
via `cpu.sh` against the surviving pools/extracts: outputs are **byte-identical**
to the committed JSONs (`CONFIRMATORY_IDENTICAL`, `CODEC_IDENTICAL`,
`GEN_SEQ3_IDENTICAL`). Worker script hashes are byte-identical to the local
checkout for all eight scripts + both configs (verified; matches the REPORT
appendix prefixes, incl. prior exporter `pt_nasal_export.py c4d5bf1b…`).

### 2.1 Exporter (`pt_hidden_export.py`) — timing sound; one latent counting defect; one wording overclaim

- **Label-blind timing holds.** Pair members share the plain-vowel recogniser
  token for Viterbi (`pt_nasal_export.py:147-157` via `to_ids_neutral`), any
  tilde segment times by its plain base (`:147-152`), true segment kept per
  token. Span pool = frames the neutral path assigns to phone j (`:253`);
  win pool = the ±6-frame midpoint-clamped window (`:224,255`). Neither pool's
  *frame selection* depends on the nasal/oral label. The posterior reading
  reproduces the prior validated extract token-for-token — I verified
  `r1_compare.json` on the worker: 3,856/3,856 `identical`, 0 diffs.
- **Wording overclaim (F-EXP-1, interpretation):** the docstring claims the win
  pool means "the probe cannot see the following coda phone beyond its
  midpoint" (`pt_hidden_export.py:17-19`). True of *which positions are
  pooled*; false of *what those positions encode* — wav2vec2 hidden states are
  contextual (self-attention over the utterance), so vowel-position vectors
  carry following-nasal-consonant information regardless of pooling. The
  builders' own context guard measures the residue (next-is-nasal-cons FA
  0.111 ɐ̃ / 0.145 ũ frozen vs 0.029/0.014 non-adjacent). The numeric claims
  survive in context-bound scope (§3.1); the sentence should not be quoted as
  acoustic isolation.
- **Latent counting defect (F-EXP-2, LOW):** a located token whose `window()`
  returned `None` would be emitted with `max_post=None` yet counted
  `tokens_read` (`pt_hidden_export.py:226-235`; inherited from the prior
  exporter — cxreview F7 analogue). It did not fire: posterior coverage is
  1.000 on eval/codec (confirmatory + codec JSONs) and `posterior_n_read ==
  n_pooled` on all 5 generation arms, so both legs' denominators coincide on
  every artifact here. Latent hazard only.
- Refuses to overwrite all four outputs (`:83-86`); fail-closed abstentions
  emitted unread (`:170-216`); pools stored float16 (`:260-265`) — precision
  loss is immaterial at these margins (a stricter build would store float32;
  not a defect at observed effect sizes ≈ 0.98 AUC).

### 2.2 LDA probe (`probe_fit.py`) — correct as stated; ũ is high-dim/low-n and rel-fragile

Standardised LDA: pooled fit-half mean/sd (`:70-74`), pooled within-class
covariance (`:78`), ridge `lam = rel·mean(diag(Sw))` (`:79`), solve
(`:80`), midpoint bias (`:81`). Implementation matches the docstring. The
measured fragility is in the *regime*, not the code: 1,024 dims vs 116 ũ
positives (all-R1 fit). At rel=0.01/0.1 the near-singular solve produces
explosive score scales (dev thresholds ≈ 400–900 for ũ rel0.01) and threshold
transport collapses (primary ũ recall 0.33–0.36 in R1 dev, 0.741 on eval,
0.574 codec — despite AUC ≥ 0.96 throughout: ranking transports, scale does
not). At rel=1.0 the frozen ũ config passes R1 both directions, eval real and
eval codec. **Any future ũ probe config at rel<1.0 should be treated as
presumptively broken**; the frozen rel=1.0 choice is the measured-good corner.
`load()` (`:97-100`) never asserts meta↔pool row alignment (the npz carries
`meta_idx`, unchecked) — **F-PROBE-1, LOW**: alignment holds by construction
(each meta row appends both pools together, `pt_hidden_export.py:238-256`), and
my byte-identical reruns confirm the surviving artifacts are aligned.

### 2.3 Posterior features (`feat_candidates.py`) — ports correct; ũ degeneracies noted

f0 reproduces the deployed one-vs-rest feature (unit test + exact R1-half
reproduction of the prior attempt: f0 fit0→rep1 AUC 0.8365, fit1→rep0 0.8726;
ũ 0.8379/0.8976 — matching `reviews/20261217_ptnasal/REPORT.md` exactly).
NO_EVIDENCE = −1e9 below the 0.001 floor (`:53,71-74`) matches precedent (no
absolute-posterior floor beyond the symbol floor — cxreview F2 construct caveat
applies in principle; here the fitted thresholds are also negative
(−2.09 ɐ̃ f5; −5.11 ũ f2), so "judged positive" again means "not strongly
contradicted". For ɐ̃ on eval this is benign (strong tokens dominate; sweep
§1.4). For ũ it is part of why the leg fails — but the failure is measured, not
hidden.) Length-variant segments (`ː`-suffixed) are stripped for class
assignment (`confirmatory.py:122`, `probe_fit.py:117`) — cxreview F6 analogue,
measured zero-loss here: class counts sum exactly to selected totals on every
panel (R1 573+2271+116+896 = 3,856; eval/gens 241+1112+54+403 = 1,810).

### 2.4 Bootstrap (`confirmatory.py:55-97`) — correct cluster bootstrap; threshold-fixed CIs

Verified by reading and by synthetic execution: speakers are resampled with
replacement (len(speakers) draws/replicate, `random.Random(12345)`,
:73-80), *all* of a drawn speaker's tokens enter with multiplicity — the
correct speaker-cluster scheme. Point estimates are the pooled-token values;
AUC is recomputed per replicate on the resampled pool (`:88`), so the AUC CI
is cluster-aware, not token-iid. Percentile indices for n=2000 are [50, 1949]
— the 2.5%/97.5% order statistics, no off-by-one of consequence. All legs
report 2,000/2,000 valid replicates. Thresholds are held fixed (no threshold
uncertainty in the CI) — stated in the code (`:6-7`) and report (§4.2), same
convention as precedents; §1.4's sweep covers the threshold-uncertainty hole
empirically for these populations. The quotable rule (`:100-105`) requires AUC
CI-lower ≥ 0.90 plus point BA/recall/FA gates — stricter than the prior
attempt's rule, nothing loosened. One asymmetry: BA/recall/FA gates are
point-only (their CIs are computed but ungated); with CIs this far from the
bounds on the passing legs (worst passing margin: ɐ̃ posterior recall CI
[0.846, 0.930] vs gate 0.80) the distinction does not change any verdict here.

### 2.5 Coverage denominators — meets the cxreview §6.4 contract on these artifacts

Posterior leg: `selected` increments before the read check, `read` after
(`confirmatory.py:126-130`); output carries both plus `read_fraction_of_selected`
(:177-179). Eval/codec: 241/241, 1112/1112, 54/54, 403/403 — 100%.
Probe leg: denominators are pooled tokens (`n_eval_tokens_pooled`, :221) with
no explicit selected-vs-pooled field — **F-COV-1, LOW** — but cross-leg
equality is checkable inside the same JSON (probe n_pos 241 == posterior
pos_selected 241, etc.), and exporter summaries record
selected == read == pooled == 1,810 on eval, codec and all 5 gen arms.
Generation application (`gen_apply.py`): probe/posterior/joint denominators
are reported separately (`n_pooled`/`n_scored`/`n_read`/`joint_n`, all equal
here: 241/1112/54/403 in every arm), so the cxreview F3 silent-shrink hazard
(`identity_calib.apply`) does not occur in this chain's artifacts. Worst-case
bounds coincide with read-denominator shares because unread = 0 (measured).

### 2.6 Codec tier (`codec_eval.py` + `codec_ceiling.py` step 1) — sound; two minor artefacts

Roundtrip receipt (committed `codec_roundtrip_receipt.json`): device **cpu**,
100/100 rows kept, 0 skipped, sr 24000, foundation `english24l`, per-row
source/dest SHA-256. The CPU path is evaluator-faithful: encode
`.float()` on device, decode with parameter dtype
(`codec_ceiling.py:587-592`); the `n_bins=0` loader deviation is stated in
that tool's docstring (:78-83) and the mimi-identity caveat is inherited,
unchanged. Thresholds/probes applied to codec audio are the R1-real fits,
unchanged (`codec_eval.py:75,102-104`) — the correct cross-regime design.
Two artefacts, neither affecting the frozen-leg verdicts:
- **F-CODEC-1 (LOW):** the codec PASS rule (`codec_eval.py:39-45`) requires
  AUC-drop ≤ 0.05 + point gates, but *not* AUC CI-lower ≥ 0.90 (weaker than
  the real-tier quotable rule). On these numbers every passing leg clears the
  stronger rule anyway (worst: ɐ̃ posterior codec CI [0.901, 0.947]).
- **F-CODEC-2 (LOW):** the descriptive f0-baseline leg's machine verdict is
  `codec_pass: false` because `real_auc` is left `None` by construction
  (`codec_eval.py:80-81`); the report's PASS* is hand-derived from
  `diag_eval.json`. I verified the hand arithmetic (0.9438 − 0.9231 = 0.021;
  BA 0.914/recall 0.880/FA 0.051 pass point gates) — correct, but the JSON and
  the report disagree on their face. Cosmetically unfortunate, substantively nil.

## 3. Claim adjudication per cell

### 3.1 Marking legs (claim 1, representation): QUOTABLE both cells, context-bound

Both frozen probes pass in **two independent transports**: R1-internal both
directions (ɐ̃ min-AUC 0.989/min-BA 0.963; ũ 0.988/0.914 — dev numbers
selection-optimistic per §1.3, but both-direction passage of the *frozen*
config is still evidence) and R1-all→eval (CIs clear 0.90 by ≥0.068), plus the
codec tier. The primary config also passes for ɐ̃ everywhere, corroborating
that the ɐ̃ marking signal is not a selection artefact.

Scope that must travel with the claim (cxreview §1.5 analogue): ũ positives
exist *only* before a nasal consonant (eval 54/54; R1 116/116), ɐ̃ positives
are nasal-adjacent on 570/573 R1 tokens. The probe therefore measures
"nasalized-vowel identity in its licensing contexts", with wav2vec context
included in the representation (§2.1 F-EXP-1). The context guard shows this is
not mere following-consonant detection: in the next-is-nasal-cons stratum on
eval, frozen-probe recall/FA give in-stratum BA 0.930 (ɐ̃: 0.971/0.111,
n=136/45) and 0.890 (ũ: 0.926/0.145, n=54/110) — both above the 0.85 gate.
But the ũ overall FA (0.050) dilutes the hard stratum (110 of 403 negatives)
with easy ones (293, FA 0.014); the honest ũ marking FA to quote alongside is
the in-stratum 0.145, uncomfortably near the 0.15 bound. Not blocking —
in-stratum BA clears — but any promotion wording quoting only the pooled
0.050 would be misleading. **MEASURED.**

### 3.2 Posterior identity legs and transport instability: ɐ̃ population-conditional; ũ rejected

The builders' caveat is real and I reproduce its full extent from the JSONs:
on R1-internal halves *every* posterior feature fails both directions for both
cells (best ɐ̃ min-AUC 0.862, best ũ 0.865 — screen_r1.json); on eval speakers
*every* ɐ̃ feature passes (AUC 0.943–0.946) and *no* ũ feature passes
(FA 0.256–0.459, diag_eval.json). This is a speaker-population × instrument
interaction, not a feature-selection effect (§1.3) and not a threshold effect
(AUC itself moves: R1-internal f0 AUC 0.837/0.873 vs eval 0.944).

Adjudication of the question the builders explicitly leave open (REPORT §4.1):
does the probe leg pass *both* populations while the posterior leg fails one?
**Yes — MEASURED.** Probe: R1-internal both directions ✓, R1→eval ✓, codec ✓
(both cells). Posterior: R1-internal ✗ (both cells, all features), R1→eval ✓
ɐ̃ only. The instability is specific to the recogniser-posterior reading, not
to nasalization information per se (the hidden states carry it transportably).

Consequence for the ɐ̃ joint cell: "quotable" is defensible **only** as a
population-locked claim. Recommended gate wording: *"ɐ̃ joint (marking ∧ f5
identity) is quotable on the eval-reader population incl. codec tier; it is
not established on the R1-reader population, where the posterior leg fails
for every candidate feature."* As an unscoped instrument claim it would be
INCONCLUSIVE pending a third population. The scoped version is the right one
for the generation application, because the generation arms are prompted by
eval-reader voices — the calibration population and the prompt population
coincide (§3.3). The *cause* of the R1/eval posterior gap (label conventions,
recording conditions, dialect mix per reader group) is **NOT verified** — no
per-group acoustic audit exists; I class all causal stories for it as
HYPOTHESIS. A third-population read (fit R1 → read a fresh reader set disjoint
from both) is the single experiment that would unlock unscoped quotability;
it needs no new code (confirmatory.py as-is) and ~4 min/100 files of export.

For ũ, the builders' §4.3 diagnosis stands and is strengthened by the eval
data: oral /u/ before a nasal consonant carries genuine decomposed-ũ posterior
mass (in-stratum posterior FA was 0.49 in the prior attempt; frozen f2 overall
FA 0.258 [0.207, 0.299] on eval, CI entirely above the 0.15 bound). This is a
label-definition vs recogniser-symbol mismatch in the only context where ũ
occurs — MEASURED negative for the posterior family (9 features × 2
populations), **not** evidence about ũ acoustics or about the probe leg. The
§4.3 hidden-state identity leg spec is the right next measurement; its cost
claims (≈12 min CPU export + ~1 dev-hour) are plausible from observed timings
but are the builders' estimates — HYPOTHESIS until run.

### 3.3 Acoustic realization in generations (claim 3): ɐ̃ supported; ũ marking yes, joint descriptive

The generation rates apply the frozen legs to *generated wav acoustics*
(wav2vec pass over TTS output, forced alignment on expected phones,
`gen_apply.py`). They therefore measure output acoustics through a recogniser
lens — they are not readings of TTS internals, and they inherit two stated
limits: (i) the generated-vs-real domain gap is unmeasured (codec tier =
roundtripped *real* speech; the builders state this, REPORT §4.2); (ii)
forced alignment cannot by itself detect deletion/substitution — mitigated
for ɐ̃ by the joint (posterior-identity) leg, absent for ũ.

My paired audit (`audit2.py`, this review; per-token joint flags, exact
McNemar, common tokens = all 241 ɐ̃ / 54 ũ positives read in both arms):

| pair (joint, positives) | discordants A-only/B-only | Δ (tokens) | McNemar p |
|---|---|---|---|
| ɐ̃ PTACQ-s11 − FS0 | 132 / 11 | +121 | 1.7e-27 |
| ɐ̃ PTACQ-s23 − FS0 | 139 / 11 | +128 | 2.3e-29 |
| ɐ̃ SEQSTEP3 − parent s23 | 24 / 31 | −7 | 0.42 (ns) |
| ɐ̃ ZS − FS0 | 54 / 13 | +41 | 4.5e-7 |
| ũ PTACQ-s11 − FS0 (descriptive leg) | 17 / 0 | +17 | 1.5e-5 |

Reading:
- **SEQSTEP3 ɐ̃ joint 0.772 (186/241) supports acoustic realization, not merely
  representation** — under the eval-population scope. Probe+ on its generations
  is 0.992 (marking realized in acoustics) and posterior+ is 0.772 with the
  joint equal to posterior (186/186 posterior-positives are probe-positive):
  the generations don't just carry nasalization colouring, they carry
  recogniser-identifiable ɐ̃ in the licensing contexts, at PTACQ-parent level
  (vs FS0 control 0.270). The paired audit shows this is not a threshold
  artefact: PTACQ-vs-FS0 discordants are 132:11.
- "SEQSTEP3 retains parent level" is **no-measurable-change, not certified
  equivalence**: −7 tokens net, p=0.42, discordants 24/31 — the cxreview §4
  pattern. At n=241 the paired CI (not computed by the builders; discordant
  count 55) cannot certify a ±0.02 retention bound. Quote as "no measurable
  change vs parent (McNemar p=0.42)", not "retention proven".
- Zero-shot ɐ̃ probe+ 0.954 with joint 0.440 is genuinely informative: the
  foundation already nasalizes acoustically at the vowel span; its deficit is
  recogniser-identity, and FS0 training made posterior identity *worse*
  (0.270 < ZS 0.440; paired joint ZS−FS0 p=4.5e-7). Mechanism (why FS0 training
  suppresses ɐ̃ posterior) is NOT verified — builders correctly leave it open.
- ũ generation joint rates (0.83–0.91) remain **descriptive only**: the
  identity leg they conjoin is rejected, so the joint number mixes a quotable
  marking leg with an unquotable posterior leg. The paired s11−FS0 signal
  (17/0) is real as a *descriptive* ON the frozen feature, but it cannot be
  promoted to an ũ-identity claim. ũ marking rates (ZS 0.796 → s11 0.926) are
  quotable-tier diagnostics per §3.1.

## 4. Causal control (claim 2): not tested — the single upgrading experiment (design only)

Nothing in this chain manipulates anything: the probe is read off wav2vec
hidden states of fixed audio. Two consequences. First, **no causal-control
claim of any form is supported** — in particular, "the model's nasal
representation" cannot refer to this probe (wrong model), and steering
PocketTTS "along the probe direction" is undefined (the direction lives in
1,024-dim wav2vec space). Second, the upgrade path must build the direction
*in generator space* and intervene there. The existing tooling for exactly
this is `experiments/prosody/activation_capture.py` +
`experiments/prosody/activation_patching.py` (note: prosody/, not r9/; it
reuses the r9 `intervene.py` quarantine/guard machinery). STATE.md records
prior patching sweeps on this stack (n=1 pair, then MP2+MP3 60/60 pair-cells),
so the path is exercised, though the patching runner's own docstring still
labels its GPU path smoke-validated — one-entry-first discipline applies.

**Design (single test): same-checkpoint activation patching on nasal/oral
minimal pairs, read out with the frozen calibrated legs.**

1. **Pairs.** From eval-manifest texts containing ɐ̃ (or ũ), build host/mod
   pairs differing in exactly one segment: host = oral twin text (ɐ), mod =
   nasal text (ɐ̃), everything else identical (same prompt audio). This
   satisfies `activation_capture.select_pairs` (equal token counts,
   `_pair_problems`; intervention-group or filename-suffix grouping). ~15
   pairs (precedent MP-multi-pair size). Text-side build: CPU, minutes.
2. **Capture.** One `activation_capture` run on the target checkpoint
   (e.g. SEQSTEP3-S23 PT or PTACQ-S11; the checkpoint whose generations §3.3
   scores) → donor npz per pair (30 generations: host+mod).
3. **Patch.** `activation_patching` spec, same checkpoint both sides:
   directions mod→host (creation) and host→mod (abolition); sites = three
   backbone layers spanning the previously observed Δ-effect band
   (STATE night-5: drift peaks L6–17; precedent used L0/L6/L18) — propose
   transformer.layers.6/12/18; α ∈ {0, 0.5, 1}. α=0 is the null control
   (must reproduce the unpatched run bit-for-bit per the tool's reading
   rules); add a self-patch sanity (donor=target condition is refused by
   spec validation — the α=0 null + reverse-direction pair covers the
   necessity/sufficiency logic). Patched generations leased to a
   non-standard schema by construction (quarantine/guard), so no patched
   output can leak into a standard readout.
4. **Readout (pre-registered gates).** Score patched wavs with the frozen
   legs (`pt_hidden_export` + probe/posterior at R1 thresholds — this chain,
   unchanged). Creation criterion: probe+ rate at the target vowel rises
   from host-α0 baseline toward the mod rate (primary endpoint: paired
   per-token flip count; McNemar vs α=0), with posterior-f5+ as secondary.
   Abolition: symmetric drop. Integrity guard (mandatory, from STATE's
   seam/shortening confound): recognition PER / cap-rate of patched audio
   within a pre-set bound of unpatched (e.g. ΔPER ≤ +0.02); items breaching
   it are reported as patch-artefact, not as null results. Cross-checkpoint
   patching is *not* in this design (seam confound; §26.1 discipline).
5. **Cost (estimate, HYPOTHESIS until the first entry is timed):** capture
   30 gens + patching ≈ 15 pairs × 3 layers × 2 α>0 × 2 directions = 180
   gens (+ α=0 controls 90, shared/one layer-set) ≈ 250–300 short
   generations on one GB10 — order **0.5–2 GPU-h** including queue overhead,
   by analogy with the completed MP2+MP3 sweep (60 pair-cells) in a shared
   night session; CPU export/scoring ≈ 4 min/100 files per patched set
   (observed §2.1 timings) → ~1–2 CPU-h. The binding one-entry-first rule
   applies: time one (pair, layer, α) entry, read its files, then size the
   sweep. **No GPU work is authorised by this design** — it is a
   preregistration draft for the coordinator.

What this buys that no probe can: if substituting a backbone layer's activations
from the nasal-condition trajectory into the oral-condition run flips the
*acoustics* (frozen-leg judged-positive) at that layer and not others, the
locus of nasalization control in the generator is localised causally for
this checkpoint/panel — the α-sweep + both-directions + null discipline is
what separates that from "activations differ" (capture alone) and from seam
artefacts. A null result at all sites would *not* prove the site carries
nothing (single donor trajectory; tool's own reading rule 4).

## 5. Defects list (file:line) — coordinator reconciliation items

**Blocking for the scoped quotable claims (§3 tables): none found.**
Byte-identical reruns, freeze order, disjointness, coverage 100%, bootstrap
and threshold behaviour all check out on the surviving artifacts.

Latent / low / wording (fix opportunistically in the next revision of this
chain; none changes a verdict above):

| id | severity | location | issue |
|---|---|---|---|
| F-EXP-1 | MEDIUM (interpretation) | `pt_hidden_export.py:17-19` | "cannot see the following coda beyond its midpoint" overclaims acoustic isolation for contextual wav2vec states; builders' strata show the residue. Reword; scope claims context-bound |
| F-EXP-2 | LOW (latent) | `pt_hidden_export.py:226-235` | `tokens_read` incremented even if `window()` is None (posterior unread but counted read; probe pool still emitted). Did not fire on any artifact here (coverage evidence §2.5) |
| F-PROBE-1 | LOW | `probe_fit.py:97-100` | `load()` never asserts meta↔pool alignment (`meta_idx` unchecked) |
| F-COV-1 | LOW | `confirmatory.py:218-222` | Probe leg reports pooled denominators only, no selected-vs-pooled coverage field (cross-leg equality checkable; summaries record it) |
| F-CODEC-1 | LOW | `codec_eval.py:39-45` | Codec PASS rule omits AUC CI-lower ≥0.90 (weaker than real-tier rule; all passing legs clear the stronger rule anyway) |
| F-CODEC-2 | LOW | `codec_eval.py:80-81` | f0-baseline machine verdict hardcodes `real_auc=None` → `codec_pass:false` contradicts report's (correct, hand-derived) PASS* |
| F-THR-1 | LOW (known class) | `feat_candidates.py:129-135`, `probe_fit.py:58-64` | Left-endpoint BA maximiser; weakly identified in the abstract (cxreview F1) — empirically stable on eval here (§1.4), unstable across R1 halves for ũ probe scale (rel<1.0, §2.2) |
| F-DIM-1 | LOW (regime warning) | `probe_fit.py:67-82` | 1,024-dim LDA on 116 ũ positives is viable only at rel=1.0; rel≤0.1 measured-broken for ũ. Document as a constraint on future configs |

Process note (not a code defect): chain remains **PROVISIONAL** until the
coordinator reconciles this list — same status transition as the cxreview
chain. No checkpoint promotion follows from this review.

## 6. NOT verified / limits of this review

- No listening; all quantities are recogniser-mediated constructs.
- I did not re-run the recogniser export passes, the codec roundtrip, or any
  generation — only the pure scoring stages (`confirmatory.py`,
  `codec_eval.py`, `gen_apply.py`) on surviving pools, plus new pure audits
  (`audit2.py` paired McNemar, `audit3.py` threshold sweeps) on the same
  pools. Byte-identity of reruns covers the scoring code; the export pass is
  covered by the builders' 3,856/3,856 cross-check (verified receipt) and by
  summary counters, not by my re-execution.
- Cause of the R1/eval posterior transport gap: NOT verified (no per-group
  acoustic audit). Third-population read proposed (§3.2), not run.
- Generated-vs-real domain gap for both legs: unmeasured (codec tier closes
  the codec condition on real speech only). Generation rates in §3.3 are
  quotable-tier *diagnostics* under the chain's precedent, pending that gap.
- Paired CIs for generation deltas: I report exact McNemar p-values and
  discordant counts; file/speaker-cluster CIs for the deltas were not
  computed (discordants are the binding quantity at these n; SEQSTEP3
  retention equivalence is explicitly NOT certified, §3.3).
- Gender/dialect strata: no fields in the pools; no claim across them —
  inherited from the builders, confirmed.
- `activation_patching` GPU path: read from source + STATE precedents; not
  executed in this review. §4 cost figures are estimates (HYPOTHESIS).
- Checkpoint/generation provenance beyond panel joins and summary counters
  was taken as produced (as in the source report); I verified denominators
  (241/1112/54/403 in every arm) from the committed JSONs.
- Eval/peek residual (§1.2): unrecorded-artifact hypotheses are unfalsifiable
  from timestamps; recorded-artifact order is MEASURED.

## Appendix — commands executed in this review

Dev machine (pure only):
```
python3 -m pytest -q reviews/20261218_ptnasal/test_pt_hidden.py   # 5 passed
sha256sum reviews/20261218_ptnasal/*.py reviews/20261218_ptnasal/*config_frozen.json
python3 -c "..."   # frozen-selection recomputation from probe_dev_r1.json/screen_r1.json;
                   # best_threshold/pct_ci/bootstrap synthetic checks; f2==f3 etc.
```

Worker dgx2 (`cd ~/upb && . standalone/env.sh`, `$UPB_STAGE/cpu.sh`, scratch
`/tmp/ptreview18/` created and removed by this review; builders' scratch
`/tmp/ptnasal18/` read-only):
```
$C /tmp/ptreview18/check_overlap.py        # speakers/filenames/audio disjoint MEASURED
stat /tmp/ptnasal18/{probe_config_frozen,feat_config_frozen,eval_hidden,probe_dev_r1,screen_r1}*
sha256sum /tmp/ptnasal18/*.py              # == local checkout, == REPORT appendix
$C /tmp/ptnasal18/confirmatory.py --out /tmp/ptreview18/confirmatory_rerun.json ...   # byte-identical
$C /tmp/ptnasal18/codec_eval.py     --out /tmp/ptreview18/codec_rerun.json ...        # byte-identical
$C /tmp/ptnasal18/gen_apply.py (seq3) --out /tmp/ptreview18/genapply_seq3_rerun.json # byte-identical
$C /tmp/ptreview18/audit2.py   # paired McNemar on gen joint flags + atilde f5 eval sweep
$C /tmp/ptreview18/audit3.py   # frozen-probe eval threshold sweeps (±0.5 SD)
rm -rf /tmp/ptreview18       # verified absent afterwards
```
Scratch scripts preserved locally as `reviews/20261218_ptreview/audit2.py`,
`audit3.py`, `check_overlap.py` (worker absolute paths inside are the receipt,
as in precedents). Nothing was written outside `/tmp/ptreview18/` on the
worker; no GPU seconds used.
