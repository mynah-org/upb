# Neon High consultation #3 — explicit phonetic-progress verification for UPB

Independent co-investigator review. Read-only: diagnose, prioritise,
propose falsifiers; do not grant GO. Classify claims MEASURED /
INFERENCE / HYPOTHESIS.

Context inlined after this prompt, in order:
1. S71B_READOUT_RECEIPT — EOS mechanism resolved against pure timer AND
   pure progressx-silence (RATE_SLOW exact content tracking;
   TRUNC_ONLY suppression). Part A trigger there is marked INVALID by
   corrigendum (see file 2).
2. MEASURER_RECOVERY excerpt (sec.3 design) + its sec.0 bottom line is
   summarised here: a state-encoding bug in UPB's sec.69-family
   consumers (expected extended-state indices 2j+1; STIT
   viterbi_states returns phone indices) invalidated the sec.69 CTC
   measurer, the sec.69b LDA probe features, the sec.69c sweep ranking,
   and the Part A completeness classifier. Bug fixed locally with
   regression test; CTC peakiness (1-frame labelled spans) and lv60
   PT-nasal vocab gaps remain as secondary causes. Full analysis:
   MEASURER_RECOVERY.md sec.0-2 (not inlined for size; excerpt sec.3
   carries the sec.69d design: bug-fix prerequisite, peak-window
   pooling, forward-backward posterior-weighted pooling, DSP arm).
3. NEUTTS_AUDIT — NeuTTS Mini 1 source audit: word timings are
   model-generated START/DUR/END/GAP event tokens under a hard Grammar
   FSM (done-counter over word units; EOS only when done == n_units;
   durations committed as tokens; 20 ms grid). Timings are intentions,
   never acoustically verified. Licence incompatible with adoption;
   ideas-only transfer.
4. DUPLEX excerpt sec.9 — Pocket Duplex imports for UPB (masked
   within-utterance scoring, K-surrender causality audits costing
   ~15 min CPU, complete-trace eval contract; no monotonic tracker
   exists there — falsified/not built) and UPB findings for Duplex.
5. PROGRESS_TRACKING_DESIGN — UPB families A-I evaluated (probes on
   activations, causal GRU head, monotonic DP tracker on target IPA,
   latent-space phone classifier, contrastive verifier, explicit
   training supervision, architectural separation, ASR distillation),
   with the content-vs-clock manipulation test as the universal control.
6. DATASET_TIMING_AUDIT — word timings exist upstream (omni_align
   words[] in historical train_ipa manifests) but current pool builders
   drop them; recovery by deterministic re-join.

Architecture facts (verified): Pocket-TTS/UPB = single causal prefix
stream (voice prompt + phonetic tokens + latents, KV cache); NO
cross-attention module. z_pre_eos per step; Mimi latents 32-dim @12.5fps.

Q1 (measurer recovery order). Bug-fix rerun of the sec.69c sweep (D1)
vs peak-window/forward-backward front-ends (sec.69d) vs blind human A/B
as measurer of record: what order, what gates before ANY generated-audio
scoring, and is a single fixed rerun enough to distinguish bug vs
peakiness vs representation? Should the K-surrender causality audit
(duplex W146) gate the bidirectional wav2vec2 front-end?

Q2 (progress mechanism choice). Three candidate routes to explicit
phonetic-progress verification:
 (i) NeuTTS-style native event tokens + FSM over UPB phonetic units
     (duration-as-token, hard grammar) — but Mini 1 never verifies the
     plan events acoustically;
 (ii) retrofit causal verifier (latent phone classifier + monotonic DP
     with evidence-gated advance + wrong-target controls) gating the
     existing EOS head on frozen checkpoints;
 (iii) diagnostic-first: attention-mass/activation probes that must
     pass the content-vs-clock manipulation battery (RATE_SLOW/TRUNC)
     before any mechanism is built.
Rank them by information-per-cost for UPB's actual failure mode
(free-run premature/late stops under TF-exact behaviour). What would
each route need to demonstrate to justify the next, and what is the
strongest argument that (i) solves a problem UPB does not have (TF
tracking already exact) while inheriting Mini 1's unverified-plan risk?

Q3 (leak-safe verifier). A tracker conditioned on the target IPA can
advance on plan rather than acoustics. Design the anti-leak controls
you would require (evidence margins, stall semantics, wrong-target and
scrambled-target batteries, deletion-insertion asymmetry checks) and
state the acceptance rule for "tracker says content complete".

Q4 (Track C connection). Can the internal content-plan variable be
isolated causally with Track C machinery (anchored steering at prefix
symbol positions, ablations)? Propose one discriminating experiment:
e.g. steer/ablate terminal-token or plan-position representations and
measure EOS-logit + progress-probe response under RATE_SLOW streams.
What result would localise the plan variable, and what would falsify
localisation (distributed plan)?

Q5 (training supervision). With words[]-derived fractional-progress
targets recoverable by re-join, assess the matched 3-arm design
(baseline / aux-progress-loss-only / aux + zero-init EOS gate) adapted
to prefix-attention or scalar head: is the aux loss likely to change
free-running behaviour given TF behaviour is already exact, or does it
only help under exposure-bias training (self-rollout)? What single
measurement decides whether to spend training budget here vs on
exposure-bias mitigation?

Q6 (roadmap critique). Our draft order: P0 measurer fixed reruns +
words[] coverage + attention-capture feasibility + listening pack;
P1 progress probe manipulation test + latent phone classifier +
tracker prototype; P2 retrofit guard on frozen checkpoint; P3 matched
training arms; P4 architectural separation. Attack this ordering:
what is over/under-weighted, what cheap experiment is missing, which
paper/mechanism (monotonic attention TTS, duration modelling,
CTC-based duration, causal ASR endpointing) should we read before
building? End with your ranked top-3 next experiments and any
OVERCLAIMED item in the inlined receipts.


===== FILE: reviews/20261222_neon_h1/S71B_READOUT_RECEIPT.md =====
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


===== FILE: reviews/20261223_mac_research/excerpt_measurer_3.md =====
## 3. §69d measurer design (preregistration-ready sketch; gates unchanged)

Design principle: fix the encoding bug first (it is not a "front-end
candidate", it is a correctness prerequisite), then discriminate
peakiness/pooling/representation/vocabulary on **real speech only** with the
§69c gates verbatim. No gate is lowered anywhere in this section.

### 3.1 Fixed front-end set (locked before any generated wav is scored)

All front-ends share: bug-fixed span extraction (`s == j` on the phone-index
path; `_path_score` rewritten to index `tg[s]`/`blank` explicitly), the same
speaker-disjoint split (speaker md5 %3, identical to §69c for comparability),
the same classifier (LDA, `solver="lsqr"`, `shrinkage="auto"`, 1024-d hidden
features as in §69b/69c), and the same health diagnostics (full `span_len`
distribution, blank fraction, per-position empty rate, per-pair nasal counts
per split).

- **F-A `peakwin` (primary candidate).** lv60 hidden layers {8, 12, 18}
  (18 included for the Large-60k phonetic-peak literature, §5; 8/12 retained
  for continuity). For phone `j`: peak frame `t* = argmax_t p(phone j | t)`
  restricted to the Viterbi neighbourhood (frames between the midpoints to
  neighbouring phones' peaks, blank runs included); feature = mean hidden
  over `[t*−2, t*+2]` (5 frames, 100 ms). Blank-excluded by construction
  (window forced around the phone peak, blanks inside the window are vowel
  acoustics, not silence). Variants ±1/±3 recorded as diagnostics only, not
  selectable (avoids window-size fishing).
- **F-B `fbweight`.** Same layers. Posterior-weighted pooling with CTC
  forward-backward occupancy `γ_t(j)` from STIT's existing
  `forward_backward` (MEASURED present in `ctc_tail.py`, with edit-score
  machinery and tests against direct forwards): feature =
  `Σ_t γ_t(j)·h_t / Σ_t γ_t(j)` over the vowel's support. This is the
  principled blank handling: blank-dominated frames get weight only insofar
  as the full forward-backward assigns them to phone `j`.
- **F-C `dsp`.** Direct acoustic nasalisation features over F-A peak windows
  (spans from F-A; no lv60 hidden states): per-vowel-segment means of
  (i) `A1−P0` in dB (A1 = harmonic amplitude at F1; P0 = amplitude of the
  low nasal peak ~250 Hz; smaller = more nasal), (ii) F1 bandwidth in Hz
  (wider = more nasal), (iii) spectral tilt / band-energy slope,
  (iv) low-band (0–500 Hz) energy share and nasal-murmur band (250–450 Hz)
  energy ratio, (v) vowel duration from the F-A window extent. STIT reuse:
  `stit.dsp_features.formant_tracks` already provides LPC F1..Fn + bandwidths
  (MEASURED present); framing/power-spectrum helpers exist there too. No
  existing A1−P0/nasalance measure was found in STIT (MEASURED by search:
  no `A1-P0`/nasalance code; only phoneme-inventory mentions of nasality) —
  A1−P0 extraction is new code (UPB-side first; candidate STIT addition
  later, owner decides). Classifier: LDA on standardised DSP vector (same
  gates). Literature effect sizes (oral→nasal): A1−P0 ≈ −4.2 dB (English
  coarticulatory) and −5.7 dB (French phonemic), F1 bandwidth and spectral
  tilt the other two large-effect correlates (Styler et al. 2017; Chen
  1995/1997 line — §5). PT values must be calibrated on PT real speech;
  do not import thresholds.
- **F-D `ipa-swap` (second wave, only if F-A…F-C fail calibration).** Replace
  the span recogniser with an IPA-phone CTC model whose inventory emits PT
  nasal vowels (XLSR-53 eSpeak-IPA fine-tunes publish ~392 IPA tokens;
  §5). Eligibility gate *before* any probe fit: STIT `phonetics.calibrate`
  `nasal_vowel` cell USABLE on real PT speech (recall ≥0.70, Youden J ≥0.50,
  marked ≥30; thresholds MEASURED from `phonetics.calibrate` defaults).
  Spans/peaks from that recogniser + F-A pooling on lv60 hidden (recogniser
  and feature extractor may differ; record both identities). This wave also
  resolves rank-3 coverage for §69 primary scoring, where host-seq alignment
  (oral host) already maps fine but real-speech nasal training segments need
  nasal tokens.

Selection rule (unchanged from §69c): a front-end locks iff held-out AUC
≥0.80 overall AND ≥0.70 per vowel pair (n≥30 held). Among locked candidates:
lowest layer first, `mean`-style pooling preferred at equal layer (retained
from §69c). If none locks: leg stays INCONCLUSIVE-measurer; human A/B (§4)
is the measurer of record. Front-end health aborts (pre-registered): if
after the encoding fix the per-position empty rate for `j < L/2` still
exceeds 5%, or median peak-window posterior mass is degenerate (single frame
carrying >95% of γ on >50% of segments), pooling assumptions are broken —
stop and diagnose rather than fit LDA (diagnostic abort, not a gate change).

### 3.2 Calibration protocol (real speech first; generated scoring once locked)

1. **Real PT pool.** Same pool/source as §69c (identical split seed) plus,
   only if nasal counts require it, additional real PT utterances from the
   same pool *selected blind to generated cells* under a pre-registered
   enrichment rule (e.g. "add utterances until each audited pair has ≥30
   held nasal+oral segments or the pool is exhausted; report achieved
   counts"). Enrichment adds data; it must not relax gates. Rationale:
   current held nasals ≈16 total (§2.1) make per-pair gates vacuous —
   a power defect, fixable with real data, not with lower thresholds.
2. **Per-pair reporting** for every base vowel with both classes (extending
   §69c's n≥30 rule: report n for *all* pairs, gate only where n≥30, and
   mark under-powered pairs explicitly — no silent omission).
3. **Anchor calibration** (identical to §69c): `G_ac = median[M(clean_mod) −
   M(clean_host)] > 0`, sign consistency ≥75% (≥6 scored pairs), synthetic
   anchor medians inside held-out real distribution (1.5×IQR extension).
4. **Anti-artifact controls** (identical targets): muffled clean_host
   (4 kHz brick-wall, as in `acoustic_probe69c.py`) median shift < 0.15·G_ac;
   random-vector steering cell < 0.15·G_ac (GPU generation; if not run,
   SUPPORTED degrades to descriptive — existing `decide69c` behaviour,
   retained); non-target oral-vowel |ΔM| median < 0.15·G_ac; dual alignment
   (host-seq primary, mod-seq reported).
5. **Decision** via existing `decide69c` unchanged: SUPPORTED-acoustic iff
   calibration + median ΔM(C1−C9) ≥ 0.25·G_ac with CI95>0 + sign ≥75% +
   ΔM(C1−C3)>0 CI95>0 + controls pass. NEGATIVE-acoustic iff CI95 upper
   < 0.20·G_ac. Otherwise INCONCLUSIVE. (`acoustic_leg.decide69c`,
   MEASURED; §69b's CI-contains-0-as-negative defect stays corrected.)
6. **§70 carry-over:** per the §70 amendment, cross-language use requires
   real 3rd-language (FR/PL) nasal-speech AUC ≥0.80 plus B-oral false-alarm
   calibration *before* scoring B generations. §69d front-end lock does not
   transfer across languages without that check (MEASURED requirement from
   `docs/SUPERVISED_TRACK.md` §70 amendment).

### 3.3 Estimated CPU cost (parametric; timings NOT-verified)

No wall-times are stored for the §69c sweep (MEASURED absence), and lv60
weights are not on this Mac, so absolute seconds cannot be computed here.
Cost model per front-end wave over `N` pool utterances:

- F-A: one lv60 forward per utterance (all layers read from the same pass,
  §69c already does this) + peak search. ≈ §69c cost ×1. Dominant term:
  `N × forward_time`. Time it on the worker with a 20-utterance probe in D0
  and extrapolate linearly before launching the full sweep (HYPOTHESIS:
  transformer forward is >90% of cost; window pooling is negligible numpy).
- F-B: F-A cost + one `forward_backward` per utterance for the *host/general*
  alignment (O(T·L) log-space numpy in STIT; T≈250 frames for 5 s, L≈30 →
  ~10⁴–10⁵ elementary ops/utterance). INFERENCE: +10–25% over F-A; verify in D0 timing probe.
- F-C: reuses F-A spans/peaks (no extra NN forward if run in the same pass);
  cost = LPC formant tracks + spectra over vowel windows only. Cheapest
  marginal cost; F1 tracking failures (NaN roots, STIT flags reliability)
  must be counted and reported, not dropped silently.
- Human A/B (§4): zero GPU/CPU beyond file inventory + level logging.

Budget note: all §69d waves are CPU (`cpu.sh` on workers per house rules);
the only GPU item remains the optional random-vector generation cell.
Do not launch full-pool runs until the D0 timing probe fixes `forward_time`.

### 3.4 Minimal discriminating experiment (real-speech only, stop rules)

- **D0 — deployment identity + bug liveness (minutes, worker CPU).**
  (a) `sha256sum` deployed `stit/ctc_tail.py` on each worker vs the
  `8b9631f` blob; same for the four consumer scripts vs this checkout.
  (b) Synthetic sustained-posterior probe (appendix code) through the
  *deployed* `segment_features`: `[]` for `j≥2` (L=5) confirms the live bug.
  (c) Dump deployed lv60 `vocab.json` nasal coverage (which PT nasal glyphs
  exist). (d) 20-utterance timing probe. **Stop/branch:** if (b) refutes the
  bug on workers, halt this recovery path and diff worker vs repo code —
  §2 ranks 2–6 still apply, rank 1 moves to "not present".
- **D1 — bug-fix-only sweep (the discrimination run).** Identical §69c
  config (layers {6,8,10,12,16,20}, mean pooling, same split) with only
  `s == j` fixed (+ `_path_score` indexing fix). Record: full `span_len`
  distribution, blank fraction, per-position empty rate, per-(pair×split)
  nasal/oral counts, AUCs. **Readout:** AUC ≥0.80 overall (+per-pair rule)
  → encoding bug was sufficient; proceed to §3.2 anchor calibration with the
  locked (§69c-rule) front-end. AUC in 0.60–0.80 with median span 1–2 →
  peakiness is the next bottleneck → D2. AUC ≈0.55 *with* healthy spans
  (median ≥4) → features/labels problem → D2 F-C/F-D prioritised.
- **D2 — pooling/DSP bake-off (only if D1 does not lock).** F-A vs F-B vs
  F-C on the identical split (§3.1). Same gates. If F-C alone locks, the
  measurer of record is DSP (recogniser-independent — acceptable: §69d
  promises a calibrated measurer, not a neural one).
- **Generated scoring** (anchors → controls → C9/C2/C1/C3 via `decide69c`)
  only after a lock. Part A re-run (fixed last-phone test `s == L−1`) is a
  separate CPU job on existing dumps; run it regardless of D1/D2 outcome
  because the §71b trigger record is currently invalid (§2.5) — but label
  its output as a correction, not a new hypothesis test.

## 4. Blind human A/B listening protocol for the 15 PT pairs

Candidate measurer of record if §69d fails to lock (per §69c preregistration).
This is a *separate* preregistration (receipt §69c: "separate
preregistration; execution needs human labelling"); the sketch below is
written to be lifted into it without changing decision numbers.

### 4.1 Material (existing DGX wavs only; no new generation)

Per pair (15 pairs; keys MEASURED from `acoustic_probe_out.json` records):
`clean_host`, `clean_mod` (Gate-0B anchors, cfg9101; sides `base` /
`replace_nasal`) and steered `C9`, `C2`, `C1`, `C3` (cfg9201, side `base`) —
6 wavs/pair, 90 total. Locate with the existing glob
`*{pair}__{side}__*.wav` (`find_wav`, `acoustic_leg.py:32-34`, MEASURED);
verify completeness by count (expect 90; any missing wav excludes its pair
from human scoring with the reason recorded — coverage rule §4.3 applies to
*scored* pairs). Steps before listening: SHA-256 manifest of all 90 files;
`stit.audio` level/clip report per file (flag clipping/near-silence; exclude
only by pre-registered integrity rule, report exclusions); **no loudness
normalisation that hides defects** (house listening-pack rule): present
files as generated, log levels; a level-matched second pass is allowed only
as a sensitivity analysis, never as the primary. Full utterances presented
(nasality is perceived in context; gating to the vowel would change the
task). Corpus recordings are never used as prompts here (not applicable —
all material is generated/anchor wavs already on the workers).

### 4.2 Blinding, randomisation, task

- Files renamed to hash IDs; the key (hash → pair × source) is held by the
  analyst and not shown to raters. Within each trial, left/right (A/B)
  order randomised per rater with recorded seeds; trial order randomised
  per rater; no rater hears the same pair's anchor and steered blocks in a
  revealing order (blocks separated, anchor block first for calibration
  integrity but labels blind).
- **Primary task** (per trial): "In which recording does the target vowel
  sound more nasal?" (forced choice A/B + 3-point confidence). Target vowel
  identified to the rater by orthographic word + position marker in the
  transcript shown *without* IPA nasal marks (showing `ã` vs `a` would
  unblind the expected direction).
- **Trial types:** (i) anchor calibration: `clean_mod` vs `clean_host`
  (15/pair-set); (ii) primary: `C1` vs `C9`; (iii) specificity: `C1` vs
  `C3`; (iv) artifact control: muffled `clean_host` (4 kHz LP, generated
  on the fly by the existing `lowpass4k`) vs `clean_host` (expect ≈chance);
  (v) catch: identical file vs itself under two hash IDs (expect ≈chance /
  "no difference" behaviour). Types (iv)–(v) are controls, not gates on
  raters — they gate the *measurer* (§4.3).
- **Raters:** PT-proficient listeners (native preferred). Minimum viable:
  **5 raters**, target **8–10** (power discussion §4.4). Screening rule
  pre-registered on anchors only: a rater whose anchor-block accuracy
  (clean_mod chosen over clean_host) is at chance (≤8/15) is excluded from
  primary scoring (reported, not silently dropped). The owner may rate as
  one rater with the conflict declared (owner labelling is the pending item
  in the receipt); owner-as-sole-rater is **not** acceptable (no
  independence, no agreement estimate). Headphones + quiet room attested;
  session ≤30 min with breaks (45–60 trials/rater ≈ 20–30 min at
  ~25 s/trial including replay limit of 2).

### 4.3 Scoring mapped onto the `decide69c` gates (same numbers, human units)

Unit of analysis = **pair** (n=15). Raters are replicates within pair;
rater-level pooling across pairs (pseudoreplication) is forbidden for gates.

Per contrast `X−Y` and pair `p`: `s_p = (n_X − n_Y)/n_raters ∈ [−1, 1]`
(preference margin; a "more nasal" choice for `X` scores +1). Bootstrap CI
over pairs (resample 15 pairs, 4000 replicates, as in `decide69c`).

- **Calibration (anchors rated blind):** `G_hum = median_p s_p(clean_mod −
  clean_host)`. Require `G_hum > 0`, sign consistency ≥75% of pairs
  (≥12/15 with `s_p > 0`), **and** catch-trial false-preference consistent
  with chance (exact binomial, two-sided p>0.05 on pooled catch trials —
  reported, gate is the pre-registered bound, not post-hoc). If calibration
  fails → INCONCLUSIVE-measurer (human), same as §69c semantics. Note: this
  replaces the automated IQR-overlap gate, which has no human analogue;
  anchor *discriminability by blind listeners* is the human calibration.
- **SUPPORTED-acoustic (human)** iff calibration passes AND
  `median_p s_p(C1−C9) ≥ 0.25·G_hum` with CI95>0 AND sign ≥75% (≥12/15,
  `s_p>0`) AND `median s_p(C1−C3) > 0` with CI95>0 AND muffled-control
  `median s_p(muffled−host) < 0.15·G_hum` (one-sided as written; muffled
  should not sound *more* nasal). Random-vector control: human analogue
  would need generated `C_rand` wavs (GPU cell); if not run, verdict caps
  at descriptive (identical degradation rule as `decide69c`).
- **NEGATIVE-acoustic (human)** iff calibration passes AND CI95 upper bound
  `< 0.20·G_hum` (equivalence bound; CI containing 0 alone is INCONCLUSIVE
  — the corrected §69c semantics, retained).
- **Coverage:** scored pairs <50% of 15 (i.e. ≤7) → INCONCLUSIVE-coverage.
  `C2` dose ordering reported descriptively (no gate), plus `C1−C2`,
  `C2−C9` margins for the record.
- Report per-pair margins, per-rater anchor accuracy, Fleiss' κ / pairwise
  agreement, and the full trial-level table (hash IDs + key) as the receipt.

### 4.4 Minimum counts and limits (honest power statement)

- Pairs are fixed at 15 (existing panel; generating more pairs is a new
  experiment, out of scope). With n=15, the ≥75% sign gate needs ≥12/15;
  under the null (p=0.5) P(≥12/15)≈0.018 — the gate is strict. Median-margin
  CI95 over 15 pairs is wide: only large effects (median margin ≳0.4–0.5 in
  preference units, rater-consistent) will clear SUPPORTED. Expect
  INCONCLUSIVE unless steering is perceptually strong. This is a property
  of the panel size, not a defect to be repaired by lowering gates.
- Raters: 5 is the floor for a median margin with any stability; 8–10
  recommended. More raters sharpen `s_p` (granularity 1/n_raters) but do not
  narrow the pair-level CI much beyond ~10 raters (pair heterogeneity
  dominates) — INFERENCE from the variance decomposition; state it in the
  preregistration rather than promising precision.
- **Limits:** (1) Perception integrates duration, voice quality and context,
  not only nasalisation — a `C1` win could ride vowel lengthening (nasal
  vowels *are* longer, §1.6) or prosody; the muffled control and anchor
  calibration bound but do not eliminate this confound. The claim supported
  is "sounds more nasal to blind PT listeners", not "velum lowered by X".
  (2) Single voice/prompt family per pair (anchors and cells share the
  Gate-0B/9201 setup) — no speaker generalisation. (3) Raters cannot be
  blind to the *existence* of a nasal/oral contrast (task wording reveals
  the dimension); they are blind to condition assignment. (4) Human
  calibration (anchor discriminability) conflates rater sensitivity with
  anchor quality — if anchors themselves are weak, `G_hum` shrinks and all
  relative gates shrink with it (same circularity guard as §70: anchors are
  *generated*, so human calibration validates the measurer against the
  generator's own clean endpoints; acceptable here because anchors are the
  unsteered endpoints of the same system, but state it).

## 5. Cross-language / front-end options from the literature

All web findings below are from search results consulted for this note
(no model/data downloads). URLs as returned by search.

**Frame-rate landscape (why 20 ms is not the bottleneck).**
Wav2vec2-family encoders (base/large, XLSR-53, XLS-R, MMS) all emit frames
every 20 ms via 320× (16 kHz) convolutional downsampling — e.g. "One frame
every 20 ms" for XLSR-53/MMS CTC models, stride 320 @16 kHz for
wav2vec2-base. No mainstream SSL backbone offers a finer phonetic grid;
switching SSL families (HuBERT, WavLM — also 20 ms) changes representations,
not resolution. Truly finer grids exist only outside SSL: MFA/Kaldi GMM-HMM
aligners run 10 ms frames with ≤25 ms boundary precision (TIMIT 72% of phone
boundaries within 25 ms) at the cost of a per-language dictionary/acoustic
model and a Kaldi environment on both workers (symmetric-deployment burden).
Phones run ~10–15/s; a 50 fps posteriorgram oversamples 3–5×. The binding
constraint is CTC *peakiness* (labelled frames 14–21% of timeline; spikes of
1–2 frames — torchaudio tutorial warning), not fps. Fixes at fixed fps, in
§69d order: peak-window pooling (F-A), forward-backward occupancy weighting
(F-B; STIT already implements `forward_backward` with junction-sum edit
scores verified against direct forwards), duration-constrained/segmental
decoding (HYPOTHESIS-level alternative if F-A/F-B fail; more new code than
F-B), and blank forward-fill rules as used by some CTC aligners (equivalent
to a window choice — must be pre-registered, not tuned).

**Which layers carry phonetics (lv60 = large, 24 layers).**
Layer-wise probing of wav2vec2-Large-60k finds phonetic information most
salient around layers 11 and 18/19 with a dip between (vs base-model peak
~6–7) — hence F-A layers {8,12,18} straddling the reported peaks. SUPERB
phone-recognition results correlate with mid-layer phonetic clustering.
INFERENCE: §69c's flat 0.52–0.58 across L6…L20 says nothing about layers
(it measured wrong-phone features, §2.1); D1 retests the full set cheaply
since one forward yields all layers.

**Phonetic posteriorgrams / IPA recognisers (the vocab fix).**
XLSR-53 fine-tuned for eSpeak-IPA phone recognition emits 392 IPA tokens
(incl. nasal vowels in the eSpeak inventory) at the same 20 ms grid —
exactly the inventory property lv60 lacks for PT (§1.5). Forced alignment
with such models via torchaudio `forced_align` + `merge_tokens` is the
standard recipe; note `merge_tokens` spans are again labelled-runs
(peaky), so the pooling fix (F-A/F-B) must be applied downstream regardless
of recogniser. Eligibility for any recogniser in UPB measurer roles should
be STIT's own calibration contract (`phonetics.calibrate`: per
(language, feature) USABLE iff recall ≥0.70 and J ≥0.50 on ≥30 real marked
tokens, else UNRELIABLE/NOT_MEASURED) — MEASURED present in STIT.
The rejected grapheme snapshot fails this by construction (no nasal-vowel
tokens to recall).

**Direct acoustic nasality measures (recogniser-free arm).**
`A1−P0` (Chen 1995/1997): A1 = amplitude of the harmonic peak at F1, P0 =
amplitude of the lowest nasal peak (~250 Hz, nasal formant); A1 falls and P0
rises with nasality, so smaller A1−P0 = more nasal. Styler et al. (2017,
English + French) found three large oral→nasal effects: A1−P0 (−4.16 dB
English coarticulatory, −5.73 dB French phonemic in pooled regressions),
F1 bandwidth (widens with nasal coupling losses), and spectral tilt. A
700–1800 Hz spectral zero and F1-bandwidth widening are further reported
correlates. Boundary conditions (HYPOTHESIS to verify in F-C calibration):
A1−P0 needs a reliable F1 estimate (harder for high vowels with low F1 near
P0); LPC formant tracking failure rates must be reported per vowel class;
PT-specific magnitudes (diphthongal nasal vowels with murmur phases, §1.6)
may differ from FR/EN values — hence calibration on real PT with the §69c
gates, no imported thresholds. STIT `dsp_features.formant_tracks` (LPC
roots → F1..Fn + bandwidths with reliability flags) covers (ii) today;
(i)/(iii)/(iv) need new numpy code over existing framing helpers.

**Cross-language transfer discipline.** §70 amendment (MEASURED): a measurer
locked on PT does not score language B until calibrated on real B-adjacent
nasal speech (FR/PL AUC ≥0.80) with B-oral false-alarm rates measured.
Literature supports the caution: A1−P0 effects differ phonemic vs
coarticulatory (FR −5.7 dB vs EN −4.2 dB), and SSL phonetic layers are
language-mixture dependent (XLSR/MMS multilingual vs lv60 English-centric —
lv60's PT behaviour is itself part of what D1 measures). Units-per-second
note: at 50 fps posteriorgrams, per-phone evidence pooling over ±2 frames
(100 ms) matches vowel-nucleus scale in all languages considered; boundary-
precision-critical uses (stop bursts, VOT) would want MFA/10 ms, vowel-
quality uses do not.

### References (web search, this session)

- Torchaudio CTC forced-alignment tutorial (peaky warning; `forced_align` /
  `merge_tokens` API): docs.pytorch.org/audio (forced alignment pages).
- CTC aligner labelled-coverage report ("CTC is peaky: labelled frames cover
  only 14–21 % of the timeline"): Hugging Face model card `Vatho/koelsch-wav2vec2-ipa`.
- Wav2vec2 frame grid (320×, 20 ms): multiple HF CTC model cards (XLSR-53
  eSpeak IPA 392 tokens; lv60 phone models; MMS aligners at 50 fps).
- Layer-wise wav2vec2 probing (Large-60k phonetic peaks ~L11, L18/19):
  arXiv:2107.04734 ("Layer-wise Analysis of a Self-Supervised Speech
  Representation Model").
- Nasality acoustics: Styler et al. 2017, JASA 142:2469 (A1−P0, F1 bandwidth,
  spectral tilt; FR/EN regressions); Chen 1995/1997 (A1−P0 definition, via
  ICPhS2015/JASA survey reports); Zellou et al. 2024 (A1−P0 usage).
- PT nasal-vowel duration: European Portuguese `V < VG = VN` (HAL halshs-02407151);
  São Tomé tautosyllabic nasalisation +48% duration; BP airflow/duration
  studies (Journal of Portuguese Linguistics 2021). Full texts not fetched;
  values used only at the order-of-magnitude level in §1.6.
- MFA precision (10 ms frames, ≤25 ms boundaries, TIMIT figures): MFA
  reviews/overviews via web search (EmergentMind topic page; speechdata.ai
  aligner comparison).



===== FILE: reviews/20261223_mac_research/NEUTTS_AUDIT.md =====
# NeuTTS Mini 1 — source audit (public sources only)

- **Subject:** `neuphonic/neutts-mini-1` (NeuTTS Mini 1), **not** NeuTTS-Air, NeuTTS-Nano or NeuTTS-2E.
- **Audited revision:** `neuphonic/neutts` @ `main` = `4041ce56190932e061ba9103e3175ddc9f29e868` (2026-12-22, "NeuTTS Open License v1.1 (#139)"), fetched 2026-12-23.
- **Method:** HF model-card page + individual raw source files fetched over HTTP (`raw.githubusercontent.com`, HF raw was access-gated) and read in full where load-bearing. No weights, no dataset, no clone of the large runtime tree, no local execution of NeuTTS code.
- **Labels:** `MEASURED-from-code` = read directly in the cited file at the audited revision. `INFERENCE` = conclusion drawn from measured code/docs, not directly stated. `NOT-VERIFIED` = listed in the closing list (mostly values inside the gated GGUF files).

## Sources actually read

| Source | URL / path in repo |
|---|---|
| HF model card | https://huggingface.co/neuphonic/neutts-mini-1 |
| Repo README, licence text, third-party notices | https://github.com/neuphonic/neutts/blob/main/README.md · `LICENSE` · `THIRD_PARTY_NOTICES.md` · `runtime/THIRD_PARTY_NOTICES.md` |
| Training doc (Air only, see Q6) | `TRAINING.md`, `examples/finetune.py` |
| Python Mini wrapper | `neutts/neutts_mini.py`, `neutts/__init__.py`, `tests/test_neutts_mini.py` (grep) |
| Python Air/Nano/2E wrapper (contrast only) | `neutts/neutts.py`, `neutts/phonemizers.py` |
| C API | `runtime/include/neutts.h`, `runtime/src/neutts.cpp` (normalise + synthesise entry points) |
| Engine glue | `runtime/src/engine/neutts_mini.{h,cpp}` (`make_request`, `word_texts`, `fill_result`, `Streamer`, `split_sentences`, `lead_cut`) |
| Backbone + flow head + event grammar | `runtime/src/runtime/models/minitts/minitts.{h,cpp}` (`Model`, `FlowHead`, `Grammar`, `parse_stream`, `Generator::run`, `Generator::text_attention`, `make_prompt`, `text_ids`) |
| Audio decoder | `runtime/src/runtime/models/minitts/minidec.{h,cpp}` (`Decoder`, `latent_in`, `transformer`, `seanet`) |
| Voice encoder + voice creation / alignment | `runtime/src/runtime/models/minitts/voice_encoder.cpp`, `voice_make.cpp` (`attention_spans`, `word_path`, `timing_stream`, `make_voice`) |
| Text front-ends (ja/zh) | `runtime/src/runtime/text/src/frontend/ja_frontend.cpp`, `zh_frontend.cpp`, `zh_g2p.cpp`; normaliser registry in `runtime/src/neutts.cpp:95-108` (`make_normaliser`) |

No paper or technical blog for Mini 1 was linked from the HF card or README that documents the architecture; the card links only the demo, the GitHub repo and PyPI. **NOT-VERIFIED:** any paper-level description (training data, losses, ablation) — none was found in the linked public sources.

---

## Q1. Architecture of Mini 1 specifically

**MEASURED-from-code / card:**

- **Separate product, separate runtime.** The public Python class is `NeuTTSMini` (`neutts/neutts_mini.py`), a thin `ctypes` wrapper over a custom C++ ggml runtime; it needs no PyTorch and no GPU. The older `NeuTTS` class in `neutts/neutts.py` (Air/Nano/2E) explicitly refuses Mini repos ("runs on its own runtime: use NeuTTSMini instead", `neutts.py:139-140`) and uses PyTorch/llama.cpp + NeuCodec + eSpeak phonemizer — none of that is Mini 1. `THIRD_PARTY_NOTICES.md` states the same split: "NeuTTS Mini 1 doesn't use it [eSpeak NG]".
- **Two GGUF files, custom architectures.** `general.architecture == "minitts"` (backbone, `minitts.cpp:Model::Model`) and `== "minidec"` (decoder, `minidec.cpp:Decoder::Decoder`); HF card lists `neutts-backbone-q8_0.gguf` (54.1 MB) + `neutts-decoder-q8_0.gguf` (24.5 MB), plus `neutts-voice-encoder-q8_0.gguf` (49.2 MB, cloning only) and optional CoreML `.mlmodelc` bundles. HF tag: `Architecture: minitts`.
- **Parameter count (card):** speech model "about 37M parameters", audio decoder "about 10.7M parameters"; HF sidebar "37M params". README table: Mini 1 "~37M" with the footnote "Parameters are for the speech model, without the part that turns its output into sound", and the performance note "Measured with an earlier 16M audio decoder; the released 10M decoder is smaller". **NOT-VERIFIED:** exact per-module counts — the GGUF `config.json`/headers are behind the HF gate (raw fetch returned "Access to model … is restricted"), so layer counts, widths and settings read from the GGUF at load time (`hp.*` / `settings.*` in `minitts.cpp:140-170`) could not be read here. Header defaults in `minitts.h` (`tok_vocab=4000, xdim=96, d=512, layers=9, heads=8, z_dim=128, max_frames_cap=375, steps=8, temp=0.4, text=1.0, voice=0.5`) are overwritten from the GGUF when present and must **not** be quoted as the released Mini 1 values.
- **Backbone:** a causal transformer operates over a mixed sequence (`Branch::append`, `Generator::run`): token embeddings (`emb.weight`, table size `table_size`) for text/event/language ids, a continuous projection `inp.weight` for frame vectors (`xdim`-dim), a learned `bos` vector, RoPE positions, and an output projection `zproj.weight` to a `z_dim` latent handed to the head. Blocks are executed via a *schedule* that may loop a slice of layers (`loop.a/b/n/use/mode/gate`, `minitts.cpp:190-215`) — whether the released GGUF enables looping is **NOT-VERIFIED** (loader supports both).
- **Two heads on the backbone state `z` (`FlowHead`, `minitts.cpp:1182-1300`):**
  1. *Event head:* one linear map `ev.weight` produces logits over the whole event vocabulary (`NE` classes, see Q3) for both the guided state `zg` and the conditional state `zc`.
  2. *Frame head (flow):* an MLP stack (`head_depth` blocks, AdaLN-style scale/shift from `cond(zg)+time_emb`) integrates a noise vector `eps * sqrt(temp)` over `settings.steps` Euler steps (`x += v/steps`) to produce one continuous frame vector per step. `time_emb` is a per-flow-step embedding built from `head.times.*` frequencies/MLP.
- **Guidance branches:** generation keeps up to three KV-cache branches — conditional `c_`, voice `v_`, text-only `t_` — whose latents are linearly combined in `guide()`: `zg = zt + text*(zc-zt) + voice*(zc-zv)` (scales from GGUF `settings.text/voice`). Branches are optional (`use_t = text != 1.0`, `use_v = voice != 0.0`). What each branch's prompt contains is in `Generator::run` (`head_c/head_v/head_t` construction); the exact branch semantics beyond "conditional / voice-conditioned / text-free" are **INFERENCE** from that construction.
- **Prompt / conditioning (MEASURED):** `make_prompt` (`minitts.cpp:452-485`) builds `prefix = {lang0+lang_index, timestamps}` (a language token + a timestamps token, both from the GGUF id layout), then text ids for **voice-transcript units followed by target units**, then a BOS element; the voice's own frame/event stream is appended in prefill (`stream_elems`). So conditioning = language id + "timestamps on" + (reference transcript text + its timed frame stream) + target text. Built-in voices ship as `.mtv` files (transcripts in `neutts/voices/voices.json`); cloned voices are created with the separate voice encoder (below).
- **Frame space:** backbone frames are continuous vectors of dim `xdim` (96 in the header default, GGUF value NOT-VERIFIED), related to a 512-dim latent `y` by learned linear maps `frames.down_t/up_t` (+ mean/scale, `Generator::x_of_y/y_of_x`, `output_y` applies an optional `post` rescale `post_a/post_b`). One frame = 0.08 s (`F = 0.08` in `minitts.h`), i.e. 12.5 fps.
- **Audio decoder (`Decoder`, `minidec.{h,cpp}`):** `latent_in` maps each 512-dim `y` through two linear projections (`latent.winv`, `latent.w_rvq`) + norm stats to the decoder input; a transformer stack (`tf.*` layers, windowed attention `minidec.window`, RoPE) runs over frames, then a SEANET-style convolutional upsampler (transposed-conv stages `st*.up` with Snake activations and dilated residual convs, `conv0/out.conv`) synthesises the waveform. `samples_per_frame`/`sample_rate` come from the GGUF (header defaults 1920 @ 24000 = exactly the 0.08 s frame). Streaming decode is chunked with cached conv/attention state (`Decoder::State`). **INFERENCE:** since no codebook lookup exists on this path, the released decoder consumes *continuous* latents, not discrete RVQ tokens — consistent with `THIRD_PARTY_NOTICES.md`: the decoder file "holds the two quantiser output projections of Qwen3-TTS's 12 Hz speech tokenizer, unchanged, and an inverse computed from them" (Apache-2.0 parts, see Q6).
- **Voice encoder (cloning only):** `voice_encoder.cpp` is a SEANET-style conv encoder + transformer (`voiceenc.*` GGUF) producing 512-dim frames `y` from PCM; per `THIRD_PARTY_NOTICES.md` it *is* Qwen3-TTS-Tokenizer-12Hz's encoder, quantised to 8-bit, wholly Apache-2.0. Voice creation then aligns the transcript to those frames (Q4) and stores `y` + the event stream in the `.mtv` file.
- **Output:** mono 24 kHz float PCM (HF card + `NeuTTSMini.sample_rate = 24000`).

**INFERENCE (summary):** Mini 1 = ~37M causal-transformer backbone emitting, frame-by-frame, (a) a continuous latent frame via a small flow head and (b) symbolic timing events via a linear event head, decoded by a ~10.7M continuous-latent vocoder derived from Qwen3-TTS's 12 Hz tokenizer decoder. It is a different design point from Air/Nano (discrete NeuCodec tokens + LLM), despite sharing the family name and the 24 kHz output.

---

## Q2. Phonetic representation fed to the model

**MEASURED-from-code:**

- **Input is plain orthographic text, not IPA/phonemes.** Public APIs take UTF-8 text + ISO language (`runtime/include/neutts.h`; `NeuTTSMini.infer(text, speaker, language)`). The C layer rejects SSML-style pronunciation markup outright: `normalise()` in `runtime/src/neutts.cpp:160-164` fails on `"<phoneme"` substrings with "typed pronunciations (<phoneme:...>) aren't supported: write the word as it sounds". eSpeak/IPA phonemization exists in this repo only in `phonemizers.py` for the Air/Nano PyTorch path.
- **Stage 1 — text normalisation (per language).** `make_normaliser` (`neutts.cpp:95-115`) selects a compiled normaliser for en (en-GB/en-US), fr, de, es, pt, ko, zh, ja, and a "light" registry normaliser for it. These write numbers, dates, times, prices and symbols out in words (HF card "Plain text in"); `neutts_normalise()` exposes the result for checking.
- **Stage 2 — word units.** `whitespace_units()` (`minitts.cpp:355-375`) splits the normalised text on Unicode whitespace; `quote_map()` first folds curly quotes to ASCII. Units are the atoms for word timings (Q3) and for the `text_unit` marker below. A unit with no letter/number codepoint is *nonspeech* (`is_nonspeech`, `minitts.cpp:377-383`).
- **Stage 3 — subword tokenisation.** `text_ids()` (`minitts.cpp:413-423`) encodes each unit with a SentencePiece **Unigram** tokenizer (`m.spm`, `neurun::UnigramTokenizer`, adapted from SentencePiece per `runtime/THIRD_PARTY_NOTICES.md`), offset by +1, and inserts the special `text_unit` id at each *word-group head* (`group_heads`: first unit, and first speech unit after leading nonspeech). Nonspeech units are thereby glued to the preceding speech word — this is both the model's word-boundary signal in the prompt and the grouping used to return word texts (`word_texts` in `engine.cpp:209-225`). Korean Hangul may be decomposed to Private-Use triples (`hangul_to_pua`) if the GGUF flag `hangul_pua` is set — **NOT-VERIFIED** for the released file.
- **Per-language reading conversion before tokenisation (the only "phonetic" layers):**
  - **Japanese:** OpenJTalk/MeCab frontend (`runtime/src/runtime/text/src/frontend/ja_frontend.cpp`): `njd_set_pronunciation` gives the reading, katakana is folded to hiragana (`Kata2Hira`), devoicing markers stripped; `JaFrontend::Units()` returns one kana unit per word — these units (not kanji orthography) are what the engine times and returns as word text. Open JTalk dictionary ships separately (107 MB, BSD-3).
  - **Chinese:** `zh::G2p` (`zh_frontend.cpp` → `zh_g2p.cpp`, a port of jieba segmentation + pypinyin) converts Han text to pinyin with tone numbers; docs state word text comes back as e.g. `wo3`.
  - **All other languages (en/fr/de/es/pt/it/ko):** after normalisation the model reads **spelled-out orthographic words** tokenised by the Unigram model. No G2P/IPA conversion exists in the Mini path for them.
- **The `n_ipa` curiosity (MEASURED, important not to over-read):** the GGUF loader reads an optional `ids.n_ipa` and checks the embedding-table layout `ev0 + NE + n_ipa == table` (`minitts.cpp:153-157`). In all inference code read, `n_ipa` is never used again — no IPA ids are ever constructed or fed. Whether the released backbone's table reserves rows for IPA symbols (e.g. an auxiliary training input) is **NOT-VERIFIED**; from public inference code, **IPA is not an input to Mini 1 at inference**.

**Verdict for Q2:** fed representation = normalised orthographic text (word-group-marked Unigram subwords), except zh→pinyin-with-tones and ja→hiragana readings. Word boundaries = whitespace units after normalisation, regrouped so punctuation-only units attach to the preceding word.

---

## Q3. Word timings: exactly how they are produced

**MEASURED-from-code.** This is the centre of the design: word timings are **model-generated symbolic events interleaved with the acoustic frames during generation** — not a post-hoc forced aligner over the output waveform, and not a separate duration-predictor network.

### The event stream

Compile-time constants (`runtime/src/runtime/models/minitts/minitts.h:26-27`):

```
FRAME = 0, EOS = 1, START0 = 2, END0 = 6, DUR0 = 10, STEPS = 4, DUR_MAX = 100, NE = DUR0+DUR_MAX+1 (=111)
F = 0.08 s (frame), RES = 0.02 s (sub-frame resolution)
```

- Event ids are classes of the linear event head, embedded at offset `hp.ev0` in the backbone table. In the stored stream, a frame is the sentinel `-1`; event tokens are `>= 0`.
- A word unit on the time axis = `time(frames, o) = frames*F + o*RES`, with sub-frame offset `o ∈ 0..3` (`START0+o` / `END0+o`) — so boundaries are quantised to a **20 ms grid**, 4× finer than the 80 ms frame.
- Per word the generated sequence is (order enforced, see Q4): `START(o)` → `DUR(d)` ("this word lasts d·20 ms", `d ≤ 100` → ≤ 2 s) → `FRAME`* until the stated end slot → `END(o')` at exactly `start + d*RES` → `DUR(g)` ("pause of g·20 ms before the next word"). After the last word: trailing `DUR(g)` → `EOS`.

### Who computes what, in code order

1. **Generation loop** — `Generator::run` (`minitts.cpp:2801-2895`): at each step, backbone state → event logits (`FlowHead::logits`) → `Grammar::allowed(nfr, al)` mask → `draw()` samples one allowed event (softmax over allowed classes; `draw()` in `minitts.cpp:1380-1402` uses an exponential proposal `q` from `NativeDraws::q`, `q = -log(1-U)`, and picks `argmax p/q` — a Gumbel-style sampler; **INFERENCE:** equivalent in intent to sampling from the masked softmax). If the drawn/forced class is `FRAME`, the flow head generates the frame vector (`FlowHead::flow`, seeded with `eps*sqrt(temp)`), which is appended to `res.x` and fed back into the backbone KV cache as `FRAME_IN`; event classes are fed back as their embeddings (`hp.ev0 + c`). The loop is strictly causal/autoregressive over this interleaved stream. A `Listener::step(res)` hook fires after every step.
2. **Decoding the timings from the stream** — `parse_stream(stream, units, violations)` (`minitts.cpp:1405-1450`): a pure function over the *symbolic* stream (no audio involved). It tracks `START→DUR→…→END→(gap DUR)` and reconstructs `units[i] = (start_s, end_s)`, then *validates* its own arithmetic: `viol` entries for "START without DUR", "DUR outside a START", "stated DUR differs from END", "START differs from stated pause", "trailing silence differs from stated pause", "unit left open". `Generator::run` ends with `parse_stream(res.stream, …)` and adds "unit count" if `units.size() != n_units`.
3. **Mapping units → words** — `fill_result` (`engine.cpp:226-243`): `word_texts(q.units)` (normalised-form texts, punctuation glued to the preceding word) zipped index-wise with `r.units`, shifted by the leading-silence cut (below). Stats expose `words_placed`, `words`, `violations`, `ended`.
4. **Streaming emission** — `Streamer::words/say` (`engine.cpp:364-382`), invoked from `Streamer::step` on every generation step: it re-parses the stream-so-far **only when a new `END` token has appeared**, and fires the word callback once per newly completed unit, in order, with times offset by previously emitted sentences. The C header documents the consequence: each word is reported "as soon as its timings are final … usually before the audio of the word's end" (`runtime/include/neutts.h`, `neutts_word_callback`) — the decoder lags the event stream by design. Python surfaces this as `infer_stream_with_words` yielding `(chunk, words-whose-times-became-known)` (`neutts/neutts_mini.py:_chunks/_Stream.run/on_word`).
5. **Leading-silence trim** — `lead_cut(trim, first_start, …)` (`engine.cpp:195-198`): if trim is on (engine default; `keep_leading_silence` option off), samples before the first unit's start are removed from the delivered audio and all returned times are shifted by `-cut_s` (Python additionally clamps starts at 0). `first_unit_start()` allows the streamer to compute this cut as soon as the first `START+DUR` pair exists, before the word has finished.

### Causal or offline?

- **Generation and timing emission: causal & streaming** (MEASURED): timings are emitted during synthesis, at the moment the `END` event is generated, potentially before that word's audio has been decoded. There is no lookahead over the whole utterance in the inference path (sentence-by-sentence mode in the engine is a separate runtime option, Q5).
- **`parse_stream` itself is a whole-stream pure decoder** — applied incrementally in streaming (re-run on the prefix) and once at the end in batch mode. It verifies symbolic self-consistency only.
- **Not a forced aligner on generated audio:** no code in the inference path aligns the *output waveform/frames* to the text to recover timings. The times are the model's stated intentions. Whether the audio actually realises those boundaries is **not checked anywhere in the code read** (no re-alignment of `res.x`/audio against text at inference). This distinction matters for Q7.
- **Separate offline aligner exists, but only for voice creation** (cloning/stock-voice authoring): `attention_spans()` + `word_probs()` + `word_path()` + `timing_stream()` in `voice_make.cpp` — see Q4. It aligns a *reference recording* to its transcript; it does not produce the timings returned for synthesised text.

**Precision:** 20 ms (RES) grid; word durations and gaps are integer counts of 20 ms implemented as a single `DUR` token each (max 100 → 2 s per word/gap token).

---

## Q4. Alignment / progress state, phoneme advancement, duration supervision

### Inference-time progress state — explicit, hard (MEASURED)

`struct Grammar` (`minitts.cpp:1304-1380`) is a finite-state machine carried through the whole generation:

```
enum Phase { FREE, STRESS, OPEN, GAP, PAUSE, TRAIL };
int n_units, done = 0;
```

- Transitions (`advance`): `START→STRESS` (record start time); in `STRESS` a `DUR` sets `end = start + d*RES` → `OPEN`; in `OPEN`, `END` (only allowed at/after the stated end; **forced** when the current frame slot exactly equals the stated end) closes the unit, `++done`, → `GAP`; in `GAP` a `DUR` sets `until = last_end + g*RES` → `PAUSE` (or `TRAIL` after the last unit); in `PAUSE`/`TRAIL`, `FRAME`s are emitted until the slot equals `until`, then `START`/`EOS` is **forced**.
- `allowed(frames, al)` returns either a *forced* event (`>= 0`, sampled classes bypassed) or a mask over the 111 event classes. Consequences, all runtime-enforced rather than hoped-for from training:
  - each speech unit gets exactly one `START/DUR/END`, in order; skips and repeats are impossible;
  - `EOS` is allowed only when `done == n_units` (in `FREE` after completion, or at the `TRAIL` slot) — the model cannot terminate early and cannot run past the last unit except by emitting the trailing gap;
  - `START` cannot precede the previous unit's end (or its stated gap end);
  - duration is *committed* at `DUR` time in `STRESS` and the subsequent `END` is pinned to it.
- `done` is therefore an explicit **unit-progress counter** (units = speech word-groups, Q2), and `n_units` is known exactly from the normalised text (`make_prompt` counts `!is_nonspeech` units). Post-hoc, `parse_stream` + stats (`words_placed vs words`, `violations`) verify the promise was kept.
- Optional runtime floor: if GGUF `settings.dur_floor` is set and we are in `STRESS` for unit 0, `DUR` classes `< dur_floor` are masked out (`Generator::run:2828`) — i.e. a minimum stated duration for the first word, enforced in code.

### Phoneme advancement?

**No.** There is no phoneme pointer anywhere in the Mini inference path. Advancement is over whitespace word units (`done` counts units). Subword tokens exist only in the prompt (prefill); during generation the backbone attends to the whole prompt via KV cache — there is no monotonic attention constraint tying individual frames to individual subwords at inference. The only monotonic-alignment machinery (attention + Viterbi) runs offline at voice-creation time over the *reference* recording (below). **INFERENCE:** Mini 1's "progress verification" is word-level and symbolic; phoneme-level verification is absent by construction.

### Duration supervision in training?

**NOT-VERIFIED** — there is no Mini 1 training code in the public repo (Q6), so no loss, label-construction or duration-supervision code could be read. What can be stated from inference-side code (**INFERENCE**, labelled as such):

- The target stream format (`START/DUR/END/GAP` on a 20 ms grid, `DUR ≤ 100`) must have been constructed for training recordings by *some* aligner, and the shipped voice-creation aligner (`voice_make.cpp`) is primed to produce exactly that format from (audio, transcript): `attention_spans()` extracts the backbone's own cross-attention (`Generator::text_attention(prefix={lang}, text=unit_ids(words), x=reference frames, heads={(3,4),(5,2)})` — attention-matrix rows for frame positions over text-token columns, averaged over the two heads), `word_probs()` sums attention per word and renormalises, `word_path()` runs a monotonic Viterbi (stay/move, with silence states at log-prob `log 0.02`) to get first/last frames per word, offsets `ATTN_START=0.122 / ATTN_END=0.099` convert frames to seconds, and `timing_stream()` quantises spans to the 20 ms grid and serialises them as `START/DUR/END/gap-DUR` events — refusing (fail-closed) if a word or pause exceeds 2 s (`> DUR_MAX`). It is *plausible* the same machinery labelled training data, but that is not documented in public sources.
- The `ids.n_ipa` table reservation (Q2) hints the training-time input may have included IPA ids that inference never uses; purpose **NOT-VERIFIED**.

### Reference-gap handling (voice prompt → first target word)

**MEASURED:** if GGUF `settings.ref_gap` is on and the voice stream is timed, prefill truncates the voice stream just after its first `END` event (`e`), the model *samples* a gap `DUR(g)` (`draw_gap`, `gap_plan`), and `g` gap frames (the constant `pause_stand_in` frame repeated, or generated frames) are inserted before the first target `START` (`Grammar` seeded in `PAUSE` with `until` from the plan). I.e. the pause between the end of the reference transcript and the first target word is model-chosen, in the same event currency as inter-word gaps — the reference's absolute timing does not leak into the target onset except through this sampled gap. (CoreML prefill pre-computes candidates for `g = 14..100`; this is an optimisation of the same mechanism, not a different semantic.)

---

## Q5. Silence/pause handling; termination (learned vs runtime)

### Learned / model-sampled (within grammar bounds)

- **Inter-word pauses:** the gap `DUR(g)` token sampled in `GAP` phase (1..100 × 20 ms per gap). The pause is realised as generated `FRAME`s (flow-head frames; in the ref-gap prefill case, the constant `pause_stand_in` frame) until the `PAUSE` slot forces the next `START`. Pause *length choice* is the model's; punctuation-driven prosody has no explicit rule in the inference code read — any effect of commas/periods is whatever the model learned from the text prompt (INFERENCE).
- **Leading silence:** before the first `START`, `FREE` phase allows `FRAME`s (and offset `START`s at `>= last_end`), so onset delay is model-chosen; with a timed voice under `ref_gap`, it is the sampled ref gap (Q4). Delivered audio then *trims* it by default (runtime, below).
- **Trailing silence:** `DUR(g)` after the last `END` (→ `TRAIL`), then `EOS` forced at the stated slot. The `parse_stream` check "trailing silence differs from stated pause" confirms trailing frames are part of the stated plan.
- **In-word silence** (stop closures etc.): frames inside `START..END` are ordinary generated frames; no special silence event exists.

### Runtime guards in code (not learned)

| Guard | Where | Effect |
|---|---|---|
| Grammar mask + forced slots (`Grammar::allowed/advance`) | `minitts.cpp:1319-1379` | Legal event order, `END` pinned to stated `DUR`, `START` pinned to stated gap end, `EOS` only after `done == n_units`. The model *chooses* DUR values and frame contents; it cannot choose an illegal sequence. |
| `dur_floor` mask (optional, GGUF) | `minitts.cpp:2828` | First word's stated duration has a runtime minimum. |
| Per-request frame cap `max_frames` | `minitts.cpp:438-450` (`frame_limit`: `min(ceil(3 * r50[lang] * qwen_tokens) + 50, max_frames_cap)`; `r50` = per-language typical frames/token from GGUF) | Hard stop: generation sets `alive=false` when `nfr >= mf` or `stream.size() > 4*mf` (`minitts.cpp:2849,2858`); `res.eos` stays false → surfaced as **cut_short** (`neutts_audio_cut_short`, `runtime/src/neutts.cpp:494-497`; Python `_CUT_SHORT` warning "stopped at the 30 s limit"). |
| Pre-refusal of over-long text | `engine.cpp:make_request:185-192` | If `typical_frames > 1.5 * cap`, the call throws "text is too long … split it" *before* generating. Docs summarise both guards as "one call speaks at most 30 s" (HF card, `runtime/README.md:106`, tests assert `<= 30 s` audio + warning, `tests/test_neutts_mini.py:345-347`). The 30 s figure is consistent with header-default `max_frames_cap=375 × 0.08 s`, but the GGUF value is **NOT-VERIFIED**. |
| Leading-silence trim (`lead_cut`) | `engine.cpp:195-198` | Default-on in the engine (`keep_leading_silence=0` default, `engine.cpp:811,839`); not exposed in the Python `neutts_options`. Word times are shifted accordingly. |
| Sentence splitting (engine option) | `engine.cpp:619-650` (`split_sentences` on `. ! ? … 。！？` + closers), `stream_sentences` concatenates per-sentence audio/times with offsets | Only when stream option `sentences > 0`; each sentence is a separate `Grammar` run (its own `EOS`), times re-based by accumulated duration. |
| Callback stop | audio callback returning 0 (`neutts.h`) | Caller-driven early stop; `cut_short` explicitly returns 0 in that case. |

### Termination verdict

**MEASURED:** termination is a *model-sampled `EOS` event token (id 1) inside a grammar that only permits it after every unit is complete* — neither pure learned behaviour (a free-running model could emit EOS any time; here the mask forbids it) nor a pure runtime length cut (the normal path ends because the model, having placed all words and the trailing gap, samples/forces `EOS` at the `TRAIL` slot; the frame cap is a backstop that fires only on pathological overrun and is *labelled* as such via `ended=0`/`cut_short`). Attention-based termination plays no role. Practically: **runaway/repetition past the text end is structurally impossible in the normal path; truncation mid-text is possible only via the frame cap, and is detectable by the caller** (`stats.ended`, `words_placed < words`, `violations`).

---

## Q6. Training code, supervision, licence; implications vs Pocket-TTS (Apache-2.0)

### Training code availability (MEASURED)

- The repo's `TRAINING.md` and `examples/finetune.py` are **for NeuTTS-Air only**: LLaSA-style finetuning of a Qwen2.5-0.5B backbone on NeuCodec-encoded Emilia-YODAS with eSpeak phonemizer (`phonemizer`/`EspeakBackend`, `finetune.py` imports + `preprocess_sample` phonemization). Air's `TRAINING.md` even ships the speech-token tag list (`<|SPEECH_GENERATION_START|>`, `<|speech_idx|>`, …). **None of this describes Mini 1**, whose GGUF architectures (`minitts`/`minidec`/`voiceenc`) appear nowhere in the training/finetune scripts.
- A tree search over the audited revision found no other training, dataset-preparation or loss code for Mini 1 (only `TRAINING.md`, `examples/finetune.py`, `examples/finetune_config.yaml`). Mini 1 ships: complete *inference* runtime (C++ ggml + Python/Swift/Android/C wrappers + tests), gated weights, and the voice-creation aligner.
- **Supervision signals for Mini 1: NOT-VERIFIED** (no training code to read). From inference formats only (INFERENCE): continuous 512-dim Qwen-tokenizer latents (down-projected to frame space), event streams derived by attention alignment (Q4), and (reference audio, transcript) pairs for voice prompts. Data, mixture, optimisation and any duration/IPA auxiliary losses are not in the public sources read.

### Licence (MEASURED from texts)

- **Repo `LICENSE` = NeuTTS Open License v1.1** (last updated 22 Dec 2026; audited commit is precisely the licence-change commit); the same text is `runtime/LICENSE`. README licence section: "The code, NeuTTS Mini 1 and NeuTTS-Nano are under the NeuTTS Open License 1.1. NeuTTS-Air and NeuTTS-2E are under Apache 2.0."
- Key terms (read in full): free research use; **commercial use is licensed only while the using entity's annual revenue is below the $1,000,000 "Threshold"** (§5; qualified non-profits exempt for non-commercial/research use) — and §5(a) extends that condition to "the Work, Derivative Works, or **Outputs**". Attribution/notice-preservation and changed-file marking on redistribution (§4); patent licence terminates if you sue over the Work (§3); no trademark rights (§7); AS-IS (§8); automatic termination + deletion duty on breach (§11).
- **Weights are HF-gated** (`neuphonic/neutts-mini-1`: "You need to agree to share your Hugging Face information to access this model"; raw `config.json` fetch returned an access-restricted message). Model-card licence summary: NeuTTS Open License 1.1 for the model; **voice encoder wholly Apache-2.0**; **Japanese dictionary BSD-3-Clause** (Open JTalk/NAIST/UniDic).
- **Component licences inside the model files** (`THIRD_PARTY_NOTICES.md`, HF card): parts of Qwen3-TTS (Apache-2.0) — voice encoder = Qwen3-TTS-Tokenizer-12Hz encoder; decoder = its two quantiser output projections + a computed inverse; backbone = Qwen3-TTS text tokenizer (vocab/merges) retained *only to count tokens for the length limit*. Stock voices: FLEURS (CC-BY-4.0, 20 voices) + Mozilla Common Voice (CC0-1.0, `amelia`/`oscar`). Runtime third-party code: ggml/llamafile/llama.cpp-unicode/BPE (MIT), SentencePiece-derived unigram (Apache-2.0), ICU (Unicode License v3), jieba/pypinyin ports (MIT), Open JTalk/MeCab (BSD-3) — `runtime/THIRD_PARTY_NOTICES.md`. (This is a summary of texts read, not legal advice.)

### Compatibility vs an Apache-2.0 ecosystem (INFERENCE, not a legal opinion)

- Pocket-TTS/UPB's stated ecosystem assumption (per task brief: Apache-2.0) permits unrestricted commercial use and redistribution under Apache terms. NeuTTS Open License 1.1 is **not** Apache-2.0: above the $1M-revenue threshold there is simply no licence for commercial use of the Work, derivatives, or outputs; and even below it, §4 notice duties and the HF gate travel with the artefacts.
- Consequences of adoption, by route:
  - **Adopting weights or copying runtime code** into a Pocket-TTS-lineage model/release would import NeuTTS-1.1 conditions into that artefact (and, per §5(a), taint commercial *outputs* above the threshold) — incompatible with a clean Apache-2.0 redistribution and with UPB's reproducibility/freedom-to-redistribute posture; the gated download also blocks byte-identical public reconstruction. The Apache-2.0 *components* (Qwen encoder etc.) do not relicense the whole.
  - **Ideas-only transfer** — reimplementing a *mechanism* (event-stream timings, grammar-constrained decoding, attention aligner) in UPB's own code, trained on UPB's own data — does not copy the licensed Work (code text, tables, weights). That is the route Q7 assumes. Boundary caution (INFERENCE): wholesale copying of code, constant tables (`pause_stand_in` frame, `ATTN_*` offsets tuned to this backbone) or the aligner's tuned heads crosses from idea into derivative code and should be treated as adoption, with the licence consequences above; get a licence review before any code-level reuse.

---

## Q7. Transferable ideas for UPB / Pocket-TTS (explicit phonetic progress verification)

All items below are mechanism transfers (own code, own weights, own data), independent of adopting NeuTTS artefacts. Evidence = the code paths cited in Q3–Q5. Per UPB's evidence rules these are *design inputs*, MEASURED-from-code as descriptions of Mini 1, INFERENCE as claims about Pocket-TTS benefit until measured there.

1. **Interleave symbolic progress events with acoustic frames, generated by the same backbone.** Mini 1's event head emits `START/DUR/END/GAP` tokens in the same autoregressive stream as frames (Q3). For Pocket-TTS's flow-matching backbone the analogue is cheap: one linear head on the backbone state predicting an event class per frame step (and a flow head for the frame itself) — exactly Mini 1's `FlowHead::logits` + `FlowHead::flow` split. Timings then exist *by construction*, causally, with no separate duration model and no post-hoc aligner.
2. **Duration-as-token on a sub-frame grid.** `DUR(d)` commits a word's duration (20 ms units, ≤2 s) *before* its frames are generated; `START/END` offsets (`STEPS=4`) give 20 ms boundary resolution inside 80 ms frames. Transfer: UPB word timings at 4× frame resolution without extra frames; the committed `DUR` also gives an immediate sanity signal (stated duration vs realised frames) at generation time.
3. **Grammar-constrained decoding as a progress verifier (the core transferable idea).** `Grammar::allowed/advance` with an explicit `done` counter over known `n_units` makes skip/repeat/early-EOS *unrepresentable*, and `parse_stream` + stats (`words_placed/words`, `violations`, `ended`, `cut_short`) turn "did it say everything, in order?" into a checkable runtime invariant instead of a post-hoc ASR judgement. For UPB this maps directly onto explicit phonetic progress verification: replace word units with IPA/phoneme-group units (UPB's representation), keep the same FSM shape (per-unit `START/DUR/END`, gap `DUR`, terminal `EOS` only at `done == n_units`), and gate promotion/readouts on the emitted violation stats. Note Mini 1's pointer is word-level only (Q4) — UPB's phoneme-level pointer would be strictly stronger, and the FSM design accommodates it unchanged.
4. **Streaming progress emission before acoustic completion.** `Streamer::step/say` fires a word's timing the moment its `END` event exists, ahead of the decoder. UPB duplex/caption paths can surface phonetic progress causally during generation rather than after utterance end — and, importantly, a *missing* expected `END` within the stated `DUR` is detectable online (the FSM forces `END` at the stated slot, so realisation failure shows up as frame content, not timing drift — see caveat 8).
5. **Self-alignment from the model's own attention for labels and enrolment.** `voice_make.cpp` builds training/enrolment timings with `text_attention` (specific heads), per-word attention pooling, monotonic Viterbi with silence states, and fail-closed refusals (word/pause > 2 s, too many words) plus graded warnings (`VOICE_TIMING` etc.). UPB can produce Pocket-TTS duration/event labels from Pocket's own cross-attention the same way — no external forced aligner dependency, and alignment quality is measurable (spans that hit refusals/warnings are excluded or flagged rather than silently labelled).
6. **Reference-gap normalisation.** Truncating the enrolment stream at its first `END` and *sampling* the gap to the first target unit (Q4) prevents enrolment timing from leaking into target onset. Relevant if UPB enrolment prompts ever condition generation onset.
7. **Honest length governance.** Frame cap derived from text length (`r50` median frames/token ×3 + margin, capped), pre-refusal at 1.5×cap, and a caller-visible `cut_short`/`ended=0` flag instead of silent truncation (Q5). UPB analogue: derive caps from measured frames-per-unit on its own panels, refuse hopeless requests early, and never let a truncated render masquerade as a complete one in readouts.
8. **Caveat / required UPB addition (MEASURED gap in Mini 1):** Mini 1 never verifies that the generated *audio* realises the stated timings — `parse_stream` checks symbolic arithmetic only (Q3). Its word times are intentions, and the FSM pins `END/START` events to the plan regardless of what the frames contain. For UPB, closing the loop means acoustically verifying progress (e.g. re-running the item-5 attention extraction over generated frames, or STIT/ASR checks) against the event plan — that verification layer is UPB's contribution, not something to copy from Mini 1.

**Non-transferable / do-not-copy list:** gated weights and GGUF tables; the Qwen3-TTS-derived decoder/encoder artefacts; `pause_stand_in`/tuned aligner constants as literal code; orthographic-word units as UPB's progress currency (UPB needs phonetic units); Air/Nano eSpeak-NeuCodec machinery (different model family, GPL-adjacent eSpeak path noted in `THIRD_PARTY_NOTICES.md`).

---

## NOT-VERIFIED list

1. Exact GGUF hyperparameters of the released Mini 1 (layers, widths, vocab/table sizes, `settings.steps/temp/text/voice/dur_floor/event_temp/ref_gap/r50/max_frames_cap`, `hangul_pua`, `ids.n_ipa`, loop schedule on/off, `samples_per_frame`): files are HF-gated; header defaults exist but are explicitly overwritten at load. Only architecture *shape* and compile-time constants are verified.
2. Whether `ids.n_ipa > 0` in the released backbone, and what role IPA ids (if any) played in training.
3. Mini 1 training code, data, losses, and duration/event supervision construction; whether `voice_make.cpp`'s aligner is the same one used to label training data.
4. Exact branch semantics of the `c_/v_/t_` guidance branches beyond the `guide()` combination formula.
5. Whether the stated word timings match the realised audio boundaries (no acoustic verification exists in code; no listening/measurement was performed — and none was permitted by the task constraints).
6. Any paper/blog specification of Mini 1 (none linked from card/README).
7. Legal compatibility conclusions in Q6 (summaries of licence texts read; INFERENCE, not legal advice).
8. HF leaderboard/performance claims on the card (quoted as card statements, not reproduced).

## Method note

Files were fetched read-only from `raw.githubusercontent.com/neuphonic/neutts/main` (pinned above) and the HF card page; `config.json` and HF raw README were access-gated and are recorded as NOT-VERIFIED rather than guessed. No model/dataset download, no repo clone, no execution. This audit file is the only file written.




===== FILE: reviews/20261223_mac_research/excerpt_duplex_9.md =====
## 9a. Concrete UPB-usable results from pocket-duplex (with maturity)

**Measurer candidates**

1. **Masked within-utterance scoring for boundary/progress probes**
   (W214b method): mask dead tails (`t < last_nonfinal_word_end`),
   primary read = mean within-utt AUROC, pooled-masked secondary, rem-X
   with multiplicity, mandatory duration-prior + scalar controls.
   Directly reusable for UPB §69c/§71b-Part-A-style decompositions and
   would have caught the lv60 "complete 0/23" collapse mode earlier.
   Maturity: **MEASURED-prototype** (12 utts in PD; method is label-side,
   portable as-is).
2. **Causality audits for any embedding measurer:** prefix-truncation
   cosine (W114) + latency-matched K-surrender probes (W146:
   PER@K=0/8/16 frames). UPB's lv60 L12 front-end is bidirectional;
   §69c's lowest-layer rule does not price right-context bleed. Run the
   K-surrender audit before trusting any segment-mean LDA score.
   Maturity: **MEASURED-mature as a gate** (caught W110/W137 twice).
3. **Causal boundary GRU protocol** (W100/W103/W122): train on pool test
   frames, report MAE in ticks *and* base rate *and* duration-prior MAE;
   causal latents phone MAE .55 ticks is the honest streaming reference
   (offline .33 is leakage). Maturity: **MEASURED-prototype** (EN pools).
4. **Holdback-k stable prefix** (W139 `lcp` implementation, §1): k=2
   committed / k=1 tentative two-tier consumer for any UPB S2S consuming
   streaming ASR. Maturity: **MEASURED-prototype** (EN test150, one vendor
   runtime; vendor-cadence sensitivity W128: 500 ms cadence final .116,
   stable .680).
5. **Complete-trace eval contract** (`experiments/eval_contract.py`:
   first/any/duration yield scoring, multi-yield counting, tick-unit +
   CTC-feasibility + clipping + split-disjoint helpers; 11/11 regression
   fixtures W161). First-vs-any rescoring moved PD latencies by 2×
   (W151 14t→7t, W170) — UPB EOS panels should adopt first-fired reads.
   Maturity: **MEASURED-mature as harness** (self-tested, parity-checked
   against shipped detector).
6. **Pool hygiene profile** (W215 equivalents + `ctc_required_len`):
   frame-count vs duration, zero-gold *alignment-failure* counting (not
   len==0), stage-direction text scan, feasibility per (tokenizer, item
   set) scoping. Maturity: **MEASURED** (one script, ~15 s CPU).

**Monotonic trackers** — none to import. The played-cursor idea was never
built (§3); the monotone cumulative-hazard head was falsified (W181);
cont12 is a binary continuation hazard, not a remaining-content tracker.
UPB's §71b TF evidence (content-plan tracking already in the EOS head)
suggests UPB should not import a tracker shape PD no longer pursues.

**GRU progress heads**

7. **RES10-cont12 binary hazard + Platt-streamwise + user-quiet resume**
   (`w177_hazard_scaleup.py` family): LOMO AUROC .765@+320 ms (seed-173),
   ensemble-baselined .746/.761 (W192 — seed173 was the lucky end);
   full-panel recomputed candidate ens-platt LONG .81/BC .09/ECHO .15/
   osc 1.59 (W204), single-seed Platt ECHO .10 (W202). Maturity:
   **MEASURED-scoped** (3 AMI meetings, 258 train eps, synthetic-echo
   scope, far-field untested, AMI mirror 503). Portable part for UPB is
   the *protocol*, not the weights: per-fold Platt (temperature unstable
   W183), streamwise θ selection incl. ECHO episodes, frozen-vs-recomputed
   paired validation, hid64 default (W194), no posterior smoothing (W193).
8. **Boundary heads on causal latents** (W100/W103, IND-trained §2):
   phone MAE .47t / word AUROC .870 causal. Maturity: **MEASURED-prototype**.

**Distillation recipes**

9. **Pseudo-gold frame labels** (W102): teacher transcript → lexicon →
   Viterbi on incumbent posteriors → frame CE. +.093 PER noise cost,
   ~0 WER cost. Maturity: **MEASURED-prototype** (EN; needs ASR+lexicon).
10. **Rate-matched BPE sequence-KD** (W115/W121): teacher-label cost
    +.058→+.042 WER with scale; char targets falsified (W96). Maturity:
    **MEASURED-scoped** (single pool, te150).
11. **Phoneme-posterior KL: do not import the W216 point.** Corrected
    reading (§4/§8): attenuated α, fp16 damage, vocab dilution. If UPB
    wants posterior KD, the live recipe is the queued fixed variant
    (logit-level, staged pretrain→finetune, fp32 cache, blank handling
    reported) — currently **HYPOTHESIS**, gated by W220.

## 9b. UPB findings pocket-duplex should use

**Sec.71b content-plan EOS behaviour** (`reviews/20261222_neon_h1/S71B_READOUT_RECEIPT.md`;
`docs/SUPERVISED_TRACK.md` §71/§71b): RATE_SLOW (1.25× warp, full content)
fires exactly at warped completion on both panels (d_manip=0, BASE-like
logits) — pure elapsed timer rejected without discontinuity confound.
TRUNC_ONLY (last 25 speech frames cut, silence fed) suppresses firing far
past manip *and* original ends (d_orig +61/+47, Δk3 ≈ −10) — pure
progress×silence also rejected. Joint reading: EOS = content-plan
completion × acoustic end, with missing-content suppression; DELETE
family derails at every dose and is retired. What PD should take:
(a) its W186 polysyllable failure (eos θ=−4.5 drawls on "understood")
is consistent with content-length-conditioned suppression, not threshold
miscalibration — before retuning θ, run UPB-style RATE_SLOW/TRUNC TF
cells on PD generations to separate duration from content effects;
(b) the eos∨cap hybrid (W189) is exactly the right shape under this
mechanism (eos detects completion when it fires; cap guarantees duration
when content suppression delays it) — PD should cite §71b as its
mechanism evidence and test whether cap cuts land mid-content
(perceptual completeness at cap cuts is still panel-owned);
(c) Part-A lesson: PD's W214b z-word-end signal must not be sold as a
suspension policy until it survives the §71b-style manipulation battery
(warp/truncation controls), because UPB TF shows the head already tracks
content completion — a z-head may duplicate eos (W190 tie says it does
for pauses).

**A2 causal steering** (`reviews/20261222_neon_h1/A2_READOUT_RECEIPT.md`):
segment-final LOPO steering is SUPPORTED-directional at the
representation leg (C1 median +3.384 vs clean gap +3.430, S +2.954
CI>0, dose-monotone, C9 exact) where the suffix site (A3) read
INCONCLUSIVE on identical pairs (~16× smaller). Acoustic propagation is
**unread**: §69/§69b/§69c measurers all INCONCLUSIVE (below). What PD
should take: (a) steering-locus specificity is ~16×, not a detail — PD's
along-w/perp-z FiLM programme (Q3 lineage) must pre-register its site
and price guidance amplification (×cfg on the along-w component,
measured in PD's own Q3b) before any UPB→PD phonetic-steering transfer;
(b) representation-leg SUPPORTED does not license rendering claims —
PD's graceful-yield/tilt work already observes this discipline (W61/W72
blind-panel owed), and T210-3-style distillation from UPB phonetics must
validate on realised audio with a calibrated measurer, not on probe
movement.

**lv60 span-collapse diagnosis** (`reviews/20261223_a2acoustic/ACOUSTIC_LEG_RECEIPT.md`
§69c): lv60 CTC contrastive measurer failed anchor calibration (0/8
positive; 6/15 pairs abstain on unmapped PT nasal phones); L12
segment-mean LDA held-out-real AUC .529; layer×pooling sweep max .579 —
no front-end locks. Root cause diagnosed on real speech: median aligned
vowel span = **1 frame** (p10=1), so segment-mean ≡ centre-3 identically;
nasal segments 3.2% of pool; 1,816 empty-span abstentions. What PD should
take: (a) its own span-pooled machinery carries the same risk — W216
pools teacher posteriors 50→12.5 Hz with ±40 ms quantisation jitter and
W214 phone-end labels are degenerate inside speech; audit span-length
distributions before any segment-mean probe (the W215 hygiene script is
the template); (b) UPB's recorded §69d option — **peak-window features
around the CTC peak instead of Viterbi spans** — is directly applicable
to PD's tone programme (W98 CTC-seg gate failure may be the same
collapse); (c) the hardened §69c decide rule (effect floor ≥0.25·G_ac vs
clean-anchor gap, muffling + norm-matched random-vector controls,
non-target preservation, equivalence-bound NEGATIVE) is importable
wholesale as PD promotion-gate discipline — it fixes defects PD's own
W180→W186 eos-stop episode exhibited (same-set selection, CI-contains-0
misread risk).

## 9c. Conflicts / contradictions between the projects' evidence

1. **Remaining-content in z: apparent contradiction, resolved convergent.**
   UPB E6: no linear remaining-content signal in z beyond elapsed+length
   (partial dR²≤0, 5/6 cells). PD W214 original: z R² .788 beats clock.
   W214b masked: clock .719 > z .526 — **convergent with UPB** once dead
   tails are removed. Residual divergence is target-shaped, not factual:
   PD word-*end* binary within-utt z .687 survives masking; UPB's z-leg
   FAIL was remaining-fraction regression on silver (Nemotron) labels.
   Both can be true: z carries local completion state, clock carries
   global remaining length. Neither project should cite the other's
   headline without its masking/label stratum.
2. **EOS readout semantics.** UPB §71b: missing content *suppresses* EOS
   (−10 logits); firing tracks warped completion exactly. PD W190/W214b:
   eos logit is the best *free* boundary/pause readout (word-end .592,
   pause pooled .901) and z adds nothing over it. PD W179 adds: eos→dip
   is energy-coupled (znorm inverted .02–.14) and eos operating ranges
   are regime-bound ([−5.6,−3.5] long gens vs −1 crossing short phrases).
   These are different measurers (TF on GT latents at thr≈−1/cfg2 vs
   free-running generated dips at θ=−4.5/no-CFG) — no contradiction once
   regime is stated, but any cross-citation without (cfg, thr, population)
   is invalid (PD's own C1/T2 transfer entries say exactly this).
3. **Segment-mean probes.** UPB §69c: lv60 segment-mean LDA AUC .529–.579
   (span collapse). PD: GRU on lat32 reaches PER .366 and phone probes
   work at .426 — but PD linear probes under-read (.549, W72) and PD's
   segment-level successes use *temporal* GRU aggregation over forced
   spans, not single-frame segment-means. Conflict dissolves into a
   shared law: **span extraction + temporal aggregation are load-bearing;
   collapsed-span mean features are not measurers.** UPB must not cite
   PD PERs as evidence a nasalisation measurer is near; PD must not cite
   its phone PERs as evidence tone/nasal contrasts are represented.
4. **Streaming trunk causality.** PD W137 ("emits = valid causal trunk,
   PER .422") vs W146 (advantage = all lookahead; delayed-only) — an
   intra-PD reversal, now corrected. It contradicts the W219 queue's
   phrasing "causal Moonshine-v2 emits as teacher upper bound": usable
   only with ≥320 ms delay priced in. UPB analogue: P-B′ silver-label
   nulls and the 2× Nemotron lag — same label-trust caution both sides.
5. **Distillation premise.** T210-3 design assumed α=0.2 phoneme-KL on
   gold-conditioned posteriors; W216 as executed ran α-eff≈0.07–0.10 on
   free-running posteriors with fp16 damage. The design's predicted
   operating point is untested, not falsified — but the executed point
   is falsified as a recipe. UPB should not budget the α=0.2 screen
   result (+.008) as evidence about posterior KD either way.
6. **Endpointing difficulty.** UPB §64c/§66: EOS fires at Tend+silence
   reliably under teacher forcing (pv 51%/48%, discordants ~38v0).
   PD dialogue endpointing: ceiling ~.68 AUC, intent duration-dominated.
   No contradiction: UPB TF supplies GT content+audio (agent-side,
   oracle completion); PD measures user-side dialogue prosody without
   the transcript. Transferring either number across that boundary is
   the error both projects' receipts warn against.
7. **Half-rate heads (intra-PD lesson for UPB).** W213 RNNT-collapse vs
   W213b parity is a bug-artifact reversal caught only by dual review +
   rerun. UPB §69–§71 receipts survive because their measurer gates fail
   closed (INCONCLUSIVE-measurer) rather than issuing mechanism claims —
   the PD W213 episode is the cautionary tale for any UPB head-shopping
   at reduced frame rates.



===== FILE: reviews/20261223_mac_research/PROGRESS_TRACKING_DESIGN.md =====
# Explicit phonetic-progress verification — design evaluation (2026-12-23)

Status: DESIGN DOCUMENT (pre-Neon-#3). No implementation yet. Every
family judged against the sec.66-71b evidence and the verified
architecture (ARCHITECTURE_NOTES.md: single causal prefix stream,
z_pre_eos per step, Mimi latents 12.5 fps, no cross-attention module).

## Evidence constraints any design must respect

1. EOS already behaves as content-plan completion x acoustic end:
   insertions tracked exactly (K=25/50), uniform warp tracked exactly
   (RATE_SLOW d_manip=0), missing terminal content suppresses firing
   far past Tend_orig (TRUNC_ONLY dk3~-10). So the backbone INTERNAL
   state carries plan-progress information sufficient for these
   behaviours under teacher forcing. The open failures are free-running
   (premature/late stops, trajectory drift), not TF firing.
2. E6 found no LINEAR remaining-content signal in z beyond
   elapsed+length (partial dR2 <= 0, 6 cells). Any probe claiming
   progress must beat that null on the same dumps and, crucially,
   follow CONTENT under manipulations (warp/trunc), not clock.
3. DELETE derails at any D: midpoint discontinuities destroy the
   mechanism under study. Manipulation-based validation must prefer
   warp/trunc/insert families.
4. Waveform-side alignment (lv60) is uncalibrated on generated audio
   (Part A: 0/23 on-time complete). Verifiers consuming WAVEFORM via
   lv60 inherit this; verifiers consuming LATENTS/activations avoid
   the codec+ASR domain gap but need their own calibration.
5. Word-level timing supervision exists historically (omni_align
   words[], DATASET_TIMING_AUDIT.md); phone-level does not (only weak
   within-word allocation). Training-time supervision is available;
   inference-time only the target IPA + generated stream.

## Family-by-family evaluation

### A. Progress probe on backbone activations
- Claim: a readout (linear/MLP/attention-mass features) on z_pre_eos /
  block outputs / prefix-attention summaries predicts fractional
  content progress generalising across manipulations.
- For: zero new modules at inference if used diagnostically; captures
  infrastructure exists (Gate-0B captures on DGX); attention to prefix
  positions is the architecture-native plan variable candidate.
- Against: E6 linear null on z. Must use richer features (multi-layer,
  attention mass over phonetic prefix, entropy) and manipulation tests.
- Discriminating test (THE control): train probe on BASE trajectories
  (target = aligned fractional progress from GT bounds), evaluate on
  RATE_SLOW (probe must follow warped completion, not original clock)
  and TRUNC_ONLY (probe must NOT reach 1.0 at manip end). A probe that
  tracks elapsed time fails both. Cost: CPU on existing captures/dumps
  + one small capture run with manipulations if states not saved.
- Verdict: P0/P1 diagnostic. High information, low cost.

### B. Small causal GRU/head predicting progress state
- Claim: a ~50-200k param causal GRU over (z_t or latent_t) with
  target-IPA conditioning tracks realised progress online.
- For: streaming, cheap, trainable on dumps+words[] targets; can serve
  as retrofit guard (P2) without touching backbone.
- Against: inference-time module (separate claim from backbone
  universality — must be reported as such); conditioning leak risk.
- Falsifier: wrong-target control (scrambled IPA) must stall the GRU;
  RATE_SLOW/TRUNC behavioural tests as in A.
- Verdict: P2 candidate, after A/D establish feature sufficiency.

### C+F. Monotonic alignment tracker on target IPA (DP over frames x phones)
- Claim: incremental DP with acoustic phone scores + monotonicity +
  evidence-gated advance estimates realised phones causally.
- For: interpretable; outputs timings (word/phone) as by-product;
  no free ASR; matches NeuTTS-style word-timing need if implemented
  on latents.
- Against: needs phone scores from somewhere (family D). Monotonic DP
  alone can hallucinate progress (leak): advance must require acoustic
  evidence (posterior margin), with explicit stall state = "content
  missing" output. DELETE-derailment warns that latent discontinuities
  break alignment — tracker must expose low-confidence states, not
  force a path.
- Verdict: P1 prototype on dumps (offline), P2 if calibrated.

### D. Phonetic recognizer on Mimi latents
- Claim: phone classifier(s) on Mimi latents of REAL pool speech
  (weak labels: words[] spans + within-word allocation) transfer to
  generated latents (same codec space, on-manifold).
- For: avoids waveform ASR domain gap that killed lv60 measurers;
  80 ms/frame vs ~60-100 ms/phone is adequate for progress (not for
  fine phonetics); training data exists (pools with words[] re-join);
  CPU-cheap to prototype tonight on dumps? Latents for real pools need
  one encode pass on DGX (existing precompute may already store them —
  check tonight).
- Against: weak phone labels (allocation error); nasal/non-nasal
  contrast at 80 ms might be exactly the hard case (sec.69 lesson:
  measure first on real held-out speakers).
- Falsifier: held-out real-speaker phone accuracy/AUC gates before any
  generated-audio use; anchor separation on Gate-0B clean wavs' latents.
- Verdict: P1, highest-value measurer-adjacent experiment. Also serves
  §69d (acoustic leg) if it calibrates.

### E. Contrastive verifier (target vs alternatives)
- Claim: score generated stream under target IPA vs shifted/wrong IPA
  hypotheses; completion = target wins decisively at final phone.
- For: calibration by construction (wrong-target is built-in negative
  control); directly estimates "was the EXPECTED content realised".
- Against: needs phone scores (D) or CTC-style machinery on latents.
- Verdict: decision layer on top of C/D/F, P1/P2.

### G. Explicit progress supervision in training
- Claim: auxiliary loss (fractional progress from words[] targets,
  on z_t or attention-mass summary) + zero-init gate into EOS head
  improves free-run stopping without hurting quality.
- For: Neon #2 Q4 design (adapted: scalar head or prefix-attention
  summary instead of cross-attention); reversible (w=0 = parent
  bit-exact); matched 3-arm test defined.
- Against: needs words[] re-join at scale; training-side change =
  Track S discipline (matched baseline first); E6 null warns the
  information may already be used implicitly under TF — benefit would
  show only free-running (exposure bias), which aux loss may not fix.
- Verdict: P3, gated on A/D showing a usable signal + Part A style
  free-run failure decomposition with a WORKING measurer.

### H. Separated architecture (content/progress/duration/completion)
- Verdict: P4 only. Current evidence (exact TF tracking) shows the
  implicit state already carries plan information; separation is
  unjustified until A/B/D show information present-but-unused or
  unusable causally.

### I. Distill ASR/aligner teacher into native module
- Omni CTC (already the words[] producer) as teacher for a latent-space
  student is the realistic version (lv60 teacher inherits sec.69
  defects). Student = family D classifier; distillation adds soft
  frame posteriors instead of hard spans — better weak labels.
- Verdict: fold into D's training recipe (soft targets from Omni
  posteriors where available), not a separate project.

## Retrofit vs native (keep claims separate)

- Retrofit guard (B/C/E on frozen checkpoint): serving-side EOS
  modulation. Legitimate engineering, but NOT evidence about backbone
  representation; report as guard with its own gates (premature/late
  rates on dumps, wrong-target stalls, quality preservation).
- Native supervision (G): changes what the backbone learns; claims
  about universality/composition only via matched comparisons.
- Diagnostic probes (A/D): measurement instruments; gated by
  calibration on real speech + manipulation behaviour, never by the
  generated outputs they will later judge.

## Risks common to all families

- Target-conditioning leak (tracker advances on plan, not acoustics):
  wrong-target/scrambled-IPA controls are mandatory in every design.
- Measurer circularity: never calibrate on the outputs under judgment.
- Free-run/TF gap: TF-exact behaviour does not imply free-run control;
  every candidate must be evaluated free-running on dumps.
- Silence confound: pauses inside content vs terminal silence —
  progress variable must be content-indexed (phones), not time-indexed.

## Minimal discriminating experiments (tonight -> DGX queue)

P0-1 words[] coverage re-join measurement on current pools (CPU, DGX files).
P0-2 Attention-weight capture feasibility (2-3 items, overhead + layout).
P0-3 Listening pack build from DGX wavs + owner A/B (measurer of record §69).
P1-1 Progress probe (A) trained on BASE captures, tested on RATE_SLOW/
     TRUNC_ONLY streams (content-vs-clock discrimination).
P1-2 Latent phone classifier (D) on real pools; held-out speaker +
     anchor gates; monotonic tracker (C/F) prototype on dumps.
P2-1 Retrofit guard (B/E) on frozen D3A3000 evaluated on free-run dumps.
P3-1 Matched 3-arm progress-supervision training (only if P1/P2 justify).


===== FILE: reviews/20261223_mac_research/DATASET_TIMING_AUDIT.md =====
# Dataset and timing supervision audit (2026-12-23, Mac-only)

Question: what temporal supervision (word/phone boundaries, pauses,
speech bounds) exists in UPB's registered datasets, what did the builders
propagate, and what can be reused for explicit-progress supervision
without new manual annotation?

## What exists upstream (verified from local code/docs)

- `omni_align.py` (labs/phoneme_tts, in the mynah-s2s tree): word
  timestamps by CTC forced alignment with Omni CTC v2 (20 ms frames,
  Viterbi `ctc_align` pure-numpy implementation), output `words[]`:
  {word, start, end} seconds per IPA word. Row format VERIFIED
  2026-12-14 on `data_a70` and `data_N` (`docs/history/memory/
  03_DATA_LINEAGE.md`): one IPA word per aligned word; punctuation-only
  orthography tokens have no IPA word (78 G1-pool rows show the
  difference).
- Pipeline: prepare_{mls,fleurs,cv} -> omni_align (train_aligned) ->
  ipa_words (+ rule_g2p) -> train_ipa[_stress] (words[] carried) ->
  trainer precompute (Mimi latents 12.5 fps) -> combine_manifests.
- Historical use of words[]: (a) legacy trainer cuts the voice prompt at
  a word boundary; (b) sec.35 T3-FRAG donor built by suffix cuts
  (3-6 s) "by words[] times" with speech_bounds trough cuts
  (SUPERVISED_TRACK sec.35). So word timings were real, used, and then
  not carried into the current pool schema.

## What current builders propagate (verified from local code)

- `upbn/acquire3.py`: no `words` field handling in pool construction
  (only IPA-split word sets for dev-split accounting). Pool rows carry
  audio path + IPA + durations/bounds derivatives (speech_bounds trim
  manifests from sec.67), not word/phone timings.
- Consequence: explicit-progress supervision at WORD level is
  recoverable by deterministic re-join (audio path + transcript hash)
  against the historical train_ipa manifests for the same recordings —
  no new annotation, no new alignment model. Coverage must be measured
  per pool (which fraction of current pool rows have a words[] mate);
  that measurement needs the DGX pools (tonight).

## Supervision options and their honest error models

1. **Word-level progress (words[] as-is).** Supervise a progress head /
   verifier at word granularity: fractional progress = (words completed
   + within-word fraction) — within-word fraction needs an intra-word
   model (uniform over frames is a prior with ±1 word/phone error).
   Omni CTC word boundaries themselves carry CTC peak-placement error
   (same family as the sec.69 span collapse, but at word level the
   spans are long enough that boundary jitter ~1-3 frames is a small
   fraction). Cheap, multilingual (Omni covers the pool languages),
   already computed historically for MLS/FLEURS/CV-derived pools.
2. **Phone-level via within-word allocation.** IPA phone count per word
   known; allocate word span proportionally (uniform or energy-guided
   by STIT frame levels). Error: coarticulation + non-uniform phone
   durations; usable as weak supervision (auxiliary loss), not as a
   gate measurer.
3. **Phone-level via phoneme recognizer alignment (lv60).** Exactly the
   machinery that failed calibration in sec.69/69c at span level
   (1-frame spans). NOT recommended as supervision source without the
   measurer recovery (see MEASURER_RECOVERY.md).
4. **Speech bounds + pause structure (STIT, already in pools).** Lead/
   trail/internal pauses at frame level from energy — calibrated
   enough for trim (sec.67 H1 used it; screen INCONCLUSIVE for training
   effect, but bounds themselves are reproducible). Gives silence/
   pause supervision, not content progress.
5. **Distillation/pseudo-labels.** Train-side: use words[] boundaries
   + bounds to derive per-frame fractional-progress targets offline
   (no inference-time aligner). Confidence filtering: drop rows whose
   words[] coverage of audio duration is low or whose bounds disagree
   with words[] span (cross-check two independent estimators).

## Inference-time vs training-time availability (keep separate)

- Training-time only: words[], bounds, IPA — all available offline.
- Inference-time: target IPA sequence (known), voice prompt, generated
  latents/activations. Any progress verifier must run on these.
  Word timings at inference would be OUTPUTS of the verifier, not
  inputs.

## Multilingual cost estimate

Re-join cost: hash joins over existing manifests (CPU minutes).
Where words[] missing (newer pools: PT/AR donor builds?): rerun
omni_align offline per pool (GPU minutes per pool on DGX; Omni CTC v2
weights already in the phoneme_tts lab tree per omni_align usage).
No manual annotation. Licence: alignments are derived labels from
public corpora under their licences; redistribution follows the pool
receipts (no new rights assumed).

## NOT verified (needs DGX tonight)

- Exact words[] coverage of the current G1-native pools
  (replay_pvdeespt_trim, donor pools) by re-join measurement.
- Whether train_ipa manifests for PT/AR donors exist with words[].
- Omni boundary error magnitude on PT nasal vowels specifically
  (same blind-spot risk as lv60: measure word-boundary agreement
  Omni-vs-STT-bounds on real PT before trusting).


===== END OF INPUT. Files inlined above, in order: reviews/20261222_neon_h1/S71B_READOUT_RECEIPT.md; reviews/20261223_mac_research/excerpt_measurer_3.md; reviews/20261223_mac_research/NEUTTS_AUDIT.md; reviews/20261223_mac_research/excerpt_duplex_9.md; reviews/20261223_mac_research/PROGRESS_TRACKING_DESIGN.md; reviews/20261223_mac_research/DATASET_TIMING_AUDIT.md =====
First line of your answer: state whether you can see this END OF INPUT marker and the file count (6).