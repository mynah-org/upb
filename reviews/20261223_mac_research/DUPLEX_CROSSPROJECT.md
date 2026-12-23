# Pocket Duplex ↔ UPB cross-project analysis (read-only, 2026-12-23)

Scope: read-only audit of `/Users/gabrielemastrapasqua/source/personal/pocket-duplex`
(PLAN.md, STATE.md, research/UPB_TRANSFER.md, research/EVIDENCE_LEDGER.md,
research/OVERNIGHT_REPORT_2026-12-20/21/22/23.md, wave receipts and the
implementation files behind cited claims). Nothing in pocket-duplex was
written, executed or tested. This file is the only write, in UPB.

Pocket-duplex has no `AGENTS.md`; its equivalents are `PLAN.md` (455 lines),
`STATE.md` (1477 lines, living wave index) and `VERSION`/`VISION.md`.
Latest duplex HEAD at audit: `8a228f3` (2026-12-23, "Record Wave 213b fixed
RNNT and Wave 219 adjudication").

Labels used here map onto that repo's own receipts: **MEASURED** =
parent-verified receipt in `experiments/results-waveNN-*.md` /
`research/EVIDENCE_LEDGER.md`; **FALSIFIED** = receipt verdict
rejected/negative/VOID/superseded; **HYPOTHESIS** = queued design, no receipt.
Where a receipt was later bannered/corrected, the corrected reading wins.

## 0. Date diff: what UPB_TRANSFER.md does not yet contain

`research/UPB_TRANSFER.md` in pocket-duplex ends with the T195-1 UPB
phonetic-conditioning inventory (2026-12-22) and the T210 three-design entry
(2026-12-23, commit `fe4361d`): T210-1 head choice, T210-2 agent-aware RIR,
T210-3 phoneme-posterior distillation design (`UPB_TRANSFER.md:318-344`).
It does **not** contain the results of those designs, executed later the
same day and consolidated in `OVERNIGHT_REPORT_2026-12-23.md:225-287`
(commit `8a228f3`, file mtime ~7 h after the transfer doc):

- W210 correction banner (deltas within noise, memorization confound).
- W213 superseded by W213b (SOS bug; RNNT collapse retracted).
- W214 headline superseded by W214b masked reanalysis (word-end z signal
  halved; remaining-phones claim reversed to the clock).
- W215 addendum (+33 zero-gold failed-alignment items missed by the
  `len==0` check; stage-direction texts root-cause the 1 infeasible test item).
- W216 verdict scoped down (effective α≈0.07–0.10 not 0.2; fp16 zeroing
  ~35%; free-running posteriors, not gold-conditioned).
- W217 VOID (+33 dB RIR bug) superseded by W217b (oracle reference +.019;
  causal gain ~0).
- W218 latency scope note (O(T²) prefix recompute, encode excluded).
- W219 dual-AGY adjudication (`results-wave219-agy-adjudication.md`).

Also untransferred: the whole W169–W207 slow-loop block (RES10 hazard,
Platt-streamwise calibration, frozen-vs-recomputed feedback, ensemble
depth grids, bootstrap CIs) summarised in
`OVERNIGHT_REPORT_2026-12-23.md:82-223` and `EVIDENCE_LEDGER.md:438-458`,
except the DGX2 parity smoke (W174) which the overnight report carries.
Any UPB citation of W210/W213/W214/W216/W217 original headlines without
the W219 banners is citing superseded text. §8 below gives the corrected
values receipt by receipt.

## 1. Causal/streaming ASR, partials and hypothesis revision

**MEASURED — vendor streaming finals beat their own non-streaming pass;
partials churn.** Moonshine tiny-streaming on EN test150 at 200 ms forced
updates: streaming-final WER .121 vs non-streaming .153 (same runtime),
21 ms/update, combined RTF .140 (`results-wave99-moonshine-stream.md:14-20`;
impl `experiments/w99_moonshine_stream.py:81-98`, forced
`MOONSHINE_FLAG_FORCE_UPDATE` per 200 ms slice). Only 66% of forced
partials are word-prefixes of the final (mean .658, min .167), so partials
are revisable hypotheses, not commits (receipt interpretation lines 27-34).
Sizing map on the same panel: tiny-stream .121 / small-stream .103 /
medium-stream .088 final WER; prefix-stable .61/.60 (`EVIDENCE_LEDGER.md`
W132/W133 lines). Kroko-IT (Zipformer int8) streaming final == offline
120/120 at 100 ms slices, final WER .080, prefix-stable mean .669
(W124, `EVIDENCE_LEDGER.md` line). No revision-aware consumer was built on
Kroko partials; the Moonshine consumer below is the implemented one.

**MEASURED — holdback-k stable-prefix extraction.** Committed prefix =
longest common word-prefix of the last k partials
(`experiments/w139_stable_prefix.py:77-87` `lcp`, sweep `:90-125`).
k=1: .915 precision vs final, coverage .512, 0 ms added delay.
k=2: **.981 precision vs final, .811 vs gold, coverage .402, median commit
delay 200 ms**; k=3 .992/.823/.338/600 ms. Gold precision saturates ~.84
(the streaming-final WER bound) (`results-wave139-stable-prefix.md:10-21`).
Adopted interface: two-tier state — raw partials (k=1) as tentative channel
for reversible actions with invalidation on revision, k=2 commits for
irreversible ones. True wall-clock commit delay additionally carries the
~320 ms emit lag once the W136/W146 causality audit is priced in
(overnight 2026-12-22 §3).

**MEASURED, then corrected — Moonshine v2 streaming emits are not a
zero-latency causal trunk.** Vendor frontend+encoder replicated exactly in
Python/ORT (`experiments/w136_moonshine_tap.py:57-145`: chunked frontend,
`VendorEncoder.streaming` with `stable = acc − LOOKAHEAD` emit logic).
Canonical emits are perturbation-causal but with ~30–37 frame
(600–740 ms) effective horizon vs nominal 320 ms, and the exported graph
is window-length dependent, so full-run features are invalid
(W136, `EVIDENCE_LEDGER.md` line; overnight 2026-12-22 §2). W137's
"valid causal trunk" (linear PER .422 vs lat32 .499) did not survive:
latency-matched probes surrendering 160 ms drop emits to PER .717 and
320 ms collapses them to .927, vs causal Mimi .499@0 ms
(`experiments/w146_latency_matched.py`, W146 ledger line; impl
`pooled_shift` K-surrender at `:129`). Corrected status: **delayed trunk
(≥320 ms) for slow-loop linguistic consumers only**; fast loop stays on
causal codec latents + ratio evidence. W116's collapse (.771/.875) remains
re-attributed to sherpa's offline v1 graph, not to the vendor streaming
graph.

**MEASURED-scoped — chunked causal decode + revision traces work as
wiring, not as quality.** W218 streams 8-frame (640 ms) causal prefixes
through a hid256 BPE-CTC student, records edit-distance revisions between
successive partials (0.70 revisions/word) and derives boundary events from
argmax change points (`experiments/w218_integrated_stream.py:147-173`).
5 items, mean WER .561 illustrative only. The 1.8 ms/chunk figure measures
full-prefix recompute O(T²) on 0.7–2.4 s clips **excluding** Mimi/DSP
encode — bannered in the receipt and W219. No duplex generation loop was
exercised; actuation is a stub.

**HYPOTHESIS (queued, W219 rec. 2):** causal Moonshine-v2 emits as a
teacher/feature upper bound in the W220 scaling×representation matrix.
Note the tension: W146 prices emits at ≥320 ms delay, so any "causal
teacher" use must budget that delay explicitly (see §9c).

## 2. Phonetic representations; boundary detection; word/phoneme timing

**MEASURED — causal boundary probes predict phone and word horizons.**
On codec latents (37d = DSP5 + lat32 @12.5 Hz): next-phone-boundary
within 2 ticks AUROC .983 / MAE 0.47 ticks (80 ms grid) vs duration prior
.764/1.40 (`results-wave100-boundary-pred.md`, ledger W100);
word-completion within 4 ticks (320 ms) AUROC .870, MAE 2.34 vs prior
3.97 ticks (W103). Both reports carry base-rate caveats (b2 base .830,
b4 base .561) — AUROC alone overstates. Impl: `experiments/w100_boundary_pred.py`
(`boundary_labels` `:25`, `Probe` GRU `:68`).

**MEASURED/FALSIFIED — offline-embedding boundary gains are right-context
artifacts.** Moonshine-embedding features (offline AED, 288d pooled)
improve everything on paper: phone PER .344 vs lat32 .400, combined .296
(W106); boundary phone MAE .23 / word AUROC .927 (W110). Prefix-truncated
(causal) versions collapse: phone PER .771 linear/.875 GRU vs full .457
and lat32 .532 (**W116 FALSIFIED for streaming use**); causal boundary
MAE .77 vs latents .55 vs full-context .33 (**W122**). W114 quantifies the
leak: full-vs-truncated cosine .859 at utterance end (min .710).
Lesson already transferred as T116-1/T122-1; it now also covers W110/T110-1,
which the transfer doc still lists without the causality price.

**MEASURED — boundary information degrades toward the CTC top layer.**
Per-layer probes phone AUROC .971/.966/.943 layer0→2 (W147), supporting a
CTC-geometry reading: boundary heads belong early, sequence heads late.
Flat joint training loses on every task (W135: SHARED WER .514 vs IND .469,
boundaries worse too; §3). Hierarchical branching with λaux=0.3 passes its
pre-registered bar (WER .481 ≤.49, phone .981/word .856 AUROC within .02
of IND, §149) with worse distance MAEs — single-model sharing viable,
independent heads remain the quality reference.
**FALSIFIED transfer:** pool-trained boundary probes snapped onto TTS agent
audio are inert (pred_d saturated at 8.7 ticks under both policies, +2t
delay, W150) — agent boundaries must come from generative state, not from
re-probing synthesised audio. This is the user-side/agent-side split UPB
must respect for any §71b-style readout (§9b).

**MEASURED-scoped — generative top-state z carries word-end signal inside
active speech, halved after masking.** W214b (corrected): scoring masked
to `t < last_nonfinal_word_end` (dead tails 27–61% removed), primary read
mean within-utterance AUROC: word-end ≤2f z .687 vs elapsed .484 / eos
.592 / scalar .582 / energy .576; remaining-phones R² clock **.719** > z
.526 > scalar .208 (`results-wave214b-masked-reanalysis.md:11-16`, impl
`w214b_masked_reanalysis.py`). Phone-end ≤2f is degenerate inside speech
(100% positive in 6/12 utts) — no read. Scope: 12 EN single-voice
utterances; a z-head suspension policy is explicitly unjustified until
multi-voice/multilingual replication + closed-loop splice comparison vs
eos-stop. The original W214 pooled-unmasked numbers (.896 word-end,
R² .788 remaining) are superseded — dead-tail driven.

**MEASURED (null) — rich generative-state features add nothing for
remaining length.** 24-layer per-layer-norm features (parity exact vs
stock generation) vs scalar eos/z: remaining-frames LOUO median R² −.177
vs −.174, elapsed −.304 (W173B). Enlarged pause-probe (152 positives):
zPCA32 .854 ≈ scalar .856 ≈ eos-only .851 LOUO, raw eos pooled .901 best
(**W190: probe-form boundary readout closed; the eos logit is the free
readout**). W182's thin-n z-edge (22 positives) is superseded by W190.
Attention-position capture remains untested and was deprioritised at W190
(top state already includes attention outputs). See §7/§9 for the UPB
convergence on remaining-content (clock wins) vs divergence on word-end.

## 3. CTC, alignment, monotonic progression — what is actually implemented

**MEASURED — native-rate BPE-CTC GRU student; feasibility is a
target-rate property.** Student: Linear→LN→2×GRU→LN→Linear over
standardised DSP+lat (37d) or lat32 @12.5 Hz
(`experiments/w210_forkc_bottleneck.py:58-70`, `Student`). CTC feasibility
counted explicitly per arm, `zero_infinity=False`
(`w210_forkc_bottleneck.py:53-55` `feasible()`, `:80` loss): **0/7407 train
and 0/150 test infeasible at 12.5 Hz for BPE-512 targets**; the
feasible-restricted control arm reproduces the base exactly (.471)
(`results-wave210-forkc-bottleneck.md:21-26`). Char-CTC at the same rate
is 55.5% infeasible (median T/L .97, **W114a**) and fails completely
(W96, §4). At halved rate (6.25 Hz) infeasibility binds: 487/7407 = 6.57%
train items (W163 exact replication), median slack +5/min −16 frames,
~1.4 frames/token.

**MEASURED (corrected) — half-rate loss is representation/timing, not
head choice.** W213b fixed rerun: CTC-half WER .619 ≈ mini-RNNT-half .606
(plausible empty 0/150, len ratio .97) at 6.25 Hz, 20ep, 7,407 utts; both
~.13–.15 above native .471 (`results-wave213b-rnnt-fixed.md:19-27`).
The pre-registered RNNT win bar (≤native+.02 **and** ≤CTC−.05) still fails
both clauses. Impl fixes vs W213: greedy SOS init through emb+pred
(W213 fed zero predictor vector) and train/eval-consistent zero-padding in
`StackEnc` pair-stacking (`experiments/w213b_rnnt_fixed.py:68-88`,
`MiniRNNT` LSTM predictor + joint net `:101-116`). RNNT loss still
descending at ep20 (3596) — unconverged, single seed, unmatched batch/LR;
"stop head-shopping" is scoped to this scale. W213's deletion-collapse
mechanism claim is retracted as a greedy-SOS bug artifact (W219).

**MEASURED/FALSIFIED — half-rate emission and multi-rate separation.**
MR2 (order-preserving stacking + explicit exclusion, `zero_infinity=False`)
WER .616 vs native .481; silent-drop/pooling artefacts account for only
~.02 of the +.153 gap — 1.4 frames/token infeasibility dominates (W163).
The earlier W157 multi-rate rejection (CTC branch pooled to 6.25 Hz) was
reopened by W160 (zero_infinity drops confounded it) and re-closed in
narrowed form by W163: async native-emission designs at 12.5 Hz remain
formally open but unmotivated by any positive signal.

**FALSIFIED — monotone multi-horizon hazard as progression tracker.**
VAP-style independent and monotone cumulative-hazard heads on RES10 lose
to the single cont12 head's transfer at every horizon (@+320 ms: ref .746
vs MH-ind .625 / MH-mon .621, W181); the cont12-anchored multi-task variant
also loses (W184: anchored-H .590). Mechanism: all-tick short-horizon
labels dilute the burst-end dynamics the cont12 auxiliary loss forces.
Horizon supervision is closed at 258 episodes/3 meetings; reopening needs
~10× data. This is the closest thing to a monotonic progression head in
the repo, and it is negative — see the explicit "no tracker" finding in §9a.

**Implicit monotonicity only.** CTC collapse decoding and RNNT joints are
monotonic by construction; argmax change-points in W218 serve as boundary
events. The "played-cursor progress labels" offered to UPB in
`UPB_TRANSFER.md:45-46` (circularity flagged, phone-per-frame mapping toy
owed) were never implemented as a tracker: offline teacher spans (W214)
and the cursor-frozen yield actuation in closed-loop simulation (W164:
duck .3 / yield cursor-frozen / next-tick actuation) are the nearest
artefacts. No monotonic remaining-content regressor is deployed anywhere
in `stack/`.

**Alignment machinery actually in use:** forced alignment via XLSR-53 /
phoneme-CTC teachers for phone labels (W22 pool, W209 rebuild:
align fails=0 after exact-cache rebuild); CTC-segmentation for tone
attempts (W98, gate-failed §6); Viterbi DP over incumbent posteriors for
pseudo-gold (§4); lexicon DP phone→word bridge (closed at word level,
W74/W84/W91: PER→WER transfer zero at PER≈.37, joint lattice −.005 WER).
Label-trust chain measured early: 960H CTC gold err 0.030 s vs
Nemotron-RNNT silver 0.061 s; XLSR↔Nemotron word-boundary disagreement
0.34 s median (es) — silver-label progress claims are capped by aligner
noise, a lesson that transfers verbatim to UPB fits.

## 4. Lightweight GRU temporal representations; encoder distillation

**MEASURED-mature (within its panels) — compact GRUs step in <0.1 ms and
match batch forward.** `stack/duplex_stack.py:25-52` defines `SeqGRU`
(controller, hid256, 37→4) and `PhonGRU` (recogniser, hid64/128);
`make_stepper` (`:55-78`) builds GRUCell-stepped equivalents verified vs
prefix forward (ctrl 3e-7, recogniser 5e-6). Stepped BPE student:
max|Δlogit| 3.05e-05, argmax identical 150/150 (W126); per-tick costs
~0.08–0.09 ms for recogniser/boundary heads, Mimi encode ~7.8 ms/chunk
(W129/W130) — the tick budget is encode-bound, not GRU-bound.

**MEASURED — capacity law for the temporal trunk.** Architecture contest
at shard-0: 7 temporal arms vs GRU128×2 referent, none clears the bar;
GRU64×2 at 0.34× params within −.005/−.010 acc (saturated) (W33 Stage-1).
Fork-C BPE student: hid192 .596 → hid384 .471 → hid640 .463 WER, but
≥384 deltas are inside te150 noise and train loss .032/.010 indicates
unregularised memorisation (**W210 scope-noted by W219**; resolution is
the queued regularised W220 matrix on all 504 test items). RES10 hazard
head: hid32 underpowered (.649/.704), hid64 (19K params) .745/.747,
hid128 .756/.751 — capacity closed at 64–128, seed ensembling is the
stronger lever (W194). **FALSIFIED:** hid32 trunk for the hazard head.

**FALSIFIED — naive sequence distillation (label source irrelevant).**
Char-CTC GRU256 student on codec features: gold WER .990 vs
Moonshine-teacher-label .981 (teacher .145, incumbent bridge .807);
train150 WER .862@8ep — alignment learning fails, not label source
(`results-wave96-distill.md:12-26`). Retest with rate-matched BPE targets:
gold .547 / teacher .605, 0 feasibility violations (**W115 supersedes the
W96 reading**; transferred as T115-1). At scale the teacher-label cost
shrinks +.058→+.042 WER (W121) and seed variance is ±~.02 (W123:
gold .533/teacher .560 seed8). DSP features are marginal in the student
(latonly +.013, within noise, W210 arm B; latonly@scale .469 W134).

**MEASURED — pseudo-gold frame supervision transfers; posterior dark
knowledge (at the tested point) does not.** Teacher transcripts →
lexicon phones → Viterbi alignment on incumbent posteriors → frame
labels trains recognisers at +.093 PER label-noise cost and zero
downstream WER cost (.459/.789 vs gold .366/.807, **W102**,
`results-wave102-pseudogold.md:14-22`). Contrast W96: same teacher labels
as sequence-CTC failed completely — supervision *shape* (forced-aligned
frame labels) transfers, label source does not matter much.

**MEASURED-scoped/FALSIFIED-at-point — phoneme-posterior soft-KL (W216).**
Paired seed-7 arms (hid384, 20ep, te150): gold BPE-CTC .471 / +soft
phoneme-KL (α=.2, T=2, blank×0.1) .463 / +hard span-CE .468; pre-registered
KD-real bar (≤min−.03 = .438) **fails** (`results-wave216-kd-posterior.md:19-26`;
impl `experiments/w216_kd_posterior.py:98-112` disposable aux head,
posteriors pooled 50→12.5 Hz `:63-69`). W219 scope-down (load-bearing for
UPB): posteriors are **free-running** teacher outputs (receipt's
"gold-conditioned" claim is an error); effective α≈0.07–0.10 not 0.2
(E[fw]=0.36); T=2 over a 392-token vocab inflates unseen-token mass
0.9%→11.4%; fp16 caching zeroed ~35% of posterior entries. Verdict:
KD-NOT-REAL **only for that attenuated single point**; staged/logit-level
KD is queued untested (W220 queue item 2). The T210-3 design's predicted
α=0.2 operating point was never actually run.

**FALSIFIED — sharing strategies around the trunk.** Articulatory BCE aux
(schema vectors): dPERf within ±.007, shuffled control matches (W33,
transferred T32-1). Naive summed-loss multitask: phone PER +.064 (W107),
shrinking to +.017 at hid128 on embedding features (W112) — sharing
penalty is capacity-dependent. Flat SHARED BPE+boundary trunk loses on
every task (W135); hierarchical branching at λaux=0.3 passes its bar
(W149, §2). Echo-aux and agent-scalar appends around RES10-cont12: null
(W207 paired diffs ≤.007; W191 mean −.005 across 4 seeds). All
conditioning/multi-task variants around the single-task head are closed
at 258 episodes.

## 5. Codec latents / acoustic representations as measurers

**MEASURED — the 32-d quantised latents are the phone substrate; wider
taps are worse.** Mimi 512-d continuous encoder taps (pre-quantisation)
probe at PER .92–1.00 vs lat32 .548 linear/.426 GRU under identical
standardised probes (**W93**); learned-downsample taps at 75 Hz also fail
(.926–1.000) while the pretrained downsample output probes at .426
(W117: information presence ≠ extractability; pretrained temporal
compression is load-bearing). TapG@12.5 pooled GRU .462 is the best
tap variant but still trails the submitted latents+GRU path at scale.
No RVQ on the encode path: bottleneck = ConvDownsample 512@200Hz→32@12.5Hz
(W28 source read). UPB implication already transferred (T93-1/T117-1):
any UPB frontend-tap proposal needs a phone-decodability probe against
the quantised baseline first — width/rate superiority cannot be assumed.

**MEASURED — matched-budget feature ranking at small scale.**
Codec-lat32 PER .366 vs from-scratch log-mel .554 (mel+lat ≡ lat-only;
capacity doubling on mel .495 and a learned causal conv frontend .554
both fail to close the gap, W101/W105; causal mel@25Hz .811–.892 vs
lat32 .499, W152). Frozen Moonshine encoder embeddings (288d, offline)
beat lat32 (.344 vs .400 GRU PER, combined .296, W106) — but §2 prices
their causality: prefix-truncated .771/.875. Pretrained streaming
frontends dominate from-scratch encoders at this scale across the board:
Kroko-IT WER .082@RTF .05 (W92), Moonshine base EN .110 (W131), ZH CER
.166 (W111) vs in-house bridge .807. Licence is a first-class selector
(MIT Moonshine vs CC-BY-SA Kroko, T95-1).

**MEASURED — acoustic measurers that survived vs died.**
Survivors, all scoped: (a) teacher recognisers with matched-pipeline
floors (lv60/XLSR PER quoted only with the >0.30 fail-closed UNCALIBRATED
rule, W26b); (b) F0-contour fidelity through the codec itself — Mimi
round-trip logF0 corr .984 cmn / .997 en, RMSE .49/.30 st (W148), i.e.
pitch contours survive the shared substrate even though tone
*decodability* is unmeasured (§6); (c) STIT-style pool hygiene run locally
as W215 equivalents (frame-count vs duration×12.5 Hz ≤1f, split disjointness,
feasibility counters — §8). Deaths: linear probes on codec latents
under-read content (.549 vs .426 nonlinear, W72 — do not gate codec choice
on linear probes); symbol-aux heads; lexicon-constrained decoding as
implemented (W23); raw-vs-round-trip codec stop claims (OPEN, instruments
cannot separate stops even raw, C3).

**MEASURED-scoped — latent subtraction is a contrast representation, not
cancellation.** RES10 = lat_mic − lat_echo (re-encoded played reference):
best frame AUROC in all W171 arms (clean .953 / RIR .956 / delay .956 /
clip .953 / gain×2 .947 vs CONCAT .907–.934; learned FIR5 never beats it),
yet superposition error ≈1.03 even clean (W171). W217b under held-out
diffuse RIR: oracle RES10 .952 vs mic-only .933 (reference worth +.019),
CONCAT-oracle .949 — subtraction ≈ concatenation oracle-side; causal arms
.924–.942 ≈ mic-only (GCC-PHAT median delay error ~29 ms, p90 ~156 ms;
FIR17 best causal +.009, within episode noise n=53)
(`results-wave217b-rir-fixed.md:23-45`). Scope: synthetic RIR families,
single fixed user-RIR seed, n=24 stress subset / n=53 RIR panel; no real
far-field claim; decision-level gates (LONG/BC/ECHO replay) untested
under RIR. The shipped waveform-domain cleaners in `stack/duplex_stack.py`
(corr-gated Wiener `:142-173`, NLMS `:178-221`, stateful O(1) versions
W68 bit-identical to batch) remain the deployable echo path; RES10 is a
slow-loop evidence feature, not a canceller. See §9a for maturity.

## 6. Recognition of actually-pronounced content (vs target text)

**No standalone "pronounced-content recogniser" exists in pocket-duplex.**
What exists is a chain of calibrations around the distinction, each
MEASURED within its scope:

- **Floors are pipeline-relative, never absolute.** Teacher PER floors
  quoted only against matched G2P/corpus: IT floor double-unconfirmed
  (lv60 .455 / XLSR53 .373 on FLEURS-it vs espeak-it, both >0.30
  fail-closed, while UPB's matched-panel IT floor is .178 — corpus/G2P
  pipeline dominates the measurement, W26b/T95 in transfer doc). Coarse-
  projection floors are convention-relative (EN gain .026 vs IT .117
  under the identical map, W28/W29): report convention-decomposed floors
  before acoustic interpretation.
- **Pseudo-gold replaces target text with hypothesised pronunciation**
  (W102, §4): the recogniser is then trained on what a strong ASR hears,
  aligned by Viterbi on incumbent posteriors — viable wherever ASR +
  lexicon exist, at zero downstream WER cost. This is the only
  PD mechanism whose training labels describe pronounced (teacher-heard)
  content rather than citation text.
- **Citation vs realised tone labels both fail the gate** (W98/W141):
  XLSR-zh CTC-seg spans (CER .276) give F0-contour gate +.007; human
  FLEURS-cmn with sandhi-realised labels gives −.007 (citation −.022),
  per-class segment F0 means identical across tones, shuffle ≈ real.
  Three alignment families exhausted (W71/W82/W98/W141): the residual
  cause localises to segmentation/label realisation, not representation —
  tone remains **UNMEASURED**, and the credible next step is
  segmentation-by-construction material, not a fourth aligner. PD also
  audited UPB's own synthesis into this question: specified Chao tones
  are not rendered by the UPB preview (F0 drift −6…−8 st per tone,
  latent intended-label probe at exact chance, W140/T140-1), so generated
  audio cannot supply realised-tone supervision from that release.
- **Measurer input conditions change the answer.** Teacher normalisation
  (raw vs normfeat) moves quiet/generated-audio PER materially (W60:
  lg panel .55–.82 raw → .415 normfeat; real-speech control .232 native /
  .266 at −17 dB — level-invariant at normal levels). A recogniser scored
  on generated audio measures rendering + level + pipeline jointly;
  UPB's §69 anchor-calibration gate is the correct guard and PD's W60 is
  independent convergent evidence for it.
- **Scoring is always against gold words/phones on real speech** for
  WER/PER claims (test150/test504 protocols throughout); generated-audio
  PER (W59: frozen-gen .775 vs real-speech control .232/.266) is reported
  as a substrate diagnostic, never as capability. Calibration instrument:
  every PER carries its same-pipeline teacher floor with twin
  recall/false-alarm discipline inherited from W161 eval contract (§7).

## 7. Silence / pause / endpoint vs linguistic completion; EOS / EOT / interruption / YIELD

Four distinct mechanisms coexist in the shipped stack
(`stack/duplex_stack.py`, `stack/pocket_gen.py`); conflating them is the
single largest source of cross-project confusion. Inventory:

**EOS (generation stop).** `pocket_gen.py:65-69`: when the backbone EOS
logit crosses −1.0 a 1-frame countdown arms and generation stops. UPB
serves the same head at cfg2/thr−1 on guidance-combined z; Mynah serves
no-CFG/thr−4.0 — every PD EOS number is regime-bound (C1). Free-running
EOS-threshold rendering was tuned in W180 (−4.5, k=1: 100% calm +
conversational on its phrase set), **falsified as universal in W186**
(held-out phrases: calm 1.00 but conversational .67 < .80 bar;
polysyllabic "understood/ho capito" drawl 32–40f below threshold),
corrected to the **eos∨cap25 hybrid** (W189: 12/12 calm+conversational
incl. cap-fired cuts; fixed-frame forced stop remains the exact-duration
default). Mechanism note from W179/W190: in long generations the eos
operating range is [−5.6,−3.5], crossing −1 only at short-phrase ends,
and eos is a linear readout of z (zPCA+eos adds nothing over eos) — a
threshold tuned on one phrase-length regime does not transfer to another.

**EOT / turn-final (user-side endpointing).** Controller head
`SeqGRU` → `turn_final` = sustained p≥thr for 2 ticks
(`duplex_stack.py:367-368`, `:431`). Dialogue-grade ceiling measured
three times at scale: L15/DSP AUC ~.68 on 2,364 turn-finals (v5),
 vs .94 on read speech — read-speech finality does not transfer to
dialogue (transfer doc Wave6/8/9 entries). Silence-duration features
(`dsp_frame` sil/run counters `:97-101`, leaky peak tracker W61) are
inputs, not the decision: linguistic completion (transition relevance)
was chance from DSP (T1/T2 .54/.55) and weak from L15 (.58), own-question
prosody excepted (.96). Decision-point heads (RES10 cont12, §9a) predict
*continuation* (+320 ms), explicitly not intent — BC-vs-LONG remains
duration-dominated on natural AMI (W162: detection reliable, intent
still duration).

**Interruption / barge (evidence events).** Two shipped detectors with
different failure modes: `barge_jump` (NLMS-cleaned level rise ≥2 dB,
`duplex_stack.py:419-424`) and `barge_ratio` (played-aligned:
median-3-smoothed mic−played dB jump ≥16 dB vs trailing min, with
mic>played−20 and mic>−50 dB guards, `:280-296`). Ratio cuts false events
5.8× offline (0.0165 vs 0.0958/tick, W69) but regresses in-loop on the
mic noise floor during reference gaps — the −50 dB guard, not lag
compensation, is the fix (W78 correction to W77). At −12 dB user gain the
fixed gate breaks (W162: level arm .16, NLMS-residual most robust .63);
adaptive-gate rescue was **rejected** on validation selection (W169).
Composition law (shipped as contract comment, `:408-412`): detectors are
edge *events*; resuming suspension on quiet jump-evidence oscillates
(4.9–5.7 yields/episode) — resume gates on user-quiet absence instead
(W169: oscillation 4.88→1.84/LONG-episode, talkover 29t→15t, rates
unchanged; `eval_contract.user_quiet`).

**YIELD (actuation).** Distinct from all three above: suspend generation,
duck/fade, freeze the played cursor, confirm, then end the epoch
gracefully. Implemented forms: countdown-injection forced-stop rendering
(exact frames on 7/7 clips, W175: emitted==target 10–20f); tilt fade
anchored at the next *phone boundary* beats arbitrary-time actuation on
prosodic slope (−1.25 vs +0.16) and retention (.332 vs .417) for +50 ms
mean delay, hard cuts still click (W72); tentative-then-confirm policy
shape — reversible duck on onset evidence, yield only after 480 ms
sustained ratio evidence — separates perfectly on the synthetic panel
(E3 1.00, false-yield 0.00, W144) because onset intent is information-
starved by construction (W138: AUROC .48@onset, FLIP pairs exactly .500,
1.000@+480 ms). **Scope honesty:** W144 perfection is panel-specific —
natural AMI saturates at AUROC ~.73@+800 ms with LONG recall .62–.94
depending on scorer version (W158→W160 correction), and the corrected
full-panel benchmark (W162, 319 eps, LOMO) gives LONG .77–.96 / BC-false
.13–.58 by evidence type. The learned slow-loop successor (RES10 cont12
+ Platt-streamwise thresholds + user-quiet resume, D=2) is validated
end-to-end under recomputed evidence at full panel in W204 (§9a);
tentative-then-confirm *shape* stands, its synthetic-panel perfection
does not.

**Silence ≠ completion, mechanically.** Generated audio has a decoder
energy floor ≈ peak−31 dB (0 frames below peak−35 dB, W179): punctuation
produces no 160 ms gaps, so pause labels defined at peak−40 dB are
degenerate by construction (W176/W173B "100% energy-active" gens).
Relative-dip labels (rel-30: 22/512…152 positives after enlargement)
are energy-coupled (eos→dip AUROC .749@rel30 but znorm inverted, W179).
UPB's §71b finding (below) is the mirror image from the generation side:
missing terminal *content* suppresses EOS by ~−10 logits where fed
silence does not substitute — silence and completion are separate inputs
to the stop decision in both projects.

## 8. Corrected values for W210–W219 (the post-transfer delta)

| wave | superseded headline | corrected surviving claim | maturity |
|---|---|---|---|
| W210 | "capacity saturates ≥384" | Feasibility clean native (0/7407, stands); hid192 clearly worse (.596); ≥384 deltas (−.008/+.013) in te150 noise; train loss .032/.010 = unregularised memorisation confound | MEASURED-scoped |
| W213→W213b | RNNT deletion collapse (.863, 17 empty) | RNNT .606 ≈ CTC-half .619, empty 0/150, len .97; win bar still fails both clauses; half-rate loss head-free | MEASURED (fixed) |
| W214→W214b | word-end .896, rem-phones R² .788 (z wins) | Masked within-utt: word-end z .687 vs ≤.592 controls (halved, survives); rem-phones reversed: clock .719 > z .526; phone-end degenerate | MEASURED-scoped (12 EN utts, 1 voice) |
| W215 | "zero zero-gold items PASS" | 33/7916 all-zero failed-alignment golds (13/11/9/shard) missed by len==0 check; 1/505 test infeasible = stage-direction text; 15 rows pool-wide carry (…) / […] directions | MEASURED (hygiene) |
| W216 | "KD-NOT-REAL at α=0.2" | KD-NOT-REAL only at attenuated point (α-eff .07–.10, fp16 zeroing ~35%, free-running posteriors); staged/logit KD untested | FALSIFIED-at-point |
| W217→W217b | "reference adds nothing" (all tie) | VOID was +33 dB RIR bug; oracle ref +.019 (RES10 .952 vs mic .933); causal ≈ mic-only; FIR17 best causal (+.009, noise) | MEASURED-scoped |
| W218 | "1.8 ms/chunk streaming" | Wiring works; latency excludes encode, O(T²) recompute on ≤2.4 s clips; 0.70 rev/word = undertraining | MEASURED-wiring only |
| W219 | — | Dual-AGY adjudication; queue = regularised scaling×representation matrix on te504 (W220) + fixed logit KD | process |

Plus the W169–W207 block now validated at full panel (319 AMI episodes,
3 meetings, mirror still 503-capped): frozen-vs-recomputed feedback is
real and large for raw thresholds (ECHO 0.00→.74, bootstrap +.74
[+.62,+.85], W196/W206); Platt-streamwise selection transfers
(ECHO .10 single-seed W202, .15 ensemble W204, θ*=0.70 reselection =
frozen choice W203); depth D3's frozen BC benefit evaporates under
feedback (W200, D2 stays); multi-horizon/echo-aux/agent-scalar variants
all null (W181/W184/W191/W207). Simulator-gating correction (W196):
pre-W196 frozen sims lacked the SPEAK onset gate — within-wave pairings
stand, cross-wave frozen comparisons are confounded ±.02–.07.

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

## NOT verified (claims whose receipts/artifacts were not opened)

- Individual receipts beyond the ledger lines and the files read above:
  W100/W103/W115/W124/W128/W149/W155–W207 detail (numbers taken from
  `EVIDENCE_LEDGER.md` + overnight reports, not re-derived); W96/W102
  scripts read only via receipts.
- All `/tmp` caches and checkpoints (w216 posterior shards, w218 student,
  w196/w202/w204 partial JSONL, w22/w70/w76 pool caches) — existence and
  hashes as receipted, contents not inspected; several are disposable by
  the receipts' own statement.
- AMI raw audio and panel construction (mirror 503 ×3 probes; panel
  taken as receipted, W154/W155/W158 VOID chain taken from W160 banner).
- DGX2 runs (W174 smoke hashes as receipted; no remote state checked —
  read-only local audit only) and UPB worker artifacts (`tf_eos` code,
  S71/S71B raw JSON) — UPB side taken from `S71B_READOUT_RECEIPT.md`,
  `ACOUSTIC_LEG_RECEIPT.md`, `A2_READOUT_RECEIPT.md`, `STATE.md`,
  `docs/SUPERVISED_TRACK.md` §69–§71b as committed.
- STIT internals beyond PD's T167 inventory (cited as PD-verified there);
  Marimba/Liquid/Nemotron/Tyger model internals (PD probe receipts only).
- No PD job, test or script was executed for this audit; every number
  above is a citation, not a reproduction. Cross-project recommendations
  in §9a/§9b are therefore import candidates requiring UPB-side
  preregistration and calibration, not adopted results.



